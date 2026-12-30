#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3.5-9B (BF16 + FSDP2 on 2x RTX 3090) on Stage 1 LIBERO keyframes for Mode B annotation.

Examples:
    # 2-GPU FSDP2 BF16 LoRA SFT + automatic CPU merge to vLLM-ready checkpoint (~12-14 GB VRAM / 3090)
    torchrun --nproc-per-node 2 scripts/train_annotator_lora.py \
      --base_model /home/gaowenbin/workspace/base_models/Qwen3.5-9B \
      --keyframes outputs/libero_reasoning/keyframes.jsonl \
      --output_dir outputs/annotator_lora_9b \
      --merge_out outputs/annotator_merged_9b

    # Only merge an already trained LoRA adapter on CPU
    python scripts/train_annotator_lora.py --merge_only \
      --base_model /home/gaowenbin/workspace/base_models/Qwen3.5-9B \
      --output_dir outputs/annotator_lora_9b \
      --merge_out outputs/annotator_merged_9b
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from annotate.lora import (  # noqa: E402
    DEFAULT_QWEN35_LORA_TARGETS,
    inject_lora,
    merge_lora_to_hf,
    save_lora_adapter,
)
from annotate.mode_b import AnnotatorCollator, KeyframeSFTDataset, response_only_loss  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_annotator_lora")

PIXELS = 256 * 256


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="/home/gaowenbin/workspace/base_models/Qwen3.5-9B")
    p.add_argument("--dataset", default="/home/gaowenbin/workspace/datasets/libero")
    p.add_argument("--keyframes", default=str(REPO / "outputs" / "libero_reasoning" / "keyframes.jsonl"))
    p.add_argument("--output_dir", default=str(REPO / "outputs" / "annotator_lora_9b"))
    p.add_argument("--merge_out", default=str(REPO / "outputs" / "annotator_merged_9b"),
                   help="If non-empty, merge LoRA into standalone HF safetensors on CPU after training")
    p.add_argument("--merge_only", action="store_true", help="Skip training and only run CPU LoRA merge")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--no_vision_merger_lora", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    p.add_argument("--batch_size", type=int, default=2, help="Per-GPU micro-batch size")
    p.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (2 GPUs x 2 x 8 = 32 global)")
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=0, help="Save adapter every N steps (0 = save each epoch + final)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--swanlab_project", default="", help="Optional SwanLab project name for logging")
    p.add_argument("--run_name", default="annotator_qwen35_9b_lora")
    return p.parse_args()


def apply_fsdp2(model: torch.nn.Module, device: torch.device) -> None:
    """Shard frozen BF16 base weights + LoRA adapters across all GPUs via PyTorch FSDP2."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.model.visual.blocks:
        fully_shard(block, mp_policy=mp)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mp_policy=mp)
    # Shard lm_head as its own unit so calling core.lm_head(hidden) outside forward auto-unshards cleanly.
    fully_shard(model.lm_head, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model.to(device)


def main() -> None:
    args = parse_args()

    if args.merge_only:
        if not args.merge_out:
            raise ValueError("--merge_out must be set with --merge_only")
        merge_lora_to_hf(args.base_model, args.output_dir, args.merge_out)
        return

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    torch.manual_seed(args.seed + rank)

    processor = AutoProcessor.from_pretrained(
        args.base_model,
        padding_side="right",
        size={"shortest_edge": PIXELS, "longest_edge": PIXELS},
    )
    processor.tokenizer.padding_side = "right"

    dataset = KeyframeSFTDataset(args.dataset, args.keyframes)
    if rank == 0:
        logger.info("Loaded %d Stage 1 keyframe training samples from %s", len(dataset), args.keyframes)

    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if ddp else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=AnnotatorCollator(processor),
        num_workers=args.num_workers,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    # Load weights onto CPU first, inject LoRA, then shard onto GPUs with FSDP2 so 9B fits easily on 2x 24GB 3090.
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    include_merger = not args.no_vision_merger_lora
    inject_lora(
        model,
        target_modules=DEFAULT_QWEN35_LORA_TARGETS,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        include_vision_merger=include_merger,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if ddp and world > 1:
        apply_fsdp2(model, device)
    else:
        model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    swan = None
    if rank == 0 and args.swanlab_project:
        import swanlab

        swan = swanlab
        swan.init(project=args.swanlab_project, experiment_name=args.run_name, config=vars(args))

    if rank == 0:
        logger.info(
            "Starting LoRA SFT: world=%d, micro_bs=%d, grad_accum=%d (global_bs=%d), epochs=%d, total_steps=%d",
            world,
            args.batch_size,
            args.grad_accum,
            world * args.batch_size * args.grad_accum,
            args.epochs,
            total_steps,
        )

    model.train()
    global_step = 0
    accum_loss = 0.0
    micro_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = response_only_loss(model, batch)
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.detach().item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = accum_loss / args.grad_accum
                accum_loss = 0.0

                if ddp:
                    lt = torch.tensor([avg_loss], device=device)
                    dist.all_reduce(lt, op=dist.ReduceOp.AVG)
                    avg_loss = float(lt.item())

                if rank == 0 and (global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps):
                    gn = float(grad_norm.full_tensor().item()) if hasattr(grad_norm, "full_tensor") else float(grad_norm)
                    lr_now = scheduler.get_last_lr()[0]
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    logger.info(
                        "step %d/%d (ep %.2f) loss=%.4f grad_norm=%.2f lr=%.2e peak_vram=%.2fGB elapsed=%.1fs",
                        global_step,
                        total_steps,
                        epoch + (micro_step % len(loader)) / max(1, len(loader)),
                        avg_loss,
                        gn,
                        lr_now,
                        peak_gb,
                        time.time() - t0,
                    )
                    if swan is not None:
                        swan.log({"train/loss": avg_loss, "train/lr": lr_now, "train/grad_norm": gn}, step=global_step)

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_lora_adapter(
                        model,
                        Path(args.output_dir) / f"checkpoint-{global_step}",
                        base_model=args.base_model,
                        r=args.lora_r,
                        alpha=args.lora_alpha,
                        dropout=args.lora_dropout,
                        target_modules=DEFAULT_QWEN35_LORA_TARGETS,
                        include_vision_merger=include_merger,
                        is_rank0=(rank == 0),
                    )

                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    save_lora_adapter(
        model,
        args.output_dir,
        base_model=args.base_model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=DEFAULT_QWEN35_LORA_TARGETS,
        include_vision_merger=include_merger,
        is_rank0=(rank == 0),
    )

    if ddp:
        dist.barrier()

    # Release GPU memory before CPU merge on rank 0.
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    if rank == 0 and args.merge_out:
        logger.info("Merging LoRA adapter into standalone vLLM-ready model at %s ...", args.merge_out)
        merge_lora_to_hf(args.base_model, args.output_dir, args.merge_out)
        if swan is not None:
            swan.finish()

    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
