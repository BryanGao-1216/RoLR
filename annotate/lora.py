"""Native PyTorch LoRA (FSDP2-friendly, zero peft/bitsandbytes dependency), SFT trainer, and CPU safetensors merger."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForImageTextToText, AutoProcessor

from .common import PIXELS
from .mode_b import AnnotatorCollator, KeyframeSFTDataset, response_only_loss

logger = logging.getLogger(__name__)

# Covers full_attention (q/k/v/o), linear_attention GatedDeltaNet (in_proj_qkv/z, out_proj), and MLP.
DEFAULT_QWEN35_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
VISION_MERGER_TARGETS = ("linear_fc1", "linear_fc2")


class LoRALinear(nn.Module):
    """Drop-in wrapper around a frozen nn.Linear adding a trainable low-rank delta (B @ A) * (alpha / r)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def inject_lora(
    model: nn.Module,
    *,
    target_modules: Iterable[str] = DEFAULT_QWEN35_LORA_TARGETS,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    include_vision_merger: bool = True,
) -> list[str]:
    """Freeze all base parameters and wrap matching Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules)
    replaced: list[str] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        in_lm = "language_model" in name and leaf in targets
        in_merger = include_vision_merger and "visual.merger" in name and leaf in VISION_MERGER_TARGETS
        if in_lm or in_merger:
            _set_submodule(model, name, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            replaced.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "Injected LoRA (r=%d, alpha=%g) into %d linear layers: %.2fM trainable / %.2fB total (%.2f%%)",
        r,
        alpha,
        len(replaced),
        trainable / 1e6,
        total / 1e9,
        100.0 * trainable / max(total, 1),
    )
    return replaced


def collect_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather only LoRA A/B weights to CPU (works for both plain models and FSDP2 DTensor models)."""
    from torch.distributed.tensor import DTensor

    state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        t = p.full_tensor() if isinstance(p, DTensor) else p
        state[name] = t.detach().cpu().contiguous()
    return state


def save_lora_adapter(
    model: nn.Module,
    output_dir: str | Path,
    *,
    base_model: str,
    r: int,
    alpha: float,
    dropout: float,
    target_modules: Iterable[str],
    include_vision_merger: bool,
    is_rank0: bool = True,
) -> None:
    """Collective call (all ranks must enter under FSDP2); rank 0 writes adapter weights + metadata."""
    state = collect_lora_state_dict(model)
    if not is_rank0:
        return
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "lora_adapter.safetensors"), metadata={"format": "pt"})
    cfg = {
        "base_model": str(base_model),
        "r": int(r),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "scaling": float(alpha) / int(r),
        "target_modules": list(target_modules),
        "include_vision_merger": bool(include_vision_merger),
        "num_tensors": len(state),
    }
    (out / "lora_config.json").write_text(json.dumps(cfg, indent=2))
    logger.info("Saved LoRA adapter (%d tensors) to %s", len(state), out)


def load_lora_adapter(model: nn.Module, adapter_dir: str | Path) -> dict:
    """Load saved LoRA A/B weights into a model that already has LoRALinear injected."""
    ad = Path(adapter_dir)
    cfg = json.loads((ad / "lora_config.json").read_text())
    state = load_file(str(ad / "lora_adapter.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing or unexpected:
        raise RuntimeError(f"LoRA load mismatch: missing={lora_missing[:5]}, unexpected={unexpected[:5]}")
    return cfg


def merge_lora_to_hf(base_model_dir: str | Path, adapter_dir: str | Path, output_dir: str | Path) -> None:
    """Merge LoRA adapter into base safetensors shard-by-shard on CPU (preserves canonical keys for vLLM)."""
    base = Path(base_model_dir)
    ad = Path(adapter_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ad / "lora_config.json").read_text())
    scaling = float(cfg["scaling"])
    lora_state = load_file(str(ad / "lora_adapter.safetensors"))

    deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in lora_state.items():
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            b_key = prefix + ".lora_B"
            if b_key not in lora_state:
                raise KeyError(f"Missing {b_key} for {k}")
            deltas[prefix + ".weight"] = (v, lora_state[b_key])

    for p in base.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out / p.name)

    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {base}")

    merged_keys: set[str] = set()
    for shard in shards:
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                if key in deltas:
                    a, b = deltas[key]
                    orig_dtype = t.dtype
                    t = (t.float() + (b.float() @ a.float()) * scaling).to(orig_dtype).contiguous()
                    merged_keys.add(key)
                tensors[key] = t
        save_file(tensors, str(out / shard.name), metadata=metadata or {"format": "pt"})
        logger.info("Merged shard %s (%d tensors)", shard.name, len(tensors))

    unmatched = sorted(set(deltas.keys()) - merged_keys)
    if unmatched:
        raise RuntimeError(f"Some LoRA keys did not match any base safetensors key: {unmatched[:8]}")
    logger.info("Merged %d LoRA matrices into %s (vLLM-ready canonical safetensors)", len(merged_keys), out)


def _apply_fsdp2(model: nn.Module, device: torch.device) -> None:
    """Shard frozen BF16 base weights + LoRA adapters across GPUs via PyTorch FSDP2."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.model.visual.blocks:
        fully_shard(block, mp_policy=mp)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model.lm_head, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model.to(device)


def run_lora_training(args: argparse.Namespace) -> None:
    """Entry point for `scripts/annotate.py train-lora`."""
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

    splits_arg = getattr(args, "splits", "") or ""
    splits_list = [s.strip() for s in splits_arg.split(",") if s.strip()] or None
    dataset = KeyframeSFTDataset(args.dataset, args.keyframes, splits=splits_list)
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
        _apply_fsdp2(model, device)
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
    global_step = micro_step = 0
    accum_loss = 0.0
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
