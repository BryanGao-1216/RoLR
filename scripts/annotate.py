#!/usr/bin/env python3
"""Unified CLI for the RoLR reasoning annotation pipeline (LIBERO & RoboTwin 2.0).

Subcommands:
    cloud       Stage 1 cloud VLM keyframe annotation + Mode A stage-aligned parquet expansion
    train-lora  Mode B Step 1: FSDP2 BF16 LoRA SFT of local Qwen3.5-9B + CPU safetensors merge
    infer       Mode B Step 2: stage-locked per-frame vLLM/Transformers inference + parquet export
    merge       Merge per-frame reasoning parquet into a LeRobot v3 dataset

Examples (RoboTwin 2.0 clean only, 2,500 eps; random stays unseen):
    # 1. Stage 1 + Mode A (clean 2,500 eps; defaults to clean on robotwin2.0 root)
    python scripts/annotate.py cloud \
      --dataset /home/gaowenbin/workspace/datasets/robotwin2.0 \
      --out outputs/robotwin_reasoning --concurrency 16

    # 2. Mode B Step 1: LoRA SFT on clean keyframes + CPU merge
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 scripts/annotate.py train-lora \
      --dataset /home/gaowenbin/workspace/datasets/robotwin2.0 \
      --keyframes outputs/robotwin_reasoning/keyframes.jsonl \
      --output_dir outputs/robotwin_annotator_lora_9b \
      --merge_out outputs/robotwin_annotator_merged_9b

    # 3. Mode B Step 2: batched vLLM inference on clean (50 FPS -> stride 4 or 5 recommended)
    VLLM_USE_FLASHINFER_SAMPLER=0 python scripts/annotate.py infer \
      --dataset /home/gaowenbin/workspace/datasets/robotwin2.0 \
      --model outputs/robotwin_annotator_merged_9b \
      --keyframes outputs/robotwin_reasoning/keyframes.jsonl \
      --out outputs/robotwin_reasoning_mode_b --tp 2 --stride 4

    # 4. Merge reasoning parquet back into clean/ only
    python scripts/annotate.py merge \
      --dataset-dir /home/gaowenbin/workspace/datasets/robotwin2.0 \
      --reasoning-parquet outputs/robotwin_reasoning_mode_b --in-place
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_DATASET = "/home/gaowenbin/workspace/datasets/libero"
DEFAULT_BASE_9B = "/data2/gaowenbin/workspace/base_models/Qwen3.5-9B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified RoLR CoT annotation pipeline (LIBERO & RoboTwin 2.0).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- 1. cloud (Stage 1 + Mode A) ----
    p_cloud = sub.add_parser("cloud", help="Stage 1 cloud VLM keyframe annotation + Mode A expansion")
    p_cloud.add_argument("--dataset", default=DEFAULT_DATASET, help="Local LeRobot v3 dir (or multi-split root)")
    p_cloud.add_argument("--splits", default="", help="Optional comma-separated splits for multi-split root (e.g. clean,random)")
    p_cloud.add_argument("--out", default=str(REPO / "outputs" / "libero_reasoning"), help="Output directory")
    p_cloud.add_argument("--env_file", default=str(REPO / ".env"), help=".env with LLM_API_KEY, LLM_URL, LLM_MODEL")
    p_cloud.add_argument("--episodes", default="", help="Comma-separated episode IDs (`0,5` or `clean:0,random:5`); empty = all")
    p_cloud.add_argument("--limit", type=int, default=0, help="Annotate at most N episodes total (0 = all)")
    p_cloud.add_argument("--limit_per_split", type=int, default=0, help="Annotate at most N episodes per split (0 = all)")
    p_cloud.add_argument("--concurrency", type=int, default=12, help="Concurrent cloud API requests")
    p_cloud.add_argument("--max_audit_retries", type=int, default=3, help="Validation feedback retries per episode")
    p_cloud.add_argument("--thinking", default="disabled", choices=("disabled", "enabled", "auto"))
    p_cloud.add_argument("--temperature", type=float, default=0.0)
    p_cloud.add_argument("--max_tokens", type=int, default=4096)
    p_cloud.add_argument("--jpeg_quality", type=int, default=85)
    p_cloud.add_argument("--decode_concurrency", type=int, default=4, help="Max concurrent local video decodes")
    p_cloud.add_argument("--use_proxy", action="store_true", help="Route API calls through HTTP_PROXY/HTTPS_PROXY")
    p_cloud.add_argument("--expand_only", action="store_true", help="Skip API calls; expand existing keyframes.jsonl")

    # ---- 2. train-lora (Mode B Step 1) ----
    p_lora = sub.add_parser("train-lora", help="Mode B Step 1: FSDP2 BF16 LoRA SFT + CPU safetensors merge")
    p_lora.add_argument("--base_model", default=DEFAULT_BASE_9B)
    p_lora.add_argument("--dataset", default=DEFAULT_DATASET)
    p_lora.add_argument("--splits", default="", help="Optional comma-separated splits (default: clean on multi-split root)")
    p_lora.add_argument("--keyframes", default=str(REPO / "outputs" / "libero_reasoning" / "keyframes.jsonl"))
    p_lora.add_argument("--output_dir", default=str(REPO / "outputs" / "annotator_lora_9b"))
    p_lora.add_argument("--merge_out", default=str(REPO / "outputs" / "annotator_merged_9b"),
                        help="If non-empty, merge LoRA into standalone HF safetensors on CPU after training")
    p_lora.add_argument("--merge_only", action="store_true", help="Skip training and only run CPU LoRA merge")
    p_lora.add_argument("--lora_r", type=int, default=16)
    p_lora.add_argument("--lora_alpha", type=float, default=32.0)
    p_lora.add_argument("--lora_dropout", type=float, default=0.05)
    p_lora.add_argument("--no_vision_merger_lora", action="store_true")
    p_lora.add_argument("--epochs", type=int, default=3)
    p_lora.add_argument("--max_steps", type=int, default=0, help="Hard cap on optimizer steps (0 = full epochs)")
    p_lora.add_argument("--batch_size", type=int, default=2, help="Per-GPU micro-batch size")
    p_lora.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    p_lora.add_argument("--lr", type=float, default=1.0e-4)
    p_lora.add_argument("--weight_decay", type=float, default=0.01)
    p_lora.add_argument("--warmup_ratio", type=float, default=0.06)
    p_lora.add_argument("--max_grad_norm", type=float, default=1.0)
    p_lora.add_argument("--num_workers", type=int, default=4)
    p_lora.add_argument("--log_every", type=int, default=10)
    p_lora.add_argument("--save_every", type=int, default=0, help="Save adapter every N steps (0 = final only)")
    p_lora.add_argument("--seed", type=int, default=42)
    p_lora.add_argument("--swanlab_project", default="", help="Optional SwanLab project name")
    p_lora.add_argument("--run_name", default="annotator_qwen35_9b_lora")

    # ---- 3. infer (Mode B Step 2) ----
    p_inf = sub.add_parser("infer", help="Mode B Step 2: stage-locked per-frame vLLM/Transformers inference")
    p_inf.add_argument("--model", default=str(REPO / "outputs" / "annotator_merged_9b"), help="Merged HF model dir")
    p_inf.add_argument("--dataset", default=DEFAULT_DATASET)
    p_inf.add_argument("--splits", default="", help="Optional comma-separated splits for multi-split root (e.g. clean,random)")
    p_inf.add_argument("--keyframes", default=str(REPO / "outputs" / "libero_reasoning" / "keyframes.jsonl"))
    p_inf.add_argument("--out", default=str(REPO / "outputs" / "libero_reasoning_mode_b"))
    p_inf.add_argument("--backend", default="vllm", choices=("vllm", "transformers"))
    p_inf.add_argument("--tp", type=int, default=2, help="vLLM tensor_parallel_size")
    p_inf.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    p_inf.add_argument("--batch_size", type=int, default=64, help="Frames per batch")
    p_inf.add_argument("--max_new_tokens", type=int, default=128)
    p_inf.add_argument("--stride", type=int, default=1, help="Infer every S-th intermediate frame within each stage")
    p_inf.add_argument("--episodes", default="", help="Comma-separated episode IDs (`0,5` or `clean:0,random:5`); empty = all")
    p_inf.add_argument("--limit", type=int, default=0, help="At most N episodes total (0 = all)")
    p_inf.add_argument("--limit_per_split", type=int, default=0, help="At most N episodes per split (0 = all)")
    p_inf.add_argument("--export_only", action="store_true", help="Skip inference and export parquet from JSONL")

    # ---- 4. merge (LeRobot v3 merge) ----
    p_merge = sub.add_parser("merge", help="Merge reasoning parquet(s) into a LeRobot v3 dataset")
    p_merge.add_argument("--dataset-dir", type=Path, default=Path(DEFAULT_DATASET))
    p_merge.add_argument("--splits", default="", help="Optional comma-separated splits (default: clean on multi-split root)")
    p_merge.add_argument(
        "--reasoning-parquet",
        type=Path,
        default=REPO / "outputs" / "libero_reasoning_mode_b" / "libero_reasoning_mode_b.parquet",
        help="Path to reasoning parquet (or directory containing <split>/*.parquet for multi-split root)",
    )
    mode = p_merge.add_mutually_exclusive_group(required=True)
    mode.add_argument("--in-place", action="store_true", help="Modify --dataset-dir in place (atomic + backup)")
    mode.add_argument("--out-dir", type=Path, default=None, help="Write merged dataset to a new directory")
    p_merge.add_argument("--columns", nargs="+", default=["reasoning", "subgoal"])
    p_merge.add_argument("--strip-think-tags", action="store_true")
    p_merge.add_argument("--copy-videos", action="store_true", help="With --out-dir, copy videos/ instead of symlinking")
    p_merge.add_argument("--no-verify", action="store_true", help="Skip post-merge LeRobotDataset verification")

    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()

    if args.command == "cloud":
        from annotate.cloud import run_cloud_annotation

        run_cloud_annotation(args)
    elif args.command == "train-lora":
        from annotate.lora import run_lora_training

        run_lora_training(args)
    elif args.command == "infer":
        from annotate.mode_b import run_mode_b_inference

        run_mode_b_inference(args)
    elif args.command == "merge":
        from annotate.merge import run_merge

        run_merge(args)


if __name__ == "__main__":
    main()
