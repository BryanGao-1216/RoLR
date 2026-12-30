"""RoLR embodied CoT annotation pipeline for local LeRobot v3 LIBERO datasets.

Pipeline stages (invoked via ``scripts/annotate.py``):
  1. ``cloud``      - Stage 1 cloud VLM keyframe annotation + Mode A stage-aligned expansion
  2. ``train-lora`` - Mode B Step 1: FSDP2 BF16 LoRA SFT of local Qwen3.5-9B + CPU safetensors merge
  3. ``infer``      - Mode B Step 2: stage-locked per-frame vLLM/Transformers inference + parquet export
  4. ``merge``      - Merge reasoning parquet into a LeRobot v3 dataset
"""

from __future__ import annotations

__all__ = ["common", "cloud", "lora", "mode_b", "merge"]
