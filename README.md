# RoLR: LIBERO Stage-Aligned Reasoning Annotation (Mode A & Mode B)

Stage-aligned embodied CoT annotation pipeline for local LeRobot v3 LIBERO (`/home/gaowenbin/workspace/datasets/libero`).

## Mode A — Stage-Aligned Cloud Keyframe Propagation (Zero Offset, Zero GPU Cost)

1. **Hybrid Keyframe Extraction** (`annotate/keyframes.py`):
   - Start frame `0` + debounced gripper transitions (`grasp` / `release`) + kinematic RDP waypoints (for zero-switch drawer/push tasks and long segments) + final frame `T-1`.
   - Stitches upright external (`agentview`) + wrist camera (`eye_in_hand`) into a labeled `512x280` dual-view image per keyframe.
2. **Stage 1 Cloud VLM Annotation** (`annotate/prompt.py`, `annotate/client.py`, `scripts/annotate_libero.py`):
   - One episode per API call (all keyframes together, 1,693 calls total) with physical-consistency audit + auto-retry + JSONL resume.
3. **Mode A Expansion** (`annotate/expand.py`):
   - Propagates each keyframe `k_j`'s audited `<think>...</think>` across `[k_j, k_{j+1})` into `outputs/libero_reasoning/libero_reasoning_mode_a.parquet`.

```bash
conda activate work
cd /home/gaowenbin/workspace/projects/RoLR

# Stage 1 + Mode A full annotation (resumable on Ctrl+C)
python scripts/annotate_libero.py --concurrency 16 --out outputs/libero_reasoning
```

## Mode B — Stage-Locked LoRA Fine-Tuning of Local Qwen3.5-9B for Per-Frame Visual Reasoning

Uses the Stage 1 audited keyframes (`~8,500` frames) to LoRA fine-tune `/home/gaowenbin/workspace/base_models/Qwen3.5-9B`, then generates dynamic per-frame visual reasoning for intermediate frames while **hard-locking each frame's ground-truth gripper state and stage subgoal** (zero early jumps, zero hallucinations).

- **LoRA targets** (`annotate/lora.py`): covers `full_attention` (`q/k/v/o_proj`), `linear_attention` GatedDeltaNet (`in_proj_qkv`, `in_proj_z`, `out_proj`), `MLP` (`gate/up/down_proj`), and `visual.merger`.
- **2× RTX 3090 (24 GB) friendly**: BF16 + PyTorch FSDP2 sharding (~12–14 GB VRAM/GPU, no `peft`/`bitsandbytes` required) + CPU shard-by-shard merge into canonical vLLM-ready safetensors.
- **Fast batched inference** (`scripts/infer_mode_b.py`): vLLM `TP=2` across both GPUs (supports `--stride 1|2|4` strictly within each stage, automatic resume, and per-frame physical-consistency fallback to Stage 1 keyframes).

```bash
cd /home/gaowenbin/workspace/projects/RoLR

# End-to-end: Step 1 (2-GPU FSDP2 LoRA SFT + CPU merge) -> Step 2 (2-GPU vLLM TP=2 inference)
bash scripts/run_mode_b.sh

# Optional: 2x faster intermediate-frame inference (still 0 stage boundary offset)
STRIDE=2 bash scripts/run_mode_b.sh

# Pilot inference on 4 episodes after merging
VLLM_USE_FLASHINFER_SAMPLER=0 /home/gaowenbin/miniconda3/envs/vllm/bin/python scripts/infer_mode_b.py \
  --model outputs/annotator_merged_9b --episodes 0,14,386,399 --out outputs/mode_b_pilot --tp 2
```
