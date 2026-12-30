# RoLR: Robot Learning with Reasoning (LIBERO)

Stage-aligned embodied CoT annotation (`annotate/`), reasoning-augmented policy training (`policy/`, supporting both `action_first` and `think_first`), and real-time closed-loop LIBERO evaluation.

## Directory Layout

- `annotate/`: CoT annotation pipeline
  - `common.py` — LeRobot v3 reader, hybrid keyframe extraction, video decoding, shared audit rules
  - `cloud.py` — Stage 1 cloud VLM keyframe annotation & Mode A expansion
  - `lora.py` — Mode B Step 1: FSDP2 BF16 LoRA SFT & CPU safetensors merge
  - `mode_b.py` — Mode B Step 2: stage-locked per-frame vLLM/Transformers inference & export
  - `merge.py` — Atomic merge of reasoning parquet into LeRobot v3 dataset
- `policy/`: Policy training (`dataset.py`, `collator.py`, `model.py`, `trainer.py`, `muon.py`) & evaluation (`evaluator.py`, `plan_codec.py`, `ipc.py`)
- `scripts/`:
  - `annotate.py` — Unified annotation CLI (`cloud` | `train-lora` | `infer` | `merge`)
  - `train.sh` / `train_libero.py` / `train_dflash.py` — Policy & DFlash training
  - `eval.sh` / `eval_libero.py` / `serve_libero.py` — LIBERO / LIBERO-plus evaluation
- `configs/`:
  - `libero_action_think_3090.yaml`, `libero_think_action_3090.yaml` (2× RTX 3090 24G)
  - `libero_action_think_4090.yaml`, `libero_think_action_4090.yaml` (2× RTX 4090 48G)

## 1. CoT Annotation (`scripts/annotate.py`)

```bash
cd /home/gaowenbin/workspace/projects/RoLR

# Stage 1 + Mode A: cloud keyframe annotation -> Mode A parquet (resumable)
python scripts/annotate.py cloud --concurrency 16 --out outputs/libero_reasoning

# Mode B Step 1: 2-GPU FSDP2 LoRA SFT of Qwen3.5-9B + CPU merge (in `work` env)
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 scripts/annotate.py train-lora \
  --base_model /home/gaowenbin/workspace/base_models/Qwen3.5-9B \
  --keyframes outputs/libero_reasoning/keyframes.jsonl \
  --output_dir outputs/annotator_lora_9b \
  --merge_out outputs/annotator_merged_9b

# Mode B Step 2: stage-locked per-frame vLLM inference (in `vllm` env; use --stride 2 for 2x speedup)
VLLM_USE_FLASHINFER_SAMPLER=0 /home/gaowenbin/miniconda3/envs/vllm/bin/python scripts/annotate.py infer \
  --model outputs/annotator_merged_9b --tp 2 --stride 1

# Merge reasoning parquet into local LeRobot v3 dataset
python scripts/annotate.py merge \
  --dataset-dir /home/gaowenbin/workspace/datasets/libero \
  --reasoning-parquet outputs/libero_reasoning_mode_b/libero_reasoning_mode_b.parquet \
  --in-place
```

## 2. Policy Training & Evaluation

```bash
# Local 2x 3090 (action -> think / think -> action)
GPUS=0,1 nohup bash scripts/train.sh libero_action_think_3090 > train.log 2>&1 &
GPUS=0,1 nohup bash scripts/train.sh libero_think_action_3090 > train_think_action.log 2>&1 &

# 2x 4090 48G server
GPUS=4,5 MASTER_PORT=29611 nohup bash scripts/train.sh libero_think_action_4090 > train_think_action.log 2>&1 &

# Evaluation (automatically adapts to action_first or think_first via dataset_stats.json)
bash scripts/eval.sh libero /home/gaowenbin/workspace/trained_models/rolr_libero_qwen35_0.8b/final
```
