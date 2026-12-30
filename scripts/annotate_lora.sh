torchrun --nproc-per-node 2 scripts/train_annotator_lora.py \
  --base_model /home/gaowenbin/workspace/base_models/Qwen3.5-9B \
  --keyframes outputs/libero_reasoning/keyframes.jsonl \
  --output_dir outputs/annotator_lora_9b \
  --merge_out outputs/annotator_merged_9b \
  --epochs 3 --batch_size 2 --grad_accum 8 --lr 1e-4 \
  --swanlab_project RoLR