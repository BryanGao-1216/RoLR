#!/usr/bin/env python3
"""Mode B Stage 2 inference: generate stage-locked per-frame CoT reasoning across all LIBERO frames.

Stage 1 cloud keyframes are kept verbatim; intermediate frames within each stage [k_j, k_{j+1}) are
annotated by the fine-tuned local Qwen3.5-9B model (seeing External + Wrist views + ground-truth
gripper + locked stage subgoal), then audited for physical consistency.

Examples:
    # Fast batched vLLM inference across 2x RTX 3090 (run in `vllm` conda env!)
    VLLM_USE_FLASHINFER_SAMPLER=0 python scripts/infer_mode_b.py \
      --model outputs/annotator_merged_9b \
      --keyframes outputs/libero_reasoning/keyframes.jsonl \
      --out outputs/libero_reasoning_mode_b \
      --backend vllm --tp 2 --batch_size 64 --stride 1

    # Quick pilot on 5 episodes (or use --stride 2 / 4 for 2x-4x speedup within each stage)
    VLLM_USE_FLASHINFER_SAMPLER=0 python scripts/infer_mode_b.py \
      --model outputs/annotator_merged_9b \
      --keyframes outputs/libero_reasoning/keyframes.jsonl \
      --out outputs/mode_b_pilot \
      --episodes 0,14,386,399 --backend vllm --tp 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from annotate.keyframes import LiberoV3Reader, decode_video_frames  # noqa: E402
from annotate.mode_b import audit_frame_think, build_frame_messages, clean_frame_think  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("infer_mode_b")

PIXELS = 256 * 256


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(REPO / "outputs" / "annotator_merged_9b"), help="Merged HF model dir")
    p.add_argument("--dataset", default="/home/gaowenbin/workspace/datasets/libero")
    p.add_argument("--keyframes", default=str(REPO / "outputs" / "libero_reasoning" / "keyframes.jsonl"))
    p.add_argument("--out", default=str(REPO / "outputs" / "libero_reasoning_mode_b"))
    p.add_argument("--backend", default="vllm", choices=("vllm", "transformers"))
    p.add_argument("--tp", type=int, default=2, help="vLLM tensor_parallel_size (2 for Qwen3.5-9B on 2x 3090)")
    p.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    p.add_argument("--batch_size", type=int, default=64, help="Inference batch size (frames per batch)")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--stride", type=int, default=1,
                   help="Infer every S-th intermediate frame strictly within each stage [k_j, k_{j+1}) (1 = every frame)")
    p.add_argument("--episodes", default="", help="Comma-separated episode indices; empty = all in keyframes.jsonl")
    p.add_argument("--limit", type=int, default=0, help="At most N episodes (0 = all)")
    p.add_argument("--export_only", action="store_true", help="Skip inference and export parquet from mode_b_episodes.jsonl")
    return p.parse_args()


def load_keyframe_records(path: Path) -> dict[int, dict[str, Any]]:
    recs: dict[int, dict[str, Any]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[int(r["episode_index"])] = r
    return recs


def load_done_episodes(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.is_file():
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["episode_index"]))
            except Exception:
                continue
    return done


class VLLMRunner:
    def __init__(self, model_dir: str, tp: int, gpu_mem: float, max_new_tokens: int) -> None:
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        size = {"shortest_edge": PIXELS, "longest_edge": PIXELS}
        self.processor = AutoProcessor.from_pretrained(model_dir, size=size)
        self.llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            tensor_parallel_size=tp,
            max_model_len=1024,
            gpu_memory_utilization=gpu_mem,
            limit_mm_per_prompt={"image": 2},
            mm_processor_kwargs={"size": size},
            seed=0,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def generate_batch(self, items: list[dict[str, Any]]) -> list[str]:
        requests = []
        for it in items:
            msgs = build_frame_messages(it["task"], it["phase"], it["gripper"], it["subgoal"])
            prompt = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, add_vision_id=True
            )
            requests.append({"prompt": prompt, "multi_modal_data": {"image": it["images"]}})
        outputs = self.llm.generate(requests, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]


class TransformersRunner:
    def __init__(self, model_dir: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForImageTextToText

        size = {"shortest_edge": PIXELS, "longest_edge": PIXELS}
        self.processor = AutoProcessor.from_pretrained(model_dir, padding_side="left", size=size)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
        ).eval()
        self.max_new_tokens = max_new_tokens

    def generate_batch(self, items: list[dict[str, Any]]) -> list[str]:
        import torch

        texts = [
            self.processor.apply_chat_template(
                build_frame_messages(it["task"], it["phase"], it["gripper"], it["subgoal"]),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
                add_vision_id=True,
            )
            for it in items
        ]
        batch = self.processor(
            text=texts, images=[it["images"] for it in items], return_tensors="pt", padding=True
        ).to(self.model.device)
        in_len = batch["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = self.model.generate(**batch, do_sample=False, max_new_tokens=self.max_new_tokens)
        return [self.processor.tokenizer.decode(seq[in_len:], skip_special_tokens=True) for seq in out_ids]


def plan_episode_frames(
    ep_rec: dict[str, Any], actions: np.ndarray, stride: int
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition an episode into fixed Stage 1 keyframes and intermediate frames to infer.

    Returns:
      - kf_by_frame: {frame_idx: keyframe_dict}
      - query_specs: list of intermediate frames actually sent to the model (respecting stride inside each stage)
      - frame_plan: length-T metadata per frame mapping each frame to its stage & source query frame
    """
    length = int(ep_rec["length"])
    task = str(ep_rec["task"])
    kfs = sorted(ep_rec["keyframes"], key=lambda x: int(x["frame_index"]))
    grip = np.where(actions[:, -1] > 0, "CLOSED", "OPEN")

    kf_by_frame = {int(kf["frame_index"]): kf for kf in kfs}
    query_specs: list[dict[str, Any]] = []
    frame_plan: list[dict[str, Any]] = [None] * length  # type: ignore[list-item]

    for j, kf in enumerate(kfs):
        start_f = int(kf["frame_index"])
        end_f = int(kfs[j + 1]["frame_index"]) if j + 1 < len(kfs) else length
        subgoal = str(kf["subgoal"])

        # Keyframe itself keeps Stage 1 cloud annotation verbatim.
        frame_plan[start_f] = {
            "frame_index": start_f,
            "stage_index": j,
            "keyframe_frame": start_f,
            "event": kf["event"],
            "gripper": str(grip[start_f]),
            "subgoal": subgoal,
            "source_frame": start_f,
            "is_keyframe": True,
        }

        # Intermediate frames strictly inside (start_f, end_f)
        last_src = start_f
        for t in range(start_f + 1, end_f):
            if (t - start_f) % stride == 0:
                last_src = t
                query_specs.append(
                    {
                        "frame_index": t,
                        "stage_index": j,
                        "keyframe_frame": start_f,
                        "task": task,
                        "phase": "in-progress",
                        "gripper": str(grip[t]),
                        "subgoal": subgoal,
                    }
                )
            frame_plan[t] = {
                "frame_index": t,
                "stage_index": j,
                "keyframe_frame": start_f,
                "event": kf["event"],
                "gripper": str(grip[t]),
                "subgoal": subgoal,
                "source_frame": last_src,
                "is_keyframe": (last_src == start_f),
            }

    return kf_by_frame, query_specs, frame_plan


def export_parquet(episodes_jsonl: Path, output_parquet: Path, report_json: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    stats_source: Counter[str] = Counter()
    audit_fallbacks = 0
    word_lens: list[int] = []
    ep_count = 0

    with open(episodes_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep_count += 1
            ep_id = int(rec["episode_index"])
            task_index = int(rec["task_index"])
            audit_fallbacks += int(rec.get("fallbacks", 0))
            for fr in rec["frames"]:
                stats_source[fr["source"]] += 1
                think_plain = clean_frame_think(fr["think"])
                word_lens.append(len(think_plain.split()))
                rows.append(
                    {
                        "episode_index": ep_id,
                        "frame_index": int(fr["frame_index"]),
                        "task_index": task_index,
                        "stage_index": int(fr["stage_index"]),
                        "keyframe_frame": int(fr["keyframe_frame"]),
                        "event": fr["event"],
                        "gripper": fr["gripper"],
                        "subgoal": fr["subgoal"],
                        "reasoning": f"<think>{think_plain}</think>",
                        "source": fr["source"],
                    }
                )

    df = pd.DataFrame(rows).sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)

    word_lens.sort()
    summary = {
        "episodes": ep_count,
        "total_frames": len(df),
        "sources": dict(stats_source),
        "audit_fallbacks": audit_fallbacks,
        "think_word_len": {
            "min": word_lens[0] if word_lens else 0,
            "median": word_lens[len(word_lens) // 2] if word_lens else 0,
            "max": word_lens[-1] if word_lens else 0,
        },
        "output_parquet": str(output_parquet),
    }
    report_json.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_jsonl = out_dir / "mode_b_episodes.jsonl"

    if not args.export_only:
        reader = LiberoV3Reader(args.dataset)
        kf_recs = load_keyframe_records(Path(args.keyframes))
        if args.episodes:
            target_ids = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
        else:
            target_ids = sorted(kf_recs.keys())
        if args.limit > 0:
            target_ids = target_ids[: args.limit]

        done_ids = load_done_episodes(ep_jsonl)
        pending = [i for i in target_ids if i not in done_ids and i in kf_recs]
        logger.info(
            "Mode B inference: model=%s backend=%s total=%d done=%d pending=%d stride=%d batch_size=%d",
            args.model,
            args.backend,
            len(target_ids),
            len(target_ids) - len(pending),
            len(pending),
            args.stride,
            args.batch_size,
        )

        if pending:
            runner: Any = (
                VLLMRunner(args.model, args.tp, args.gpu_mem, args.max_new_tokens)
                if args.backend == "vllm"
                else TransformersRunner(args.model, args.max_new_tokens)
            )
            t0 = time.time()
            total_inferred = 0
            total_fallbacks = 0

            with open(ep_jsonl, "a") as f_out:
                pbar = tqdm(pending, desc="Mode B episodes")
                for ep_id in pbar:
                    ep_rec = kf_recs[ep_id]
                    ep = reader.load_episode(ep_id)
                    kf_by_frame, query_specs, frame_plan = plan_episode_frames(ep_rec, ep.actions, args.stride)

                    generated_by_frame: dict[int, str] = {}
                    ep_fallbacks = 0

                    if query_specs:
                        q_fidxs = [q["frame_index"] for q in query_specs]
                        ext_imgs = decode_video_frames(ep.ext_video_path, ep.ext_from_ts, q_fidxs, ep.fps)
                        wrist_imgs = decode_video_frames(ep.wrist_video_path, ep.wrist_from_ts, q_fidxs, ep.fps)
                        for q, e_img, w_img in zip(query_specs, ext_imgs, wrist_imgs):
                            q["images"] = [e_img, w_img]

                        for start in range(0, len(query_specs), args.batch_size):
                            chunk = query_specs[start : start + args.batch_size]
                            raw_outs = runner.generate_batch(chunk)
                            for q, raw_txt in zip(chunk, raw_outs):
                                cleaned = clean_frame_think(raw_txt)
                                errs = audit_frame_think(cleaned, phase=q["phase"], gripper=q["gripper"])
                                if not errs:
                                    generated_by_frame[q["frame_index"]] = cleaned
                                else:
                                    # Fallback to the latest valid frame in the same stage, else the Stage 1 keyframe.
                                    prev_valid = [
                                        t for t in generated_by_frame
                                        if q["keyframe_frame"] < t < q["frame_index"]
                                    ]
                                    if prev_valid:
                                        generated_by_frame[q["frame_index"]] = generated_by_frame[max(prev_valid)]
                                    else:
                                        generated_by_frame[q["frame_index"]] = clean_frame_think(
                                            kf_by_frame[q["keyframe_frame"]]["think"]
                                        )
                                    ep_fallbacks += 1
                        total_inferred += len(query_specs)
                        total_fallbacks += ep_fallbacks

                    frames_out = []
                    for fp in frame_plan:
                        src_f = fp["source_frame"]
                        if src_f in kf_by_frame:
                            think = clean_frame_think(kf_by_frame[src_f]["think"])
                            source = "cloud_keyframe"
                        else:
                            think = generated_by_frame[src_f]
                            source = "local_vlm" if src_f == fp["frame_index"] else "local_vlm_stride"
                        frames_out.append(
                            {
                                "frame_index": fp["frame_index"],
                                "stage_index": fp["stage_index"],
                                "keyframe_frame": fp["keyframe_frame"],
                                "event": fp["event"],
                                "gripper": fp["gripper"],
                                "subgoal": fp["subgoal"],
                                "think": think,
                                "source": source,
                            }
                        )

                    f_out.write(
                        json.dumps(
                            {
                                "episode_index": ep_id,
                                "task_index": int(ep_rec["task_index"]),
                                "length": int(ep_rec["length"]),
                                "fallbacks": ep_fallbacks,
                                "frames": frames_out,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f_out.flush()
                    fps_rate = total_inferred / max(time.time() - t0, 1e-3)
                    pbar.set_postfix(frames=total_inferred, fb=total_fallbacks, f_s=f"{fps_rate:.1f}")

    if ep_jsonl.is_file() and ep_jsonl.stat().st_size > 0:
        summary = export_parquet(
            ep_jsonl,
            out_dir / "libero_reasoning_mode_b.parquet",
            out_dir / "mode_b_audit_report.json",
        )
        logger.info("Mode B export complete: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
