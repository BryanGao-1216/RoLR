"""Mode B: stage-locked single-frame reasoning dataset/collator and batched vLLM/Transformers inference."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoProcessor

from .common import (
    FRAME_NUM_RE,
    HOLDING_RE,
    NUMERIC_RE,
    PIXELS,
    LiberoV3Reader,
    clean_think_text,
    decode_video_frames,
    load_jsonl_by_episode,
    parse_episode_ids,
    word_len_summary,
)

logger = logging.getLogger(__name__)

FRAME_SYSTEM_PROMPT = (
    "You are an embodied robotics reasoning annotator. Given the External camera view (Picture 1), "
    "the Wrist camera view (Picture 2), the global task instruction, the current physical phase, "
    "the ground-truth gripper state, and the locked stage subgoal, write ONE concise English reasoning "
    "paragraph (25-60 words, plain text, no tags, no bullet points, no numbers or frame indices). "
    "Describe the current spatial scene and robot/gripper state accurately from both views, strictly obey "
    "the ground-truth gripper state and locked subgoal, and never hallucinate unrelated objects. "
    "Start with 'This is the initial frame.' ONLY when phase is 'initial'; never mention 'initial frame' otherwise."
)


def build_frame_user_text(task: str, phase: str, gripper: str, subgoal: str) -> str:
    return (
        f"Global Task: {task}\n"
        f"Phase: {phase}\n"
        f"Gripper State: {gripper}\n"
        f"Locked Subgoal: {subgoal}\n"
        "Write the concise reasoning paragraph for this frame:"
    )


def build_frame_messages(
    task: str,
    phase: str,
    gripper: str,
    subgoal: str,
    target_think: str | None = None,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": FRAME_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": build_frame_user_text(task, phase, gripper, subgoal)},
            ],
        },
    ]
    if target_think is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_think}]})
    return msgs


def phase_for_keyframe(event: str) -> str:
    return event if event in ("initial", "final") else "in-progress"


def audit_frame_think(think: str, *, phase: str, gripper: str) -> list[str]:
    """Check physical consistency and formatting of a single generated Mode B frame reasoning."""
    errs: list[str] = []
    words = think.split()
    if len(words) < 12 or len(words) > 95:
        errs.append(f"word_count={len(words)}")
    if FRAME_NUM_RE.search(think):
        errs.append("mentions_frame_number")
    if NUMERIC_RE.search(think):
        errs.append("mentions_units")
    if phase != "initial" and "initial frame" in think.lower():
        errs.append("false_initial_frame")
    if gripper == "OPEN" and HOLDING_RE.search(think):
        errs.append("open_claims_holding")
    return errs


@dataclass
class KeyframeSample:
    episode_index: int
    frame_index: int
    task: str
    phase: str
    gripper: str
    subgoal: str
    think: str


class KeyframeSFTDataset(Dataset):
    """Dataset of Stage 1 cloud-annotated keyframes for LoRA fine-tuning a local Qwen3.5-9B annotator."""

    def __init__(self, dataset_root: str | Path, keyframes_jsonl: str | Path) -> None:
        self.reader = LiberoV3Reader(dataset_root)
        self.samples: list[KeyframeSample] = []
        for ep_id, rec in sorted(load_jsonl_by_episode(keyframes_jsonl).items()):
            task = str(rec["task"])
            for kf in rec["keyframes"]:
                self.samples.append(
                    KeyframeSample(
                        episode_index=ep_id,
                        frame_index=int(kf["frame_index"]),
                        task=task,
                        phase=phase_for_keyframe(kf["event"]),
                        gripper=str(kf["gripper"]),
                        subgoal=str(kf["subgoal"]),
                        think=clean_think_text(kf["think"]),
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        ep = self.reader.load_episode(s.episode_index)
        ext_img = decode_video_frames(ep.ext_video_path, ep.ext_from_ts, [s.frame_index], ep.fps)[0]
        wrist_img = decode_video_frames(ep.wrist_video_path, ep.wrist_from_ts, [s.frame_index], ep.fps)[0]
        messages = build_frame_messages(s.task, s.phase, s.gripper, s.subgoal, target_think=s.think)
        return {"messages": messages, "images": [ext_img, wrist_img], "target": s.think}


class AnnotatorCollator:
    """Right-padded multimodal collator masking prompt tokens (labels = -100) so only reasoning is supervised."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.processor.tokenizer.padding_side = "right"
        self._suffix = self._measure_suffix()

    def _measure_suffix(self) -> int:
        probe = "1234567890"
        conv = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {"role": "user", "content": [{"type": "text", "text": "usr"}]},
            {"role": "assistant", "content": [{"type": "text", "text": probe}]},
        ]
        full = self.processor.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        prefix = self.processor.apply_chat_template(
            conv[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not full.startswith(prefix + probe):
            return 2
        suffix = full[len(prefix + probe) :]
        return len(self.processor.tokenizer(suffix, add_special_tokens=False)["input_ids"])

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [
            self.processor.apply_chat_template(
                ex["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
                add_vision_id=True,
            )
            for ex in examples
        ]
        batch = self.processor(
            text=texts,
            images=[ex["images"] for ex in examples],
            return_tensors="pt",
            padding=True,
        )
        labels = batch["input_ids"].clone()
        for i, ex in enumerate(examples):
            n_target = len(self.processor.tokenizer(ex["target"], add_special_tokens=False)["input_ids"])
            seq_len = int(batch["attention_mask"][i].sum().item())
            prompt_len = seq_len - n_target - self._suffix
            if prompt_len <= 0:
                raise RuntimeError(f"Invalid prompt_len={prompt_len} (seq_len={seq_len}, n_target={n_target})")
            labels[i, :prompt_len] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def response_only_loss(model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute CE loss only at supervised response positions (avoids materializing full-seq 248k-vocab logits)."""
    inputs = dict(inputs)
    labels = inputs.pop("labels")
    core = model.module if hasattr(model, "module") else model
    cap: dict[str, torch.Tensor] = {}
    handle = core.model.language_model.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    try:
        model(**inputs, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()
    tgt = labels[:, 1:]
    mask = tgt != -100
    logits = core.lm_head(cap["h"][:, :-1][mask]).float()
    return F.cross_entropy(logits, tgt[mask], reduction="mean")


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
        from transformers import AutoModelForImageTextToText

        size = {"shortest_edge": PIXELS, "longest_edge": PIXELS}
        self.processor = AutoProcessor.from_pretrained(model_dir, padding_side="left", size=size)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
        ).eval()
        self.max_new_tokens = max_new_tokens

    def generate_batch(self, items: list[dict[str, Any]]) -> list[str]:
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
    """Partition an episode into fixed Stage 1 keyframes and intermediate frames to infer."""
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


def export_mode_b_parquet(episodes_jsonl: Path, output_parquet: Path, report_json: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    stats_source: Counter[str] = Counter()
    audit_fallbacks = 0
    word_lens: list[int] = []
    records = load_jsonl_by_episode(episodes_jsonl)

    for ep_id in sorted(records):
        rec = records[ep_id]
        task_index = int(rec["task_index"])
        audit_fallbacks += int(rec.get("fallbacks", 0))
        for fr in rec["frames"]:
            stats_source[fr["source"]] += 1
            think_plain = clean_think_text(fr["think"])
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

    summary = {
        "episodes": len(records),
        "total_frames": len(df),
        "sources": dict(stats_source),
        "audit_fallbacks": audit_fallbacks,
        "think_word_len": word_len_summary(word_lens),
        "output_parquet": str(output_parquet),
    }
    report_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_mode_b_inference(args: argparse.Namespace) -> None:
    """Entry point for `scripts/annotate.py infer`."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_jsonl = out_dir / "mode_b_episodes.jsonl"

    if not args.export_only:
        reader = LiberoV3Reader(args.dataset)
        kf_recs = load_jsonl_by_episode(args.keyframes)
        target_ids = parse_episode_ids(args.episodes, sorted(kf_recs.keys()), args.limit)
        done_ids = set(load_jsonl_by_episode(ep_jsonl).keys())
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
            total_inferred = total_fallbacks = 0

            with open(ep_jsonl, "a", encoding="utf-8") as f_out:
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
                                cleaned = clean_think_text(raw_txt)
                                if not audit_frame_think(cleaned, phase=q["phase"], gripper=q["gripper"]):
                                    generated_by_frame[q["frame_index"]] = cleaned
                                else:
                                    prev_valid = [
                                        t for t in generated_by_frame if q["keyframe_frame"] < t < q["frame_index"]
                                    ]
                                    if prev_valid:
                                        generated_by_frame[q["frame_index"]] = generated_by_frame[max(prev_valid)]
                                    else:
                                        generated_by_frame[q["frame_index"]] = clean_think_text(
                                            kf_by_frame[q["keyframe_frame"]]["think"]
                                        )
                                    ep_fallbacks += 1
                        total_inferred += len(query_specs)
                        total_fallbacks += ep_fallbacks

                    frames_out = []
                    for fp in frame_plan:
                        src_f = fp["source_frame"]
                        if src_f in kf_by_frame:
                            think = clean_think_text(kf_by_frame[src_f]["think"])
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
        summary = export_mode_b_parquet(
            ep_jsonl,
            out_dir / "libero_reasoning_mode_b.parquet",
            out_dir / "mode_b_audit_report.json",
        )
        logger.info("Mode B export complete: %s", json.dumps(summary, ensure_ascii=False))
