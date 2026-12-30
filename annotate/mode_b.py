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

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoProcessor

from .common import (
    FRAME_NUM_RE,
    NUMERIC_RE,
    PIXELS,
    EpisodeMeta,
    MultiSplitV3Reader,
    claims_holding,
    clean_think_text,
    decode_episode_views,
    gripper_status_series,
    is_all_open_gripper,
    load_jsonl_by_key,
    parse_episode_keys,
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

ROBOTWIN_FRAME_SYSTEM_PROMPT = (
    "You are a dual-arm embodied robotics reasoning annotator for a bimanual ALOHA robot. Given the Head camera "
    "view (Picture 1), the Left Wrist camera view (Picture 2), the Right Wrist camera view (Picture 3), the global "
    "task instruction, the current physical phase, the ground-truth left/right gripper state (L:OPEN/CLOSED, "
    "R:OPEN/CLOSED), and the locked stage subgoal, write ONE concise English reasoning paragraph (25-65 words, "
    "plain text, no tags, no bullet points, no numeric units or frame indices). Describe the current table scene "
    "and both arms' states accurately from all three views, strictly obey the ground-truth left/right gripper state "
    "and locked subgoal, and never hallucinate unrelated objects. "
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
    *,
    embodiment: str = "libero",
    num_images: int | None = None,
) -> list[dict[str, Any]]:
    is_rt = embodiment == "robotwin"
    n_imgs = num_images if num_images is not None else (3 if is_rt else 2)
    sys_prompt = ROBOTWIN_FRAME_SYSTEM_PROMPT if is_rt else FRAME_SYSTEM_PROMPT
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {
            "role": "user",
            "content": [{"type": "image"} for _ in range(n_imgs)]
            + [{"type": "text", "text": build_frame_user_text(task, phase, gripper, subgoal)}],
        },
    ]
    if target_think is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_think}]})
    return msgs


def phase_for_keyframe(event: str) -> str:
    return event if event in ("initial", "final") else "in-progress"


def audit_frame_think(think: str, *, phase: str, gripper: str, embodiment: str = "libero") -> list[str]:
    """Check physical consistency and formatting of a single generated Mode B frame reasoning."""
    errs: list[str] = []
    max_words = 105 if embodiment == "robotwin" else 95
    words = think.split()
    if len(words) < 12 or len(words) > max_words:
        errs.append(f"word_count={len(words)}")
    if FRAME_NUM_RE.search(think):
        errs.append("mentions_frame_number")
    if NUMERIC_RE.search(think):
        errs.append("mentions_units")
    if phase != "initial" and "initial frame" in think.lower():
        errs.append("false_initial_frame")
    if is_all_open_gripper(gripper) and claims_holding(think):
        errs.append("open_claims_holding")
    return errs


@dataclass
class KeyframeSample:
    split: str
    episode_index: int
    frame_index: int
    task: str
    phase: str
    gripper: str
    subgoal: str
    think: str
    embodiment: str


class KeyframeSFTDataset(Dataset):
    """Dataset of Stage 1 cloud-annotated keyframes (single- or multi-split) for local 9B LoRA SFT."""

    def __init__(
        self,
        dataset_root: str | Path,
        keyframes_jsonl: str | Path,
        splits: list[str] | None = None,
    ) -> None:
        self.reader = MultiSplitV3Reader(dataset_root, splits=splits)
        self.embodiment = self.reader.embodiment
        self.num_images = len(self.reader.cameras)
        self.samples: list[KeyframeSample] = []
        single_name = self.reader.root.name if not self.reader.is_multi_split else None
        for (split, ep_id), rec in sorted(load_jsonl_by_key(keyframes_jsonl).items()):
            # Allow matching either `--dataset .../robotwin2.0` (split='clean') or `.../robotwin2.0/clean` (split='')
            if split in self.reader.readers:
                mapped_split = split
            elif single_name is not None and split == single_name:
                mapped_split = ""
            else:
                continue
            task = str(rec["task"])
            emb = str(rec.get("embodiment") or self.embodiment)
            for kf in rec["keyframes"]:
                self.samples.append(
                    KeyframeSample(
                        split=mapped_split,
                        episode_index=ep_id,
                        frame_index=int(kf["frame_index"]),
                        task=task,
                        phase=phase_for_keyframe(kf["event"]),
                        gripper=str(kf["gripper"]),
                        subgoal=str(kf["subgoal"]),
                        think=clean_think_text(kf["think"]),
                        embodiment=emb,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        ep = self.reader.load_episode((s.split, s.episode_index))
        images = decode_episode_views(ep, [s.frame_index])[0]
        messages = build_frame_messages(
            s.task,
            s.phase,
            s.gripper,
            s.subgoal,
            target_think=s.think,
            embodiment=s.embodiment,
            num_images=len(images),
        )
        return {"messages": messages, "images": images, "target": s.think}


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
    def __init__(
        self,
        model_dir: str,
        tp: int,
        gpu_mem: float,
        max_new_tokens: int,
        *,
        num_images: int = 2,
        embodiment: str = "libero",
    ) -> None:
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        self.num_images = num_images
        self.embodiment = embodiment
        size = {"shortest_edge": PIXELS, "longest_edge": PIXELS}
        self.processor = AutoProcessor.from_pretrained(model_dir, size=size)
        self.llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            tensor_parallel_size=tp,
            max_model_len=1536 if num_images >= 3 else 1024,
            gpu_memory_utilization=gpu_mem,
            limit_mm_per_prompt={"image": num_images},
            mm_processor_kwargs={"size": size},
            seed=0,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def generate_batch(self, items: list[dict[str, Any]]) -> list[str]:
        requests = []
        for it in items:
            msgs = build_frame_messages(
                it["task"],
                it["phase"],
                it["gripper"],
                it["subgoal"],
                embodiment=self.embodiment,
                num_images=self.num_images,
            )
            prompt = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, add_vision_id=True
            )
            requests.append({"prompt": prompt, "multi_modal_data": {"image": it["images"]}})
        outputs = self.llm.generate(requests, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]


class TransformersRunner:
    def __init__(
        self,
        model_dir: str,
        max_new_tokens: int,
        *,
        num_images: int = 2,
        embodiment: str = "libero",
    ) -> None:
        from transformers import AutoModelForImageTextToText

        self.num_images = num_images
        self.embodiment = embodiment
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
                build_frame_messages(
                    it["task"],
                    it["phase"],
                    it["gripper"],
                    it["subgoal"],
                    embodiment=self.embodiment,
                    num_images=self.num_images,
                ),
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
    ep_rec: dict[str, Any], ep: EpisodeMeta, stride: int
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition an episode into fixed Stage 1 keyframes and intermediate frames to infer."""
    length = int(ep_rec["length"])
    task = str(ep_rec["task"])
    kfs = sorted(ep_rec["keyframes"], key=lambda x: int(x["frame_index"]))
    grip = gripper_status_series(ep)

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


def _export_split_mode_b(
    split_records: dict[int, dict[str, Any]], output_parquet: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    stats_source: Counter[str] = Counter()
    audit_fallbacks = 0
    word_lens: list[int] = []

    for ep_id in sorted(split_records):
        rec = split_records[ep_id]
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

    return {
        "episodes": len(split_records),
        "total_frames": len(df),
        "sources": dict(stats_source),
        "audit_fallbacks": audit_fallbacks,
        "think_word_len": word_len_summary(word_lens),
        "output_parquet": str(output_parquet),
    }


def export_mode_b_parquet(
    episodes_jsonl: Path,
    out_dir: Path,
    report_json: Path,
    *,
    embodiment: str = "libero",
) -> dict[str, Any]:
    records_by_key = load_jsonl_by_key(episodes_jsonl)
    by_split: dict[str, dict[int, dict[str, Any]]] = {}
    for (split, ep_id), rec in records_by_key.items():
        by_split.setdefault(split, {})[ep_id] = rec

    prefix = "robotwin" if embodiment == "robotwin" else "libero"
    if list(by_split.keys()) == [""]:
        summary = _export_split_mode_b(by_split[""], out_dir / f"{prefix}_reasoning_mode_b.parquet")
    else:
        split_summaries: dict[str, Any] = {}
        total_eps = total_frames = total_fb = 0
        for sp in sorted(by_split):
            sp_name = sp or "default"
            pq_path = out_dir / sp_name / f"{prefix}_reasoning_mode_b.parquet"
            s = _export_split_mode_b(by_split[sp], pq_path)
            split_summaries[sp_name] = s
            total_eps += s["episodes"]
            total_frames += s["total_frames"]
            total_fb += s["audit_fallbacks"]
        summary = {
            "embodiment": embodiment,
            "episodes": total_eps,
            "total_frames": total_frames,
            "audit_fallbacks": total_fb,
            "splits": split_summaries,
        }

    report_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_mode_b_inference(args: argparse.Namespace) -> None:
    """Entry point for `scripts/annotate.py infer`."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_jsonl = out_dir / "mode_b_episodes.jsonl"

    splits_arg = getattr(args, "splits", "") or ""
    splits_list = [s.strip() for s in splits_arg.split(",") if s.strip()] or None
    reader = MultiSplitV3Reader(args.dataset, splits=splits_list)

    if not args.export_only:
        raw_kf_recs = load_jsonl_by_key(args.keyframes)
        # Allow matching either `--dataset .../robotwin2.0` (split='clean') or `.../robotwin2.0/clean` (split='')
        kf_recs: dict[tuple[str, int], dict[str, Any]] = {}
        single_name = reader.root.name if not reader.is_multi_split else None
        for (sp, ep_id), rec in raw_kf_recs.items():
            if sp in reader.readers:
                kf_recs[(sp, ep_id)] = rec
            elif single_name is not None and sp == single_name:
                kf_recs[("", ep_id)] = rec
        avail_keys = [k for k in reader.episode_keys if k in kf_recs]
        target_keys = parse_episode_keys(
            args.episodes,
            avail_keys,
            splits_arg=splits_arg,
            limit=args.limit,
            limit_per_split=getattr(args, "limit_per_split", 0),
        )
        done_keys = set(load_jsonl_by_key(ep_jsonl).keys())
        pending = [k for k in target_keys if k not in done_keys and k in kf_recs]

        logger.info(
            "Mode B inference: embodiment=%s splits=%s model=%s backend=%s total=%d done=%d pending=%d stride=%d bs=%d",
            reader.embodiment,
            reader.split_names,
            args.model,
            args.backend,
            len(target_keys),
            len(target_keys) - len(pending),
            len(pending),
            args.stride,
            args.batch_size,
        )

        if pending:
            num_images = len(reader.cameras)
            runner: Any = (
                VLLMRunner(
                    args.model,
                    args.tp,
                    args.gpu_mem,
                    args.max_new_tokens,
                    num_images=num_images,
                    embodiment=reader.embodiment,
                )
                if args.backend == "vllm"
                else TransformersRunner(
                    args.model,
                    args.max_new_tokens,
                    num_images=num_images,
                    embodiment=reader.embodiment,
                )
            )
            t0 = time.time()
            total_inferred = total_fallbacks = 0

            with open(ep_jsonl, "a", encoding="utf-8") as f_out:
                pbar = tqdm(pending, desc=f"Mode B ({reader.embodiment})")
                for ep_key in pbar:
                    ep_rec = kf_recs[ep_key]
                    ep = reader.load_episode(ep_key)
                    kf_by_frame, query_specs, frame_plan = plan_episode_frames(ep_rec, ep, args.stride)

                    generated_by_frame: dict[int, str] = {}
                    ep_fallbacks = 0

                    if query_specs:
                        q_fidxs = [q["frame_index"] for q in query_specs]
                        per_frame_views = decode_episode_views(ep, q_fidxs)
                        for q, imgs in zip(query_specs, per_frame_views):
                            q["images"] = imgs

                        for start in range(0, len(query_specs), args.batch_size):
                            chunk = query_specs[start : start + args.batch_size]
                            raw_outs = runner.generate_batch(chunk)
                            for q, raw_txt in zip(chunk, raw_outs):
                                cleaned = clean_think_text(raw_txt)
                                if not audit_frame_think(
                                    cleaned, phase=q["phase"], gripper=q["gripper"], embodiment=ep.embodiment
                                ):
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

                    out_rec: dict[str, Any] = {
                        "episode_index": ep.episode_index,
                        "task_index": int(ep_rec["task_index"]),
                        "length": int(ep_rec["length"]),
                        "embodiment": ep.embodiment,
                        "fallbacks": ep_fallbacks,
                        "frames": frames_out,
                    }
                    if ep.split:
                        out_rec["split"] = ep.split
                    f_out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    f_out.flush()
                    fps_rate = total_inferred / max(time.time() - t0, 1e-3)
                    pbar.set_postfix(frames=total_inferred, fb=total_fallbacks, f_s=f"{fps_rate:.1f}")

    if ep_jsonl.is_file() and ep_jsonl.stat().st_size > 0:
        summary = export_mode_b_parquet(
            ep_jsonl,
            out_dir,
            out_dir / "mode_b_audit_report.json",
            embodiment=reader.embodiment,
        )
        logger.info("Mode B export complete: %s", json.dumps(summary, ensure_ascii=False))
