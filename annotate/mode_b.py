"""Mode B: stage-locked single-frame reasoning prompt, SFT dataset/collator, and output auditor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .keyframes import LiberoV3Reader, decode_video_frames

FRAME_SYSTEM_PROMPT = (
    "You are an embodied robotics reasoning annotator. Given the External camera view (Picture 1), "
    "the Wrist camera view (Picture 2), the global task instruction, the current physical phase, "
    "the ground-truth gripper state, and the locked stage subgoal, write ONE concise English reasoning "
    "paragraph (25-60 words, plain text, no tags, no bullet points, no numbers or frame indices). "
    "Describe the current spatial scene and robot/gripper state accurately from both views, strictly obey "
    "the ground-truth gripper state and locked subgoal, and never hallucinate unrelated objects. "
    "Start with 'This is the initial frame.' ONLY when phase is 'initial'; never mention 'initial frame' otherwise."
)

_HOLDING_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bno longer\s)\b("
    r"(is|now|currently)\s+(holding|gripping|grasping|carrying|securing)"
    r"|has\s+(grasped|closed\s+around|closed\s+on|secured)"
    r"|closed\s+gripper"
    r"|carry\s+the\s+(grasped|held)"
    r"|transport\s+the\s+(grasped|held)"
    r"|gripped)\b",
    re.IGNORECASE,
)
_FRAME_NUM_RE = re.compile(r"\b(frame|keyframe|step)\s+\d+\b", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"\b\d+(\.\d+)?\s*(mm|cm|m|deg|degrees|steps|hz)\b", re.IGNORECASE)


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
    if event == "initial":
        return "initial"
    if event == "final":
        return "final"
    return "in-progress"


def clean_frame_think(raw: str) -> str:
    text = re.sub(r"</?think>", "", str(raw), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def audit_frame_think(think: str, *, phase: str, gripper: str) -> list[str]:
    """Check physical consistency and formatting of a single generated Mode B frame reasoning."""
    errs: list[str] = []
    words = think.split()
    if len(words) < 12 or len(words) > 95:
        errs.append(f"word_count={len(words)}")
    if _FRAME_NUM_RE.search(think):
        errs.append("mentions_frame_number")
    if _NUMERIC_RE.search(think):
        errs.append("mentions_units")
    if phase != "initial" and "initial frame" in think.lower():
        errs.append("false_initial_frame")
    if gripper == "OPEN" and _HOLDING_RE.search(think):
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
        with open(keyframes_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ep_id = int(rec["episode_index"])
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
                            think=clean_frame_think(kf["think"]),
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
    hidden = cap["h"][:, :-1][mask]
    # Run lm_head via forward (FSDP2 handles unsharding if lm_head is sharded on root unit).
    logits = core.lm_head(hidden).float()
    return F.cross_entropy(logits, tgt[mask], reduction="mean")
