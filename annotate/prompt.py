"""Prompt builder, JSON parser, and physical-consistency auditor for LIBERO CoT annotation."""

from __future__ import annotations

import json
import re
from typing import Any

from .keyframes import EpisodeMeta, Keyframe

SYSTEM_PROMPT = """\
You are an expert robotics vision-language annotator producing concise, physically grounded Chain-of-Thought (CoT) reasoning for robot manipulation demonstrations.

You will receive:
1. A Global Task Instruction.
2. An ordered sequence of N keyframe images from ONE successful demonstration. Each image shows the External camera view (left) and Wrist camera view (right), together with ground-truth physical state hints (event and gripper OPEN/CLOSED).

Output ONLY a valid JSON array of length N (no markdown fences, no commentary) where element j describes Keyframe j:
[
  {
    "keyframe_index": 0,
    "scene": "One concise sentence tagging task-relevant objects and their positions in the external view, e.g., white mug (left-middle), left plate (left-front).",
    "state": "One concise sentence describing the robot arm and gripper state, strictly matching the ground-truth gripper status and wrist view.",
    "subgoal": "Short imperative English subgoal advancing the global task during the stage starting at this keyframe (or exactly 'finish' ONLY on the final keyframe). No numbers.",
    "think": "One coherent plain-text English paragraph (25-60 words, no line breaks, no tags) combining scene, state, brief spatial reasoning, and ending with the immediate subgoal."
  }
]

Strict rules:
- Produce EXACTLY N JSON objects in order (keyframe_index 0 .. N-1).
- Keyframe 0 ONLY: begin "think" with "This is the initial frame."
- Keyframe j > 0: NEVER write "initial frame". Internally compare against earlier keyframes to describe what changed, but NEVER mention frame numbers, step indices, "Success", or "Failure".
- Physical truth: When the ground-truth gripper is OPEN (and event is not GRASP), NEVER claim the robot is holding, gripping, or has grasped an object. When event is GRASP (gripper just closed), describe that the gripper is grasping/holding the target object and now needs to lift/move/place it. When event is RELEASE (gripper just opened), describe that the object has been released/placed and state the next subgoal (or finish if final).
- Only the final keyframe (keyframe_index N-1) may have subgoal == "finish". All earlier keyframes must state a concrete manipulation subgoal matching the Global Task Instruction—never hallucinate grasping irrelevant distractor objects.
- Always preserve the exact object and destination names from the Global Task Instruction (note that the external camera faces the robot, so "left"/"right" in the instruction may be in the robot's frame rather than image left/right—never contradict the instruction's naming, and use phrases like "on the right side of the view" only when referring to image position).
- Do NOT include raw numbers, coordinates, distances, or low-level motor directions (e.g. mm, degrees, frame numbers) in "think" or "subgoal".
"""

_HOLDING_RE = re.compile(
    r"\b(is|now|currently)\s+(holding|gripping|grasping|carrying|securing)\b|\bhas\s+grasped\b|\bgripped\b",
    re.IGNORECASE,
)
_FRAME_NUM_RE = re.compile(r"\b(frame|keyframe|step)\s+\d+\b", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"\b\d+(\.\d+)?\s*(mm|cm|m|deg|degrees|steps|hz)\b", re.IGNORECASE)


def build_messages(
    ep: EpisodeMeta,
    keyframes: list[Keyframe],
    image_data_urls: list[str],
    feedback: list[str] | None = None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Global Task Instruction: {ep.task}\n"
                f"Total Keyframes: {len(keyframes)}\n"
                "Below are the ordered keyframes with ground-truth physical hints:"
            ),
        }
    ]
    for kf, url in zip(keyframes, image_data_urls):
        hint = (
            f"Keyframe {kf.index} (event={kf.event}, ground_truth_gripper={kf.gripper}, "
            f"upcoming={kf.next_event}):"
        )
        content.append({"type": "text", "text": hint})
        content.append({"type": "image_url", "image_url": {"url": url}})

    tail = (
        f"Return ONLY the JSON array with exactly {len(keyframes)} objects "
        f"(keyframe_index 0 to {len(keyframes) - 1})."
    )
    if feedback:
        issues = "\n".join(f"- {err}" for err in feedback)
        tail += f"\n\nYour previous response failed validation with these issues—fix ALL of them:\n{issues}"
    content.append({"type": "text", "text": tail})

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Extract and parse the JSON array from an LLM response (tolerating markdown code fences)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in model output")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list, got {type(data).__name__}")
    return data


def clean_text(text: str) -> str:
    text = re.sub(r"</?think>", "", str(text), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def audit_annotations(items: list[dict[str, Any]], keyframes: list[Keyframe]) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate structure and physical consistency; returns (cleaned_items, errors)."""
    errors: list[str] = []
    n = len(keyframes)
    if len(items) != n:
        return [], [f"Expected {n} items, got {len(items)}"]

    cleaned: list[dict[str, Any]] = []
    for j, (raw, kf) in enumerate(zip(items, keyframes)):
        if not isinstance(raw, dict):
            errors.append(f"Item {j} is not a JSON object")
            continue
        scene = clean_text(raw.get("scene", ""))
        state = clean_text(raw.get("state", ""))
        subgoal = clean_text(raw.get("subgoal", "")).rstrip(".")
        think = clean_text(raw.get("think", ""))

        if not scene or not state or not subgoal or not think:
            errors.append(f"Keyframe {j}: missing one of scene/state/subgoal/think")
            continue

        words = think.split()
        if len(words) < 12 or len(words) > 90:
            errors.append(f"Keyframe {j}: think word count {len(words)} outside [12, 90]")

        if _FRAME_NUM_RE.search(think):
            errors.append(f"Keyframe {j}: think mentions explicit frame/step index")
        if _NUMERIC_RE.search(think) or re.search(r"\d", subgoal):
            errors.append(f"Keyframe {j}: contains disallowed numeric measurements")

        if j == 0 and "initial frame" not in think.lower():
            errors.append("Keyframe 0: think should start with 'This is the initial frame.'")
        if j > 0 and "initial frame" in think.lower():
            errors.append(f"Keyframe {j}: non-initial keyframe falsely says 'initial frame'")

        is_final = j == n - 1
        sub_is_finish = subgoal.lower() == "finish"
        if is_final and not sub_is_finish:
            errors.append(f"Keyframe {j} (final): subgoal must be 'finish', got {subgoal!r}")
        if not is_final and sub_is_finish:
            errors.append(f"Keyframe {j} (non-final): subgoal must not be 'finish'")

        if kf.gripper == "OPEN" and kf.event != "grasp":
            if _HOLDING_RE.search(state) or _HOLDING_RE.search(think):
                errors.append(
                    f"Keyframe {j}: ground_truth_gripper is OPEN (event={kf.event}) "
                    "but text claims robot is holding/gripping an object"
                )

        cleaned.append(
            {
                "keyframe_index": j,
                "frame_index": kf.frame_index,
                "event": kf.event,
                "gripper": kf.gripper,
                "scene": scene,
                "state": state,
                "subgoal": subgoal,
                "think": think,
            }
        )

    return cleaned, errors
