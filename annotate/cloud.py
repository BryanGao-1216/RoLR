"""Stage 1 / Mode A: cloud VLM keyframe annotation, physical-consistency audit, and stage-aligned expansion."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from .common import (
    FRAME_NUM_RE,
    HOLDING_RE,
    NUMERIC_RE,
    EpisodeMeta,
    Keyframe,
    LiberoV3Reader,
    clean_think_text,
    extract_episode_bundle,
    load_jsonl_by_episode,
    parse_episode_ids,
    word_len_summary,
)

logger = logging.getLogger(__name__)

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


@dataclass
class UsageStats:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    retries: int = 0

    def add(self, usage: dict[str, Any] | None) -> None:
        self.requests += 1
        if not usage:
            return
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("completion_tokens_details") or {}
        self.reasoning_tokens += int(details.get("reasoning_tokens", 0) or 0)


class CloudVLMClient:
    """Async OpenAI-compatible multimodal client with bounded concurrency and exponential backoff."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int = 8,
        timeout: float = 120.0,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        thinking: str = "disabled",
        max_http_retries: int = 5,
        trust_env: bool | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self.max_http_retries = max_http_retries
        self.sem = asyncio.Semaphore(concurrency)
        self.usage = UsageStats()
        if trust_env is None:
            trust_env = "volces.com" not in base_url.lower()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0),
            limits=httpx.Limits(max_connections=max(concurrency * 2, 16), max_keepalive_connections=concurrency),
            trust_env=trust_env,
        )

    async def __aenter__(self) -> CloudVLMClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.aclose()

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.thinking in ("disabled", "enabled", "auto"):
            payload["thinking"] = {"type": self.thinking}
        return payload

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = self._build_payload(messages)
        last_err: Exception | None = None

        async with self.sem:
            for attempt in range(self.max_http_retries):
                try:
                    resp = await self._client.post(self.url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        self.usage.add(data.get("usage"))
                        return data["choices"][0]["message"]["content"]
                    if resp.status_code in (429, 500, 502, 503, 504):
                        self.usage.retries += 1
                        wait = min(60.0, (2.0**attempt) + random.uniform(0.0, 1.0))
                        logger.warning(
                            "HTTP %d (attempt %d/%d): %s; retrying in %.1fs",
                            resp.status_code,
                            attempt + 1,
                            self.max_http_retries,
                            resp.text[:200],
                            wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    raise RuntimeError(f"API HTTP {resp.status_code}: {resp.text[:500]}")
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = exc
                    self.usage.retries += 1
                    wait = min(60.0, (2.0**attempt) + random.uniform(0.0, 1.0))
                    logger.warning(
                        "Network error %s (attempt %d/%d); retrying in %.1fs",
                        type(exc).__name__,
                        attempt + 1,
                        self.max_http_retries,
                        wait,
                    )
                    await asyncio.sleep(wait)
        raise RuntimeError(f"API failed after {self.max_http_retries} attempts: {last_err}")


def build_keyframe_messages(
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


def audit_keyframe_annotations(
    items: list[dict[str, Any]], keyframes: list[Keyframe]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate structure and physical consistency for one episode's keyframes."""
    errors: list[str] = []
    n = len(keyframes)
    if len(items) != n:
        return [], [f"Expected {n} items, got {len(items)}"]

    cleaned: list[dict[str, Any]] = []
    for j, (raw, kf) in enumerate(zip(items, keyframes)):
        if not isinstance(raw, dict):
            errors.append(f"Item {j} is not a JSON object")
            continue
        scene = clean_think_text(raw.get("scene", ""))
        state = clean_think_text(raw.get("state", ""))
        subgoal = clean_think_text(raw.get("subgoal", "")).rstrip(".")
        think = clean_think_text(raw.get("think", ""))

        if not scene or not state or not subgoal or not think:
            errors.append(f"Keyframe {j}: missing one of scene/state/subgoal/think")
            continue

        words = think.split()
        if len(words) < 12 or len(words) > 90:
            errors.append(f"Keyframe {j}: think word count {len(words)} outside [12, 90]")

        if FRAME_NUM_RE.search(think):
            errors.append(f"Keyframe {j}: think mentions explicit frame/step index")
        if NUMERIC_RE.search(think) or re.search(r"\d", subgoal):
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
            if HOLDING_RE.search(state) or HOLDING_RE.search(think):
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


def expand_mode_a(keyframes_jsonl: Path, output_parquet: Path, report_json: Path | None = None) -> dict[str, Any]:
    """Propagate audited episode keyframes across [k_j, k_{j+1}) into per-frame Mode A parquet."""
    records_by_ep = load_jsonl_by_episode(keyframes_jsonl)
    rows: list[dict[str, Any]] = []
    event_counts: Counter[str] = Counter()
    word_lens: list[int] = []

    for ep_id in sorted(records_by_ep):
        rec = records_by_ep[ep_id]
        length = int(rec["length"])
        task_index = int(rec["task_index"])
        kfs = sorted(rec["keyframes"], key=lambda x: int(x["frame_index"]))
        if not kfs or int(kfs[0]["frame_index"]) != 0 or int(kfs[-1]["frame_index"]) != length - 1:
            raise ValueError(f"Episode {ep_id}: keyframes must cover [0, {length - 1}]")

        for j, kf in enumerate(kfs):
            event_counts[kf["event"]] += 1
            word_lens.append(len(kf["think"].split()))
            start_f = int(kf["frame_index"])
            end_f = int(kfs[j + 1]["frame_index"]) if j + 1 < len(kfs) else length
            reasoning = f"<think>{kf['think']}</think>"
            for t in range(start_f, end_f):
                rows.append(
                    {
                        "episode_index": ep_id,
                        "frame_index": t,
                        "task_index": task_index,
                        "stage_index": j,
                        "keyframe_frame": start_f,
                        "event": kf["event"],
                        "gripper": kf["gripper"],
                        "subgoal": kf["subgoal"],
                        "reasoning": reasoning,
                    }
                )

    df = pd.DataFrame(rows)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)

    summary = {
        "episodes": len(records_by_ep),
        "total_frames": len(df),
        "total_keyframes": len(word_lens),
        "avg_keyframes_per_episode": round(len(word_lens) / max(len(records_by_ep), 1), 2),
        "keyframe_events": dict(event_counts),
        "think_word_len": word_len_summary(word_lens),
        "output_parquet": str(output_parquet),
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, indent=2))
    return summary


async def _annotate_one(
    reader: LiberoV3Reader,
    client: CloudVLMClient,
    decode_sem: asyncio.Semaphore,
    ep_id: int,
    *,
    jpeg_quality: int,
    max_audit_retries: int,
) -> tuple[bool, dict[str, Any]]:
    async with decode_sem:
        ep, keyframes, data_urls = await asyncio.to_thread(
            extract_episode_bundle, reader, ep_id, jpeg_quality=jpeg_quality
        )

    feedback: list[str] | None = None
    last_raw = ""
    for attempt in range(1, max_audit_retries + 1):
        messages = build_keyframe_messages(ep, keyframes, data_urls, feedback=feedback)
        try:
            raw = await client.chat(messages)
            last_raw = raw
            cleaned, errors = audit_keyframe_annotations(parse_json_array(raw), keyframes)
            if not errors:
                return True, {
                    "episode_index": ep.episode_index,
                    "task_index": ep.task_index,
                    "task": ep.task,
                    "length": ep.length,
                    "attempts": attempt,
                    "keyframes": cleaned,
                }
            feedback = errors
            logger.debug("ep %d attempt %d audit errors: %s", ep_id, attempt, errors)
        except Exception as exc:
            feedback = [f"Output parsing/API error: {exc}"]
            logger.debug("ep %d attempt %d exception: %s", ep_id, attempt, exc)

    return False, {
        "episode_index": ep.episode_index,
        "task_index": ep.task_index,
        "task": ep.task,
        "length": ep.length,
        "errors": feedback or ["unknown error"],
        "last_raw": last_raw[:1500],
    }


async def _run_stage1(args: argparse.Namespace, out_dir: Path) -> None:
    load_dotenv(args.env_file)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if not (api_key and base_url and model):
        raise RuntimeError(f"Missing LLM_API_KEY / LLM_URL / LLM_MODEL in {args.env_file} or environment")

    reader = LiberoV3Reader(args.dataset)
    target_ids = parse_episode_ids(args.episodes, reader.episode_ids, args.limit)
    kf_path = out_dir / "keyframes.jsonl"
    fail_path = out_dir / "failed.jsonl"
    done_ids = set(load_jsonl_by_episode(kf_path).keys())
    pending = [i for i in target_ids if i not in done_ids]

    logger.info(
        "Stage 1: model=%s total=%d already_done=%d pending=%d concurrency=%d thinking=%s",
        model,
        len(target_ids),
        len(target_ids) - len(pending),
        len(pending),
        args.concurrency,
        args.thinking,
    )
    if not pending:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = n_fail = 0
    write_lock = asyncio.Lock()

    async with CloudVLMClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        thinking=args.thinking,
        trust_env=True if args.use_proxy else None,
    ) as client:
        decode_sem = asyncio.Semaphore(max(1, args.decode_concurrency))
        queue: asyncio.Queue[int] = asyncio.Queue()
        for ep_id in pending:
            queue.put_nowait(ep_id)

        with open(kf_path, "a", encoding="utf-8") as f_ok, open(fail_path, "a", encoding="utf-8") as f_fail:
            pbar = tqdm(total=len(pending), desc="Annotating episodes")

            async def _worker() -> None:
                nonlocal n_ok, n_fail
                while True:
                    try:
                        ep_id = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        ok, rec = await _annotate_one(
                            reader,
                            client,
                            decode_sem,
                            ep_id,
                            jpeg_quality=args.jpeg_quality,
                            max_audit_retries=args.max_audit_retries,
                        )
                        async with write_lock:
                            if ok:
                                f_ok.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f_ok.flush()
                                n_ok += 1
                            else:
                                f_fail.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f_fail.flush()
                                n_fail += 1
                            tok_k = (client.usage.prompt_tokens + client.usage.completion_tokens) / 1e3
                            pbar.set_postfix(ok=n_ok, fail=n_fail, tok=f"{tok_k:.1f}k")
                            pbar.update(1)
                    finally:
                        queue.task_done()

            await asyncio.gather(*(_worker() for _ in range(min(args.concurrency, len(pending)))))
            pbar.close()

        logger.info(
            "Stage 1 finished in %.1fs: ok=%d fail=%d requests=%d retries=%d prompt_tok=%d comp_tok=%d",
            time.time() - t0,
            n_ok,
            n_fail,
            client.usage.requests,
            client.usage.retries,
            client.usage.prompt_tokens,
            client.usage.completion_tokens,
        )


def run_cloud_annotation(args: argparse.Namespace) -> None:
    """Entry point for `scripts/annotate.py cloud`."""
    out_dir = Path(args.out)
    if not args.expand_only:
        asyncio.run(_run_stage1(args, out_dir))

    kf_path = out_dir / "keyframes.jsonl"
    if not kf_path.is_file() or kf_path.stat().st_size == 0:
        logger.warning("No successful keyframes found in %s; skipping Mode A expansion", kf_path)
        return

    summary = expand_mode_a(
        kf_path,
        out_dir / "libero_reasoning_mode_a.parquet",
        out_dir / "audit_report.json",
    )
    logger.info("Mode A expansion complete: %s", json.dumps(summary, ensure_ascii=False))
