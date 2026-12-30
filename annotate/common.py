"""Shared utilities for LIBERO v3 reading, hybrid keyframe extraction, text auditing, and JSONL I/O."""

from __future__ import annotations

import base64
import io
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

EXTERNAL_CAM = "observation.images.image"
WRIST_CAM = "observation.images.image2"
DEFAULT_DATASET_DIR = "/home/gaowenbin/workspace/datasets/libero"
PIXELS = 256 * 256

# Shared physical-consistency and formatting regexes (used by both Mode A and Mode B auditors).
HOLDING_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bno longer\s)\b("
    r"(is|now|currently)\s+(holding|gripping|grasping|carrying|securing)"
    r"|has\s+(grasped|closed\s+around|closed\s+on|secured)"
    r"|closed\s+gripper"
    r"|carry\s+the\s+(grasped|held)"
    r"|transport\s+the\s+(grasped|held)"
    r"|gripped)\b",
    re.IGNORECASE,
)
FRAME_NUM_RE = re.compile(r"\b(frame|keyframe|step)\s+\d+\b", re.IGNORECASE)
NUMERIC_RE = re.compile(r"\b\d+(\.\d+)?\s*(mm|cm|m|deg|degrees|steps|hz)\b", re.IGNORECASE)


def clean_think_text(raw: Any) -> str:
    """Strip outer/stray <think> tags and normalize whitespace to a single line."""
    text = re.sub(r"</?think>", "", str(raw), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def load_jsonl_by_episode(path: str | Path) -> dict[int, dict[str, Any]]:
    """Read an episode-keyed JSONL file into {episode_index: record} (latest entry wins)."""
    records: dict[int, dict[str, Any]] = {}
    p = Path(path)
    if not p.is_file():
        return records
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[int(rec["episode_index"])] = rec
            except Exception:
                continue
    return records


def parse_episode_ids(episodes_arg: str, available_ids: list[int], limit: int = 0) -> list[int]:
    """Resolve optional comma-separated `--episodes` and `--limit` against available episode IDs."""
    ids = [int(x.strip()) for x in episodes_arg.split(",") if x.strip()] if episodes_arg else list(available_ids)
    return ids[:limit] if limit > 0 else ids


def word_len_summary(word_lens: list[int]) -> dict[str, int]:
    """Return min/median/max summary dict for a list of word counts."""
    if not word_lens:
        return {"min": 0, "median": 0, "max": 0}
    s = sorted(word_lens)
    return {"min": s[0], "median": s[len(s) // 2], "max": s[-1]}


@dataclass
class Keyframe:
    index: int            # 0..N-1 within the episode's keyframe list
    frame_index: int      # exact frame index in [0, length - 1]
    event: str            # "initial" | "grasp" | "release" | "waypoint" | "final"
    gripper: str          # "OPEN" | "CLOSED"
    next_event: str       # human-readable summary of what ends this stage


@dataclass
class EpisodeMeta:
    episode_index: int
    task_index: int
    task: str
    length: int
    actions: np.ndarray          # (T, 7) float64
    states: np.ndarray           # (T, 8) float64
    ext_video_path: Path
    ext_from_ts: float
    wrist_video_path: Path
    wrist_from_ts: float
    fps: float


class LiberoV3Reader:
    """Fast direct reader for local LeRobot v3 LIBERO datasets (parquet + AV1 mp4)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(self.info["fps"])

        tasks_df = pd.read_parquet(self.root / "meta" / "tasks.parquet")
        self.task_map: dict[int, str] = {int(row["task_index"]): str(idx) for idx, row in tasks_df.iterrows()}

        ep_files = sorted((self.root / "meta" / "episodes").glob("chunk-*/*.parquet"))
        ep_df = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
        self.ep_meta_map: dict[int, dict[str, Any]] = {
            int(row["episode_index"]): row.to_dict() for _, row in ep_df.iterrows()
        }
        self.episode_ids: list[int] = sorted(self.ep_meta_map.keys())
        self._data_cache: dict[tuple[int, int], pd.DataFrame] = {}
        self._cache_lock = threading.Lock()

    def _load_data_file(self, chunk_idx: int, file_idx: int) -> pd.DataFrame:
        key = (chunk_idx, file_idx)
        with self._cache_lock:
            if key in self._data_cache:
                return self._data_cache[key]
        rel = self.info["data_path"].format(chunk_index=chunk_idx, file_index=file_idx)
        df = pd.read_parquet(
            self.root / rel,
            columns=["episode_index", "frame_index", "action", "observation.state", "task_index"],
        )
        with self._cache_lock:
            self._data_cache[key] = df
            if len(self._data_cache) > 16:
                self._data_cache.pop(next(iter(self._data_cache)))
            return df

    def _video_path(self, cam: str, chunk_idx: int, file_idx: int) -> Path:
        rel = self.info["video_path"].format(video_key=cam, chunk_index=chunk_idx, file_index=file_idx)
        return self.root / rel

    def load_episode(self, episode_index: int) -> EpisodeMeta:
        m = self.ep_meta_map[episode_index]
        df = self._load_data_file(int(m["data/chunk_index"]), int(m["data/file_index"]))
        ep_df = df[df["episode_index"] == episode_index].sort_values("frame_index")
        actions = np.stack(ep_df["action"].to_numpy()).astype(np.float64)
        states = np.stack(ep_df["observation.state"].to_numpy()).astype(np.float64)
        task_index = int(ep_df["task_index"].iloc[0])

        ext_path = self._video_path(
            EXTERNAL_CAM,
            int(m[f"videos/{EXTERNAL_CAM}/chunk_index"]),
            int(m[f"videos/{EXTERNAL_CAM}/file_index"]),
        )
        wrist_path = self._video_path(
            WRIST_CAM,
            int(m[f"videos/{WRIST_CAM}/chunk_index"]),
            int(m[f"videos/{WRIST_CAM}/file_index"]),
        )
        return EpisodeMeta(
            episode_index=episode_index,
            task_index=task_index,
            task=self.task_map[task_index],
            length=len(actions),
            actions=actions,
            states=states,
            ext_video_path=ext_path,
            ext_from_ts=float(m[f"videos/{EXTERNAL_CAM}/from_timestamp"]),
            wrist_video_path=wrist_path,
            wrist_from_ts=float(m[f"videos/{WRIST_CAM}/from_timestamp"]),
            fps=self.fps,
        )


def _debounced_gripper_switches(actions: np.ndarray, min_hold: int = 3, min_gap: int = 5) -> list[tuple[int, str]]:
    """Return [(frame_index, 'grasp'|'release')] for stable gripper transitions."""
    grip = np.where(actions[:, -1] > 0, 1, -1)
    n = len(grip)
    switches: list[tuple[int, str]] = []
    cur = int(grip[0])
    last_t = -min_gap
    i = 1
    while i < n:
        if int(grip[i]) != cur:
            new_val = int(grip[i])
            end = min(n, i + min_hold)
            if np.all(grip[i:end] == new_val) and (i - last_t) >= min_gap:
                switches.append((i, "grasp" if new_val == 1 else "release"))
                cur = new_val
                last_t = i
                i = end
                continue
        i += 1
    return switches


def _rdp_split_point(pos: np.ndarray, a: int, b: int, margin: int = 12) -> tuple[int, float] | None:
    """Find the frame in (a + margin, b - margin) with max perpendicular deviation from segment pos[a]->pos[b]."""
    if b - a <= 2 * margin:
        return None
    seg = pos[a : b + 1]
    t = np.linspace(0.0, 1.0, len(seg))[:, None]
    line = seg[0] + (seg[-1] - seg[0]) * t
    err = np.linalg.norm(seg - line, axis=1)
    inner = err[margin : len(err) - margin]
    if len(inner) == 0:
        return None
    rel_idx = int(np.argmax(inner))
    return a + margin + rel_idx, float(inner[rel_idx])


def extract_keyframes(
    ep: EpisodeMeta,
    *,
    min_hold: int = 3,
    min_gap: int = 5,
    max_segment_len: int = 80,
    rdp_tol_m: float = 0.03,
) -> list[Keyframe]:
    """Extract physical keyframes: start + debounced gripper switches + RDP waypoints for long/0-switch segments + end."""
    n = ep.length
    grip = np.where(ep.actions[:, -1] > 0, 1, -1)
    pos = ep.states[:, :3]

    events: dict[int, str] = {0: "initial", n - 1: "final"}
    switches = _debounced_gripper_switches(ep.actions, min_hold=min_hold, min_gap=min_gap)
    for t, ev in switches:
        if 0 < t < n - 1:
            events[t] = ev

    force_split = len(switches) == 0
    cuts = sorted(events.keys())
    to_check = list(zip(cuts[:-1], cuts[1:]))
    while to_check:
        a, b = to_check.pop(0)
        if not force_split and (b - a) <= max_segment_len:
            continue
        res = _rdp_split_point(pos, a, b)
        if res is None:
            continue
        mid, dev = res
        if force_split or dev >= rdp_tol_m:
            events[mid] = "waypoint"
            force_split = False
            if (mid - a) > max_segment_len:
                to_check.append((a, mid))
            if (b - mid) > max_segment_len:
                to_check.append((mid, b))

    sorted_frames = sorted(events.keys())
    event_desc = {
        "grasp": "gripper will close to grasp target",
        "release": "gripper will open to release object",
        "waypoint": "arm will reach intermediate contact/turning point",
        "final": "task will reach completion",
    }

    keyframes: list[Keyframe] = []
    for idx, f in enumerate(sorted_frames):
        ev = events[f]
        g_str = "CLOSED" if grip[f] == 1 else "OPEN"
        if idx + 1 < len(sorted_frames):
            next_ev = events[sorted_frames[idx + 1]]
            next_desc = event_desc.get(next_ev, next_ev)
        else:
            next_desc = "none (final frame, task already completed)"
        keyframes.append(Keyframe(index=idx, frame_index=f, event=ev, gripper=g_str, next_event=next_desc))
    return keyframes


def decode_video_frames(video_path: Path, from_ts: float, frame_indices: list[int], fps: float) -> list[Image.Image]:
    """Decode exact frames at `from_ts + frame_idx / fps` from an MP4 file using PyAV."""
    targets = [from_ts + fi / fps for fi in frame_indices]
    half_step = 0.5 / fps
    images: list[Image.Image] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        tb = float(stream.time_base)

        start_pts = max(0, int((targets[0] - 0.1) / tb))
        container.seek(start_pts, stream=stream, backward=True)

        target_i = 0
        last_img: Image.Image | None = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts_s = frame.pts * tb
            if pts_s + half_step < targets[target_i]:
                continue
            img = frame.to_image().convert("RGB")
            last_img = img
            while target_i < len(targets) and pts_s + half_step >= targets[target_i]:
                images.append(img)
                target_i += 1
            if target_i >= len(targets):
                break

        while len(images) < len(targets):
            if last_img is None:
                raise RuntimeError(f"Failed to decode frames {frame_indices} from {video_path}")
            images.append(last_img)

    return images


def stitch_dual_view(ext_img: Image.Image, wrist_img: Image.Image, kf: Keyframe) -> Image.Image:
    """Create a 512x280 side-by-side image with a concise header banner."""
    w, h = ext_img.size
    banner_h = 24
    canvas = Image.new("RGB", (w * 2, h + banner_h), (24, 24, 24))
    canvas.paste(ext_img, (0, banner_h))
    canvas.paste(wrist_img, (w, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.line([(w, banner_h), (w, h + banner_h)], fill=(90, 90, 90), width=1)
    header = f"Step {kf.index} | External (Left) & Wrist (Right) | Event: {kf.event.upper()} | Gripper: {kf.gripper}"
    draw.text((8, 6), header, fill=(240, 240, 240))
    return canvas


def image_to_data_url(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_episode_bundle(
    reader: LiberoV3Reader,
    episode_index: int,
    *,
    jpeg_quality: int = 85,
) -> tuple[EpisodeMeta, list[Keyframe], list[str]]:
    """Load episode, extract hybrid keyframes, decode & stitch dual-view images as data URLs."""
    ep = reader.load_episode(episode_index)
    keyframes = extract_keyframes(ep)
    fidxs = [kf.frame_index for kf in keyframes]
    ext_imgs = decode_video_frames(ep.ext_video_path, ep.ext_from_ts, fidxs, ep.fps)
    wrist_imgs = decode_video_frames(ep.wrist_video_path, ep.wrist_from_ts, fidxs, ep.fps)
    data_urls = [
        image_to_data_url(stitch_dual_view(e, w, kf), quality=jpeg_quality)
        for e, w, kf in zip(ext_imgs, wrist_imgs, keyframes)
    ]
    return ep, keyframes, data_urls
