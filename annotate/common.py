"""Shared utilities for LeRobot v3 (LIBERO & RoboTwin 2.0) reading, hybrid keyframe extraction, auditing, and JSONL I/O."""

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
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

EXTERNAL_CAM = "observation.images.image"
WRIST_CAM = "observation.images.image2"
LIBERO_CAMERAS = (EXTERNAL_CAM, WRIST_CAM)
ROBOTWIN_CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
DEFAULT_DATASET_DIR = "/home/gaowenbin/workspace/datasets/libero"
PIXELS = 256 * 256

EpisodeKey = tuple[str, int]  # (split_name, episode_index); split_name == "" for single-root datasets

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
_CLAUSE_NEG_RE = re.compile(r"\b(not|no\s+longer|neither|never|without|none|nothing)\b", re.IGNORECASE)
_NOISY_TASK_SUBSTRINGS = ("without mentioning", "the bottle the")


def claims_holding(text: str) -> bool:
    """Return True if `text` affirmatively claims a gripper/arm is holding an object (ignoring negated clauses)."""
    for m in HOLDING_RE.finditer(text):
        clause_start = max(
            text.rfind(".", 0, m.start()),
            text.rfind(",", 0, m.start()),
            text.rfind(";", 0, m.start()),
            text.rfind(" and ", 0, m.start()),
        )
        prefix = text[clause_start + 1 : m.start()] if clause_start != -1 else text[: m.start()]
        if not _CLAUSE_NEG_RE.search(prefix):
            return True
    return False


def clean_think_text(raw: Any) -> str:
    """Strip outer/stray <think> tags and normalize whitespace to a single line."""
    text = re.sub(r"</?think>", "", str(raw), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def is_all_open_gripper(gripper: str) -> bool:
    """True when no gripper is closed (single-arm OPEN or bimanual L:OPEN, R:OPEN)."""
    g = gripper.strip().upper()
    return g == "OPEN" or g == "L:OPEN, R:OPEN"


def format_episode_key(key: EpisodeKey) -> str:
    split, ep_id = key
    return f"{split}:{ep_id}" if split else str(ep_id)


def load_jsonl_by_key(path: str | Path) -> dict[EpisodeKey, dict[str, Any]]:
    """Read an episode-keyed JSONL file into {(split, episode_index): record} (latest entry wins)."""
    records: dict[EpisodeKey, dict[str, Any]] = {}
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
                key: EpisodeKey = (str(rec.get("split", "")), int(rec["episode_index"]))
                records[key] = rec
            except Exception:
                continue
    return records


def load_jsonl_by_episode(path: str | Path) -> dict[int, dict[str, Any]]:
    """Backwards-compatible single-split loader into {episode_index: record}."""
    return {ep_id: rec for (_, ep_id), rec in load_jsonl_by_key(path).items()}


def parse_episode_keys(
    episodes_arg: str,
    available_keys: list[EpisodeKey],
    *,
    splits_arg: str = "",
    limit: int = 0,
    limit_per_split: int = 0,
) -> list[EpisodeKey]:
    """Resolve optional `--splits`, `--episodes` (`0,5` or `clean:0,random:5`), `--limit_per_split`, `--limit`."""
    avail_set = set(available_keys)
    keys = list(available_keys)

    if splits_arg:
        wanted_splits = [s.strip() for s in splits_arg.split(",") if s.strip()]
        keys = [k for k in keys if k[0] in wanted_splits]

    if episodes_arg:
        selected: list[EpisodeKey] = []
        seen: set[EpisodeKey] = set()
        splits_in_keys = list(dict.fromkeys(k[0] for k in keys))
        for tok in (x.strip() for x in episodes_arg.split(",") if x.strip()):
            if ":" in tok:
                sp, ep_s = tok.split(":", 1)
                k = (sp.strip(), int(ep_s.strip()))
                if k in avail_set and k not in seen:
                    selected.append(k)
                    seen.add(k)
            else:
                ep_i = int(tok)
                for sp in splits_in_keys:
                    k = (sp, ep_i)
                    if k in avail_set and k not in seen:
                        selected.append(k)
                        seen.add(k)
        keys = selected

    if limit_per_split > 0:
        counts: dict[str, int] = {}
        trimmed: list[EpisodeKey] = []
        for k in keys:
            c = counts.get(k[0], 0)
            if c < limit_per_split:
                trimmed.append(k)
                counts[k[0]] = c + 1
        keys = trimmed

    return keys[:limit] if limit > 0 else keys


def parse_episode_ids(episodes_arg: str, available_ids: list[int], limit: int = 0) -> list[int]:
    """Backwards-compatible episode-ID parser for single-split callers."""
    ids = [int(x.strip()) for x in episodes_arg.split(",") if x.strip()] if episodes_arg else list(available_ids)
    return ids[:limit] if limit > 0 else ids


def word_len_summary(word_lens: list[int]) -> dict[str, int]:
    """Return min/median/max summary dict for a list of word counts."""
    if not word_lens:
        return {"min": 0, "median": 0, "max": 0}
    s = sorted(word_lens)
    return {"min": s[0], "median": s[len(s) // 2], "max": s[-1]}


def detect_embodiment(info: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Infer ('robotwin' | 'libero', camera_keys) from a LeRobot v3 meta/info.json."""
    features = info.get("features") or {}
    state_shape = (features.get("observation.state") or {}).get("shape") or []
    if all(c in features for c in ROBOTWIN_CAMERAS) and len(state_shape) == 1 and int(state_shape[0]) == 14:
        return "robotwin", ROBOTWIN_CAMERAS
    if all(c in features for c in LIBERO_CAMERAS):
        return "libero", LIBERO_CAMERAS
    vid_keys = tuple(k for k, v in features.items() if (v or {}).get("dtype") == "video")
    if len(vid_keys) == 3 and len(state_shape) == 1 and int(state_shape[0]) == 14:
        return "robotwin", vid_keys
    if vid_keys:
        return "libero", vid_keys
    raise ValueError(f"Could not infer embodiment/cameras from info.json features: {sorted(features)}")


@dataclass
class Keyframe:
    index: int            # 0..N-1 within the episode's keyframe list
    frame_index: int      # exact frame index in [0, length - 1]
    event: str            # libero: initial|grasp|release|waypoint|final; robotwin: + left_/right_/dual_ variants
    gripper: str          # libero: "OPEN"|"CLOSED"; robotwin: "L:OPEN, R:OPEN" etc.
    next_event: str       # human-readable summary of what ends this stage


@dataclass
class EpisodeMeta:
    episode_index: int
    task_index: int
    task: str
    length: int
    actions: np.ndarray          # (T, D_act) float64
    states: np.ndarray           # (T, D_state) float64
    video_paths: tuple[Path, ...]
    video_from_ts: tuple[float, ...]
    fps: float
    embodiment: str = "libero"
    cameras: tuple[str, ...] = LIBERO_CAMERAS
    split: str = ""

    @property
    def ext_video_path(self) -> Path:
        return self.video_paths[0]

    @property
    def ext_from_ts(self) -> float:
        return self.video_from_ts[0]

    @property
    def wrist_video_path(self) -> Path:
        return self.video_paths[1]

    @property
    def wrist_from_ts(self) -> float:
        return self.video_from_ts[1]


class _IndexedParquetFile:
    """Compact numpy representation of one LeRobot v3 data parquet with O(1) episode slicing."""

    def __init__(self, path: Path) -> None:
        tbl = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "action", "observation.state", "task_index"],
        )
        ep_arr = tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        self.frame_index = tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        self.task_index = tbl["task_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        self.actions = np.stack(tbl["action"].to_numpy(zero_copy_only=False)).astype(np.float64)
        self.states = np.stack(tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64)

        # Build O(1) episode -> index slice (contiguous fast path) or index array
        self._ep_slices: dict[int, slice | np.ndarray] = {}
        n = len(ep_arr)
        if n > 0:
            change = np.flatnonzero(ep_arr[1:] != ep_arr[:-1]) + 1
            starts = np.concatenate(([0], change))
            ends = np.concatenate((change, [n]))
            for s, e in zip(starts, ends):
                ep_id = int(ep_arr[s])
                if ep_id not in self._ep_slices:
                    self._ep_slices[ep_id] = slice(int(s), int(e))
                else:
                    prev = self._ep_slices[ep_id]
                    prev_idx = np.arange(prev.start, prev.stop) if isinstance(prev, slice) else prev
                    self._ep_slices[ep_id] = np.concatenate((prev_idx, np.arange(int(s), int(e))))

    def get_episode(self, episode_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sel = self._ep_slices[episode_index]
        fi = self.frame_index[sel]
        act = self.actions[sel]
        st = self.states[sel]
        ti = self.task_index[sel]
        if len(fi) > 1 and not np.all(fi[:-1] <= fi[1:]):
            order = np.argsort(fi)
            act, st, ti = act[order], st[order], ti[order]
        return act, st, ti


def _pick_clean_task(candidates: list[str], fallback: str) -> str:
    """Pick the first clean instruction string from candidate paraphrases (avoiding known noisy templates)."""
    for cand in candidates:
        s = str(cand).strip()
        low = s.lower()
        if s and not any(bad in low for bad in _NOISY_TASK_SUBSTRINGS):
            return s
    return fallback


class LeRobotV3Reader:
    """Fast direct reader for a single local LeRobot v3 dataset (LIBERO or RoboTwin 2.0)."""

    def __init__(self, root: str | Path, split: str = "") -> None:
        self.root = Path(root)
        self.split = split
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(self.info["fps"])
        self.embodiment, self.cameras = detect_embodiment(self.info)

        tasks_df = pd.read_parquet(self.root / "meta" / "tasks.parquet")
        self.task_map: dict[int, str] = dict(
            zip(tasks_df["task_index"].astype(int).tolist(), tasks_df.index.astype(str).tolist())
        )

        ep_files = sorted((self.root / "meta" / "episodes").glob("chunk-*/*.parquet"))
        ep_df = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
        # Keep only the columns needed for episode loading (avoids copying 100+ stats columns per row).
        keep_cols = [c for c in ep_df.columns if not c.startswith("stats/")]
        ep_df = ep_df[keep_cols]
        ep_records = ep_df.to_dict("records")
        self.ep_meta_map: dict[int, dict[str, Any]] = {int(rec["episode_index"]): rec for rec in ep_records}
        self.episode_ids: list[int] = sorted(self.ep_meta_map.keys())
        self._data_cache: dict[tuple[int, int], _IndexedParquetFile] = {}
        self._cache_lock = threading.Lock()
        # Keep fewer huge RoboTwin parquets cached (~150 MB each) vs tiny LIBERO parquets.
        self._max_cached_files = 4 if self.embodiment == "robotwin" else 16

    def _load_data_file(self, chunk_idx: int, file_idx: int) -> _IndexedParquetFile:
        key = (chunk_idx, file_idx)
        with self._cache_lock:
            if key in self._data_cache:
                return self._data_cache[key]
        rel = self.info["data_path"].format(chunk_index=chunk_idx, file_index=file_idx)
        indexed = _IndexedParquetFile(self.root / rel)
        with self._cache_lock:
            self._data_cache[key] = indexed
            while len(self._data_cache) > self._max_cached_files:
                self._data_cache.pop(next(iter(self._data_cache)))
            return indexed

    def _video_path(self, cam: str, chunk_idx: int, file_idx: int) -> Path:
        rel = self.info["video_path"].format(video_key=cam, chunk_index=chunk_idx, file_index=file_idx)
        return self.root / rel

    def load_episode(self, episode_index: int) -> EpisodeMeta:
        m = self.ep_meta_map[episode_index]
        indexed = self._load_data_file(int(m["data/chunk_index"]), int(m["data/file_index"]))
        actions, states, task_indices = indexed.get_episode(episode_index)
        task_index = int(task_indices[0])

        fallback_task = self.task_map.get(task_index, "")
        ep_tasks = m.get("tasks")
        if ep_tasks is not None and len(ep_tasks) > 0:
            task_text = _pick_clean_task(list(ep_tasks), fallback_task)
        else:
            task_text = fallback_task

        video_paths = tuple(
            self._video_path(
                cam,
                int(m[f"videos/{cam}/chunk_index"]),
                int(m[f"videos/{cam}/file_index"]),
            )
            for cam in self.cameras
        )
        video_from_ts = tuple(float(m[f"videos/{cam}/from_timestamp"]) for cam in self.cameras)
        return EpisodeMeta(
            episode_index=episode_index,
            task_index=task_index,
            task=task_text,
            length=len(actions),
            actions=actions,
            states=states,
            video_paths=video_paths,
            video_from_ts=video_from_ts,
            fps=self.fps,
            embodiment=self.embodiment,
            cameras=self.cameras,
            split=self.split,
        )


# Backwards-compatible alias
LiberoV3Reader = LeRobotV3Reader


class MultiSplitV3Reader:
    """Unified reader for either a single LeRobot v3 root or a multi-split directory (e.g. robotwin2.0/{clean,random})."""

    def __init__(self, root: str | Path, splits: list[str] | None = None) -> None:
        self.root = Path(root)
        self.readers: dict[str, LeRobotV3Reader] = {}

        if (self.root / "meta" / "info.json").is_file():
            self.readers[""] = LeRobotV3Reader(self.root, split="")
            self.is_multi_split = False
        else:
            discovered = sorted(
                d.name for d in self.root.iterdir() if d.is_dir() and (d / "meta" / "info.json").is_file()
            )
            if not discovered:
                raise FileNotFoundError(
                    f"No meta/info.json found in {self.root} or its immediate subdirectories."
                )
            if splits:
                missing = [s for s in splits if s not in discovered]
                if missing:
                    raise ValueError(f"Requested splits {missing} not found under {self.root} (available: {discovered})")
                ordered = list(splits)
            elif "clean" in discovered:
                # Default strictly to `clean` on RoboTwin-style roots so held-out `random` stays invisible.
                ordered = ["clean"]
            else:
                ordered = discovered
            for sp in ordered:
                self.readers[sp] = LeRobotV3Reader(self.root / sp, split=sp)
            self.is_multi_split = True

        first_reader = next(iter(self.readers.values()))
        self.embodiment = first_reader.embodiment
        self.cameras = first_reader.cameras
        for sp, r in self.readers.items():
            if r.embodiment != self.embodiment or r.cameras != self.cameras:
                raise ValueError(
                    f"Inconsistent embodiment across splits: {sp!r} has ({r.embodiment}, {r.cameras}) "
                    f"vs ({self.embodiment}, {self.cameras})"
                )

        self.episode_keys: list[EpisodeKey] = [
            (sp, ep_id) for sp, r in self.readers.items() for ep_id in r.episode_ids
        ]

    @property
    def split_names(self) -> list[str]:
        return list(self.readers.keys())

    def load_episode(self, key: EpisodeKey) -> EpisodeMeta:
        split, ep_id = key
        return self.readers[split].load_episode(ep_id)


def binary_gripper_signals(ep: EpisodeMeta) -> dict[str, np.ndarray]:
    """Return RoLT-consistent binary gripper arrays (+1 = CLOSED, -1 = OPEN).

    - LIBERO: ``actions[:, -1] > 0`` -> +1 (CLOSED), else -1 (OPEN).
    - RoboTwin 2.0 (exact match to RoLT ``prepare_robotwin.py``):
      ``states[:, 6] < 0.5`` -> L +1 (CLOSED), ``states[:, 13] < 0.5`` -> R +1 (CLOSED).
    """
    if ep.embodiment == "robotwin":
        return {
            "L": np.where(ep.states[:, 6] < 0.5, 1, -1),
            "R": np.where(ep.states[:, 13] < 0.5, 1, -1),
        }
    return {"G": np.where(ep.actions[:, -1] > 0, 1, -1)}


def gripper_status_series(ep: EpisodeMeta) -> list[str]:
    """Per-frame human-readable gripper status matching RoLT's exact binary convention."""
    sigs = binary_gripper_signals(ep)
    if ep.embodiment == "robotwin":
        lg, rg = sigs["L"], sigs["R"]
        return [
            f"L:{'CLOSED' if lg[i] == 1 else 'OPEN'}, R:{'CLOSED' if rg[i] == 1 else 'OPEN'}"
            for i in range(ep.length)
        ]
    g = sigs["G"]
    return ["CLOSED" if g[i] == 1 else "OPEN" for i in range(ep.length)]


def _debounced_binary_switches(
    grip: np.ndarray,
    *,
    min_hold: int = 3,
    min_gap: int = 5,
    prefix: str = "",
) -> list[tuple[int, str]]:
    """Return [(frame_index, '<prefix>grasp'|'<prefix>release')] for stable binary (+1 closed / -1 open) transitions."""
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
                ev = f"{prefix}grasp" if new_val == 1 else f"{prefix}release"
                switches.append((i, ev))
                cur = new_val
                last_t = i
                i = end
                continue
        i += 1
    return switches


def _rdp_split_point(
    ys: np.ndarray,
    a: int,
    b: int,
    *,
    margin: int = 12,
    metric: str = "l2",
) -> tuple[int, float] | None:
    """Find the frame in (a + margin, b - margin) with max deviation from segment ys[a]->ys[b]."""
    if b - a <= 2 * margin:
        return None
    seg = ys[a : b + 1]
    t = np.linspace(0.0, 1.0, len(seg))[:, None]
    line = seg[0] + (seg[-1] - seg[0]) * t
    diff = seg - line
    err = np.abs(diff).max(axis=1) if metric == "linf" else np.linalg.norm(diff, axis=1)
    inner = err[margin : len(err) - margin]
    if len(inner) == 0:
        return None
    rel_idx = int(np.argmax(inner))
    return a + margin + rel_idx, float(inner[rel_idx])


def _merge_simultaneous_bimanual_events(
    l_switches: list[tuple[int, str]],
    r_switches: list[tuple[int, str]],
    *,
    window: int = 5,
    length: int,
) -> dict[int, str]:
    """Combine L and R gripper switches, merging simultaneous transitions within `window` frames."""
    raw = sorted(
        [(t, "L", ev) for t, ev in l_switches if 0 < t < length - 1]
        + [(t, "R", ev) for t, ev in r_switches if 0 < t < length - 1],
        key=lambda x: x[0],
    )
    events: dict[int, str] = {}
    i = 0
    while i < len(raw):
        t1, arm1, ev1 = raw[i]
        if i + 1 < len(raw):
            t2, arm2, ev2 = raw[i + 1]
            if arm1 != arm2 and (t2 - t1) <= window:
                # Merge at t2 so both gripper states have already transitioned at the keyframe.
                acts = {ev1.split("_", 1)[1], ev2.split("_", 1)[1]}
                if acts == {"grasp"}:
                    merged_ev = "dual_grasp"
                elif acts == {"release"}:
                    merged_ev = "dual_release"
                else:
                    l_ev = ev1 if arm1 == "L" else ev2
                    r_ev = ev2 if arm2 == "R" else ev1
                    merged_ev = f"{l_ev}+{r_ev}"
                events[t2] = merged_ev
                i += 2
                continue
        events[t1] = ev1
        i += 1
    return events


def extract_keyframes(
    ep: EpisodeMeta,
    *,
    min_hold: int = 3,
    min_gap: int = 5,
    max_segment_len: int | None = None,
    rdp_tol_m: float = 0.03,
    rdp_tol_deg: float = 20.0,
) -> list[Keyframe]:
    """Extract physical keyframes: start + RoLT-consistent gripper switches + RDP waypoints + end."""
    n = ep.length
    grip_strs = gripper_status_series(ep)
    sigs = binary_gripper_signals(ep)
    events: dict[int, str] = {0: "initial", n - 1: "final"}

    if ep.embodiment == "robotwin":
        l_sw = _debounced_binary_switches(sigs["L"], min_hold=min_hold, min_gap=min_gap, prefix="left_")
        r_sw = _debounced_binary_switches(sigs["R"], min_hold=min_hold, min_gap=min_gap, prefix="right_")
        merged = _merge_simultaneous_bimanual_events(l_sw, r_sw, window=5, length=n)
        events.update(merged)
        n_switches = len(merged)
        # RoLT joint-space RDP: 12-DoF joint angles in degrees, max-abs deviation
        traj = np.rad2deg(np.concatenate([ep.states[:, 0:6], ep.states[:, 7:13]], axis=1))
        seg_cap = max_segment_len if max_segment_len is not None else 150
        rdp_tol = rdp_tol_deg
        rdp_margin = 20
        rdp_metric = "linf"
    else:
        switches = _debounced_binary_switches(sigs["G"], min_hold=min_hold, min_gap=min_gap)
        for t, ev in switches:
            if 0 < t < n - 1:
                events[t] = ev
        n_switches = len(switches)
        traj = ep.states[:, :3]
        seg_cap = max_segment_len if max_segment_len is not None else 80
        rdp_tol = rdp_tol_m
        rdp_margin = 12
        rdp_metric = "l2"

    force_split = n_switches == 0
    cuts = sorted(events.keys())
    to_check = list(zip(cuts[:-1], cuts[1:]))
    while to_check:
        a, b = to_check.pop(0)
        if not force_split and (b - a) <= seg_cap:
            continue
        res = _rdp_split_point(traj, a, b, margin=rdp_margin, metric=rdp_metric)
        if res is None:
            continue
        mid, dev = res
        if force_split or dev >= rdp_tol:
            events[mid] = "waypoint"
            force_split = False
            if (mid - a) > seg_cap:
                to_check.append((a, mid))
            if (b - mid) > seg_cap:
                to_check.append((mid, b))

    sorted_frames = sorted(events.keys())
    event_desc = {
        "grasp": "gripper will close to grasp target",
        "release": "gripper will open to release object",
        "left_grasp": "left gripper will close to grasp target",
        "left_release": "left gripper will open to release object",
        "right_grasp": "right gripper will close to grasp target",
        "right_release": "right gripper will open to release object",
        "dual_grasp": "both grippers will close to grasp target(s)",
        "dual_release": "both grippers will open to release object(s)",
        "left_grasp+right_release": "left gripper will close while right gripper opens (handover/switch)",
        "left_release+right_grasp": "left gripper will open while right gripper closes (handover/switch)",
        "waypoint": "arm(s) will reach intermediate contact/turning point",
        "final": "task will reach completion",
    }

    keyframes: list[Keyframe] = []
    for idx, f in enumerate(sorted_frames):
        ev = events[f]
        if idx + 1 < len(sorted_frames):
            next_ev = events[sorted_frames[idx + 1]]
            next_desc = event_desc.get(next_ev, next_ev)
        else:
            next_desc = "none (final frame, task already completed)"
        keyframes.append(Keyframe(index=idx, frame_index=f, event=ev, gripper=grip_strs[f], next_event=next_desc))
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


def decode_episode_views(ep: EpisodeMeta, frame_indices: list[int]) -> list[list[Image.Image]]:
    """Decode all cameras of `ep` at `frame_indices`, returning per-frame lists `[cam0, cam1, ...]`."""
    per_cam = [
        decode_video_frames(vp, ts, frame_indices, ep.fps)
        for vp, ts in zip(ep.video_paths, ep.video_from_ts)
    ]
    return [[per_cam[c][i] for c in range(len(per_cam))] for i in range(len(frame_indices))]


def stitch_views(views: list[Image.Image], kf: Keyframe, embodiment: str = "libero") -> Image.Image:
    """Stitch 2-view (LIBERO: 512x280) or 3-view (RoboTwin: 960x268) frame with concise state header."""
    if embodiment == "robotwin" and len(views) == 3:
        tile_w, tile_h = 320, 240
        banner_h = 28
        resized = [im.resize((tile_w, tile_h), Image.BILINEAR) for im in views]
        canvas = Image.new("RGB", (tile_w * 3, tile_h + banner_h), (24, 24, 24))
        for idx, im in enumerate(resized):
            canvas.paste(im, (idx * tile_w, banner_h))
        draw = ImageDraw.Draw(canvas)
        for x in (tile_w, tile_w * 2):
            draw.line([(x, banner_h), (x, tile_h + banner_h)], fill=(90, 90, 90), width=1)
        header = (
            f"Step {kf.index} | Head (Left) · Left Wrist (Mid) · Right Wrist (Right) "
            f"| Event: {kf.event.upper()} | Gripper: {kf.gripper}"
        )
        draw.text((8, 7), header, fill=(240, 240, 240))
        return canvas

    ext_img, wrist_img = views[0], views[1]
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


def stitch_dual_view(ext_img: Image.Image, wrist_img: Image.Image, kf: Keyframe) -> Image.Image:
    """Backwards-compatible LIBERO 2-view stitcher."""
    return stitch_views([ext_img, wrist_img], kf, embodiment="libero")


def image_to_data_url(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_episode_bundle(
    reader: MultiSplitV3Reader | LeRobotV3Reader,
    episode_key: EpisodeKey | int,
    *,
    jpeg_quality: int = 85,
) -> tuple[EpisodeMeta, list[Keyframe], list[str]]:
    """Load episode, extract hybrid keyframes, decode & stitch multi-view images as data URLs."""
    ep = reader.load_episode(episode_key) if isinstance(reader, MultiSplitV3Reader) else reader.load_episode(int(episode_key))  # type: ignore[arg-type]
    keyframes = extract_keyframes(ep)
    fidxs = [kf.frame_index for kf in keyframes]
    per_frame_views = decode_episode_views(ep, fidxs)
    data_urls = [
        image_to_data_url(stitch_views(views, kf, ep.embodiment), quality=jpeg_quality)
        for views, kf in zip(per_frame_views, keyframes)
    ]
    return ep, keyframes, data_urls
