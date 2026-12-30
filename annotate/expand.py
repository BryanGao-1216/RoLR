"""Mode A expansion: propagate audited episode keyframes to every frame with zero temporal offset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def expand_mode_a(keyframes_jsonl: Path, output_parquet: Path, report_json: Path | None = None) -> dict[str, Any]:
    """Expand episode-level keyframe annotations to per-frame reasoning parquet (Mode A: exact stage alignment).

    For an episode of length T with sorted keyframes k_0 = 0 < k_1 < ... < k_m = T - 1:
      - Frames t in [k_j, k_{j+1}) inherit keyframe k_j's audited reasoning (stage j).
      - Frame t == T - 1 inherits keyframe k_m's final ('finish') reasoning (stage m).
    """
    records_by_ep: dict[int, dict[str, Any]] = {}
    with open(keyframes_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records_by_ep[int(rec["episode_index"])] = rec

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

    sorted_wl = sorted(word_lens)
    summary = {
        "episodes": len(records_by_ep),
        "total_frames": len(df),
        "total_keyframes": len(word_lens),
        "avg_keyframes_per_episode": round(len(word_lens) / max(len(records_by_ep), 1), 2),
        "keyframe_events": dict(event_counts),
        "think_word_len": {
            "min": sorted_wl[0] if sorted_wl else 0,
            "median": sorted_wl[len(sorted_wl) // 2] if sorted_wl else 0,
            "max": sorted_wl[-1] if sorted_wl else 0,
        },
        "output_parquet": str(output_parquet),
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, indent=2))
    return summary
