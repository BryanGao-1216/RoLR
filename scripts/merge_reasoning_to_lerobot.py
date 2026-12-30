#!/usr/bin/env python3
"""Merge per-frame reasoning annotations into a LeRobot v3 dataset.

Supports both:
  1. Safe new-directory export (`--out-dir /path/to/libero_reasoning`), which
     symlinks `videos/` by default (instant, ~30 MB extra disk) and leaves the
     original dataset untouched.
  2. Atomic in-place update (`--in-place`) directly on the target dataset
     directory (e.g. `/home/gaowenbin/workspace/datasets/libero`), validating
     all 1-to-1 `(episode_index, frame_index)` alignments before modifying any
     file and backing up `meta/info.json` once.

Examples:
  # Option 1 (recommended first): create a separate dataset dir sharing videos
  python scripts/merge_reasoning_to_lerobot.py \
      --dataset-dir /home/gaowenbin/workspace/datasets/libero \
      --reasoning-parquet outputs/libero_reasoning_mode_b/libero_reasoning_mode_b.parquet \
      --out-dir /home/gaowenbin/workspace/datasets/libero_reasoning

  # Option 2: modify /home/gaowenbin/workspace/datasets/libero directly in place
  python scripts/merge_reasoning_to_lerobot.py \
      --dataset-dir /home/gaowenbin/workspace/datasets/libero \
      --reasoning-parquet outputs/libero_reasoning_mode_b/libero_reasoning_mode_b.parquet \
      --in-place
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_DATASET_DIR = "/home/gaowenbin/workspace/datasets/libero"
DEFAULT_REASONING_PARQUET = (
    "/home/gaowenbin/workspace/projects/RoLR/outputs/libero_reasoning_mode_b/"
    "libero_reasoning_mode_b.parquet"
)
KEY_COLS = ("episode_index", "frame_index")

# Mapping from PyArrow type to LeRobot v3 meta/info.json dtype string
def _pa_type_to_lerobot_dtype(pa_type: pa.DataType) -> str:
    if pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type):
        return "string"
    if pa.types.is_int64(pa_type):
        return "int64"
    if pa.types.is_int32(pa_type):
        return "int32"
    if pa.types.is_float32(pa_type):
        return "float32"
    if pa.types.is_float64(pa_type):
        return "float64"
    if pa.types.is_boolean(pa_type):
        return "bool"
    raise ValueError(f"Unsupported PyArrow column type for LeRobot feature: {pa_type}")


def _strip_think_tags(text: str) -> str:
    s = text.strip()
    if s.startswith("<think>"):
        s = s[len("<think>") :]
    if s.endswith("</think>"):
        s = s[: -len("</think>")]
    return s.strip()


def _load_reasoning_index(
    parquet_path: Path,
    columns: list[str],
    strip_think_tags: bool = False,
) -> tuple[dict[tuple[int, int], int], dict[str, list], dict[str, pa.DataType], np.ndarray | None]:
    """Load reasoning parquet and build an O(1) `(episode_index, frame_index)` lookup."""
    table = pq.read_table(parquet_path)
    available = set(table.column_names)
    for req in KEY_COLS:
        if req not in available:
            raise ValueError(f"Reasoning parquet missing required key column '{req}': {parquet_path}")
    missing = [c for c in columns if c not in available]
    if missing:
        raise ValueError(
            f"Reasoning parquet missing requested column(s) {missing}. "
            f"Available columns: {table.column_names}"
        )

    ep_arr = table["episode_index"].to_numpy(zero_copy_only=False)
    fr_arr = table["frame_index"].to_numpy(zero_copy_only=False)
    n_rows = len(ep_arr)

    key_to_row: dict[tuple[int, int], int] = {}
    for idx in range(n_rows):
        key = (int(ep_arr[idx]), int(fr_arr[idx]))
        if key in key_to_row:
            raise ValueError(f"Duplicate key (episode_index, frame_index)={key} in {parquet_path}")
        key_to_row[key] = idx

    col_values: dict[str, list] = {}
    col_types: dict[str, pa.DataType] = {}
    for col in columns:
        arr = table[col]
        if arr.null_count > 0:
            raise ValueError(f"Column '{col}' contains {arr.null_count} null values in {parquet_path}")
        vals = arr.to_pylist()
        pa_type = arr.type
        if pa.types.is_large_string(pa_type):
            pa_type = pa.string()
        if col == "reasoning" and strip_think_tags:
            vals = [_strip_think_tags(v) for v in vals]
        if pa.types.is_string(pa_type):
            empty_cnt = sum(1 for v in vals if not isinstance(v, str) or not v.strip())
            if empty_cnt > 0:
                raise ValueError(f"Column '{col}' contains {empty_cnt} empty strings in {parquet_path}")
        col_values[col] = vals
        col_types[col] = pa_type

    task_arr = (
        table["task_index"].to_numpy(zero_copy_only=False)
        if "task_index" in available
        else None
    )
    return key_to_row, col_values, col_types, task_arr


def _discover_data_parquets(dataset_dir: Path) -> list[Path]:
    data_dir = dataset_dir / "data"
    files = sorted(data_dir.glob("chunk-*/file-*.parquet"))
    if not files:
        files = sorted(data_dir.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data parquet files found under {data_dir}")
    return files


def _validate_alignment(
    data_files: list[Path],
    key_to_row: dict[tuple[int, int], int],
    reasoning_task_arr: np.ndarray | None,
) -> int:
    """Validate 1-to-1 alignment between dataset parquets and reasoning annotations."""
    total_rows = 0
    seen_keys: set[tuple[int, int]] = set()
    for pq_file in data_files:
        tbl = pq.read_table(pq_file, columns=["episode_index", "frame_index", "task_index"])
        eps = tbl["episode_index"].to_numpy(zero_copy_only=False)
        frs = tbl["frame_index"].to_numpy(zero_copy_only=False)
        tasks = tbl["task_index"].to_numpy(zero_copy_only=False)
        for i in range(len(eps)):
            key = (int(eps[i]), int(frs[i]))
            r_idx = key_to_row.get(key)
            if r_idx is None:
                raise ValueError(
                    f"Missing reasoning annotation for (episode_index, frame_index)={key} "
                    f"found in {pq_file}"
                )
            if reasoning_task_arr is not None and int(reasoning_task_arr[r_idx]) != int(tasks[i]):
                raise ValueError(
                    f"task_index mismatch at {key}: dataset={int(tasks[i])} vs "
                    f"reasoning={int(reasoning_task_arr[r_idx])}"
                )
            seen_keys.add(key)
        total_rows += len(eps)

    if len(seen_keys) != len(key_to_row):
        extra = len(key_to_row) - len(seen_keys)
        raise ValueError(
            f"Row count mismatch: dataset has {len(seen_keys)} unique frames, "
            f"reasoning parquet has {len(key_to_row)} ({extra:+d} difference)."
        )
    return total_rows


def _prepare_output_dir(src_dir: Path, out_dir: Path, copy_videos: bool) -> None:
    if out_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {out_dir}. "
            "Remove it first or choose a different --out-dir."
        )
    out_dir.mkdir(parents=True, exist_ok=False)

    for entry in sorted(src_dir.iterdir()):
        dst = out_dir / entry.name
        if entry.name == "data":
            dst.mkdir(parents=True, exist_ok=True)
        elif entry.name == "videos":
            if copy_videos:
                shutil.copytree(entry, dst)
            else:
                os.symlink(entry.resolve(), dst)
        elif entry.is_dir():
            shutil.copytree(entry, dst)
        else:
            shutil.copy2(entry, dst)


def _atomic_write_parquet(table: pa.Table, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp_path, compression="snappy")
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _update_metadata(
    target_dir: Path,
    col_types: dict[str, pa.DataType],
    in_place: bool,
) -> None:
    info_path = target_dir / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing LeRobot metadata file: {info_path}")

    if in_place:
        bak_path = info_path.with_suffix(".json.bak")
        if not bak_path.exists():
            shutil.copy2(info_path, bak_path)
            print(f"[Backup] Saved original meta/info.json -> {bak_path}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    features = info.setdefault("features", {})
    for col, pa_type in col_types.items():
        features[col] = {
            "dtype": _pa_type_to_lerobot_dtype(pa_type),
            "shape": [1],
            "names": None,
        }

    tmp_info = info_path.with_name(f".info.json.tmp.{os.getpid()}")
    with open(tmp_info, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_info, info_path)

    # Also keep HuggingFace dataset_infos.json in sync if present
    ds_infos_path = target_dir / "dataset_infos.json"
    if ds_infos_path.exists():
        if in_place:
            ds_bak = ds_infos_path.with_suffix(".json.bak")
            if not ds_bak.exists():
                shutil.copy2(ds_infos_path, ds_bak)
        with open(ds_infos_path, "r", encoding="utf-8") as f:
            ds_infos = json.load(f)
        if "default" in ds_infos and isinstance(ds_infos["default"].get("features"), dict):
            for col in col_types:
                ds_infos["default"]["features"][col] = {"_type": "Value"}
            tmp_ds = ds_infos_path.with_name(f".dataset_infos.json.tmp.{os.getpid()}")
            with open(tmp_ds, "w", encoding="utf-8") as f:
                json.dump(ds_infos, f, ensure_ascii=False)
            os.replace(tmp_ds, ds_infos_path)


def _verify_with_lerobot(
    target_dir: Path,
    columns: list[str],
    key_to_row: dict[tuple[int, int], int],
    col_values: dict[str, list],
    expected_rows: int,
) -> None:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print("[Verify] lerobot is not installed in this Python env; skipping LeRobotDataset read test.")
        return

    print(f"[Verify] Loading merged dataset via LeRobotDataset from {target_dir} ...")
    ds = LeRobotDataset(
        repo_id=f"local/{target_dir.resolve().name}",
        root=str(target_dir),
        video_backend="pyav",
    )
    assert len(ds) == expected_rows, f"len(ds)={len(ds)} != expected {expected_rows}"

    probe_indices = sorted({0, 1, expected_rows // 3, expected_rows // 2, expected_rows - 1})
    for idx in probe_indices:
        item = ds[idx]
        ep = int(item["episode_index"].item())
        fr = int(item["frame_index"].item())
        r_idx = key_to_row[(ep, fr)]
        for col in columns:
            assert col in item, f"Column '{col}' missing from LeRobotDataset item!"
            got = item[col]
            if hasattr(got, "item"):
                got = got.item()
            expected = col_values[col][r_idx]
            assert got == expected, (
                f"Value mismatch at idx={idx} (ep={ep}, fr={fr}), col='{col}': "
                f"got={got!r} vs expected={expected!r}"
            )
    sample = ds[0]
    print(
        f"[Verify] OK! len={len(ds)}, keys={sorted(sample.keys())}, "
        f"sample[0]['reasoning'][:90]={str(sample.get(columns[0]))[:90]!r}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge per-frame reasoning annotations into a LeRobot v3 dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(DEFAULT_DATASET_DIR),
        help=f"Path to source LeRobot v3 dataset (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--reasoning-parquet",
        type=Path,
        default=Path(DEFAULT_REASONING_PARQUET),
        help=f"Path to reasoning parquet (default: {DEFAULT_REASONING_PARQUET})",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--in-place",
        action="store_true",
        help="Modify --dataset-dir directly in place (atomic per-file replace + info.json backup).",
    )
    mode.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write merged dataset to a new directory (symlinks videos/ by default).",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        default=["reasoning", "subgoal"],
        help="Columns from reasoning parquet to add to the LeRobot dataset (default: reasoning subgoal).",
    )
    parser.add_argument(
        "--strip-think-tags",
        action="store_true",
        help="Strip leading '<think>' and trailing '</think>' from the 'reasoning' column.",
    )
    parser.add_argument(
        "--copy-videos",
        action="store_true",
        help="With --out-dir, copy videos/ instead of symlinking.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-merge LeRobotDataset read verification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = args.dataset_dir.resolve()
    reasoning_pq = args.reasoning_parquet.resolve()

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {src_dir}")
    if not reasoning_pq.is_file():
        raise FileNotFoundError(f"Reasoning parquet not found: {reasoning_pq}")

    for bad in set(args.columns) & set(KEY_COLS):
        raise ValueError(f"Cannot overwrite key column '{bad}' via --columns")

    print(f"[1/4] Loading reasoning annotations from {reasoning_pq} (columns={args.columns}) ...")
    key_to_row, col_values, col_types, reasoning_task_arr = _load_reasoning_index(
        reasoning_pq, args.columns, strip_think_tags=args.strip_think_tags
    )
    print(f"      Loaded {len(key_to_row):,} frames.")

    data_files = _discover_data_parquets(src_dir)
    print(f"[2/4] Validating 1-to-1 alignment across {len(data_files)} data parquet files ...")
    total_rows = _validate_alignment(data_files, key_to_row, reasoning_task_arr)
    print(f"      Alignment verified: {total_rows:,} frames matched with 0 errors.")

    if args.in_place:
        target_dir = src_dir
    else:
        target_dir = args.out_dir.resolve()
        print(
            f"[3/4] Preparing output directory {target_dir} "
            f"(videos={'copy' if args.copy_videos else 'symlink'}) ..."
        )
        _prepare_output_dir(src_dir, target_dir, copy_videos=args.copy_videos)

    print(f"[3/4] Writing updated parquet files into {target_dir / 'data'} ...")
    for idx, src_pq in enumerate(data_files, 1):
        rel = src_pq.relative_to(src_dir)
        dst_pq = target_dir / rel

        tbl = pq.read_table(src_pq)
        eps = tbl["episode_index"].to_numpy(zero_copy_only=False)
        frs = tbl["frame_index"].to_numpy(zero_copy_only=False)
        row_indices = [key_to_row[(int(eps[i]), int(frs[i]))] for i in range(len(eps))]

        # Replace existing column if re-running (idempotent), otherwise append
        new_tbl = tbl
        for col in args.columns:
            vals = [col_values[col][r] for r in row_indices]
            pa_arr = pa.array(vals, type=col_types[col])
            if col in new_tbl.column_names:
                col_idx = new_tbl.column_names.index(col)
                new_tbl = new_tbl.set_column(col_idx, col, pa_arr)
            else:
                new_tbl = new_tbl.append_column(col, pa_arr)

        _atomic_write_parquet(new_tbl, dst_pq)
        if idx % 100 == 0 or idx == len(data_files):
            print(f"      Written {idx}/{len(data_files)} parquet files...")

    print(f"[4/4] Updating metadata in {target_dir / 'meta' / 'info.json'} ...")
    _update_metadata(target_dir, col_types, in_place=args.in_place)

    if not args.no_verify:
        _verify_with_lerobot(
            target_dir=target_dir,
            columns=args.columns,
            key_to_row=key_to_row,
            col_values=col_values,
            expected_rows=total_rows,
        )

    print(f"Done! Merged dataset ready at: {target_dir}")


if __name__ == "__main__":
    main()
