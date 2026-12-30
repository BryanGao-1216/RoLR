"""Merge per-frame reasoning annotations into a LeRobot v3 dataset (single-root or multi-split, safe copy or in-place)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import clean_think_text

KEY_COLS = ("episode_index", "frame_index")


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
            f"Reasoning parquet missing requested column(s) {missing}. Available columns: {table.column_names}"
        )

    ep_arr = table["episode_index"].to_numpy(zero_copy_only=False)
    fr_arr = table["frame_index"].to_numpy(zero_copy_only=False)

    key_to_row: dict[tuple[int, int], int] = {}
    for idx in range(len(ep_arr)):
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
        pa_type = pa.string() if pa.types.is_large_string(arr.type) else arr.type
        if col == "reasoning" and strip_think_tags:
            vals = [clean_think_text(v) for v in vals]
        if pa.types.is_string(pa_type):
            empty_cnt = sum(1 for v in vals if not isinstance(v, str) or not v.strip())
            if empty_cnt > 0:
                raise ValueError(f"Column '{col}' contains {empty_cnt} empty strings in {parquet_path}")
        col_values[col] = vals
        col_types[col] = pa_type

    task_arr = table["task_index"].to_numpy(zero_copy_only=False) if "task_index" in available else None
    return key_to_row, col_values, col_types, task_arr


def _discover_data_parquets(dataset_dir: Path) -> list[Path]:
    data_dir = dataset_dir / "data"
    files = sorted(data_dir.glob("chunk-*/file-*.parquet")) or sorted(data_dir.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data parquet files found under {data_dir}")
    return files


def _validate_alignment(
    data_files: list[Path],
    key_to_row: dict[tuple[int, int], int],
    reasoning_task_arr: np.ndarray | None,
) -> int:
    """Validate 1-to-1 alignment between dataset parquets and reasoning annotations.

    Note: RoboTwin 2.0 assigns random paraphrase `task_index` per frame within an episode, whereas LIBERO
    uses a single constant `task_index` per episode. We enforce strict `task_index` equality only when the
    dataset's `task_index` is constant within episodes, while always enforcing exact 1-to-1 `(episode_index,
    frame_index)` coverage across 100% of frames.
    """
    # Detect whether task_index varies per frame within the first episode of file 0.
    first_tbl = pq.read_table(data_files[0], columns=["episode_index", "task_index"])
    f_eps = first_tbl["episode_index"].to_numpy(zero_copy_only=False)
    f_tasks = first_tbl["task_index"].to_numpy(zero_copy_only=False)
    ep0_tasks = f_tasks[f_eps == f_eps[0]] if len(f_eps) else f_tasks
    per_frame_paraphrased = len(np.unique(ep0_tasks)) > 1
    if per_frame_paraphrased:
        print("      Detected per-frame paraphrased task_index (e.g. RoboTwin 2.0); aligning strictly by (episode_index, frame_index).")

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
                raise ValueError(f"Missing reasoning annotation for {key} found in {pq_file}")
            if (
                not per_frame_paraphrased
                and reasoning_task_arr is not None
                and int(reasoning_task_arr[r_idx]) != int(tasks[i])
            ):
                raise ValueError(
                    f"task_index mismatch at {key}: dataset={int(tasks[i])} vs reasoning={int(reasoning_task_arr[r_idx])}"
                )
            seen_keys.add(key)
        total_rows += len(eps)

    if len(seen_keys) != len(key_to_row):
        diff = len(key_to_row) - len(seen_keys)
        raise ValueError(
            f"Row count mismatch: dataset has {len(seen_keys)} unique frames, "
            f"reasoning parquet has {len(key_to_row)} ({diff:+d} difference)."
        )
    return total_rows


def _prepare_output_dir(src_dir: Path, out_dir: Path, copy_videos: bool) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}. Remove it or choose another --out-dir.")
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


def _update_metadata(target_dir: Path, col_types: dict[str, pa.DataType], in_place: bool) -> None:
    info_path = target_dir / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing LeRobot metadata file: {info_path}")

    if in_place:
        bak_path = info_path.with_suffix(".json.bak")
        if not bak_path.exists():
            shutil.copy2(info_path, bak_path)
            print(f"[Backup] Saved original meta/info.json -> {bak_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.setdefault("features", {})
    for col, pa_type in col_types.items():
        features[col] = {"dtype": _pa_type_to_lerobot_dtype(pa_type), "shape": [1], "names": None}

    tmp_info = info_path.with_name(f".info.json.tmp.{os.getpid()}")
    tmp_info.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_info, info_path)

    ds_infos_path = target_dir / "dataset_infos.json"
    if ds_infos_path.exists():
        if in_place:
            ds_bak = ds_infos_path.with_suffix(".json.bak")
            if not ds_bak.exists():
                shutil.copy2(ds_infos_path, ds_bak)
        ds_infos = json.loads(ds_infos_path.read_text(encoding="utf-8"))
        if "default" in ds_infos and isinstance(ds_infos["default"].get("features"), dict):
            for col in col_types:
                ds_infos["default"]["features"][col] = {"_type": "Value"}
            tmp_ds = ds_infos_path.with_name(f".dataset_infos.json.tmp.{os.getpid()}")
            tmp_ds.write_text(json.dumps(ds_infos, ensure_ascii=False), encoding="utf-8")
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

    for idx in sorted({0, 1, expected_rows // 3, expected_rows // 2, expected_rows - 1}):
        item = ds[idx]
        ep, fr = int(item["episode_index"].item()), int(item["frame_index"].item())
        r_idx = key_to_row[(ep, fr)]
        for col in columns:
            assert col in item, f"Column '{col}' missing from LeRobotDataset item!"
            got = item[col].item() if hasattr(item[col], "item") else item[col]
            expected = col_values[col][r_idx]
            assert got == expected, f"Mismatch at idx={idx} (ep={ep}, fr={fr}), col='{col}': {got!r} != {expected!r}"
    sample = ds[0]
    print(
        f"[Verify] OK! len={len(ds)}, keys={sorted(sample.keys())}, "
        f"sample[0][{columns[0]!r}][:90]={str(sample.get(columns[0]))[:90]!r}"
    )


def _merge_single_dataset(
    src_dir: Path,
    reasoning_pq: Path,
    *,
    columns: list[str],
    in_place: bool,
    out_dir: Path | None,
    strip_think_tags: bool,
    copy_videos: bool,
    no_verify: bool,
) -> None:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {src_dir}")
    if not reasoning_pq.is_file():
        raise FileNotFoundError(f"Reasoning parquet not found: {reasoning_pq}")
    for bad in set(columns) & set(KEY_COLS):
        raise ValueError(f"Cannot overwrite key column '{bad}' via --columns")

    print(f"[1/4] Loading reasoning annotations from {reasoning_pq} (columns={columns}) ...")
    key_to_row, col_values, col_types, reasoning_task_arr = _load_reasoning_index(
        reasoning_pq, columns, strip_think_tags=strip_think_tags
    )
    print(f"      Loaded {len(key_to_row):,} frames.")

    data_files = _discover_data_parquets(src_dir)
    print(f"[2/4] Validating 1-to-1 alignment across {len(data_files)} data parquet files ...")
    total_rows = _validate_alignment(data_files, key_to_row, reasoning_task_arr)
    print(f"      Alignment verified: {total_rows:,} frames matched with 0 errors.")

    if in_place:
        target_dir = src_dir
    else:
        assert out_dir is not None
        target_dir = out_dir.resolve()
        print(f"[3/4] Preparing output directory {target_dir} (videos={'copy' if copy_videos else 'symlink'}) ...")
        _prepare_output_dir(src_dir, target_dir, copy_videos=copy_videos)

    print(f"[3/4] Writing updated parquet files into {target_dir / 'data'} ...")
    for idx, src_pq in enumerate(data_files, 1):
        dst_pq = target_dir / src_pq.relative_to(src_dir)
        tbl = pq.read_table(src_pq)
        eps = tbl["episode_index"].to_numpy(zero_copy_only=False)
        frs = tbl["frame_index"].to_numpy(zero_copy_only=False)
        row_indices = [key_to_row[(int(eps[i]), int(frs[i]))] for i in range(len(eps))]

        new_tbl = tbl
        for col in columns:
            pa_arr = pa.array([col_values[col][r] for r in row_indices], type=col_types[col])
            if col in new_tbl.column_names:
                new_tbl = new_tbl.set_column(new_tbl.column_names.index(col), col, pa_arr)
            else:
                new_tbl = new_tbl.append_column(col, pa_arr)

        _atomic_write_parquet(new_tbl, dst_pq)
        if idx % 100 == 0 or idx == len(data_files):
            print(f"      Written {idx}/{len(data_files)} parquet files...")

    print(f"[4/4] Updating metadata in {target_dir / 'meta' / 'info.json'} ...")
    _update_metadata(target_dir, col_types, in_place=in_place)

    if not no_verify:
        _verify_with_lerobot(target_dir, columns, key_to_row, col_values, total_rows)
    print(f"Done! Merged dataset ready at: {target_dir}")


def run_merge(args: argparse.Namespace) -> None:
    """Entry point for `scripts/annotate.py merge`."""
    src_dir = Path(args.dataset_dir).resolve()
    reasoning_path = Path(args.reasoning_parquet).resolve()

    if (src_dir / "meta" / "info.json").is_file():
        _merge_single_dataset(
            src_dir,
            reasoning_path,
            columns=args.columns,
            in_place=args.in_place,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            strip_think_tags=args.strip_think_tags,
            copy_videos=args.copy_videos,
            no_verify=args.no_verify,
        )
        return

    # Multi-split root (e.g. /home/gaowenbin/workspace/datasets/robotwin2.0)
    discovered = sorted(d.name for d in src_dir.iterdir() if d.is_dir() and (d / "meta" / "info.json").is_file())
    if not discovered:
        raise FileNotFoundError(f"No meta/info.json found under {src_dir} or its immediate subdirectories.")
    splits_arg = getattr(args, "splits", "") or ""
    if splits_arg:
        splits = [s.strip() for s in splits_arg.split(",") if s.strip()]
        missing = [s for s in splits if s not in discovered]
        if missing:
            raise ValueError(f"Requested splits {missing} not found under {src_dir} (available: {discovered})")
    elif "clean" in discovered:
        # Default strictly to `clean` so held-out `random` is never touched unless explicitly requested.
        splits = ["clean"]
    else:
        splits = discovered
    if not reasoning_path.is_dir():
        raise ValueError(
            f"Multi-split dataset {src_dir} requires --reasoning-parquet to be the output directory "
            f"containing <split>/*.parquet (got {reasoning_path})."
        )

    out_root = Path(args.out_dir).resolve() if args.out_dir else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        for entry in src_dir.iterdir():
            if entry.is_file():
                shutil.copy2(entry, out_root / entry.name)

    for sp in splits:
        sp_candidates = sorted((reasoning_path / sp).glob("*.parquet"))
        if not sp_candidates:
            print(f"[Skip] No reasoning parquet found for split '{sp}' under {reasoning_path / sp}")
            continue
        print(f"\n========== Merging split: {sp} ==========")
        _merge_single_dataset(
            src_dir / sp,
            sp_candidates[0],
            columns=args.columns,
            in_place=args.in_place,
            out_dir=(out_root / sp) if out_root is not None else None,
            strip_think_tags=args.strip_think_tags,
            copy_videos=args.copy_videos,
            no_verify=args.no_verify,
        )
