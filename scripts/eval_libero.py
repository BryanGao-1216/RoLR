#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
"""Evaluate a RoLR checkpoint on LIBERO (4 suites x 10 tasks x 50 initial states); starts ``scripts/serve_libero.py``.

    python scripts/eval_libero.py --model <ckpt> --server_python <serve-env>/bin/python \
        --plan_ahead 3 --plan_ahead_prefix --realtime [--draft <dflash draft>]

Multi-GPU: one process per GPU with RANK, WORLD_SIZE and LOCAL_RANK set (scripts/eval.sh); not torchrun.
Results: <log_dir>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint dir with dataset_stats.json")
    p.add_argument("--plan_ahead", type=int, default=0, help="request each plan K control steps before the current ends")
    p.add_argument("--plan_ahead_prefix", action="store_true", help="forced start: the K committed commands begin the plan")
    p.add_argument("--suites", "--suite", dest="suites",
                   default=",".join(("libero_spatial", "libero_object", "libero_goal", "libero_10")),
                   help="comma-separated suite name(s)")
    p.add_argument("--tasks", "--task", dest="tasks", default="",
                   help="comma-separated task names or 0-based task indices within each suite")
    p.add_argument("--max_episodes_per_task", "--episodes", dest="max_episodes_per_task", type=int, default=0,
                   help="number of episodes per task (0 = all initial states)")
    p.add_argument("--episode_start", type=int, default=0,
                   help="starting initial-state index when running a subset of episodes")
    p.add_argument("--repeat_init_states", action="store_true",
                   help="wrap around initial states if --episodes exceeds available initial states")
    p.add_argument("--max_tasks_per_suite", type=int, default=0, help="first N tasks per suite (0 = all)")
    p.add_argument("--categories", default="", help="LIBERO-plus only: comma-separated perturbation categories to run")
    p.add_argument("--task_classification", default=None, help="optional path to LIBERO-plus task_classification.json")
    p.add_argument("--log_dir", default=None, help="default: outputs/eval_libero/<checkpoint name>_k<K>")
    p.add_argument("--server_python", default=os.environ.get("ROLR_SERVE_PYTHON", sys.executable))
    p.add_argument("--gpu_mem", type=float, default=0.4, help="vLLM gpu_memory_utilization")
    p.add_argument("--draft", default=None, help="DFlash draft trained for --model (speculative decoding)")
    p.add_argument("--realtime", action="store_true", help="robot keeps running during generation; report control rate")
    p.add_argument("--encoder_graphs", action="store_true", help="server: CUDA graphs for the vision encoder")
    p.add_argument("--record", action="store_true",
                   help="save per-step frames/actions, per-request VLM I/O, and rollout video for every episode")
    p.add_argument("--overwrite", action="store_true",
                   help="re-run tasks even if results.json already exists in --log_dir")
    p.add_argument("--list_tasks", action="store_true",
                   help="print available task indices and names for --suites and exit")
    return p.parse_args()


_CONDA_TOOLCHAIN_VARS = (
    "CC", "CXX", "CPP", "GCC", "GXX", "LD", "AR", "AS", "NM", "RANLIB",
    "STRIP", "OBJCOPY", "OBJDUMP", "READELF", "SIZE", "STRINGS",
    "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
    "DEBUG_CFLAGS", "DEBUG_CXXFLAGS", "DEBUG_CPPFLAGS",
    "CMAKE_PREFIX_PATH", "CMAKE_ARGS", "CONDA_BUILD_SYSROOT",
    "_CONDA_PYTHON_SYSCONFIGDATA_NAME",
)


def _server_env(server_python: str, gpu: str) -> dict[str, str]:
    """Build a clean subprocess env for the vLLM server without leaked simulator-conda compiler vars."""
    sim_bin = str(Path(os.path.abspath(sys.executable)).parent)
    sim_prefix = str(Path(sim_bin).parent)
    server_bin = str(Path(os.path.abspath(server_python)).parent)
    server_prefix = str(Path(server_bin).parent)

    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    cc = env.get("CC", "")
    if sim_prefix != server_prefix or "conda" in cc:
        for k in _CONDA_TOOLCHAIN_VARS:
            env.pop(k, None)
    if sim_prefix != server_prefix:
        drop_bins = {sim_bin}
        conda_prefix = env.get("CONDA_PREFIX")
        if conda_prefix and os.path.realpath(conda_prefix) != os.path.realpath(server_prefix):
            drop_bins.add(os.path.join(conda_prefix, "bin"))
            env["CONDA_PREFIX"] = server_prefix
        path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p not in drop_bins]
        if server_bin not in path_parts:
            path_parts.insert(0, server_bin)
        env["PATH"] = os.pathsep.join(path_parts)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def start_server(args: argparse.Namespace, gpu: str, sock: str, log_path: str) -> subprocess.Popen:
    env = _server_env(args.server_python, gpu)
    cmd = [args.server_python, str(REPO / "scripts" / "serve_libero.py"), "--model", args.model, "--socket", sock,
           "--gpu_mem", str(args.gpu_mem)] + (["--draft", args.draft] if args.draft else [])  # fmt: skip
    cmd += ["--encoder_graphs"] if args.encoder_graphs else []
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    while "[rolr] server ready" not in Path(log_path).read_text():
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log_path}")
        time.sleep(5)
    return proc


def latency(timings: list[dict]) -> dict:
    """Median / p90 (ms) of the generation time per plan request and of the time to its first new keyframe."""
    def stats(xs):
        xs = sorted(xs)
        return {"median_ms": round(1000 * xs[len(xs) // 2], 1), "p90_ms": round(1000 * xs[int(0.9 * (len(xs) - 1))], 1)}

    if not timings:
        return {}
    out = {"requests": len(timings), "plan": stats([t["seconds"] for t in timings]),
           "first_keyframe": stats([t["first_keyframe_s"] for t in timings]),
           "tokens_mean": round(sum(t["tokens"] for t in timings) / len(timings), 1),
           "runaway_plans": sum(bool(t.get("runaway")) for t in timings)}  # fmt: skip
    think_ts = [t["think_seconds"] for t in timings if "think_seconds" in t]
    if think_ts:
        out["think"] = stats(think_ts)
        out["think_tokens_mean"] = round(
            sum(t.get("think_tokens", 0) for t in timings if "think_seconds" in t) / len(think_ts), 1
        )
    return out


def _load_task_classification(path: str | None = None) -> dict[tuple[str, str], dict]:
    """Load LIBERO-plus task_classification.json -> {(suite, task_name): entry} if available."""
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    if os.environ.get("LIBERO_BENCHMARK_ROOT"):
        candidates.append(Path(os.environ["LIBERO_BENCHMARK_ROOT"]) / "benchmark" / "task_classification.json")
    if os.environ.get("LIBERO_PLUS_ROOT"):
        candidates.append(Path(os.environ["LIBERO_PLUS_ROOT"]) / "libero" / "libero" / "benchmark" / "task_classification.json")
    for c in candidates:
        if c.is_file():
            raw = json.loads(c.read_text())
            out = {}
            for suite, items in raw.items():
                for item in items:
                    out[(suite, item["name"])] = item
            return out
    return {}


def summarize(log_dir: str, suites: list[str], task_classification: str | None = None) -> dict:
    """Per-suite success (mean of task rates, as in VLA-0) and overall (mean of suites), plus LIBERO-plus categories."""
    out = {"suites": {}}
    for suite in suites:
        tasks = {}
        for f in sorted(Path(log_dir, suite).glob("*/results.json")):
            r = json.loads(f.read_text())
            tasks[f.parent.name] = {"success": r["success"], "total": r["total"], "success_rate": r["success"] / r["total"]}
        if tasks:
            out["suites"][suite] = {
                "success_rate": sum(t["success_rate"] for t in tasks.values()) / len(tasks),
                "success": sum(t["success"] for t in tasks.values()),
                "total": sum(t["total"] for t in tasks.values()),
                "tasks": tasks,
            }
    rates = [s["success_rate"] for s in out["suites"].values()]
    out["overall"] = {
        "success_rate": sum(rates) / len(rates) if rates else None,
        "success": sum(s["success"] for s in out["suites"].values()),
        "total": sum(s["total"] for s in out["suites"].values()),
    }
    cls_map = _load_task_classification(task_classification)
    if cls_map:
        cats: dict[str, list[float]] = {}
        cat_counts: dict[str, list[int]] = {}
        diffs: dict[str, list[float]] = {}
        for suite, sdata in out["suites"].items():
            for tname, tdata in sdata["tasks"].items():
                meta = cls_map.get((suite, tname))
                if not meta:
                    continue
                cat = meta["category"]
                cats.setdefault(cat, []).append(tdata["success_rate"])
                c = cat_counts.setdefault(cat, [0, 0])
                c[0] += tdata["success"]
                c[1] += tdata["total"]
                lvl = f"level_{meta.get('difficulty_level', 0)}"
                diffs.setdefault(lvl, []).append(tdata["success_rate"])
        if cats:
            out["categories"] = {
                cat: {
                    "success_rate": sum(vals) / len(vals),
                    "success": cat_counts[cat][0],
                    "total": cat_counts[cat][1],
                    "num_tasks": len(vals),
                }
                for cat, vals in sorted(cats.items())
            }
            all_s = sum(v["success"] for v in out["categories"].values())
            all_t = sum(v["total"] for v in out["categories"].values())
            out["overall_micro"] = {"success_rate": all_s / all_t if all_t else None, "success": all_s, "total": all_t}
            out["difficulty"] = {
                lvl: {"success_rate": sum(vals) / len(vals), "num_tasks": len(vals)}
                for lvl, vals in sorted(diffs.items())
            }
    timings = [t for f in Path(log_dir).glob("*/*/results.json") for t in json.loads(f.read_text()).get("timings", [])]
    out["latency"] = latency(timings)
    steps = [s for f in Path(log_dir).glob("*/*/results.json") for s in json.loads(f.read_text()).get("steps", [])]
    if steps:
        from policy.evaluator import CONTROL_HZ

        rates = [CONTROL_HZ * s[0] / (s[0] + s[1]) for s in steps if s[0] + s[1]]
        motion, hold = sum(s[0] for s in steps), sum(s[1] for s in steps)
        out["control_rate"] = {"hz_mean_over_episodes": round(sum(rates) / len(rates), 2),
                               "hz_overall": round(CONTROL_HZ * motion / (motion + hold), 2), "nominal_hz": CONTROL_HZ,
                               "motion_steps": motion, "hold_steps": hold,
                               "startup_hold_steps": sum(s[2] for s in steps if len(s) > 2)}  # fmt: skip
    return out


def _select_tasks(suite: str, all_tasks: list[str], task_spec: str) -> list[str]:
    """Resolve comma-separated task names or 0-based indices for ``suite``."""
    tokens = [tok.strip() for tok in task_spec.split(",") if tok.strip()]
    if not tokens:
        return all_tasks
    selected: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok.isdigit():
            idx = int(tok)
            if not (0 <= idx < len(all_tasks)):
                raise ValueError(f"Task index {idx} out of range for {suite} (0..{len(all_tasks) - 1})")
            name = all_tasks[idx]
        elif tok in all_tasks:
            name = tok
        else:
            listing = "\n".join(f"  {i}: {t}" for i, t in enumerate(all_tasks[:20]))
            more = f"\n  ... ({len(all_tasks)} total)" if len(all_tasks) > 20 else ""
            raise ValueError(f"Unknown task {tok!r} in suite {suite}. Available tasks:\n{listing}{more}")
        if name not in seen:
            seen.add(name)
            selected.append(name)
    return selected


def main() -> None:
    args = parse_args()
    from policy.evaluator import CONTROL_HZ, Episode, make_env, MAX_STEPS, suite_tasks
    from policy.ipc import PlanClient
    from policy.recorder import EpisodeRecorder

    import numpy as np

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if args.list_tasks:
        for s in suites:
            tasks = suite_tasks(s)
            print(f"=== {s} ({len(tasks)} tasks) ===")
            for i, t in enumerate(tasks):
                print(f"  {i}: {t}")
        return

    name = f"{Path(args.model).resolve().name}_k{args.plan_ahead}{'fs' if args.plan_ahead_prefix else ''}"
    log_dir = args.log_dir or str(REPO / "outputs" / "eval_libero" / name)
    stats = json.loads((Path(args.model) / "dataset_stats.json").read_text())

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    gpu = visible[local_rank] if visible else str(local_rank)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = gpu  # a physical device index, like CUDA_VISIBLE_DEVICES entries
    cls_map = _load_task_classification(args.task_classification)
    wanted_cats = {c.strip() for c in args.categories.split(",") if c.strip()}
    all_pairs: list[tuple[str, str]] = []
    for s in suites:
        tasks = suite_tasks(s)
        if wanted_cats:
            tasks = [t for t in tasks if cls_map.get((s, t), {}).get("category") in wanted_cats]
        if args.tasks:
            tasks = _select_tasks(s, tasks, args.tasks)
        if args.max_tasks_per_suite > 0:
            tasks = tasks[: args.max_tasks_per_suite]
        all_pairs.extend((s, t) for t in tasks)
    pairs = all_pairs[rank::world]

    os.makedirs(log_dir, exist_ok=True)
    todo = [
        (s, t) for s, t in pairs
        if args.overwrite or not os.path.exists(os.path.join(log_dir, s, t, "results.json"))
    ]
    if todo:
        sock = f"/tmp/rolr_libero_{os.getpid()}.sock"
        server = start_server(args, gpu, sock, os.path.join(log_dir, f"server_rank{rank}.log"))
        try:
            client = PlanClient(sock, return_prompt=args.record)
            for suite, task in todo:
                task_dir = os.path.join(log_dir, suite, task)
                np.random.seed(7)
                env, init_states, instruction = make_env(suite, task)
                n_avail = len(init_states)
                if args.max_episodes_per_task <= 0:
                    n = max(0, n_avail - args.episode_start)
                elif args.repeat_init_states:
                    n = args.max_episodes_per_task
                else:
                    n = min(args.max_episodes_per_task, max(0, n_avail - args.episode_start))
                outcomes, steps = [], []
                client.timings = []
                for i in range(n):
                    init_idx = (args.episode_start + i) % n_avail
                    recorder = None
                    if args.record:
                        ep_dir = os.path.join(task_dir, "episodes", f"ep_{i:03d}")
                        recorder = EpisodeRecorder(
                            out_dir=ep_dir,
                            suite=suite,
                            task=task,
                            episode_idx=i,
                            instruction=instruction,
                            stats=stats,
                            fps=CONTROL_HZ,
                            extra_meta={
                                "init_state_idx": int(init_idx),
                                "model": str(Path(args.model).resolve()),
                                "plan_ahead": int(args.plan_ahead),
                                "plan_ahead_prefix": bool(args.plan_ahead_prefix),
                                "realtime": bool(args.realtime),
                            },
                        )
                    ep = Episode(
                        env, client, stats, instruction, args.plan_ahead, args.plan_ahead_prefix,
                        args.realtime, recorder=recorder,
                    )
                    outcomes.append(ep.run(init_states[init_idx], MAX_STEPS[suite]))
                    steps.append([ep.motion_steps, ep.hold_steps, ep.startup_hold_steps])
                    extra = f" -> {os.path.join(task_dir, 'episodes', f'ep_{i:03d}')}" if args.record else ""
                    print(
                        f"{suite}/{task} episode {i} (init={init_idx}): {'success' if outcomes[-1] else 'failure'}{extra}",
                        flush=True,
                    )
                env.close()
                os.makedirs(task_dir, exist_ok=True)
                with open(os.path.join(task_dir, "results.json"), "w") as f:
                    json.dump({"success": sum(outcomes), "total": len(outcomes), "episodes": outcomes,
                               "timings": client.timings, **({"steps": steps} if args.realtime else {})}, f)  # fmt: skip
            client.shutdown()
        finally:
            server.terminate()
            server.wait()

    summary = summarize(log_dir, suites, args.task_classification)
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for suite, s in summary["suites"].items():
        print(f"{suite}: {100 * s['success_rate']:.2f}% ({s['success']}/{s['total']})")
    if summary.get("categories"):
        for cat, c in summary["categories"].items():
            print(f"  [{cat}]: {100 * c['success_rate']:.2f}% ({c['success']}/{c['total']})")
    if summary["overall"]["success_rate"] is not None:
        o = summary["overall"]
        print(f"overall: {100 * o['success_rate']:.2f}% ({o['success']}/{o['total']})")
    if summary["latency"]:
        lat = summary["latency"]
        print(f"latency per plan request: plan {lat['plan']['median_ms']} ms median ({lat['plan']['p90_ms']} p90), "
              f"first keyframe {lat['first_keyframe']['median_ms']} ms median ({lat['first_keyframe']['p90_ms']} p90)")
    if "control_rate" in summary:
        c = summary["control_rate"]
        print(f"control rate: {c['hz_mean_over_episodes']} Hz of {c['nominal_hz']:g} (mean over episodes); "
              f"{c['hold_steps']} hold / {c['motion_steps']} motion steps")


if __name__ == "__main__":
    main()
