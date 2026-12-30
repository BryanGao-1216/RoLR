#!/usr/bin/env python3
"""Annotate local LeRobot v3 LIBERO trajectories with stage-aligned CoT reasoning (Mode A).

Examples:
    # 1. Pilot run on 5 diverse episodes (including a 0-switch drawer/push episode)
    python scripts/annotate_libero.py --episodes 0,1,2,100,500 --out outputs/pilot

    # 2. Full annotation of all 1,693 LIBERO episodes (resumable, async concurrency)
    python scripts/annotate_libero.py --concurrency 16 --out outputs/libero_reasoning

    # 3. Only re-run Mode A expansion from existing keyframes.jsonl
    python scripts/annotate_libero.py --expand_only --out outputs/libero_reasoning
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from annotate.client import CloudVLMClient  # noqa: E402
from annotate.expand import expand_mode_a  # noqa: E402
from annotate.keyframes import LiberoV3Reader, extract_episode_bundle  # noqa: E402
from annotate.prompt import audit_annotations, build_messages, parse_json_array  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("annotate_libero")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="/home/gaowenbin/workspace/datasets/libero", help="Local LeRobot v3 dataset dir")
    p.add_argument("--out", default=str(REPO / "outputs" / "libero_reasoning"), help="Output directory")
    p.add_argument("--env_file", default=str(REPO / ".env"), help=".env file with LLM_API_KEY, LLM_URL, LLM_MODEL")
    p.add_argument("--episodes", default="", help="Comma-separated episode indices (e.g. '0,1,2'); empty = all")
    p.add_argument("--limit", type=int, default=0, help="Annotate at most N episodes (0 = all)")
    p.add_argument("--concurrency", type=int, default=12, help="Concurrent cloud API requests")
    p.add_argument("--max_audit_retries", type=int, default=3, help="Retries with validation feedback per episode")
    p.add_argument("--thinking", default="disabled", choices=("disabled", "enabled", "auto"), help="Cloud VLM thinking mode")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--jpeg_quality", type=int, default=85)
    p.add_argument("--decode_concurrency", type=int, default=4, help="Max concurrent local video decodes")
    p.add_argument("--use_proxy", action="store_true", help="Route API calls through HTTP_PROXY/HTTPS_PROXY even for volces.com")
    p.add_argument("--expand_only", action="store_true", help="Skip Stage 1 API calls; expand existing keyframes.jsonl")
    return p.parse_args()


def load_completed_episodes(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.is_file():
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["episode_index"]))
            except Exception:
                continue
    return done


async def annotate_one(
    reader: LiberoV3Reader,
    client: CloudVLMClient,
    decode_sem: asyncio.Semaphore,
    ep_id: int,
    *,
    jpeg_quality: int,
    max_audit_retries: int,
) -> tuple[bool, dict]:
    # Bound concurrent AV1 decodes so CPU/GIL never starve the asyncio HTTP event loop.
    async with decode_sem:
        ep, keyframes, data_urls = await asyncio.to_thread(
            extract_episode_bundle, reader, ep_id, jpeg_quality=jpeg_quality
        )

    feedback: list[str] | None = None
    last_raw = ""
    for attempt in range(1, max_audit_retries + 1):
        messages = build_messages(ep, keyframes, data_urls, feedback=feedback)
        try:
            raw = await client.chat(messages)
            last_raw = raw
            parsed = parse_json_array(raw)
            cleaned, errors = audit_annotations(parsed, keyframes)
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


async def run_stage1(args: argparse.Namespace, out_dir: Path) -> None:
    load_dotenv(args.env_file)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if not (api_key and base_url and model):
        raise RuntimeError(f"Missing LLM_API_KEY / LLM_URL / LLM_MODEL in {args.env_file} or environment")

    reader = LiberoV3Reader(args.dataset)
    if args.episodes:
        target_ids = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
    else:
        target_ids = list(reader.episode_ids)
    if args.limit > 0:
        target_ids = target_ids[: args.limit]

    kf_path = out_dir / "keyframes.jsonl"
    fail_path = out_dir / "failed.jsonl"
    done_ids = load_completed_episodes(kf_path)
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
    n_ok = 0
    n_fail = 0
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

        with open(kf_path, "a") as f_ok, open(fail_path, "a") as f_fail:
            pbar = tqdm(total=len(pending), desc="Annotating episodes")

            async def _worker() -> None:
                nonlocal n_ok, n_fail
                while True:
                    try:
                        ep_id = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        ok, rec = await annotate_one(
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
                            pbar.set_postfix(
                                ok=n_ok,
                                fail=n_fail,
                                tok=f"{(client.usage.prompt_tokens + client.usage.completion_tokens)/1e3:.1f}k",
                            )
                            pbar.update(1)
                    finally:
                        queue.task_done()

            n_workers = min(args.concurrency, len(pending))
            await asyncio.gather(*(_worker() for _ in range(n_workers)))
            pbar.close()

        dt = time.time() - t0
        logger.info(
            "Stage 1 finished in %.1fs: ok=%d fail=%d requests=%d retries=%d prompt_tok=%d comp_tok=%d",
            dt,
            n_ok,
            n_fail,
            client.usage.requests,
            client.usage.retries,
            client.usage.prompt_tokens,
            client.usage.completion_tokens,
        )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    if not args.expand_only:
        asyncio.run(run_stage1(args, out_dir))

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


if __name__ == "__main__":
    main()
