#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM plan server for LIBERO evaluation behind a Unix socket; started by ``scripts/eval_libero.py``.

    python scripts/serve_libero.py --model <checkpoint> --socket /tmp/rolr_libero.sock [--draft <dflash draft>]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

# The LM-head patch must reach the engine, so the engine runs in this process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["OMP_NUM_THREADS"] = "8"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from policy import plan_codec  # noqa: E402
from policy.ipc import recv_msg, send_msg  # noqa: E402
from policy.lm_head_prune import install as prune_lm_head  # noqa: E402
from policy.model import allowed_token_ids, PIXELS  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams  # noqa: E402

READY = "[rolr] server ready"
STOP_TOKEN_IDS = [248046, 248044]  # Qwen3.5 <|im_end|>, <|endoftext|>
DRAFT_TOKENS = 15


class Engine:
    def __init__(self, model: str, gpu_mem: float, draft: str | None = None, encoder_graphs: bool = False) -> None:
        stats = json.loads((Path(model) / "dataset_stats.json").read_text())
        plan = stats["plan"]
        self.action_tags = bool(stats.get("action_tags", False))
        self.reasoning_order = str(stats.get("reasoning_order", "action_first"))
        self.think_first = bool(stats.get("use_reasoning", False)) and self.reasoning_order == "think_first"
        self.n_images = 2 * int(stats["history"])
        size = {"shortest_edge": PIXELS, "longest_edge": PIXELS}
        self.processor = AutoProcessor.from_pretrained(model, size=size)
        self.system_prompt = plan_codec.system_prompt(plan["control_hz"], int(plan["horizon"]))
        allowed = allowed_token_ids(self.processor.tokenizer, action_tags=self.action_tags)
        # In think_first mode, Phase 1 generates free-form <think> text so the LM head cannot be pruned.
        if not self.think_first:
            prune_lm_head(allowed)
        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=1536 if self.think_first else 1024,
            gpu_memory_utilization=gpu_mem,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": self.n_images},
            mm_processor_kwargs={"size": size},
            mm_processor_cache_gb=0.0,
            max_num_seqs=16,
            seed=0,
            compilation_config={"max_cudagraph_capture_size": 512, **({"cudagraph_mm_encoder": True} if encoder_graphs else {})},
            **({"speculative_config": {"method": "dflash", "model": draft, "num_speculative_tokens": DRAFT_TOKENS}}
               if draft else {}),
        )
        horizon = int(plan["horizon"])
        self.regex = {
            False: plan_codec.plan_regex(horizon, action_tags=self.action_tags),
            True: plan_codec.plan_regex(horizon, after_forced_start=True, action_tags=self.action_tags),
        }
        self.params = SamplingParams(
            temperature=0.0,
            max_tokens=int(plan["max_new_tokens"]),
            min_tokens=0,
            allowed_token_ids=allowed,
            stop=["</action>"] if self.action_tags else None,
            stop_token_ids=STOP_TOKEN_IDS,
            skip_special_tokens=True,
        )
        if self.think_first:
            think_end_ids = self.processor.tokenizer.encode("</think>", add_special_tokens=False)
            self.think_params = SamplingParams(
                temperature=0.0,
                max_tokens=int(stats.get("think_max_new_tokens", 256)),
                min_tokens=0,
                stop=["</think>"],
                stop_token_ids=sorted(set(STOP_TOKEN_IDS + think_end_ids)),
                skip_special_tokens=True,
            )
        else:
            self.think_params = None
        self.prefetch_params = SamplingParams(temperature=0.0, max_tokens=1)

    def _base_prompt(self, instruction: str, n_images: int) -> str:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": instruction}]},
        ]
        return (
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, add_vision_id=True
            )
            + "<|im_start|>assistant\n"
        )

    def _prompt(self, instruction: str, n_images: int) -> str:
        if self.think_first:
            return self._base_prompt(instruction, n_images) + "<think>\n"
        if self.action_tags:
            return self._base_prompt(instruction, n_images) + "<action>\n"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": instruction}]},
        ]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False, add_vision_id=True
        )

    @staticmethod
    def _images(header: dict, blobs: list[bytes]) -> list[Image.Image]:
        return [Image.frombytes("RGB", (w, h), b) for (h, w), b in zip(header["shapes"], blobs)]

    def _stream_action(self, request: dict, prefix: str, t0: float) -> tuple[str, int, float | None, list, str]:
        params = self.params.clone()
        params.structured_outputs = StructuredOutputsParams(regex=self.regex[bool(prefix)])
        params.output_kind = RequestOutputKind.DELTA
        engine = self.llm.llm_engine
        rid = str(next(self.llm.request_counter))
        engine.add_request(rid, request, params)
        text, tokens, first_kf, marks, finish = "", 0, None, [], ""
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.request_id != rid:
                    continue
                text += out.outputs[0].text
                tokens += len(out.outputs[0].token_ids)
                marks.append([round(time.perf_counter() - t0, 4), len(text)])
                # the first new keyframe is complete at the 2nd "; " (or the end)
                if out.finished:
                    finish = out.outputs[0].finish_reason or ""
                if first_kf is None and (text.count("; ") >= 2 or out.finished):
                    first_kf = time.perf_counter() - t0
        return text, tokens, first_kf, marks, finish

    def generate(self, header: dict, blobs: list[bytes]) -> dict:
        """The model continues ``prefix`` (forced start). ``marks``: [[seconds, characters so far], ...]."""
        t0 = time.perf_counter()
        imgs = self._images(header, blobs)
        mm_data = {"image": imgs if len(imgs) > 1 else imgs[0]}
        prefix = header.get("prefix") or ""

        if self.think_first:
            base = self._base_prompt(header["instruction"], len(imgs))
            think_prompt = base + "<think>\n"
            think_req = {"prompt": think_prompt, "multi_modal_data": mm_data}
            think_out = self.llm.generate([think_req], self.think_params, use_tqdm=False)[0].outputs[0]
            think_seconds = time.perf_counter() - t0
            think_body = plan_codec.strip_think_tags(think_out.text)
            think_tokens = len(think_out.token_ids)

            action_prompt = f"{base}<think>\n{think_body}\n</think>\n<action>\n{prefix}"
            action_req = {"prompt": action_prompt, "multi_modal_data": mm_data}
            text, action_tokens, first_kf, marks, finish = self._stream_action(action_req, prefix, t0)
            out = {
                "text": text,
                "think": think_body,
                "seconds": time.perf_counter() - t0,
                "think_seconds": think_seconds,
                "first_keyframe_s": first_kf,
                "tokens": think_tokens + action_tokens,
                "think_tokens": think_tokens,
                "action_tokens": action_tokens,
                "marks": marks,
                "finish": finish,
            }
            if header.get("return_prompt"):
                out["prompt"] = action_prompt
                out["think_prompt"] = think_prompt
                out["action_prompt"] = action_prompt
            return out

        prompt = self._prompt(header["instruction"], len(imgs)) + prefix
        request = {
            "prompt": prompt,
            "multi_modal_data": mm_data,
        }
        text, tokens, first_kf, marks, finish = self._stream_action(request, prefix, t0)
        out = {"text": text, "seconds": time.perf_counter() - t0, "first_keyframe_s": first_kf, "tokens": tokens,
               "marks": marks, "finish": finish}
        if header.get("return_prompt"):
            out["prompt"] = prompt
        return out

    def prefetch(self, header: dict, blobs: list[bytes]) -> dict:
        """Run the vision encoder on future history frames so the later request finds them in vLLM's encoder cache."""
        imgs = self._images(header, blobs)
        self.llm.generate([{"prompt": self._prompt("", len(imgs)), "multi_modal_data": {"image": imgs}}],
                          self.prefetch_params, use_tqdm=False)  # fmt: skip
        return {}

    def warm_up(self) -> None:
        imgs = [Image.new("RGB", (256, 256)) for _ in range(self.n_images)]
        if self.think_first:
            base = self._base_prompt("warm up", len(imgs))
            think_req = {"prompt": base + "<think>\n", "multi_modal_data": {"image": imgs}}
            action_req = {"prompt": base + "<think>\nwarm up\n</think>\n<action>\n", "multi_modal_data": {"image": imgs}}
            for _ in range(2):
                self.llm.generate([think_req], self.think_params, use_tqdm=False)
                self.llm.generate([action_req], self.params, use_tqdm=False)
            return
        request = {"prompt": self._prompt("warm up", len(imgs)), "multi_modal_data": {"image": imgs}}
        for _ in range(2):
            self.llm.generate([request], self.params, use_tqdm=False)


def serve(engine: Engine, path: str) -> None:
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    print(READY, flush=True)
    while True:
        conn, _ = server.accept()
        with conn:
            while True:
                try:
                    header, blobs = recv_msg(conn)
                except ConnectionError:
                    break
                op = header.get("op")
                if op == "shutdown":
                    send_msg(conn, {})
                    return
                send_msg(conn, engine.prefetch(header, blobs) if op == "prefetch" else engine.generate(header, blobs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint dir with dataset_stats.json")
    p.add_argument("--socket", required=True)
    p.add_argument("--gpu_mem", type=float, default=0.4)
    p.add_argument("--draft", default=None, help="DFlash draft trained for this checkpoint (speculative decoding)")
    p.add_argument("--encoder_graphs", action="store_true",
                   help="CUDA graphs for the vision encoder")
    args = p.parse_args()
    torch.set_num_threads(8)
    engine = Engine(args.model, args.gpu_mem, args.draft, args.encoder_graphs)
    engine.warm_up()
    serve(engine, args.socket)


if __name__ == "__main__":
    main()
