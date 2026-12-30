# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""Chat samples + images -> model inputs whose labels cover only the assistant's plan (minus any forced start)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch

logger: logging.Logger = logging.getLogger(__name__)

_PROBE = "1234567890"


def measure_assistant_suffix(processor: Any) -> int:
    """Token count the chat template appends after the assistant's content (``<|im_end|>\\n`` for Qwen)."""
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": "probe system"}]},
        {"role": "user", "content": [{"type": "text", "text": "probe user"}]},
        {"role": "assistant", "content": [{"type": "text", "text": _PROBE}]},
    ]
    full = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
    prefix = processor.apply_chat_template(conversation[:-1], tokenize=False, add_generation_prompt=True)
    if not full.startswith(prefix + _PROBE):
        return 2
    suffix = full[len(prefix + _PROBE) :]
    return len(processor.tokenizer(suffix, add_special_tokens=False)["input_ids"])


@dataclass
class Collator:
    processor: Any
    _suffix: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # The prompt length is measured from index 0, which only holds with right padding.
        if self.processor.tokenizer.padding_side != "right":
            raise ValueError("tokenizer.padding_side must be 'right'")

    def _encode_ids(self, text: str) -> list[int]:
        return self.processor.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _n_tokens(self, text: str) -> int:
        return len(self._encode_ids(text))

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        if examples and "action_text" in examples[0] and "think_text" in examples[0]:
            return self._collate_with_reasoning(examples)
        if self._suffix is None:
            self._suffix = measure_assistant_suffix(self.processor)
        texts = [
            self.processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False, add_vision_id=True
            )
            for ex in examples
        ]
        batch = self.processor(
            text=texts, images=[list(ex["images"]) for ex in examples], return_tensors="pt", padding=True
        )
        labels = batch["input_ids"].clone()
        for i, ex in enumerate(examples):
            n_target = self._n_tokens(ex["target"])
            prompt_len = int(batch["attention_mask"][i].sum().item()) - n_target - self._suffix
            if prompt_len <= 0:
                raise RuntimeError(f"prompt length {prompt_len} for sample {i}")
            labels[i, :prompt_len] = -100
            if ex.get("prefix"):
                # the forced start is given at inference, not a target
                labels[i, prompt_len : prompt_len + min(self._n_tokens(ex["prefix"]), n_target)] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch

    def _collate_with_reasoning(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        """Build the assistant turn directly for either ``action_first`` or ``think_first`` order:

        - ``action_first``: ``<|im_start|>assistant\\n<action>\\n...\\n</action>\\n<think>\\n...\\n</think><|im_end|>\\n``
        - ``think_first``:  ``<|im_start|>assistant\\n<think>\\n...\\n</think>\\n<action>\\n...\\n</action><|im_end|>\\n``

        We format the assistant turn explicitly rather than through Qwen3.5's Jinja template because Qwen3.5's
        template parses ``</think>`` inside assistant text and strips everything preceding ``<think>``.
        """
        eos_suffix = "<|im_end|>\n"
        texts: list[str] = []
        orders: list[str] = []
        act_ids_list: list[list[int]] = []
        thk_ids_list: list[list[int]] = []
        for ex in examples:
            order = ex.get("reasoning_order", "action_first")
            if order not in ("action_first", "think_first"):
                raise ValueError(f"Unsupported reasoning_order: {order!r}")
            prompt = (
                self.processor.apply_chat_template(
                    ex["messages"][:2], tokenize=False, add_generation_prompt=False, add_vision_id=True
                )
                + "<|im_start|>assistant\n"
            )
            if order == "think_first":
                think_seg = ex["think_text"]
                action_seg = ex["action_text"] + eos_suffix
                texts.append(prompt + think_seg + action_seg)
                thk_ids_list.append(self._encode_ids(think_seg))
                act_ids_list.append(self._encode_ids(action_seg))
            else:
                action_seg = ex["action_text"]
                think_seg = ex["think_text"] + eos_suffix
                texts.append(prompt + action_seg + think_seg)
                act_ids_list.append(self._encode_ids(action_seg))
                thk_ids_list.append(self._encode_ids(think_seg))
            orders.append(order)

        batch = self.processor(
            text=texts, images=[list(ex["images"]) for ex in examples], return_tensors="pt", padding=True
        )
        labels = batch["input_ids"].clone()
        think_mask = torch.zeros_like(labels, dtype=torch.bool)
        for i, ex in enumerate(examples):
            order = orders[i]
            ids_act = act_ids_list[i]
            ids_thk = thk_ids_list[i]
            n_act = len(ids_act)
            n_thk = len(ids_thk)
            seq_len = int(batch["attention_mask"][i].sum().item())
            prompt_len = seq_len - n_act - n_thk
            if prompt_len <= 0:
                raise RuntimeError(f"prompt length {prompt_len} for sample {i}")
            if order == "think_first":
                think_start = prompt_len
                action_start = prompt_len + n_thk
                # Guard against unexpected BPE merges across segment boundaries.
                if (
                    batch["input_ids"][i, think_start:action_start].tolist() != ids_thk
                    or batch["input_ids"][i, action_start:seq_len].tolist() != ids_act
                ):
                    raise RuntimeError(
                        f"Token boundary mismatch for sample {i}: "
                        f"think/action segments merged across boundaries."
                    )
                labels[i, :prompt_len] = -100
                if ex.get("prefix"):
                    # In two-stage forced-start inference, `<action>\n{prefix}` is prefilled after `</think>\n`.
                    n_pref = self._n_tokens(f"<action>\n{ex['prefix']}")
                    labels[i, action_start : action_start + min(n_pref, n_act)] = -100
                think_mask[i, think_start:action_start] = True
            else:
                action_start = prompt_len
                think_start = prompt_len + n_act
                # Guard against unexpected BPE merges across segment boundaries.
                if (
                    batch["input_ids"][i, action_start:think_start].tolist() != ids_act
                    or batch["input_ids"][i, think_start:seq_len].tolist() != ids_thk
                ):
                    raise RuntimeError(
                        f"Token boundary mismatch for sample {i}: "
                        f"action/think segments merged across boundaries."
                    )
                labels[i, :prompt_len] = -100
                if ex.get("prefix"):
                    # With forced start at inference, `<action>\n{prefix}` is prefilled and not supervised.
                    n_pref = self._n_tokens(f"<action>\n{ex['prefix']}")
                    labels[i, action_start : action_start + min(n_pref, n_act)] = -100
                think_mask[i, think_start:seq_len] = True
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        batch["think_mask"] = think_mask
        return batch
