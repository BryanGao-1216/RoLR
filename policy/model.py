# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""Backbone, processor and the plan's token vocabulary."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

IMG_SIZE = 256
# Every image yields the same number of vision tokens: min == max pixels.
PIXELS = IMG_SIZE * IMG_SIZE

_PLAN_STRINGS = ("-", ";", "; ", " -", "open", " open", "close", " close", "open;", "close;")


def load_model(model_id: str, attn_implementation: str = "sdpa") -> torch.nn.Module:
    return AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation=attn_implementation
    )


def plan_loss(
    model: torch.nn.Module,
    inputs: dict,
    num_items_in_batch=None,
    think_loss_weight: float = 1.0,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cross-entropy over supervised tokens only, avoiding full-sequence LM-head logits in VRAM.

    When ``think_mask`` is present in ``inputs``, computes separate mean losses over ``<action>`` tokens
    and ``<think>`` tokens and combines them as ``action_loss + think_loss_weight * think_loss``.
    """
    inputs = dict(inputs)
    labels = inputs.pop("labels")
    think_mask = inputs.pop("think_mask", None)
    core = model.module if hasattr(model, "module") else model
    cap: dict[str, torch.Tensor] = {}
    handle = core.model.language_model.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    try:
        model(**inputs, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()
    tgt = labels[:, 1:]
    mask = tgt != -100
    logits = core.lm_head(cap["h"][:, :-1][mask]).float()

    if think_mask is None:
        loss = F.cross_entropy(logits, tgt[mask], reduction="sum")
        denom = num_items_in_batch if num_items_in_batch is not None else mask.sum().clamp(min=1)
        if torch.is_tensor(denom):
            denom = denom.to(loss.device)
        loss = loss / denom
        return (loss, {}) if return_metrics else loss

    per_tok = F.cross_entropy(logits, tgt[mask], reduction="none")
    is_think = think_mask[:, 1:][mask]
    is_action = ~is_think

    n_action = is_action.sum()
    n_think = is_think.sum()
    action_loss = per_tok[is_action].sum() / n_action.clamp(min=1) if n_action > 0 else per_tok.new_zeros(())
    think_loss = per_tok[is_think].sum() / n_think.clamp(min=1) if n_think > 0 else per_tok.new_zeros(())
    if think_loss_weight != 0.0 and n_think > 0:
        loss = action_loss + float(think_loss_weight) * think_loss
    else:
        loss = action_loss
    if return_metrics:
        return loss, {"action_loss": action_loss.detach(), "think_loss": think_loss.detach()}
    return loss


def load_processor(model_id: str) -> Any:
    processor = AutoProcessor.from_pretrained(
        model_id, padding_side="right", size={"shortest_edge": PIXELS, "longest_edge": PIXELS}
    )
    processor.tokenizer.padding_side = "right"
    return processor


def allowed_token_ids(tokenizer: Any, action_tags: bool = False) -> list[int]:
    """Every token a plan can contain, plus EOS (and ``\\n</action>`` when ``action_tags=True``)."""
    allowed = set()
    for s in [*(str(d) for d in range(10)), " "]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            allowed.add(ids[0])
    if tokenizer.eos_token_id is not None:
        allowed.add(tokenizer.eos_token_id)
    for s in _PLAN_STRINGS:
        allowed.update(tokenizer.encode(s, add_special_tokens=False))
    if action_tags:
        allowed.update(tokenizer.encode("\n</action>", add_special_tokens=False))
    return sorted(allowed)
