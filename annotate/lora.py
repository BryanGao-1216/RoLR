"""Lightweight native PyTorch LoRA (FSDP2-friendly, zero peft/bitsandbytes dependency) + CPU safetensors merger."""

from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

# Covers both full_attention (q/k/v/o), linear_attention GatedDeltaNet (in_proj_qkv/z, out_proj), and MLP.
DEFAULT_QWEN35_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
VISION_MERGER_TARGETS = ("linear_fc1", "linear_fc2")


class LoRALinear(nn.Module):
    """Drop-in wrapper around a frozen nn.Linear adding a trainable low-rank delta (B @ A) * (alpha / r)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def inject_lora(
    model: nn.Module,
    *,
    target_modules: Iterable[str] = DEFAULT_QWEN35_LORA_TARGETS,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    include_vision_merger: bool = True,
) -> list[str]:
    """Freeze all base parameters and wrap matching Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules)
    replaced: list[str] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        in_lm = "language_model" in name and leaf in targets
        in_merger = include_vision_merger and "visual.merger" in name and leaf in VISION_MERGER_TARGETS
        if in_lm or in_merger:
            _set_submodule(model, name, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            replaced.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "Injected LoRA (r=%d, alpha=%g) into %d linear layers: %.2fM trainable / %.2fB total (%.2f%%)",
        r,
        alpha,
        len(replaced),
        trainable / 1e6,
        total / 1e9,
        100.0 * trainable / max(total, 1),
    )
    return replaced


def collect_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather only LoRA A/B weights to CPU (works for both plain models and FSDP2 DTensor models)."""
    from torch.distributed.tensor import DTensor

    state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        t = p.full_tensor() if isinstance(p, DTensor) else p
        state[name] = t.detach().cpu().contiguous()
    return state


def save_lora_adapter(
    model: nn.Module,
    output_dir: str | Path,
    *,
    base_model: str,
    r: int,
    alpha: float,
    dropout: float,
    target_modules: Iterable[str],
    include_vision_merger: bool,
    is_rank0: bool = True,
) -> None:
    """Collective call (all ranks must enter under FSDP2); rank 0 writes adapter weights + metadata."""
    state = collect_lora_state_dict(model)
    if not is_rank0:
        return
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "lora_adapter.safetensors"), metadata={"format": "pt"})
    cfg = {
        "base_model": str(base_model),
        "r": int(r),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "scaling": float(alpha) / int(r),
        "target_modules": list(target_modules),
        "include_vision_merger": bool(include_vision_merger),
        "num_tensors": len(state),
    }
    (out / "lora_config.json").write_text(json.dumps(cfg, indent=2))
    logger.info("Saved LoRA adapter (%d tensors) to %s", len(state), out)


def load_lora_adapter(model: nn.Module, adapter_dir: str | Path) -> dict:
    """Load saved LoRA A/B weights into a model that already has LoRALinear injected."""
    ad = Path(adapter_dir)
    cfg = json.loads((ad / "lora_config.json").read_text())
    state = load_file(str(ad / "lora_adapter.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing or unexpected:
        raise RuntimeError(f"LoRA load mismatch: missing={lora_missing[:5]}, unexpected={unexpected[:5]}")
    return cfg


def merge_lora_to_hf(base_model_dir: str | Path, adapter_dir: str | Path, output_dir: str | Path) -> None:
    """Merge LoRA adapter into base safetensors shard-by-shard on CPU (preserves canonical keys for vLLM)."""
    base = Path(base_model_dir)
    ad = Path(adapter_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ad / "lora_config.json").read_text())
    scaling = float(cfg["scaling"])
    lora_state = load_file(str(ad / "lora_adapter.safetensors"))

    # Group pairs: "<module_path>.lora_A" & "<module_path>.lora_B" -> base key "<module_path>.weight"
    deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in lora_state.items():
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            b_key = prefix + ".lora_B"
            if b_key not in lora_state:
                raise KeyError(f"Missing {b_key} for {k}")
            deltas[prefix + ".weight"] = (v, lora_state[b_key])

    # Copy non-weight files (config, tokenizer, chat_template, preprocessor, index, etc.)
    for p in base.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out / p.name)

    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {base}")

    merged_keys: set[str] = set()
    for shard in shards:
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] | None = None
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                if key in deltas:
                    a, b = deltas[key]
                    orig_dtype = t.dtype
                    t = (t.float() + (b.float() @ a.float()) * scaling).to(orig_dtype).contiguous()
                    merged_keys.add(key)
                tensors[key] = t
        save_file(tensors, str(out / shard.name), metadata=metadata or {"format": "pt"})
        logger.info("Merged shard %s (%d tensors)", shard.name, len(tensors))

    unmatched = sorted(set(deltas.keys()) - merged_keys)
    if unmatched:
        raise RuntimeError(f"Some LoRA keys did not match any base safetensors key: {unmatched[:8]}")
    logger.info("Merged %d LoRA matrices into %s (vLLM-ready canonical safetensors)", len(merged_keys), out)
