"""MOMENT-1-small wrapper with four PEFT modes.

Modes (encoder otherwise frozen, head always trainable):
  A  "linear"   linear probe — head only.
  B  "rmsnorm"  RMSNorm scaling — unfreeze T5 layer_norm gain weights.
  C  "lora8"    LoRA rank-8 on attention Q and V projections.
  D  "last2"    Unfreeze the last two transformer blocks (encoder.block.6/7).

`build_moment(mode, num_classes)` returns (model, info_dict). Info dict
includes the trainable parameter count so the caller can log it.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
from momentfm import MOMENTPipeline  # noqa: E402

MODES = ("linear", "rmsnorm", "lora8", "last2")


@dataclass
class ModelInfo:
    mode: str
    total: int
    trainable: int
    trainable_names: list[str]


# --- LoRA -----------------------------------------------------------------

class LoRALinear(nn.Module):
    """LoRA-wrapped Linear. Original weight is kept frozen; output is

        y = W x + (alpha / r) * B (A x)

    with A:(r, in), B:(out, r) zero-init on B.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.base(x) + (x @ self.A.T) @ self.B.T * self.scaling


def _inject_lora(model: nn.Module, target_suffixes=(".q", ".v"), r: int = 8):
    """Replace Linear modules whose dotted name ends in any of `target_suffixes`."""
    replaced = []
    # collect first to avoid mutating while iterating
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            targets.append(name)
    for name in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        base = getattr(parent, child_name)
        setattr(parent, child_name, LoRALinear(base, r=r))
        replaced.append(name)
    return replaced


# --- builder --------------------------------------------------------------

def _freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _unfreeze_by_name(model: nn.Module, predicate) -> list[str]:
    names: list[str] = []
    for n, p in model.named_parameters():
        if predicate(n):
            p.requires_grad_(True)
            names.append(n)
    return names


def build_moment(mode: str, num_classes: int = 5) -> tuple[nn.Module, ModelInfo]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-small",
        model_kwargs={
            "task_name": "classification",
            "n_channels": 1,
            "num_class": num_classes,
            "freeze_encoder": True,
            "freeze_embedder": True,
            "freeze_head": False,
        },
    )
    model.init()

    # Start from "all frozen except head" (the MOMENTPipeline default with
    # freeze_encoder=True, freeze_embedder=True, freeze_head=False).
    _freeze_all(model)
    trainable_names: list[str] = []
    # Always unfreeze the head.
    trainable_names += _unfreeze_by_name(model, lambda n: n.startswith("head."))

    if mode == "linear":
        pass
    elif mode == "rmsnorm":
        # T5 RMSNorm modules are named "*layer_norm*". 17 in total.
        trainable_names += _unfreeze_by_name(
            model, lambda n: "layer_norm" in n or n.endswith("final_layer_norm.weight")
        )
    elif mode == "lora8":
        lora_targets = _inject_lora(model, target_suffixes=(".q", ".v"), r=8)
        # LoRA A/B are trainable by construction; record their names.
        for t in lora_targets:
            trainable_names += [f"{t}.A", f"{t}.B"]
    elif mode == "last2":
        trainable_names += _unfreeze_by_name(
            model, lambda n: n.startswith("encoder.block.6.") or n.startswith("encoder.block.7.")
        )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, ModelInfo(mode=mode, total=total, trainable=trainable,
                            trainable_names=trainable_names)


if __name__ == "__main__":
    for m in MODES:
        mdl, info = build_moment(m)
        print(f"[{m:<8}] total={info.total:>11,}  trainable={info.trainable:>10,}  "
              f"({100*info.trainable/info.total:.4f}%)")
