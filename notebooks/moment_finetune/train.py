"""Single-fold training loop for MOMENT fine-tuning.

Held-constant recipe across PEFT modes: AdamW, cosine schedule, cross-entropy
with class-balanced weights, 10 epochs, batch 64. Two learning rates exposed
so heavier modes (LoRA, last-2) can use a smaller LR than the head/norm-only
modes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix,
)


@dataclass
class FoldMetrics:
    mode: str
    fold: str
    n_train: int
    n_test: int
    trainable: int
    epochs: int
    train_time_s: float
    acc: float
    macro_f1: float
    per_class_f1: list[float]
    per_class_prec: list[float]
    per_class_rec: list[float]
    per_class_support: list[int]
    confusion: list[list[int]]
    history: list[dict] = field(default_factory=list)


def _make_loaders(X_train, y_train, X_test, y_test, batch=64, device="mps"):
    # Tensors stay on CPU; DataLoader pinning isn't supported on mps.
    tr = TensorDataset(torch.from_numpy(X_train).unsqueeze(1).float(),
                       torch.from_numpy(y_train).long())
    te = TensorDataset(torch.from_numpy(X_test).unsqueeze(1).float(),
                       torch.from_numpy(y_test).long())
    return (
        DataLoader(tr, batch_size=batch, shuffle=True, num_workers=0),
        DataLoader(te, batch_size=batch, shuffle=False, num_workers=0),
    )


def _class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def train_fold(
    model,
    X_train, y_train, X_test, y_test,
    mode: str, fold: str, trainable: int,
    num_classes: int = 5,
    epochs: int = 10, batch: int = 64,
    lr: float = 1e-3,
    device: str = "mps",
    verbose: bool = True,
) -> FoldMetrics:
    model = model.to(device)
    train_loader, test_loader = _make_loaders(X_train, y_train, X_test, y_test, batch, device)

    weights = _class_weights(y_train, num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    # Only optimize parameters that require grad.
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    history: list[dict] = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            mask = torch.ones(xb.shape[0], xb.shape[-1], device=device)
            optim.zero_grad()
            out = model(x_enc=xb, input_mask=mask)
            loss = criterion(out.logits, yb)
            loss.backward()
            optim.step()
            tr_loss += loss.item() * xb.shape[0]
            n += xb.shape[0]
        sched.step()

        # quick val pass
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device); yb = yb.to(device)
                mask = torch.ones(xb.shape[0], xb.shape[-1], device=device)
                out = model(x_enc=xb, input_mask=mask)
                y_pred.append(out.logits.argmax(-1).cpu().numpy())
                y_true.append(yb.cpu().numpy())
        y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
        val_acc = float(accuracy_score(y_true, y_pred))
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        history.append({"epoch": ep+1, "train_loss": tr_loss/max(n, 1),
                        "val_acc": val_acc, "val_macro_f1": val_f1})
        if verbose:
            print(f"  [{mode:<8} fold={fold}] ep {ep+1:>2}/{epochs}  "
                  f"loss={tr_loss/max(n,1):.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}",
                  flush=True)

    train_time = time.time() - t0

    # final detailed metrics
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return FoldMetrics(
        mode=mode, fold=str(fold),
        n_train=len(y_train), n_test=len(y_test),
        trainable=trainable, epochs=epochs,
        train_time_s=train_time,
        acc=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        per_class_f1=f1.tolist(),
        per_class_prec=prec.tolist(),
        per_class_rec=rec.tolist(),
        per_class_support=sup.tolist(),
        confusion=cm.tolist(),
        history=history,
    )
