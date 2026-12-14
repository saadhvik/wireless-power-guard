"""Train the GRU, export it to ONNX, then calibrate every detector on dev sessions.

    uv run --group train python -m wpguard.train

Uses seed 101 only. Dev and test seeds live in `calibration.py` and `score.py`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wpguard.calibration import calibrate_all
from wpguard.features import extract
from wpguard.model import HIDDEN, FaultGRU, export_onnx
from wpguard.physics import CHARGERS
from wpguard.plant import FAULTS, Sessions, simulate

ART = Path(__file__).resolve().parents[2] / "artifacts"
PER_CHARGER, EPOCHS, BATCH = 4000, 14, 48


def labels(s: Sessions) -> np.ndarray:
    """Per-second class: normal until the fault starts."""
    t = np.arange(s.readings.shape[1])[None, :]
    return np.where(t >= s.onset[:, None], s.fault[:, None], 0).astype(np.int64)


def main() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train = [simulate(c, PER_CHARGER, 101) for c in CHARGERS]
    x = np.concatenate([extract(s.charger, s.readings) for s in train])
    y = np.concatenate([labels(s) for s in train])

    model = FaultGRU()
    steps = EPOCHS * int(np.ceil(len(x) / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        model.train()
        t0, total = time.time(), 0.0
        order = rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            b = order[i : i + BATCH]
            logits, _ = model(torch.from_numpy(x[b]), torch.zeros(1, len(b), HIDDEN))
            loss = loss_fn(logits.reshape(-1, len(FAULTS)), torch.from_numpy(y[b]).reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        print(f"epoch {epoch + 1:2d} loss {total / len(x):.4f} ({time.time() - t0:.0f}s)", flush=True)

    ART.mkdir(exist_ok=True)
    export_onnx(model, ART / "detector.onnx")
    calibrate_all()


if __name__ == "__main__":
    main()
