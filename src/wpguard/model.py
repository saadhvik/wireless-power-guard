"""Training side only (needs PyTorch): a small causal GRU that reads one second at a time."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from wpguard.features import FEATURES
from wpguard.plant import FAULTS

HIDDEN = 48


class FaultGRU(nn.Module):
    """Causal by construction: the output at second t depends only on readings up to t."""

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.inp = nn.Linear(len(FEATURES), hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, len(FAULTS))

    def forward(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        y, h = self.gru(torch.tanh(self.inp(x)), h)
        return self.out(y), h


def export_onnx(model: FaultGRU, path: Path) -> None:
    """Export a one-second step: (features, state) -> (probabilities, new state)."""

    class Step(nn.Module):
        def __init__(self, m: FaultGRU) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
            y, h2 = self.m(x.unsqueeze(1), h)
            return y.squeeze(1).softmax(-1), h2

    torch.onnx.export(
        Step(model.eval()),
        (torch.zeros(2, len(FEATURES)), torch.zeros(1, 2, HIDDEN)),
        str(path),
        input_names=["features", "state"],
        output_names=["probs", "new_state"],
        dynamic_axes={"features": {0: "n"}, "state": {1: "n"}, "probs": {0: "n"}, "new_state": {1: "n"}},
        dynamo=False,
    )
