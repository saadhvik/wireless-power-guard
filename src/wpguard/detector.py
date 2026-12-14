"""Runtime detector: one charger, one reading at a time. Needs onnxruntime but not PyTorch."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from wpguard.evaluate import SMOOTH_S
from wpguard.features import FeatureExtractor
from wpguard.physics import Array
from wpguard.plant import FAULTS, SENSORS

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


class Model:
    """The exported network and its thresholds, shared by every device."""

    def __init__(self, folder: Path = ARTIFACTS) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # one tiny step at a time: more threads only add latency
        self.path = folder / "detector.onnx"
        self.options = options

    @cached_property
    def session(self) -> ort.InferenceSession:
        return ort.InferenceSession(str(self.path), self.options, providers=["CPUExecutionProvider"])

    @cached_property
    def meta(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads((self.path.parent / "detector.json").read_text(encoding="utf-8"))
        return loaded

    def thresholds(self, charger: str) -> dict[str, float]:
        return dict(self.meta["thresholds"]["gru"][charger])


@dataclass
class Verdict:
    probs: dict[str, float]  # smoothed
    alarms: list[str]


class Detector:
    """State for one charging session. Create a new one when a session starts."""

    def __init__(self, model: Model, charger: str) -> None:
        self.model = model
        self.features = FeatureExtractor(charger, 1)
        self.state = np.zeros((1, 1, int(model.meta["hidden"])), dtype=np.float32)
        self.recent: deque[Array] = deque(maxlen=SMOOTH_S)
        self.limits = model.thresholds(charger)

    def step(self, reading: dict[str, float]) -> Verdict:
        row = np.array([[reading[s] for s in SENSORS]], dtype=np.float32)
        x = self.features.step(row).astype(np.float32)
        probs, self.state = self.model.session.run(None, {"features": x, "state": self.state})
        self.recent.append(probs[0])
        mean = np.mean(self.recent, axis=0)
        smoothed = {f: float(p) for f, p in zip(FAULTS, mean, strict=True)}
        return Verdict(smoothed, [f for f, limit in self.limits.items() if smoothed[f] > limit])
