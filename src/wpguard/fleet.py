"""Devices, the alarm rules, and the simulated chargers behind the demo.

Real hardware and simulated chargers go through the same `Device.ingest`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wpguard.detector import Detector, Model
from wpguard.physics import CHARGERS
from wpguard.plant import FAULTS, OBJECT_LOSS, Plant

HISTORY = 900  # seconds kept in memory, which is one full session
# Only a hot object is worth cutting power for; the other faults ask for maintenance.
CUT_POWER = {"foreign_object"}


@dataclass
class Event:
    device_id: str
    session: int
    second: int
    kind: str
    message: str
    object_temp: float | None = None  # simulator truth, never available on real hardware


@dataclass
class Device:
    id: str
    charger: str
    model: Model
    session: int = 1
    second: int = 0
    power_cut: bool = False
    active: set[str] = field(default_factory=set)
    probs: dict[str, float] = field(default_factory=lambda: {f: float(f == "normal") for f in FAULTS})
    history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=HISTORY))

    def __post_init__(self) -> None:
        self.detector = Detector(self.model, self.charger)

    def new_session(self) -> None:
        self.session += 1
        self.second = 0
        self.power_cut = False
        self.active.clear()
        self.history.clear()
        self.detector = Detector(self.model, self.charger)

    def ingest(self, reading: dict[str, float], object_temp: float | None = None) -> list[Event]:
        """Take one reading, update the state, and return any new events."""
        events: list[Event] = []
        if not self.power_cut:
            verdict = self.detector.step(reading)
            self.probs = verdict.probs
            for fault in verdict.alarms:
                if fault in self.active:
                    continue
                self.active.add(fault)
                cut = fault in CUT_POWER
                self.power_cut |= cut
                text = "power cut" if cut else "maintenance alert"
                events.append(
                    Event(
                        self.id,
                        self.session,
                        self.second,
                        fault,
                        f"{fault.replace('_', ' ')}: {text}",
                        object_temp,
                    )
                )
        p_in, p_out = reading["p_in"], reading["p_out"]
        self.history.append(
            {
                "second": self.second,
                "p_out": round(p_out, 2),
                "efficiency": round(p_out / p_in, 4) if p_in > 0.02 * CHARGERS[self.charger].power_w else None,
                "t1": round(reading["t1"], 1),
                "object_prob": round(self.probs["foreign_object"], 4),
                "object_temp": None if object_temp is None else round(object_temp, 1),
            }
        )
        self.second += 1
        return events

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "charger": self.charger,
            "rated_w": CHARGERS[self.charger].power_w,
            "session": self.session,
            "power_cut": self.power_cut,
            "active": sorted(self.active),
            "probs": {k: round(v, 4) for k, v in self.probs.items()},
            "thresholds": self.detector.limits,
            "latest": self.history[-1] if self.history else None,
        }


class SimulatedCharger:
    """A charger that produces readings for a `Device`, with faults that can be injected on demand."""

    def __init__(self, device: Device, seed: int) -> None:
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.start()

    def start(self) -> None:
        c = CHARGERS[self.device.charger]
        self.plant = Plant(c, 1, self.rng)
        self.load = float(self.rng.uniform(0.6, 0.95))
        self.k_rel = float(self.rng.uniform(0.75, 1.0))
        self.ambient = float(self.rng.uniform(15, 27))
        self.fault = "normal"
        self.fault_at = 0
        self.size = 0.5

    def inject(self, fault: str, size: float) -> None:
        """Start a fault now. `size` runs from 0 (barely there) to 1 (severe)."""
        self.fault, self.size, self.fault_at = fault, size, self.device.second

    def tick(self) -> list[Event]:
        d = self.device
        if d.second >= HISTORY and not d.power_cut:
            d.new_session()
            self.start()
        ramp = min(1.0, (d.second - self.fault_at) / 120)
        low, high = OBJECT_LOSS[d.charger]
        loss = math.exp(math.log(low) + self.size * math.log(high / low))
        reading, hot = self.plant.step(
            np.array([self.load * (1 + 0.01 * math.sin(d.second / 15))]),
            np.array([self.k_rel]),
            np.array([self.ambient]),
            object_loss=loss if self.fault == "foreign_object" else 0.0,
            detune=(0.02 + 0.04 * self.size) * ramp if self.fault == "detuning" else 0.0,
            cooling=1.6 + 1.9 * self.size if self.fault == "cooling_fault" else 1.0,
            meter=1 - (0.015 + 0.045 * self.size) * ramp if self.fault == "meter_fault" else 1.0,
            powered=0.0 if d.power_cut else 1.0,
        )
        temp = float(hot[0]) if self.fault == "foreign_object" else None
        return d.ingest({k: float(v[0]) for k, v in reading.items()}, temp)
