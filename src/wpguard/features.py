"""Turn raw sensor readings into unit-free, physics-informed features, one second at a time.

Only nameplate values are used: nothing here knows a unit's true tolerances or whether an object is present.
Because every feature is relative to the nameplate, one model serves a 15 W pad and an 11 kW EV charger.
"""

from __future__ import annotations

import numpy as np

from wpguard.physics import CHARGERS, Array
from wpguard.plant import COPPER_TEMPCO, SENSORS, nominal_scale

FEATURES = (
    "load",  # delivered power over rated power
    "i1",
    "v1",
    "k_est",  # coupling inferred from the two currents, relative to perfect alignment
    "efficiency_gap",  # 1 - efficiency
    "unexplained",  # loss the coils cannot account for, in units of transmitter-coil loss
    "unexplained_w",  # the same loss relative to rated power
    "reactive",  # how far the transmitter is from resonance
    "meter_check",  # output-power meter against the receiver current
    "t1_gap",  # transmitter coil temperature above what the load explains
    "t2_gap",
)
SCALE = np.array([1, 1, 1, 0.3, 0.05, 1, 0.02, 0.5, 0.02, 15, 15], dtype=np.float64)


class FeatureExtractor:
    """Stateful: it integrates a nominal thermal model alongside the real unit. Works on a batch of `n`."""

    def __init__(self, charger: str, n: int) -> None:
        self.c = CHARGERS[charger]
        self.nominal = nominal_scale(self.c)
        self.w = 2 * np.pi * self.c.freq_hz
        self.r1 = self.w * self.c.l1 / self.c.q1
        self.r2 = self.w * self.c.l2 / self.c.q2
        self.t1 = np.full(n, np.nan)
        self.t2 = np.full(n, np.nan)

    def step(self, reading: Array, dt: float = 1.0) -> Array:
        """`reading` is [n, sensor]; returns [n, feature]."""
        v1, i1, i2, p_in, p_out, t1, t2, amb = (reading[:, j].astype(np.float64) for j in range(len(SENSORS)))
        c, nom = self.c, self.nominal
        i1s, i2s = np.maximum(i1, 1e-3 * nom["i1"]), np.maximum(i2, 1e-3 * nom["i2"])

        coil1 = i1**2 * self.r1 * (1 + COPPER_TEMPCO * (t1 - 25))
        coil2 = i2**2 * self.r2 * (1 + COPPER_TEMPCO * (t2 - 25))
        unexplained = p_in - p_out - coil1 - coil2

        start = np.isnan(self.t1)
        self.t1 = np.where(start, t1, self.t1)
        self.t2 = np.where(start, t2, self.t2)
        a = -np.expm1(-dt / c.tau_s)
        self.t1 = self.t1 + a * (amb + coil1 * c.r_th1 - self.t1)
        self.t2 = self.t2 + a * (amb + coil2 * c.r_th2 - self.t2)

        v_ac = 2 * np.sqrt(2) / np.pi * c.v_out
        wm = (v_ac + i2 * self.r2) / i1s
        power_factor = np.clip(p_in / np.maximum(v1 * i1, 1e-6), 0, 1)
        x = np.stack(
            [
                p_out / c.power_w,
                i1 / nom["i1"],
                v1 / nom["v1"],
                wm / (self.w * c.k * np.sqrt(c.l1 * c.l2)) - 1,
                1 - p_out / np.maximum(p_in, 1e-3 * c.power_w),
                unexplained / (i1s**2 * self.r1),
                unexplained / c.power_w,
                np.sqrt(1 - power_factor**2),
                p_out / (v_ac * i2s) - 1,
                t1 - self.t1,
                t2 - self.t2,
            ],
            axis=1,
        )
        return np.asarray(np.clip(x / SCALE, -8, 8))


def extract(charger: str, readings: Array) -> Array:
    """Features for whole sessions: [session, second, sensor] -> [session, second, feature]."""
    fx = FeatureExtractor(charger, len(readings))
    return np.stack([fx.step(readings[:, s]) for s in range(readings.shape[1])], axis=1).astype(np.float32)
