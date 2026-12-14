"""Alarm rules, threshold calibration and session-level metrics, shared by every detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from wpguard.features import FEATURES, SCALE, FeatureExtractor
from wpguard.physics import CHARGERS, Array
from wpguard.plant import COPPER_TEMPCO, FAULTS, SENSORS, Sessions

HAZARD_C = 60.0  # an object hotter than this can burn skin
SMOOTH_S = 5


def smooth(x: Array, seconds: int = SMOOTH_S) -> Array:
    """Causal moving average over the last `seconds` (fewer at the start)."""
    c = np.cumsum(x, axis=1, dtype=np.float64)
    out = c.copy()
    out[:, seconds:] = c[:, seconds:] - c[:, :-seconds]
    return np.asarray(out / np.minimum(np.arange(1, x.shape[1] + 1), seconds))


def baseline_scores(charger: str, readings: Array, x: Array) -> dict[str, Array]:
    """Object scores that need no training, over whole sessions.

    The last one is the strongest rule found on dev: it works out the delivered power from the receiver current
    and the regulated voltage, so a faulty output meter cannot fool it.
    """
    j = {f: i for i, f in enumerate(FEATURES)}
    c, fx = CHARGERS[charger], FeatureExtractor(charger, 1)
    i1, i2, p_in, t1, t2 = (
        readings[..., SENSORS.index(s)].astype(np.float64) for s in ("i1", "i2", "p_in", "t1", "t2")
    )
    coils = i1**2 * fx.r1 * (1 + COPPER_TEMPCO * (t1 - 25)) + i2**2 * fx.r2 * (1 + COPPER_TEMPCO * (t2 - 25))
    from_current = (p_in - 2 * np.sqrt(2) / np.pi * c.v_out * i2 - coils) / c.power_w
    return {
        "efficiency": smooth(x[..., j["efficiency_gap"]] * SCALE[j["efficiency_gap"]], 10),
        "power balance (meter)": smooth(x[..., j["unexplained_w"]] * SCALE[j["unexplained_w"]], 10),
        "power balance (current)": smooth(from_current, 10),
    }


def calibrate(score: Array, negative: NDArray[np.bool_], budget: float = 0.01) -> float:
    """Smallest threshold at which at most `budget` of the negative sessions ever alarm."""
    peaks = np.sort(score[negative].max(axis=1))[::-1]
    return float(np.nextafter(peaks[int(np.floor(budget * len(peaks)))], np.inf))


@dataclass
class ObjectResult:
    sessions_without_object: int
    false_alarms: int
    hazardous: int  # objects that would pass 60 C if nothing intervened
    caught_in_time: int  # alarm raised before the object reached 60 C
    harmless: int
    harmless_caught: int
    median_delay_s: float

    def as_dict(self) -> dict[str, float]:
        d = {k: float(v) for k, v in self.__dict__.items()}
        d["false_alarm_rate"] = self.false_alarms / max(1, self.sessions_without_object)
        d["caught_in_time_rate"] = self.caught_in_time / max(1, self.hazardous)
        return d


def object_result(s: Sessions, score: Array, threshold: float) -> ObjectResult:
    """Score a detector on metal objects. An alarm before the object arrives counts as a miss."""
    obj = s.fault == FAULTS.index("foreign_object")
    seconds = score.shape[1]
    alarm = score > threshold
    first = np.where(alarm.any(axis=1), alarm.argmax(axis=1), seconds + 1)
    hot = s.t_obj > HAZARD_C
    hot_at = np.where(hot.any(axis=1), hot.argmax(axis=1), seconds + 1)
    hazardous = obj & hot.any(axis=1)
    valid = first >= s.onset
    caught = hazardous & valid & (first < hot_at)
    harmless = obj & ~hot.any(axis=1)
    found = obj & valid & (first < seconds)
    return ObjectResult(
        sessions_without_object=int((~obj).sum()),
        false_alarms=int(alarm[~obj].any(axis=1).sum()),
        hazardous=int(hazardous.sum()),
        caught_in_time=int(caught.sum()),
        harmless=int(harmless.sum()),
        harmless_caught=int((harmless & found).sum()),
        median_delay_s=float(np.median((first - s.onset)[found])) if found.any() else float("nan"),
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z**2 / n
    mid, half = p + z**2 / (2 * n), z * float(np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)))
    return (mid - half) / d, (mid + half) / d
