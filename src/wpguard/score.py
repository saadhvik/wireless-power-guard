"""One-time scoring on the held-out test sessions, through the same ONNX detector the service uses.

    uv run python -m wpguard.score

Refuses to run twice: if `artifacts/test_results.json` exists, the test data has been used.
"""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from wpguard.calibration import onnx_probabilities
from wpguard.detector import ARTIFACTS, Detector, Model
from wpguard.evaluate import baseline_scores, object_result, smooth, wilson
from wpguard.features import extract
from wpguard.physics import CHARGERS, Array
from wpguard.plant import FAULTS, SENSORS, SHIFTED, STANDARD, Sessions, World, simulate

SESSIONS = 2000
OUT = ARTIFACTS / "test_results.json"
COUNTS = (
    "sessions_without_object",
    "false_alarms",
    "hazardous",
    "caught_in_time",
    "harmless",
    "harmless_caught",
)


def first_alarm(s: Sessions, prob: Array, limits: dict[str, float]) -> Array:
    """Which fault the service would report first in each session (0 when it stays quiet)."""
    best = np.zeros(len(prob), dtype=int)
    when = np.full(len(prob), prob.shape[1] + 1)
    for j, f in enumerate(FAULTS):
        if j == 0:
            continue
        alarm = smooth(prob[..., j]) > limits[f]
        t = np.where(alarm.any(axis=1), alarm.argmax(axis=1), prob.shape[1] + 1)
        earlier = t < when
        best[earlier], when[earlier] = j, t[earlier]
    return best


def score_world(model: Model, world: World, seed: int) -> dict[str, object]:
    pooled: dict[str, Counter[str]] = {}
    per_charger: dict[str, dict[str, dict[str, float]]] = {}
    confusion = np.zeros((len(FAULTS), len(FAULTS)), dtype=int)
    for c in CHARGERS:
        s = simulate(c, SESSIONS, seed, world)
        x = extract(c, s.readings)
        prob = onnx_probabilities(model, x)
        np.add.at(confusion, (s.fault, first_alarm(s, prob, model.thresholds(c))), 1)
        per_charger[c] = {}
        for name, score in {"gru": smooth(prob[..., 1]), **baseline_scores(c, s.readings, x)}.items():
            r = object_result(s, score, model.meta["thresholds"][name][c]["foreign_object"]).as_dict()
            per_charger[c][name] = r
            pooled.setdefault(name, Counter()).update({k: int(r[k]) for k in COUNTS})
    summary = {}
    for name, n in pooled.items():
        summary[name] = {
            **n,
            "caught_in_time_rate": n["caught_in_time"] / n["hazardous"],
            "caught_in_time_95ci": wilson(n["caught_in_time"], n["hazardous"]),
            "false_alarm_rate": n["false_alarms"] / n["sessions_without_object"],
            "false_alarm_95ci": wilson(n["false_alarms"], n["sessions_without_object"]),
        }
    return {"pooled": summary, "per_charger": per_charger, "first_alarm_by_true_fault": confusion.tolist()}


def latency_p99_ms(model: Model, steps: int = 5000) -> float:
    s = simulate("pad-15w", 1, 999, seconds=900)
    rows = [{k: float(v) for k, v in zip(SENSORS, r, strict=True)} for r in s.readings[0]]
    detector = Detector(model, "pad-15w")
    times = []
    for i in range(steps):
        t = time.perf_counter()
        detector.step(rows[i % 900])
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 99))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the test data has already been used.")
    model = Model()
    results = {
        "faults": FAULTS,
        "test": score_world(model, STANDARD, 901),
        "shifted": score_world(model, SHIFTED, 902),
        "latency_p99_ms": latency_p99_ms(model),
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for world in ("test", "shifted"):
        for name, r in results[world]["pooled"].items():  # type: ignore[index]
            print(f"{world:8s} {name:24s} caught {r['caught_in_time_rate']:.3f}  false {r['false_alarm_rate']:.4f}")
    print(f"p99 {results['latency_p99_ms']:.2f} ms")


if __name__ == "__main__":
    main()
