"""Set every detector's threshold on dev sessions (seed 201), using the exported ONNX model.

uv run python -m wpguard.calibration
"""

from __future__ import annotations

import json

import numpy as np

from wpguard.detector import ARTIFACTS, Model
from wpguard.evaluate import baseline_scores, calibrate, object_result, smooth
from wpguard.features import FEATURES, extract
from wpguard.physics import CHARGERS, Array
from wpguard.plant import FAULTS, simulate

DEV_SESSIONS, DEV_SEED = 1500, 201


def onnx_probabilities(model: Model, x: Array) -> Array:
    """Run the exported one-second step over whole sessions."""
    hidden = int(model.session.get_inputs()[1].shape[2])
    state = np.zeros((1, len(x), hidden), dtype=np.float32)
    out = []
    for s in range(x.shape[1]):
        probs, state = model.session.run(None, {"features": x[:, s], "state": state})
        out.append(probs)
    return np.stack(out, axis=1)


def calibrate_all() -> None:
    model = Model()
    hidden = int(model.session.get_inputs()[1].shape[2])
    thresholds: dict[str, dict[str, dict[str, float]]] = {"gru": {}}
    report: dict[str, dict[str, dict[str, float]]] = {}
    for c in CHARGERS:
        s = simulate(c, DEV_SESSIONS, DEV_SEED)
        x = extract(c, s.readings)
        prob = onnx_probabilities(model, x)
        thresholds["gru"][c] = {f: calibrate(smooth(prob[..., j]), s.fault != j) for j, f in enumerate(FAULTS) if j > 0}
        report[c] = {}
        for name, score in {"gru": smooth(prob[..., 1]), **baseline_scores(c, s.readings, x)}.items():
            if name != "gru":
                thresholds.setdefault(name, {})[c] = {"foreign_object": calibrate(score, s.fault != 1)}
            r = report[c][name] = object_result(s, score, thresholds[name][c]["foreign_object"]).as_dict()
            print(f"{c:14s} {name:24s} caught {r['caught_in_time_rate']:.3f}  false {r['false_alarm_rate']:.4f}")
    meta = {"features": FEATURES, "faults": FAULTS, "hidden": hidden, "thresholds": thresholds}
    (ARTIFACTS / "detector.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "dev_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    calibrate_all()
