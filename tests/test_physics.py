import numpy as np
import pytest

from wpguard.features import FEATURES, FeatureExtractor, extract
from wpguard.physics import CHARGERS, solve
from wpguard.plant import FAULTS, SENSORS, simulate


@pytest.mark.parametrize("name", CHARGERS)
def test_power_is_conserved(name):
    c = CHARGERS[name]
    r = solve(c, np.array([c.power_w] * 3), np.array([1.0, 0.8, 0.6]) * c.k, object_loss=0.7, c1_scale=1.02)
    assert r.p_in == pytest.approx(r.p_out + r.p_coil1 + r.p_coil2 + r.p_object, rel=1e-9)


def test_matches_the_textbook_tuned_circuit():
    c = CHARGERS["ev-11kw"]
    r = solve(c, np.array([c.power_w]), np.array([c.k]))
    w = 2 * np.pi * c.freq_hz
    r1, r2 = w * c.l1 / c.q1, w * c.l2 / c.q2
    load = 8 / np.pi**2 * c.v_out**2 / c.power_w
    wm2 = (w * c.k) ** 2 * c.l1 * c.l2
    efficiency = wm2 * load / ((r2 + load) * (r1 * (r2 + load) + wm2))
    assert r.p_out / r.p_in == pytest.approx(efficiency, rel=1e-9)


def test_misalignment_lowers_efficiency_but_is_not_unexplained_loss():
    c = CHARGERS["pad-15w"]
    good, bad = (solve(c, np.array([15.0]), np.array([c.k * k])) for k in (1.0, 0.6))
    assert bad.p_out / bad.p_in < good.p_out / good.p_in - 0.02
    assert bad.p_object == 0


def test_simulation_is_repeatable_and_seeds_differ():
    a, b, c = (
        simulate("pad-15w", 5, 1, seconds=30),
        simulate("pad-15w", 5, 1, seconds=30),
        simulate("pad-15w", 5, 2, seconds=30),
    )
    assert np.array_equal(a.readings, b.readings)
    assert not np.array_equal(a.readings, c.readings)


def test_features_never_look_ahead():
    s = simulate("appliance-2kw", 4, 3, seconds=80)
    whole = extract(s.charger, s.readings)
    changed = s.readings.copy()
    changed[:, 50:] *= 1.5
    assert np.array_equal(extract(s.charger, changed)[:, :50], whole[:, :50])


def test_object_shows_up_as_unexplained_loss():
    s = simulate("pad-15w", 400, 4, seconds=300)
    x = extract(s.charger, s.readings)[..., FEATURES.index("unexplained")][:, -60:].mean(axis=1)
    started = s.onset < 200
    assert x[(s.fault == FAULTS.index("foreign_object")) & started].mean() > 1
    assert abs(x[s.fault == 0].mean()) < 0.1


def test_features_survive_a_dead_sensor():
    x = FeatureExtractor("pad-15w", 1).step(np.zeros((1, len(SENSORS))))
    assert np.isfinite(x).all()
