import numpy as np

from wpguard.evaluate import calibrate, object_result, smooth
from wpguard.plant import Sessions


def sessions(fault, onset, t_obj):
    n, t = t_obj.shape
    return Sessions("pad-15w", np.zeros((n, t, 8)), np.array(fault), np.array(onset), t_obj, np.zeros(n))


def test_alarm_must_come_after_the_object_and_before_60c():
    hot = np.full((4, 10), 20.0)
    hot[:, 6:] = 70.0  # dangerous from second 6
    hot[3] = 20.0  # no object in the last session
    score = np.zeros((4, 10))
    score[0, 4] = 1  # in time
    score[1, 7] = 1  # too late
    score[2, 1] = 1  # before the object arrived at second 2: luck, not detection
    score[3, 5] = 1  # false alarm
    r = object_result(sessions([1, 1, 1, 0], [2, 2, 2, 0], hot), score, 0.5)
    assert (r.hazardous, r.caught_in_time, r.false_alarms, r.sessions_without_object) == (3, 1, 1, 1)


def test_calibration_respects_the_budget():
    score = np.random.default_rng(0).random((1000, 5))
    negative = np.ones(1000, dtype=bool)
    limit = calibrate(score, negative, 0.01)
    assert (score.max(axis=1) > limit).mean() <= 0.01


def test_smoothing_is_a_causal_mean():
    x = np.arange(12.0)[None, :]
    assert smooth(x, 5)[0, 0] == 0
    assert smooth(x, 5)[0, 2] == 1
    assert smooth(x, 5)[0, 10] == 8
