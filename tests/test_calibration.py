import numpy as np

from deepfake_detector import calibration


def overconfident_scores(count=20000):
    """Fakes and reals whose true odds are known, with scores pushed too far towards 0 and 1."""
    rng = np.random.default_rng(0)
    true_prob = rng.uniform(0.02, 0.98, count)
    is_fake = rng.random(count) < true_prob
    return 1 / (1 + np.exp(-3 * calibration.logit(true_prob))), is_fake


def test_platt_undoes_overconfidence():
    scores, is_fake = overconfident_scores()
    platt = calibration.fit_platt(scores, is_fake)
    assert abs(platt["slope"] - 1 / 3) < 0.02
    assert calibration.calibration_error(scores, is_fake) > 0.1
    assert calibration.calibration_error(calibration.apply_platt(platt, scores), is_fake) < 0.02


def test_cutoffs_keep_false_alarms_under_the_target():
    scores, is_fake = overconfident_scores()
    fitted = calibration.fit_calibration(scores, is_fake, false_alarms=0.017)
    real = calibration.apply_platt(fitted, scores[~is_fake])
    assert 0.016 < np.mean(real > fitted["fake_above"]) <= 0.017
    assert 0.099 < np.mean(real > fitted["unsure_above"]) <= 0.10


def test_verdicts():
    cutoffs = {"unsure_above": 0.5, "fake_above": 0.9}
    verdicts = [calibration.give_verdict(cutoffs, p) for p in (None, 0.4, 0.6, 0.95)]
    assert verdicts == ["unsure", "nothing found", "unsure", "manipulated"]
