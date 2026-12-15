import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(scores):
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(scores, is_fake):
    # alpha is tiny so the fit is not pulled towards zero
    model = LogisticRegression(alpha=1e-6).fit(logit(scores)[:, None], is_fake)
    return {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}


def apply_platt(platt, scores):
    return 1 / (1 + np.exp(-(platt["slope"] * logit(scores) + platt["intercept"])))


def pick_cutoff(real_probs, false_alarms):
    """Lowest cut-off that at most this share of the real files scores above."""
    return float(np.quantile(real_probs, 1 - false_alarms, method="higher"))


def fit_calibration(scores, is_fake, false_alarms, unsure_false_alarms=0.10):
    platt = fit_platt(scores, is_fake)
    real_probs = apply_platt(platt, scores[~is_fake])
    return platt | {
        "unsure_above": pick_cutoff(real_probs, unsure_false_alarms),
        "fake_above": pick_cutoff(real_probs, false_alarms),
    }


def give_verdict(calibration, prob):
    if prob is None:
        return "unsure"
    if prob > calibration["fake_above"]:
        return "manipulated"
    return "unsure" if prob > calibration["unsure_above"] else "nothing found"


def reliability(probs, is_fake, bins=10):
    """(count, mean predicted, share really fake) for each tenth of the scale."""
    index = np.minimum((probs * bins).astype(int), bins - 1)
    used = [index == i for i in range(bins) if (index == i).any()]
    return [(int(m.sum()), float(probs[m].mean()), float(is_fake[m].mean())) for m in used]


def calibration_error(probs, is_fake):
    table = reliability(probs, is_fake)
    return sum(n * abs(predicted - actual) for n, predicted, actual in table) / len(probs)
