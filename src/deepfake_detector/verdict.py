from deepfake_detector.calibration import apply_platt, give_verdict

NAMES = {"e1": "face swap", "e2": "AI-made image", "e5": "AI-made video"}
LOW_QUALITY = 480  # px on the shorter side; E1 missed 39 % of fakes in such VAL videos


def check(detector, calibration, score):
    """One detector's result; a score of None means it looked but could not decide."""
    prob = None if score is None else float(apply_platt(calibration, score))
    return {
        "detector": detector,
        "name": NAMES[detector],
        "score": None if score is None else float(score),
        "probability": prob,
        "verdict": give_verdict(calibration, prob),
    }


def combine(checks, kind, width, height):
    """The file's verdict: manipulated if any detector says so, clear only if all say so."""
    flagged = [c["name"] for c in checks if c["verdict"] == "manipulated"]
    if flagged:
        verdict = "Likely manipulated"
        reason = "Flagged by the " + " and ".join(flagged) + " detector."
    elif all(c["verdict"] == "nothing found" for c in checks):
        verdict = "No manipulation found"
        reason = "No detector found signs of manipulation. This is not proof that it is real."
    else:
        verdict = "Unsure"
        reason = "At least one detector could not decide."
    notes = []
    if kind == "video" and min(width, height) <= LOW_QUALITY:
        notes.append("Low-quality video: face swaps are easier to miss here.")
    return {"verdict": verdict, "reason": reason, "notes": notes}
