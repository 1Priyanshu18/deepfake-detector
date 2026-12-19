from deepfake_detector.verdict import check, combine

CALIBRATION = {"slope": 1.0, "intercept": 0.0, "unsure_above": 0.3, "fake_above": 0.8}


def test_check_uses_the_cutoffs():
    assert check("e5", CALIBRATION, 0.9)["verdict"] == "manipulated"
    assert check("e5", CALIBRATION, 0.5)["verdict"] == "unsure"
    assert check("e5", CALIBRATION, 0.1)["verdict"] == "nothing found"
    no_face = check("e1", CALIBRATION, None)
    assert no_face["verdict"] == "unsure" and no_face["probability"] is None


def test_one_flag_is_enough_and_clear_needs_everyone():
    clear, unsure, fake = (check("e1", CALIBRATION, s) for s in (0.1, 0.5, 0.9))
    video = check("e5", CALIBRATION, 0.1)
    assert combine([fake, video], "video", 1280, 720)["verdict"] == "Likely manipulated"
    assert "face swap" in combine([fake, video], "video", 1280, 720)["reason"]
    assert combine([clear, video], "video", 1280, 720)["verdict"] == "No manipulation found"
    assert combine([unsure, video], "video", 1280, 720)["verdict"] == "Unsure"


def test_low_quality_note_only_for_small_videos():
    video = [check("e5", CALIBRATION, 0.1)]
    assert combine(video, "video", 480, 854)["notes"]  # an upright phone video counts too
    assert not combine(video, "video", 1280, 720)["notes"]
    assert not combine([check("e2", CALIBRATION, 0.1)], "image", 320, 240)["notes"]
