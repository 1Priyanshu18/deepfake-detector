import random
from collections import Counter
from pathlib import Path

import pytest

from deepfake_detector import data

MANIFESTS = sorted((Path(__file__).parent.parent / "manifests").glob("*.csv"))


def labels(*reals):
    out = {}
    for real in reals:
        out[f"{real}.mp4"] = {"label": "REAL"}
        for i in range(5):
            out[f"{real}_fake{i}.mp4"] = {"label": "FAKE", "original": f"{real}.mp4"}
    return out


def test_each_real_gets_one_of_its_own_fakes():
    parts = {0: labels("a", "b"), 1: labels("c")}
    rows = data.build_dfdc(parts, {"VAL": [1], "TEST": [0]}, seed=0)
    assert Counter((r["split"], r["label"]) for r in rows) == {
        ("VAL", "real"): 1,
        ("VAL", "fake"): 1,
        ("TEST", "real"): 2,
        ("TEST", "fake"): 2,
    }
    for row in rows:
        assert Path(row["path"]).name.startswith(row["group"].removesuffix(".mp4"))
    assert rows == data.build_dfdc(parts, {"VAL": [1], "TEST": [0]}, seed=0)


def test_rare_sources_are_used_up_before_common_ones():
    rows = [{"model": "common"}] * 100 + [{"model": "rare"}] * 3 + [{"model": "medium"}] * 20
    picked = data.pick_evenly(rows, 23, random.Random(0))
    assert Counter(r["model"] for r in picked) == {"common": 10, "medium": 10, "rare": 3}


def test_image_or_prompt_from_an_earlier_split_is_skipped():
    def image(row_id, sha, prompt, label="real"):
        info = {"file": "f", "row_id": row_id, "image_sha256": sha, "prompt": prompt}
        return {**info, "label": label, "model": "m"}

    labels = {
        "TEST": [image("t1", "A", "a cat"), image("t2", "B", "a dog", "fake")],
        "TRAIN": [
            image("same image", "A", "other words"),
            image("same prompt", "C", "a dog"),
            image("new", "D", None),
            image("new fake", "E", "a fox", "fake"),
        ],
    }
    rows = data.build_openfake(labels, {"TEST": 1, "TRAIN": 1}, seed=0)
    assert [r["path"] for r in rows] == ["f/t1", "f/t2", "f/new", "f/new fake"]


def test_lipsync_clips_that_share_a_source_stay_together():
    def clip(path, tool, *made_from):
        label = "fake" if "fake" in path else "real"
        return {"path": path, "label": label, "tool": tool, "made_from": list(made_from)}

    clips = [
        clip("real1", "Old", "r1"),
        clip("fake1", "Old", "r1", "voice"),
        clip("fake2", "Newest", "photo", "voice"),
    ]
    for i in range(40):
        clips += [clip(f"real_{i}", "Old", f"a{i}"), clip(f"fake_{i}", "Old", f"a{i}")]
        clips.append(clip(f"unseen_fake_{i}", "ValOnly", f"a{i}"))
    rows = data.build_lipsync(clips, ["Newest"], ["ValOnly"], 0.25, seed=0)
    data.check_manifest(rows)
    # real1 shares fake1's clip, and fake1 shares the voice of a TEST fake
    assert {r["path"] for r in rows if r["split"] == "TEST"} == {"real1", "fake2"}
    assert Counter((r["split"], r["source"]) for r in rows if r["split"] != "TEST") == {
        ("TRAIN", "Old"): 60,
        ("VAL", "Old"): 20,
        ("VAL", "ValOnly"): 10,
    }


def test_leak_is_caught():
    rows = [
        {"path": "a.mp4", "label": "real", "group": "a.mp4", "split": "VAL"},
        {"path": "a_fake.mp4", "label": "fake", "group": "a.mp4", "split": "TEST"},
    ]
    with pytest.raises(AssertionError, match="more than one split"):
        data.check_manifest(rows)


def test_frozen_manifest_is_not_overwritten(tmp_path):
    path = tmp_path / "m.csv"
    data.write_manifest(path, [])
    with pytest.raises(FileExistsError):
        data.write_manifest(path, [])


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_committed_manifest_has_no_leaks(path):
    rows = data.read_manifest(path)
    assert {r["label"] for r in rows} == {"real", "fake"}
    data.check_manifest(rows)


def test_short_run_keeps_whole_pairs_from_across_the_list():
    rows = [{"group": g, "label": label} for g in range(100) for label in ("real", "fake")]
    picked = data.spread_groups(rows, 4)
    assert [r["group"] for r in picked] == [0, 0, 25, 25, 50, 50, 75, 75]
    assert data.spread_groups(rows, 500) == rows


def test_ai_video_keeps_each_youtube_video_in_one_split():
    split_of = {
        "a_0_0to10.mp4": "TRAIN",
        "a_1_10to20.mp4": "TEST",  # same YouTube video as the TRAIN clip: both are dropped
        "b_0_0to10.mp4": "TRAIN",
        "c_0_0to10.mp4": "TRAIN",
        "d_0_0to10.mp4": "TEST",
        "magictime_1.mp4": "TEST",
    }
    generators = {"T2V/X.zip": set(split_of), "T2V/Y.zip": set(split_of)}
    closed = {"ClosedSource/sora.zip": {"0001.mp4", "0002.mp4"}}
    rows = data.build_ai_video(
        split_of, generators, closed, ["Vlog/360P/v.mkv"], {"TRAIN": 2, "TEST": 2}, 1, seed=0
    )
    data.check_manifest(rows)
    assert not any(r["group"] == "a" for r in rows)
    pairs = Counter((r["split"], r["group"], r["label"]) for r in rows if r["split"] != "TEST_UGC")
    assert set(pairs.values()) == {1}
    assert {r["source"] for r in rows if r["label"] == "fake" and r["split"] == "TRAIN"} == set(
        generators
    )
    assert Counter(r["split"] for r in rows)["TEST_CLOSED"] == 1
