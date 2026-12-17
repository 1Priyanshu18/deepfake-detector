import cv2
import numpy as np
import pytest
import torch
from skimage import data

from deepfake_detector import lip_sync
from test_media import write_video


@pytest.fixture(scope="module")
def detector():
    from deepfake_detector.scrfd import SCRFD

    return SCRFD()


def astronaut():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def test_frames_come_from_the_middle_without_repeats():
    assert lip_sync.middle_indices(100, 25) == list(range(25, 75))
    assert lip_sync.middle_indices(45, 24) == list(range(45))
    at_60_fps = lip_sync.middle_indices(300, 60)
    assert len(at_60_fps) == 50
    assert set(np.diff(at_60_fps)) == {2}


def test_face_that_fills_the_frame_is_found(detector):
    close_up = cv2.resize(astronaut()[60:210, 150:300], (600, 600))
    face = lip_sync.find_close_faces(detector, close_up)[0]
    assert face.size > 300


def test_size_of_the_video_does_not_change_the_points(tmp_path, detector):
    model = lip_sync.fetch_landmarker()
    results = []
    for size in (512, 1024):
        path = tmp_path / f"{size}.mp4"
        write_video(path, [cv2.resize(astronaut(), (size, size))] * 60, fps=25)
        (talking,) = lip_sync.prepare_talking(path, detector, model)
        assert talking.mouths.shape == (50, 96, 96, 3)
        results.append(talking.points)
    assert np.abs(results[0] - results[1]).mean() < 0.02


def test_short_clip_gives_nothing(tmp_path, detector):
    path = tmp_path / "short.mp4"
    write_video(path, [astronaut()] * 30, fps=25)
    assert lip_sync.prepare_talking(path, detector, model_path=None) == []


def test_movement_changes_the_score_but_place_does_not():
    torch.manual_seed(0)
    model = lip_sync.LipSyncNet().eval()
    mouths = np.zeros((40, 96, 96, 3), dtype=np.uint8)
    moving = np.random.default_rng(0).normal(0, 0.01, (40, lip_sync.POINTS, 2))
    scores = lip_sync.score_windows(model, mouths, moving)
    assert scores.shape == (3, 2)
    assert ((scores > 0) & (scores < 1)).all()
    elsewhere = lip_sync.score_windows(model, mouths, moving + 0.5)
    assert np.allclose(scores, elsewhere, atol=1e-5)
    still = lip_sync.score_windows(model, mouths, np.zeros_like(moving))
    assert not np.allclose(scores[:, 1], still[:, 1], atol=1e-4)
