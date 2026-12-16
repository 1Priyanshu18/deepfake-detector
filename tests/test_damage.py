import cv2
import numpy as np
import pytest

from deepfake_detector.damage import damage_image, damage_video
from test_media import write_video


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(1280, 720, (854, 480)), (720, 1280, (480, 854)), (320, 240, (320, 240))],
)
def test_damaged_copy_is_480p_and_smaller(tmp_path, width, height, expected):
    noise = np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)
    write_video(tmp_path / "clean.mp4", [cv2.GaussianBlur(noise, (9, 9), 0)] * 10)
    damage_video(tmp_path / "clean.mp4", tmp_path / "damaged.mp4")
    video = cv2.VideoCapture(str(tmp_path / "damaged.mp4"))
    size = (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert size == expected
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 10
    assert (tmp_path / "damaged.mp4").stat().st_size < (tmp_path / "clean.mp4").stat().st_size


def test_damaged_photo_is_at_most_1600_px():
    assert damage_image(np.zeros((3000, 4000, 3), np.uint8)).shape == (1200, 1600, 3)
    assert damage_image(np.zeros((200, 300, 3), np.uint8)).shape == (200, 300, 3)
