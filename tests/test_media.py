import subprocess

import cv2
import numpy as np
import pytest
from skimage import data

from deepfake_detector import media
from deepfake_detector.media import Face, MediaError


@pytest.fixture(scope="module")
def detector():
    from deepfake_detector.scrfd import SCRFD

    return SCRFD()


def astronaut():
    # skimage's astronaut photo: one clear frontal face, upscaled so it passes the 100 px check
    image = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    return cv2.resize(image, (768, 768))


def write_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    cmd += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def face(x, y, size=100):
    return Face(np.array([x, y, x + size, y + size], dtype=float), np.zeros((5, 2)))


def test_type_comes_from_content_not_name(tmp_path):
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_text("not a video")
    with pytest.raises(MediaError, match="not a supported"):
        media.check_file(fake_video)

    renamed = tmp_path / "photo.txt"
    cv2.imwrite(str(tmp_path / "photo.png"), astronaut())
    (tmp_path / "photo.png").rename(renamed)
    assert media.check_file(renamed) == "image"


def test_corrupt_video_is_rejected(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 40)
    with pytest.raises(MediaError):
        media.prepare(path, detector=None)


def test_too_long_video_is_rejected(tmp_path):
    path = tmp_path / "long.mp4"
    frames = [np.full((64, 64, 3), 128, dtype=np.uint8)] * (2 * 61)
    write_video(path, frames, fps=2)
    with pytest.raises(MediaError, match="longer than 60 seconds"):
        media.prepare(path, detector=None)


def test_tracking_keeps_ids_and_the_largest_people():
    frames = [
        [face(0, 0, 200), face(500, 0, 120), face(900, 0, 60), face(1200, 0, 40)],
        [face(10, 5, 200), face(510, 0, 120), face(905, 0, 60)],
        [face(20, 10, 200), face(515, 0, 120)],
    ]
    tracks = media.track_people(frames)
    assert [len(t) for t in tracks] == [3, 3, 2]
    assert [t[0][1].box[0] for t in tracks] == [0, 500, 900]


def test_image_without_face_goes_to_e2_only(tmp_path, detector):
    path = tmp_path / "sky.png"
    gradient = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    cv2.imwrite(str(path), cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR))
    prepared = media.prepare(path, detector)
    assert prepared.kind == "image"
    assert prepared.people == []
    assert prepared.detectors == ["e2"]


def test_multi_person_video_keeps_each_person(tmp_path, detector):
    path = tmp_path / "two.mp4"
    face_img = cv2.resize(astronaut(), (384, 384))
    frames = []
    for shift in range(0, 20, 2):
        frame = np.zeros((480, 960, 3), dtype=np.uint8)
        frame[40 : 40 + 384, 40 + shift : 424 + shift] = face_img
        frame[40 : 40 + 384, 520 - shift : 904 - shift] = face_img
        frames.append(frame)
    write_video(path, frames)

    prepared = media.prepare(path, detector)
    assert prepared.detectors == ["e1", "e3", "e5"]
    assert len(prepared.people) == 2
    for person in prepared.people:
        assert len(person.crops) == len(frames)
        assert person.times == sorted(person.times)
    assert len(prepared.frames) == 8


def test_rotated_phone_video_comes_out_upright(tmp_path, detector):
    upright = np.zeros((960, 544, 3), dtype=np.uint8)
    upright[100:644] = cv2.resize(astronaut(), (544, 544))
    stored = cv2.rotate(upright, cv2.ROTATE_90_CLOCKWISE)  # landscape pixels, like a phone
    plain, rotated = tmp_path / "plain.mp4", tmp_path / "rotated.mp4"
    write_video(plain, [stored] * 10)
    # rotation flag only, pixels untouched; players turn the picture 90 degrees back
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-display_rotation", "90", "-i", str(plain)]
    subprocess.run(cmd + ["-c", "copy", str(rotated)], check=True)

    prepared = media.prepare(rotated, detector)
    assert (prepared.height, prepared.width) == (960, 544)
    assert len(prepared.people) == 1
