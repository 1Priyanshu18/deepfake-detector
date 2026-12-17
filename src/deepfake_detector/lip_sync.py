import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from deepfake_detector.media import Face, count_frames, find_faces, read_frames, track_people

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FRAMES = 50  # 2 seconds at 25 fps
MIN_FPS = 20  # with fewer, lips and head jump further between frames than in training
MIN_FRAMES = 40  # the points must be found in at least this many of them
FACE = 128  # px; every face is brought to this size, so the size of the video is no clue
REGION = 256
MOUTH = 96
POINTS = 478
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


@dataclass
class Talking:
    person: int
    times: list[float]
    mouths: np.ndarray  # (frames, 96, 96, 3), BGR
    points: np.ndarray  # (frames, 478, 2), in face widths from the middle of the region


def fetch_landmarker(folder="data"):
    path = Path(folder) / "face_landmarker.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LANDMARKER_URL, path)
    return path


def middle_indices(total, fps, count=FRAMES):
    """Frames next to each other from the middle, skipping some above about 37 fps.

    Frames are never repeated to reach a fixed rate, because the repeats would be a clue.
    """
    step = max(1, round(fps / 25))
    count = min(count, math.ceil(total / step))
    start = (total - (count - 1) * step - 1) // 2
    return [start + i * step for i in range(count)]


def find_close_faces(detector, frame):
    """SCRFD misses faces that fill the frame, so an empty frame is tried again with a border."""
    faces = find_faces(detector, frame)
    if faces:
        return faces
    border = max(frame.shape[:2]) // 2
    padded = cv2.copyMakeBorder(frame, *[border] * 4, cv2.BORDER_CONSTANT)
    return [
        Face(face.box - border, face.keypoints - border) for face in find_faces(detector, padded)
    ]


def face_region(boxes):
    """Square around a face that stays put for the whole stretch, so head movement is kept."""
    boxes = np.array(boxes)
    center = (boxes[:, :2].min(0) + boxes[:, 2:].max(0)) / 2
    size = float(np.median((boxes[:, 2:] - boxes[:, :2]).max(1)))
    return center, size * REGION / FACE


def cut_region(frame, center, side):
    scale = REGION / side
    if scale < 1:  # blur first, or shrinking a large face leaves jagged edges
        frame = cv2.GaussianBlur(frame, (0, 0), 0.5 / scale)
    shift = REGION / 2 - center * scale
    matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]])
    return cv2.warpAffine(frame, matrix, (REGION, REGION), flags=cv2.INTER_LINEAR)


def cut_mouth(region, points):
    """Square half a face wide around the lips; `points` are pixels of the region."""
    lips = points[LIPS]
    center = (lips.min(0) + lips.max(0)) / 2
    scale = MOUTH / (FACE / 2)
    shift = MOUTH / 2 - center * scale
    matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]])
    return cv2.warpAffine(region, matrix, (MOUTH, MOUTH), flags=cv2.INTER_LINEAR)


def follow_mouth(frames, times, center, side, model_path, person=0):
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
    )
    kept, mouths, all_points = [], [], []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for time, frame in zip(times, frames, strict=True):
            region = cut_region(frame, center, side)
            image = mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
            found = landmarker.detect_for_video(image, round(time * 1000)).face_landmarks
            if not found:
                continue
            points = np.array([(p.x, p.y) for p in found[0]], dtype=np.float32) * REGION
            kept.append(time)
            mouths.append(cut_mouth(region, points))
            all_points.append((points - REGION / 2) / FACE)
    if len(kept) < MIN_FRAMES:
        return None
    return Talking(person, kept, np.stack(mouths), np.stack(all_points))


def prepare_talking(path, detector, model_path, right_half=False):
    """Two seconds of mouth crops and face points for each person, from the middle of the video."""
    total, fps = count_frames(path)
    if fps < MIN_FPS:
        return []
    wanted = middle_indices(total, fps)
    decoded = read_frames(path, wanted)
    frames = [decoded[i] for i in wanted if i in decoded]
    times = [i / fps for i in wanted if i in decoded]
    if right_half:  # IP_LAP saves a sketch of the face next to its result
        frames = [np.ascontiguousarray(f[:, f.shape[1] // 2 :]) for f in frames]
    if len(frames) < MIN_FRAMES:
        return []

    looks = [frames[i] for i in range(0, len(frames), 10)]
    tracks = track_people([find_close_faces(detector, frame) for frame in looks])
    people = []
    for person, track in enumerate(tracks):
        center, side = face_region([face.box for _, face in track])
        talking = follow_mouth(frames, times, center, side, model_path, person)
        if talking:
            people.append(talking)
    return people
