from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MAX_BYTES = 100 * 1024 * 1024
MAX_SECONDS = 60
MAX_PEOPLE = 3
MIN_TRACK_IOU = 0.2


class MediaError(ValueError):
    """The upload is rejected; the message says why in plain words."""


@dataclass
class Face:
    box: np.ndarray  # x1, y1, x2, y2
    keypoints: np.ndarray  # (5, 2): eyes, nose, mouth corners

    @property
    def size(self):
        return float(min(self.box[2] - self.box[0], self.box[3] - self.box[1]))


@dataclass
class Person:
    id: int
    times: list[float]
    crops: list[np.ndarray]
    face_size: float  # median shorter side of the face box, in pixels


@dataclass
class Prepared:
    path: Path
    kind: str  # "image" or "video"
    width: int
    height: int
    frames: list[np.ndarray]  # BGR; the image itself, or the evenly spaced frames for E5
    times: list[float]
    people: list[Person] = field(default_factory=list)
    detectors: list[str] = field(default_factory=list)


def sniff_kind(head):
    if head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        return "image"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image"
    # HEIC and AVIF photos also start with an ftyp box, but OpenCV cannot read them
    if head[4:8] == b"ftyp" and head[8:12] not in (b"heic", b"heix", b"mif1", b"avif"):
        return "video"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"
    return None


def check_file(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise MediaError("the file is larger than 100 MB")
    with open(path, "rb") as f:
        kind = sniff_kind(f.read(16))
    if kind is None:
        raise MediaError("the file is not a supported image or video")
    return kind


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError("the video cannot be read")
    return cap


def count_frames(path):
    """Frame count and fps, found by walking the stream: container headers are often wrong."""
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        cap.release()
        raise MediaError("the video cannot be read")
    total = 0
    while cap.grab():
        total += 1
        if total > fps * MAX_SECONDS:
            cap.release()
            raise MediaError("the video is longer than 60 seconds")
    cap.release()
    if total == 0:
        raise MediaError("the video has no readable frames")
    return total, fps


def even_indices(total, count):
    return np.unique(np.linspace(0, total - 1, count, dtype=int)).tolist()


def read_frames(path, indices):
    """Decode only the wanted frames, in one pass and without re-encoding anything."""
    wanted = set(indices)
    frames = {}
    cap = open_video(path)
    for i in range(max(wanted) + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames[i] = frame
    cap.release()
    return frames


def find_faces(detector, frame):
    boxes, keypoints = detector.detect(frame)
    return [Face(b[:4], k) for b, k in zip(boxes, keypoints, strict=True)]


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_people(faces_per_frame, max_people=MAX_PEOPLE):
    """Link faces across frames by box overlap; keep the people with the most face area overall."""
    tracks = []  # each track: list of (frame position, Face)
    for t, faces in enumerate(faces_per_frame):
        pairs = sorted(
            (
                (box_iou(track[-1][1].box, face.box), i, j)
                for i, track in enumerate(tracks)
                for j, face in enumerate(faces)
            ),
            reverse=True,
        )
        used_tracks, used_faces = set(), set()
        for iou, i, j in pairs:
            if iou < MIN_TRACK_IOU:
                break
            if i in used_tracks or j in used_faces:
                continue
            tracks[i].append((t, faces[j]))
            used_tracks.add(i)
            used_faces.add(j)
        tracks += [[(t, face)] for j, face in enumerate(faces) if j not in used_faces]

    def face_area(track):
        return sum(f.size**2 for _, f in track)

    return sorted(tracks, key=face_area, reverse=True)[:max_people]


def align_face(frame, keypoints, scale=1.3):
    """TwinD's crop (detector.py, MIT): align the 5 keypoints to a template, face box enlarged
    1.3x, crop kept at about the face's size in the frame. E1 must see faces cut this way."""
    dst = np.array(
        [[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], dtype=np.float32
    )
    iu = np.triu_indices(len(dst), k=1)
    src_dists = np.linalg.norm(keypoints[:, None] - keypoints[None], axis=-1)[iu]
    dst_dists = np.linalg.norm(dst[:, None] - dst[None], axis=-1)[iu]
    size = int(np.round(np.mean(src_dists / dst_dists) * scale))
    margin = size * (scale - 1) / 2.0
    dst = (dst * size + margin) * size / (size + 2 * margin)
    matrix = cv2.estimateAffinePartial2D(keypoints.astype(np.float32), dst, method=cv2.LMEDS)[0]
    return cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_LINEAR)


def collect_people(frames, times, detector):
    tracks = track_people([find_faces(detector, frame) for frame in frames])
    people = []
    for person_id, track in enumerate(tracks):
        people.append(
            Person(
                id=person_id,
                times=[times[t] for t, _ in track],
                crops=[align_face(frames[t], face.keypoints) for t, face in track],
                face_size=float(np.median([face.size for _, face in track])),
            )
        )
    return people


def prepare(path, detector, face_frames=32, video_frames=8):
    """Everything the detectors need from one upload, and which detectors should run."""
    path = Path(path)
    kind = check_file(path)

    if kind == "image":
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies the EXIF rotation
        if image is None:
            raise MediaError("the image cannot be read")
        people = collect_people([image], [0.0], detector)
        height, width = image.shape[:2]
        detectors = (["e1"] if people else []) + ["e2"]
        return Prepared(path, kind, width, height, [image], [0.0], people, detectors)

    total, fps = count_frames(path)
    face_ids = even_indices(total, face_frames)
    video_ids = even_indices(total, video_frames)
    decoded = read_frames(path, face_ids + video_ids)
    face_ids = [i for i in face_ids if i in decoded]
    video_ids = [i for i in video_ids if i in decoded]

    people = collect_people([decoded[i] for i in face_ids], [i / fps for i in face_ids], detector)
    height, width = decoded[video_ids[0]].shape[:2]
    detectors = (["e1", "e3"] if people else []) + ["e5"]
    frames = [decoded[i] for i in video_ids]
    times = [i / fps for i in video_ids]
    return Prepared(path, kind, width, height, frames, times, people, detectors)
