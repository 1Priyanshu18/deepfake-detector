import numpy as np

from deepfake_detector.ai_image import SIZE, enlarge_small
from deepfake_detector.media import count_frames, even_indices, read_frames

FRAMES = 8


def cut_frame_crops(path):
    """A centre crop at original size from each of 8 evenly spaced frames."""
    total, _ = count_frames(path)
    decoded = read_frames(path, even_indices(total, FRAMES))
    crops = []
    for frame in decoded.values():
        frame = enlarge_small(frame)
        top, left = (frame.shape[0] - SIZE) // 2, (frame.shape[1] - SIZE) // 2
        crops.append(frame[top : top + SIZE, left : left + SIZE])
    return np.stack(crops)
