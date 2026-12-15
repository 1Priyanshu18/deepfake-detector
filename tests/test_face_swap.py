import numpy as np

from deepfake_detector import face_swap
from deepfake_detector.media import Person


def person(person_id, crops):
    return Person(id=person_id, times=[0.0] * len(crops), crops=crops, face_size=200.0)


def test_video_score_is_the_most_suspicious_person(monkeypatch):
    # each fake crop carries its own score, so no model is needed
    monkeypatch.setattr(face_swap, "score_crops", lambda model, crops: np.array(crops))
    people = [person(0, [0.1, 0.3] * 2), person(1, [0.9, 0.7] * 2), person(2, [0.5] * 4)]
    video_score, per_person = face_swap.score_people(None, people)
    assert np.isclose(video_score, 0.8)
    assert [len(s) for s in per_person] == [4, 4, 4]


def test_small_or_briefly_seen_faces_do_not_count():
    clear, brief = [0.2] * 4, [0.9] * 3
    assert np.isclose(face_swap.combine_people([200, 200], [clear, brief]), 0.2)
    assert np.isclose(face_swap.combine_people([200, 31], [clear, [0.9] * 4]), 0.2)
    assert face_swap.combine_people([200], [brief]) is None
    assert np.isclose(face_swap.combine_people([200], [[0.9]], min_frames=1), 0.9)


def test_no_people_means_no_score():
    assert face_swap.score_people(None, []) == (None, [])
