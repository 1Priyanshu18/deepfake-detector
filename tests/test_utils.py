import random

import numpy as np

from deepfake_detector.utils import load_config, set_seed


def test_load_config_reads_nested_yaml(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("seed: 7\nframes:\n  e1: 8\n  e5: 8\n", encoding="utf-8")
    assert load_config(path) == {"seed": 7, "frames": {"e1": 8, "e5": 8}}


def test_set_seed_repeats_random_draws():
    set_seed(3)
    first = (random.random(), np.random.rand())
    set_seed(3)
    assert (random.random(), np.random.rand()) == first
