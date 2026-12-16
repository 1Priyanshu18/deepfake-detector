import numpy as np
import torch

from deepfake_detector import ai_image


def test_crops_are_the_untouched_centre_and_corners():
    image = np.random.default_rng(0).integers(0, 255, (500, 800, 3), dtype=np.uint8)
    crops = ai_image.cut_crops(image)
    assert crops.shape == (5, 336, 336, 3)
    assert (crops[0] == image[82:418, 232:568]).all()
    assert (crops[4] == image[-336:, -336:]).all()


def test_small_and_thin_images_still_give_full_crops():
    rng = np.random.default_rng(0)
    for shape in [(64, 64, 3), (100, 900, 3), (336, 336, 3), (2000, 170, 3)]:
        image = rng.integers(0, 255, shape, dtype=np.uint8)
        assert ai_image.cut_crops(image).shape == (5, 336, 336, 3)
        for _ in range(5):
            assert ai_image.cut_varied_crop(image, rng).shape == (1, 336, 336, 3)


def test_dda_lora_is_folded_into_its_layer():
    rng = torch.Generator().manual_seed(0)
    weight, up, down = (torch.randn(s, generator=rng) for s in [(6, 4), (6, 8), (8, 4)])
    layer = "base_model.model.blocks.0.mlp.fc1."
    state = {
        layer + "original_layer.weight": weight,
        layer + "lora.lora_A": down,
        layer + "lora.lora_B": up,
        "base_model.model.pos_embed": torch.zeros(1, 1370, 4),
        "base_model.fc.weight": torch.ones(1, 4),
    }
    out = ai_image.convert_dda(state)
    assert set(out) == {"blocks.0.mlp.fc1.weight", "pos_embed", "head.weight"}
    x = torch.randn(4, generator=rng)
    expected = weight @ x + up @ (down @ x) / 8
    assert torch.allclose(out["blocks.0.mlp.fc1.weight"] @ x, expected, atol=1e-5)
    assert out["pos_embed"].shape == (1, 1 + 24 * 24, 4)


def test_probe_averages_an_images_crops():
    probe = {"weights": np.array([1.0, -2.0]), "bias": 0.5}
    numbers = np.array([[[1, 0], [3, 0]], [[0, 1], [0, 1]]], dtype=np.float16)
    assert ai_image.score_probe(probe, numbers).tolist() == [2.5, -1.5]
