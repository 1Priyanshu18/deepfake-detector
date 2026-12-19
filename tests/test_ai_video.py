import torch

from deepfake_detector.ai_video import AIVideoNet


def test_folding_lora_keeps_the_outputs():
    torch.manual_seed(0)
    model = AIVideoNet(rank=4, pretrained=False).eval()
    for name, weights in model.named_parameters():
        if ".up." in name:
            torch.nn.init.normal_(weights, std=0.02)  # LoRA starts at zero; make it do something
    images = torch.randn(2, 3, 336, 336)
    with torch.no_grad():
        before = model(images)
        after = model.fold_lora()(images)
    assert not any(".down." in name for name, _ in model.named_parameters())
    assert torch.allclose(before, after, atol=1e-4)
