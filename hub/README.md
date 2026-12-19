---
license: cc-by-nc-4.0
tags:
  - deepfake-detection
  - ai-generated-content-detection
base_model: timm/vit_pe_core_large_patch14_336.fb
---

# deepfake-detector weights

The small parts I trained for [deepfake-detector](https://github.com/1Priyanshu18/deepfake-detector), plus the calibration files the app uses to turn scores into verdicts. Both models sit on top of Meta's PE-Core-L (`vit_pe_core_large_patch14_336.fb` in timm), which is not copied here.

| File | What it is |
| --- | --- |
| `ai_image_probe.safetensors` | E2, AI-made images: a linear layer (`weights` 1024, `bias`) on PE-Core-L's image features, averaged over the centre and four corner crops at 336 px |
| `ai_video_lora.safetensors` | E5, AI-made videos: LoRA rank 16 on every attention layer of PE-Core-L, plus a one-output head; scored on a centre crop of 8 evenly spaced frames |
| `face_swap_calibration.json` | E1 (TwinD, used as released) cut-offs for videos and photos |
| `ai_image_calibration.json` | E2 cut-offs |
| `ai_video_calibration.json` | E5 cut-offs |

Each calibration file holds a Platt scaling (`slope`, `intercept`) and two cut-offs on the resulting probability: above `fake_above` the verdict is "manipulated", above `unsure_above` it is "unsure". The cut-offs were set on validation data so that about 1.7 % of real videos and 2.5 % of real photos are flagged.

## Training data

- E2: images from [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (CC BY-NC 4.0), saved again as JPEG and randomly shrunk and blurred so file quality is no clue.
- E5: clips from five open video generators in [AIGVDBench](https://huggingface.co/datasets/AIGVDBench/AIGVDBench) (CC BY 4.0) against its real clips, with WhatsApp-style copies at random sizes and qualities.

The non-commercial licence follows from OpenFake.

## Test results (AUROC)

| Model | Test set | Original | WhatsApp-style copy |
| --- | --- | --- | --- |
| E2 | OpenFake test | 98.6 % | 98.7 % |
| E2 | OpenFake Reddit | 97.8 % | 97.0 % |
| E2 | WildRF | 98.8 % | 98.9 % |
| E5 | AIGVDBench, generators seen in training | 99.7 % | 100.0 % |
| E5 | AIGVDBench, 11 unseen generators | 98.6 % | 99.1 % |
| E5 | DF26 (2026 talking-head generators) | 73.8 % | 62.1 % |

E2 replaced another detector (DDA) after the test sets had been scored, so its test numbers are less clean than E5's. E5 misses many clips from the newest generators, especially after compression, and wrongly flags some polished studio footage. Neither model is proof that a file is real.
