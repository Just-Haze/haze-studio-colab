# Models in Haze Studio (GPU edition)

Every model below is used unchanged and mirrored, byte for byte, on Haze's model host. Each file's SHA-256 is pinned in `haze_studio/models.json`. Only licences that allow commercial use are accepted (MIT, BSD-3-Clause, Apache-2.0).

| Id | Model | Source | Licence |
|---|---|---|---|
| `esrgan-x4plus` | Real-ESRGAN x4plus, Copyright (c) 2021 Xintao Wang | github.com/xinntao/Real-ESRGAN v0.1.0 | BSD-3-Clause |
| `esrgan-general-x4v3` | Real-ESRGAN general x4v3 | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-general-wdn-x4v3` | Real-ESRGAN general x4v3 (with denoise) | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-anime` | Real-ESRGAN anime video v3 | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-x2plus` | Real-ESRGAN x2plus, Copyright (c) 2021 Xintao Wang | github.com/xinntao/Real-ESRGAN v0.2.1 | BSD-3-Clause |
| `fbcnn-color` | FBCNN (colour), Jiaxi Jiang, Kai Zhang, Radu Timofte | github.com/jiaxi-jiang/FBCNN v1.0 | Apache-2.0 |
| `nafnet-reds` | NAFNet-REDS-width64, Copyright (c) 2022 megvii-model (BasicSR parts Copyright 2018-2020 BasicSR Authors, Apache-2.0); trained on REDS (CC BY 4.0) | github.com/megvii-research/NAFNet (weights from the authors' Google Drive link) | MIT |
| `scunet` | SCUNet (real, PSNR), Kai Zhang et al. | github.com/cszn/KAIR v1.0 | Apache-2.0 |
| `gfpgan-1.4` | GFPGAN v1.4, Tencent ARC | github.com/TencentARC/GFPGAN v1.3.0 | Apache-2.0 |
| `face-detect` | RetinaFace ResNet-50 (facexlib) | github.com/xinntao/facexlib v0.1.0 | MIT |
| `face-parse` | ParseNet (facexlib) | github.com/xinntao/facexlib v0.2.2 | MIT |
| `rife-4.26` | RIFE 4.26, Copyright (c) Megvii Inc. (hzwer/Practical-RIFE); network code from HolyWu/vs-rife, Copyright (c) 2021 HolyWu | huggingface.co/Comfy-Org/Frame-Interpolation | MIT |
| `film` | FILM, Google Research (google-research/frame-interpolation); PyTorch port by dajes | github.com/dajes/frame-interpolation-pytorch v1.0.2 | Apache-2.0 |
| `seedvr2-3b` | SeedVR2 3B (fp16), Copyright (c) ByteDance Ltd. (ByteDance-Seed/SeedVR2-3B), fp16 conversion by numz | huggingface.co/numz/SeedVR2_comfyUI | Apache-2.0 |
| `seedvr2-vae` | SeedVR2 VAE (fp16), ByteDance-Seed | huggingface.co/numz/SeedVR2_comfyUI | Apache-2.0 |
| `seedvr2-code` | SeedVR2 command-line runner, numz/ComfyUI-SeedVR2_VideoUpscaler at commit f7362118 | github.com/numz/ComfyUI-SeedVR2_VideoUpscaler | Apache-2.0 |
| `lift-detect` | Haze photo/anime detector: torchvision MobileNetV3-small (IMAGENET1K_V1, BSD-3-Clause) with a head trained by Haze | models.tikhaze.com/studio | BSD-3-Clause |
| `isnet` | ISNet general use (DIS), rembg release | github.com/danielgatis/rembg v0.0.0 | Apache-2.0 |
| `isnetis` | isnetis anime segmentation, SkyTNT | huggingface.co/skytnt/anime-seg | Apache-2.0 |

SeedVR2 is licensed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0); this notice and that licence travel with it. Its size limit and settings on a T4 are set by the timing test.

Never used: CodeFormer, GIMM-VFI, 4x-UltraSharp, Upscale-A-Video, FlashVSR (non-commercial or unclear terms).
