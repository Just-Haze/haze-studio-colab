# Models in Haze Upscaler

The separate Haze Upscaler ONNX library contains Topaz model variants supplied under owner-confirmed distribution permission. They remain proprietary. Since worker 3.4.0 the files are no longer in a public release: they are kept encrypted in Haze's private storage, and a signed-in member's own worker receives short-lived access for the family in use and decrypts it in memory only (see README, Protected model library). The open-source licenses below do not apply to those files. See `haze_studio/nets/session_models.json` for the exact files and checksums.

Every model in the following table is used unchanged and downloaded from the publisher's own release page. Each file's SHA-256 is pinned in `haze_studio/models.json` and checked before the file is used. Only licences that allow commercial use are accepted (MIT, BSD-3-Clause, Apache-2.0).

| Id | Model | Source | Licence |
|---|---|---|---|
| `esrgan-x4plus` | Real-ESRGAN x4plus, Copyright (c) 2021 Xintao Wang | github.com/xinntao/Real-ESRGAN v0.1.0 | BSD-3-Clause |
| `esrgan-general-x4v3` | Real-ESRGAN general x4v3 | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-general-wdn-x4v3` | Real-ESRGAN general x4v3 (with denoise) | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-anime` | Real-ESRGAN anime video v3 (realesr-animevideov3) | github.com/xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `esrgan-anime-x2` | Real-ESRGAN anime video x2 (RealESRGANv2-animevideo-xsx2, native x2 compact) | github.com/xinntao/Real-ESRGAN v0.2.3.0 | BSD-3-Clause |
| `esrgan-anime6b` | Real-ESRGAN x4plus anime 6B (RealESRGAN_x4plus_anime_6B, RRDB with 6 blocks), Copyright (c) 2021 Xintao Wang | github.com/xinntao/Real-ESRGAN v0.2.2.4 | BSD-3-Clause |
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

SeedVR2 is licensed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0); this notice and that licence travel with it. Its size limit and settings on a T4 are set by the timing test.

**TensorRT** (NVIDIA, proprietary licence): installed into the visitor's own Colab session from NVIDIA's pinned wheels (`haze_studio/nets/trt_pins.json`). Haze does not redistribute it. Engines built from the models above are generated on the visitor's GPU, or published as Release assets of the notebook repo, keyed by model, TensorRT version and GPU.

Weights are published by their authors in these places: GitHub Releases for Real-ESRGAN, facexlib, FBCNN, KAIR (SCUNet), GFPGAN and the FILM port; Hugging Face for RIFE 4.26 (Comfy-Org's safetensors copy of hzwer's MIT weights, because the author only offers Google Drive and Baidu links and the other public copy is a pickle file) and SeedVR2 (numz's fp16 copy of ByteDance's Apache-2.0 weights); NAFNet's authors only offer a Google Drive link.

GFPGAN is Apache-2.0 (code and the v1.3.0 release weights, per its LICENSE file and README). Its training data (FFHQ) has its own terms, which apply to the dataset, not to the weights.

**Derived, not downloaded:** the All-round and Faces looks use `general-x2` when a clip needs at most 2x. It is `esrgan-general-x4v3` (and, for Reduce noise, the blend with `esrgan-general-wdn-x4v3`) with its last convolution's 16 output channels per colour averaged in groups of four (`haze_studio/nets/fold.py`). It is a rearrangement of the same BSD-3-Clause weights with no training and no other model; it equals the x4 output averaged over 2x2 blocks. Its TensorRT engine, when one is built, is keyed `esrgan-general-x2d`, never as the x4 net.

Considered and not added: SPAN (Apache-2.0 code, but the authors publish weights only on Google Drive for benchmark use), RealBasicVSR (code is Apache-2.0, but neither the author's repository nor OpenMMLab's mmagic states a licence for the pretrained weights, the author's links are Dropbox, Google Drive and OneDrive, and the checkpoint carries SPyNet flow weights and was trained on REDS, so its terms cannot be confirmed from the official files; left out), and community models from openmodeldb.info (licences vary and many are non-commercial).

Never used: CodeFormer, GIMM-VFI, 4x-UltraSharp, Upscale-A-Video, FlashVSR (non-commercial or unclear terms), and any proprietary model: the worker has no route to import model files and loads only the pinned weights above.
