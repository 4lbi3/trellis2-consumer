# License inventory — TRELLIS.2 on ROCm and CUDA

Compiled on 2026-11-28 from the metadata of the 62 packages in `.venv`, the LICENSE files of the
sources built from source, the 69 license files shipped in the ROCm pip packages and the Hugging Face
model cards. **This is not legal advice**: it is a list for whoever has to review it.

## Points to be aware of

| Component | License | Where it is used | Note |
|---|---|---|---|
| DINOv3 (`facebook/dinov3-vitl16-pretrain-lvd1689m`) | DINOv3 License (Meta) | image encoder | Commercial use allowed; redistribution only with a copy of the license and under the same terms; ITAR / sanctions restrictions. Check how it applies to generated outputs. |
| BiRefNet (`ZhengPeng7/BiRefNet@e2bf8e4`) | MIT | background removal | MIT weights, trained on academic datasets (e.g. DIS5K) that have their own terms. |
| TRELLIS.2-4B / TRELLIS-image-large | MIT | 3D models | Trained on data with mixed licenses (a general risk of generative models). |
| CuMesh HIP build fixes (`patches/cumesh-01`: clean_up.cu, dtypes.cuh) | — | build | Small mechanical changes, first published in a ROCm install script that declares no license. |
| TripoSG (`VAST-AI/TripoSG`, weights only) — optional shape model `stages/triposg/` of the staged mode (extra download), not in the default path | weights MIT; our code MIT | optional stage-2 shape generator | **Clean-room reimplementation.** The official TripoSG repository's transformer file (`triposg_transformer.py`) states that it is based on HunyuanDiT under the Tencent Hunyuan Community License; it was **never read** and no official TripoSG code is in this repository. The network structure was derived from the weight names and shapes, and checked with black-box input/output probes of the official modules (forward hooks; source unread), only on a rented test machine as an equivalence reference. Only the MIT-licensed parts of the official repository were read (pipeline, VAE wrapper, frequency embedding, grid extraction helpers). The image encoder runs with transformers' `Dinov2Model` (Apache-2.0) on TripoSG's DINOv2 weights (MIT). No FlashVDM, no RMBG (BiRefNet is used). See `stages/triposg/README.md`. |
| `utils3d` | MIT | geometry utilities | Its metadata still requires `plyfile` (GPL); it imports it only inside PLY functions we do not use. `setup.sh` installs it with `--no-deps`. |

| Pixal3D (`TencentARC/Pixal3D@b0cb2e1b`, optional weights) | MIT (code and weights) | `models/pixal3d/`, `download_models.py --pixal3d` | The model card still carries an `extra_gated_eu_disallowed` flag although the repository is not gated and its LICENSE/NOTICE are MIT for code, parameters and weights since 2026-05-20 (commit b648b3c); the user considers the MIT terms authoritative. Uses the same DINOv3 as TRELLIS.2. |
| NAF (`valeoai/NAF@37f2dfc`, weights `naf_release.pth`) | Apache-2.0 | `models/pixal3d/naf.py` (vendored, modified), Pixal3D's feature upsampler | Keep `models/pixal3d/LICENSE-NAF` and the notice; natten (NAF's attention kernel) is NOT used. |
| MoGe-2 (`microsoft/MoGe@74fbce0`, weights `Ruicheng/moge-2-vitl@39c4d5e9`) and `utils3d-moge@62f09d5` | MIT | Pixal3D's camera estimation; `setup.sh` and `setup.ps1` install both with `--no-deps` | MoGe bundles DINOv2 model code (Apache-2.0). Its declared dependencies (gradio, a FlexGEMM fork, numpy pin) are not installed: only the v2 inference path is used. |

## Excluded or removed (non-commercial or copyleft)

| Component | License | Status |
|---|---|---|
| RMBG-2.0 | CC BY-NC 4.0 | only with `--rembg rmbg2`; BiRefNet is the default |
| cubvh (inside CuMesh) | NVIDIA Source Code License (instant-ngp), research use only | removed from the build; `cumesh.cuBVH` uses the MIT cubvh (below) or libigl |
| nvdiffrast | NVIDIA Source Code License-NC | not installed; replaced by `shims/nvdiffrast` (pure PyTorch) |
| nvdiffrec | NVIDIA, non-commercial | not installed (only used for previews) |
| plyfile | GPL-3.0-or-later | not installed; imports made lazy in `o_voxel/io/ply.py` and `trellis2/utils/mesh_utils.py` |
| easydict | LGPL-3.0-only | not installed; replaced by `trellis2/utils/attrdict.py` and `o_voxel/_attrdict.py` (verified identical behavior) |

## Permissive (keep the copyright notices)

- **Built from source**: TRELLIS.2 + o-voxel (MIT; `o_voxel`'s metadata does not declare it, the repository
  LICENSE applies), CuMesh (MIT), xatlas (MIT), FlexGEMM (MIT), utils3d (MIT), Eigen (MPL-2.0), libigl (MPL-2.0),
  cubvh at `de1badf` (MIT; after PR #34 no instant-ngp code remains: it contains `gpu_memory.h` from tiny-cuda-nn,
  BSD-3-Clause, and `pcg32.h`, Apache-2.0; `patch/eigen` holds pybind11 headers, BSD-3-Clause, not used by the build;
  installed with `--no-deps`, so its `kiui` dependency is not installed),
  meshoptimizer v1.3 at `9e1f07b` (MIT; plain C++ compiled by setup into a shared library loaded with ctypes,
  `shims/meshopt_simplify.py`; the final simplification at low face budgets; not modified).
- **PyTorch stack**: torch (BSD-3 plus Apache-2.0/MIT/Zlib/BSL for components), torchvision (BSD), triton (MIT).
- **ROCm 10.2 pip** (licenses in `_rocm_sdk_*/share/doc`): HIP, hipBLAS, hipBLASLt, rocBLAS, rocPRIM, rocThrust,
  MIOpen, rocFFT, rocRAND, rocSPARSE, rocSOLVER, hipCUB, ROCr, comgr, rocprofiler, amd-smi… all MIT, BSD,
  Apache-2.0 or University of Illinois/NCSA. Only copyleft: `mpfr` (GPL/LGPL) in `_rocm_sdk_devel/lib/rocm_sysdeps`,
  part of the compiler toolchain, not loaded at runtime. The `amd-torch-device-*` and `rocm-sdk-*` packages
  declare no license in their metadata: they contain kernels and libraries covered by the files above.
- **CUDA backend** (`BACKEND=cuda`, PyTorch 2.6.0+cu124): the `nvidia-*-cu12` wheels pulled by torch
  (cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, cuSPARSELt, NCCL, CUDA runtime, NVRTC, nvJitLink, CUPTI,
  NVTX) are "NVIDIA Proprietary Software": NVIDIA's license for these redistributable runtime libraries allows
  commercial use, under its own terms (e.g. no reverse engineering). The CUDA toolkit (`nvcc`) is only used
  to build CuMesh, FlexGEMM and o-voxel. triton 3.2 (MIT), sympy 1.13.1 (BSD). flash-attn 2.7.3
  (BSD-3-Clause; bundles CUTLASS, BSD-3-Clause), the attention of the original TRELLIS.2, installed from its
  official wheel; optional. No non-commercial NVIDIA research code is used on this backend either (no
  nvdiffrast, no cubvh).
- **Native Windows** (`setup.ps1`): `triton-windows` 3.2 (MIT, community build of Triton for FlexGEMM's kernels);
  the CUDA Toolkit and Visual Studio Build Tools are only used to compile the extensions.
- **Python**: transformers, timm, kornia, kornia_rs, huggingface_hub, hf-xet, safetensors, tokenizers, requests,
  opencv-python-headless, regex, ninja (Apache-2.0); scikit-image (BSD-3-Clause, with files under
  BSD-2-Clause and MIT; marching cubes of the optional TripoSG module, CPU) and the two packages it needs, tifffile and
  lazy-loader (BSD-3-Clause); numpy, scipy, sympy, mpmath, networkx, fsspec, idna, Jinja2,
  MarkupSafe, imageio, imageio-ffmpeg, prompt_toolkit, zstandard (BSD); trimesh, einops, PyYAML, setuptools, wheel,
  urllib3, filelock, charset-normalizer, moderngl, glcontext, inquirerpy, pfzy, wcwidth, rocm-bootstrap (MIT);
  certifi, tqdm (MPL-2.0 / MIT); pillow (MIT-CMU); typing_extensions (PSF-2.0); packaging (Apache-2.0 or BSD-2).
  `imageio-ffmpeg` can download an FFmpeg binary (LGPL/GPL) only when used for video: not used here.
- **Web UI** (`app.py`): gradio, gradio-client (Apache-2.0; the browser bundle includes its 3D viewer);
  fastapi, uvicorn, starlette, httpx, httpcore, h11, anyio, pydantic, typer, rich, markdown-it-py, mdurl,
  pydub, pytz, tomlkit, safehttpx, groovy, hf-gradio, annotated-types, annotated-doc, typing-inspection,
  brotli (MIT / BSD); python-multipart, opentelemetry-api, tzdata (Apache-2.0); click, pandas, pygments,
  python-dateutil, semantic-version (BSD); shellingham (ISC); orjson (Apache-2.0 or MIT, parts MPL-2.0).
  Gradio analytics are disabled by `app.py` (`GRADIO_ANALYTICS_ENABLED=False`).
- **Staged mode** (`stages/`, `staged_ui.py`): no new runtime dependency in `.venv`. The TRELLIS.2 texture stage
  on external meshes also loads the TRELLIS.2 shape encoder (`ckpts/shape_enc_next_dc_f16c32_fp16`, microsoft/TRELLIS.2-4B,
  MIT). The photo reprojection uses PyTorch, OpenCV (Apache-2.0), trimesh and the PyTorch rasterizer shim (no
  nvdiffrast).
- **Face landmarks** (optional, `tools/setup_landmarks.sh`, own environment `.venv-landmarks`, off by default):
  `mediapipe` 0.10.21 (Apache-2.0; the repository LICENSE adds a separate notice for one text-processing
  subdirectory, not used here) and its dependencies; the model bundle `face_landmarker.task` (float16, version 1,
  SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`) contains BlazeFace short range,
  Face Mesh V2 and Blendshape V2, whose model cards each state "LICENSED UNDER Apache License, Version 2.0". The
  cards list surveillance and identity recognition as out of scope; here the points only align the photo with the
  texture.
- **Firmware** (optional, Radeon 780M fix): AMD linux-firmware files, redistributable under AMD's firmware
  license; not stored in this repository (`firmware-gc11.0.1/fetch-firmware.sh` downloads them).

To regenerate the package list: `uv pip list -p .venv/bin/python` plus each package's `License` metadata
(e.g. with `pip-licenses`).
