# TripoSG shape generator (optional, not in the default path)

Image → mesh with the published TripoSG weights ([VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG), MIT),
run by our own implementation in pure PyTorch. It is meant for characters and faces, where TRELLIS.2's shape is weak
(close-up portraits come out as cubes or flat cards). Textures come from the fork's texturers (`trellis2_mesh`).

**Status: optional stage-2 model `triposg` of the staged mode** (`docs/MODEL_REGISTRY.md`), measured within the ship
limits on a 6 GB laptop (native Windows), an RTX 3060 12 GB (Linux) and a Radeon 780M (ROCm); see "Memory". It is
listed when its weights are there: `python download_models.py --with-triposg` (the pinned snapshot, 7.5 GB), or a
folder with the same layout named by `TRIPOSG_WEIGHTS` (e.g. the reduced fp16 set of
`tests/triposg/laptop/make_laptop_weights.py`, 3.7 GB, same results). Shape only: texture it with `trellis2_mesh`.

```bash
python -m stages.cli shape triposg JOB --seed 42 [--opt guidance=7.0]
python -m stages.cli texture trellis2_mesh JOB --opt resolution=1024
```

## How this implementation was written (clean room)

The official TripoSG repository contains a transformer file that states it is based on HunyuanDiT and carries the
Tencent Hunyuan Community License. That file was **never read**, and no official TripoSG code is in this repository
or in anything shipped from it.

- **Architecture from the weights.** The structure of the flow transformer and of the VAE decoder was derived from
  the parameter names and shapes in the published safetensors files and from the model configs.
- **Black-box probes.** Ambiguities (time embedding, head layout of the attention projections, normalisation epsilons,
  activation functions, which block feeds which skip connection, sampler update) were settled by running the
  official modules on fixed inputs on a rented test machine and recording their inputs and outputs with forward hooks,
  without reading their source, then matching our modules to those recordings.
- **Only MIT parts read.** From the official repository only the MIT-licensed files without HunyuanDiT code were read:
  the pipeline, the VAE wrapper, the frequency embedding and the grid extraction helpers.
- The official code is used **only as a reference** in the equivalence tests on that test machine.

## What it does

1. RGBA cut-out (BiRefNet, stage 1) → crop to the foreground, composite on white, square with a 10% margin.
2. DINOv2-large (transformers `Dinov2Model`, Apache-2.0) with TripoSG's weights on a 224 px centre crop.
3. 50 Euler steps of rectified flow, t = 1000 → 20, classifier-free guidance 7.0 against a zero image embedding.
4. Signed distances on a 256³ grid, refined to 512³ in the band near the surface, marching cubes with scikit-image
   (BSD, CPU). No FlashVDM, no CUDA-only kernels (no `diso`), no hard-coded `.cuda()`.

## Equivalence with the official implementation

Measured on an RTX 3060 12 GB against the official TripoSG pipeline with `use_flash_decoder=False` (its path without
FlashVDM), same pre-cropped image, seed 42, 50 steps, guidance 7.0:

| Case | dtype | Final latents, max abs diff | Mesh |
|---|---|---|---|
| braids bust | fp32 | 0.0 | identical (1,976,022 faces, vertices diff 0.0) |
| braids bust | fp16 | 0.0 | identical (1,984,492 faces) |
| blonde portrait | fp16 | 0.0 | identical (2,182,034 faces) |
| face close-up | fp16 | 0.0 | identical (3,917,900 faces) |

Bit-identical results needed: transformers' `BitImageProcessor` with the config shipped with the weights (a
hand-written bicubic resize differs by one grey level); RMS query/key normalisation computed in float32, cast back,
then scaled; sigmas computed in float64 and cast to float32; the Euler step done as fp32 latents + (fp32 scalar ×
fp16 velocity). The comparison scripts import the official code, so they are kept outside this repository (they
ran only on the rented test machine).

## Memory

Each network is read from its fp32 file tensor by tensor (plain reads, no mmap), cast to fp16 and placed on the GPU
for its stage only, then dropped: DINOv2 (0.6 GB), then the flow transformer (2.9 GB), then the VAE decoder (0.5 GB).
Nothing stays on the GPU or in RAM between calls. Measured on an RTX 3060 12 GB with the PyTorch allocator capped at
5.0 GiB and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (as the fork sets it): device peak 3.26 GiB
(nvidia-smi, CUDA context included), PyTorch allocated peak 3.08 GiB, process RSS peak 3.3–4.5 GiB, 97–119 s per image;
same meshes as without the cap. On 12 character images: device peak 3.26 GiB, RSS peak ≤ 4.93 GiB, 78–125 s each;
shapes match the official default (FlashVDM) output (mean surface distance 0.013–0.015 in the [−1, 1] frame, 0.024–0.039
on two face close-ups; the difference is the extraction method, not the network).

**ROCm (Radeon 780M, PyTorch 2.15 + ROCm 10.2, same code)**, 5.0 GiB cap, expandable segments: device peak 3.42–3.97 GiB
(above the idle baseline), PyTorch allocated 3.09 GiB, RSS peak 2.6–3.7 GiB, 541–746 s per image. Results are valid but
not bit-identical to CUDA: ROCm's random generator gives different initial noise for the same seed, the DINOv2
embedding differs by up to 0.1, and from the same noise and embedding the fp16 latents drift apart over 50 steps (max
abs 2.8–3.1) — a different sample of the same quality.

**6 GB laptop (RTX 3060 Laptop 6 GB, native Windows, fp32 weights)**, 5.0 GiB cap, Windows allocator
settings of the fork (`garbage_collection_threshold:0.8,max_split_size_mb:256`, no expandable segments), no OOM:

| Image | Total | Sampling | Decoding | Device peak | PyTorch reserved | PyTorch allocated | Faces (Linux) |
|---|---|---|---|---|---|---|---|
| face close-up | 137.7 s | 44.4 s | 87.7 s | 4.37 GiB | 4.34 GiB | 3.08 GiB | 3,917,950 (3,917,900) |
| braids bust | 124.4 s | 46.5 s | 76.8 s | 4.37 GiB | 4.34 GiB | 3.08 GiB | 1,966,782 (1,984,492) |

Cross-platform: Windows and Linux CUDA builds are not bit-identical either; the braids bust differs by 0.9% in face
count, the expected fp16 drift (the network and the code are the same). Process RSS peak on the laptop: 2.33 GiB
(face close-up, rerun with the fixed RSS probe: 144 s, same device peaks, same 3,917,950 faces as the first run, so the
result is deterministic on Windows too).
