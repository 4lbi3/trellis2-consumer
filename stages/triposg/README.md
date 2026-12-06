# TripoSG shape generator (optional, not in the default path)

Image → mesh with the published TripoSG weights ([VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG), MIT),
run by our own implementation in pure PyTorch. It is meant for characters and faces, where TRELLIS.2's shape is weak
(close-up portraits come out as cubes or flat cards). Textures come from the fork's texturers (`trellis2_mesh`).

**Status: optional stage-2 model `triposg` of the staged mode** (`docs/MODEL_REGISTRY.md`), measured within the ship
limits on a 6 GB laptop (native Windows), an RTX 3060 12 GB (Linux) and a Radeon 780M (ROCm); see "Memory". It is
listed when its packages (scikit-image, tifffile, lazy-loader, in `requirements-lock.txt`) and its weights are there:
`python download_models.py --with-triposg` (the pinned snapshot, 7.95 GB on top of TRELLIS.2's base models, which the
command downloads first if they are missing; DINOv3 is gated and needs an account that accepted its license), or a
folder with the same layout named by `TRIPOSG_WEIGHTS` (e.g. the reduced fp16 set of
`tests/triposg/laptop/make_laptop_weights.py`, 3.7 GB: every tensor in it equals the fp32 one cast to fp16, compared
tensor by tensor; meshes from the two sets were not compared). For such a folder the listing also reads the header of
each `.safetensors` file and compares the sizes it declares with the file's, so a truncated copy is reported as missing;
the loader does the same per tensor and refuses a damaged file, naming it and the tensor. Shape only: texture it with `trellis2_mesh`.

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
on two face close-ups; whether the difference comes from the extraction method or from the network was not tested
separately on these cases).

**ROCm (Radeon 780M, PyTorch 2.15 + ROCm 10.2, same code)**, 5.0 GiB cap, expandable segments: device peak 3.42–3.97 GiB
(above the idle baseline), PyTorch allocated 3.09 GiB, RSS peak 2.6–3.7 GiB, 541–746 s per image. Results are valid but
not bit-identical to CUDA: ROCm's random generator gives different initial noise for the same seed, the DINOv2
embedding differs by up to 0.1, and from the same noise and embedding the final latents differ by up to 2.8–3.1 (max
abs). The cause of that last difference was not isolated.

**Staged app, commit dfe3906** (`birefnet` → `triposg` → `trellis2_mesh` in one process, one face close-up, seed 42,
5.0 GiB allocator cap, the fork's environment settings, fp32 weight files, one run per device). These are the figures
behind `Requirements.vram_gib`: the peak **reserved** by PyTorch's allocator, worst device; the device peak is
informative only.

| Device | TripoSG reserved | TripoSG device | TripoSG time | Texture reserved | Texture time | Process RSS peak |
|---|---|---|---|---|---|---|
| Radeon 780M (ROCm, Linux) | 4.76 GiB | 5.13 GiB | 772 s | 4.56 GiB | 667 s | 4.02 GiB |
| RTX 3060 Laptop 6 GB (Windows) | 3.71 GiB | 4.74 GiB | 135 s | 4.88 GiB | 304 s | 6.02 GiB |
| RTX 3060 12 GB (Linux) | 3.11 GiB | 3.26 GiB | 111 s | 4.65 GiB | 155 s | 4.75 GiB |

- The decoding returns the allocator's cached blocks between its levels (`_release()` in `pipeline.py`). Against the
  commit before it (356849d), same device and same input: reserved peak 4.96 → 4.76 GiB on the 780M (allocated 3.19 GiB
  both times), 3.11 GiB unchanged on the RTX 3060 12 GB; mesh and textured GLB byte-identical on both. Why reserved stays
  above allocated is not identified. There is no before/after comparison on the laptop.
- The 780M figures of this table were measured on a tree with uncommitted edits. The edits recorded around the run
  were to declared requirements, comments and this README; no snapshot was taken at launch.
- The texture stage alone, on the laptop with a 4.5 GiB cap: reserved 4.36 GiB, the same GLB bytes as at 5.0.
- The laptop's 6.02 GiB process RSS was already reached when the background stage ended; it did not rise during TripoSG,
  so for that stage it is only an upper bound.
- Two images one after the other in one process (RTX 3060 12 GB, Linux): process RSS peak 5.31 GiB.
- All TripoSG measurements on this page were made in environments where scikit-image had been installed separately, not
  by setup.sh or setup.ps1: it was missing from `requirements-lock.txt` until after them.

**RSS of TripoSG alone, in its own process** (cumulative peaks, fp32 weight files):

| Device | Peak | Case | Code |
|---|---|---|---|
| RTX 3060 12 GB (Linux) | 4.93 GiB | 12 images in one process, mesh export included (3.32 GiB after the first) | 7a7da9b, older loader |
| Radeon 780M | 3.65 GiB | 2 images | before 05a7ba0, older loader |
| RTX 3060 Laptop 6 GB (Windows) | 2.33 GiB | face close-up (fp32 from the session record, not in the result file) | 4616cdb |
| RTX 3060 12 GB (Linux) | 2.52 GiB | face close-up | 356849d |

05a7ba0 changed how the weights are cast while loading. `Requirements.ram_gib` is 5.0: a conservative value from the
older loader, not a measurement of the current one.

**6 GB laptop (RTX 3060 Laptop 6 GB, native Windows, fp32 weights, TripoSG alone, 05a7ba0)**, 5.0 GiB cap, Windows allocator
settings of the fork (`garbage_collection_threshold:0.8,max_split_size_mb:256`, no expandable segments), no OOM:

| Image | Total | Sampling | Decoding | Device peak | PyTorch reserved | PyTorch allocated | Faces (Linux) |
|---|---|---|---|---|---|---|---|
| face close-up | 137.7 s | 44.4 s | 87.7 s | 4.37 GiB | 4.34 GiB | 3.08 GiB | 3,917,950 (3,917,900) |
| braids bust | 124.4 s | 46.5 s | 76.8 s | 4.37 GiB | 4.34 GiB | 3.08 GiB | 1,966,782 (1,984,492) |

The same code does not give the same mesh on every machine: the braids bust differs by 0.9% in face count between
Windows and Linux, and a second Linux machine with an RTX 3060 and the same PyTorch 2.6.0+cu124 gives 3,980,256 faces for
the face close-up instead of 3,917,900. The cause is not identified. On one machine, the registry's mesh and the pipeline
called directly are byte-identical (after the registry's normalisation). A rerun of the face close-up on the laptop with
a corrected RSS probe (TripoSG code of 4616cdb; the measuring script is not in this repository) took 144 s, with the same
device peaks and the same face count (bytes not compared).

**Commits cited on this page.** The runs were made on local commits from before the branch history was cleaned up for
publication; `stages/triposg/*.py` is identical in those commits and in the ones cited here. For the staged-app figures
and the RTX 3060 12 GB figure at 356849d the rest of the code was the same too, apart from measuring scripts that are not
in this repository. The figures at 7a7da9b, 05a7ba0 and 4616cdb (TripoSG alone) were measured on an older main, before
the staged mode was merged: the other files differed, but those runs import only `stages/triposg/`.

The reduced fp16 weight set (`tests/triposg/laptop/make_laptop_weights.py`) has not been run on the laptop: every laptop
figure here is with the fp32 set.
