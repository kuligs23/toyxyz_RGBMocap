# Linux with an AMD GPU (ROCm)

This branch ports the experimental Linux installation to AMD GPUs. The base
pipelines (ExMR, FlowHMR, GVHMR) run on `torch` ROCm wheels; every pinned
package version stays identical to upstream — only the wheel *flavor* changes
from `+cu128` to `+rocm6.3`.

Verified on: Arch Linux, AMD Radeon RX 7900 XTX (gfx1100), system ROCm 10.1,
X11 session. The torch 2.7.1/2.8.0 `+rocm6.3` wheels work against the newer
system ROCm without changing any system package.

Verified end to end on that machine: clean install of all six runtimes, GPU
detection and matmul self-test in Help ▸ Check System, GUI launch under X11,
CLI `check`, and real inference — YOLO + OSNet person tracking over a full
clip, and the Sapiens2 1B keypoint stage (`exmr_preprocess`) running on the
AMD device. The two ROCm-specific bugs found during that verification are
recorded below and fixed on this branch.

## Install

```sh
./install.sh
```

The installer detects the GPU flavor itself:

- `RGB_MOCAP_GPU=amd` (or `rocm`) forces ROCm wheels,
- `RGB_MOCAP_GPU=nvidia` (or `cuda`) forces CUDA wheels,
- otherwise ROCm is auto-detected from `/opt/rocm`, `rocm-smi` or `hipcc` on
  Linux; everything else defaults to CUDA.

The same rule selects the runtime lock: AMD machines install
`installer/runtime-lock-linux-amd.json` (rocm6.3 torch, no `nvidia-*` packages,
`pytorch-triton-rocm` instead of `triton`). The native motion-correction module
is CPU-only C++ and builds from source on Linux as usual (CMake 3.24 or newer
plus a C++17 compiler; FFmpeg must be available for video preparation).

## Launch

```sh
./RGBMoCap.sh          # GUI (X11; QT_QPA_PLATFORM=xcb is set automatically)
runtime/bin/python3.10 -I -X utf8 -u -B cli_boot.py --help   # CLI
```

Help ▸ Check System reports the GPU through the usual `torch.cuda` path (ROCm
maps it to HIP). On ROCm builds it also shows the HIP runtime version, and the
GPU matmul self-test runs on the AMD device.

## Updating

Updates come from `main`, not from the old `linux_support` branch:

```sh
git fetch origin && git merge origin/main   # then ./install.sh
```

`tools/amd_lock.py` re-derives the AMD lock when the Linux lock or
`mocap/runtime_registry.py` changes (it also audits the pinned PyTorch-index
wheels and records any broken RECORD entries, which `verify_runtime.py` honors).

## ROCm-specific bugs found and fixed on this branch

Both were hit while verifying real inference on the RX 7900 XTX and are fixed
here. They do not affect NVIDIA or Windows.

- **Broken wheel RECORD metadata.** PyTorch repackages some `+rocm6.3` wheels
  after their `RECORD` file is written: HIP libraries are re-linked (hash/size
  drift) and soname symlinks such as `libamdhip64.so.6` are dropped from the
  archive while remaining listed. The wheels work, but strict verification
  failed on `triton/_C/libproton.so`. `tools/amd_lock.py` now audits each
  pinned PyTorch-index wheel against its own RECORD and records the affected
  paths as `record_exceptions`; `installer/verify_runtime.py` skips exactly
  those for that dist (the archive itself is still sha256-verified). The torch
  and torchvision wheels audited clean.

- **Sapiens2 UDP decoder segfault on RDNA 3.** Sapiens2's heatmap decoder runs
  a batched double-precision matmul, which segfaults inside the hipBLAS Tensile
  placeholder library on gfx1100 (`rocblas_dgemm_strided_batched` → SEGV). The
  product is a 2×2 by 2×1 and is exact as dot products, so
  `third_party/ExMR/exmr/preprocessing/keypoints/sapiens2.py` computes it that
  way. Verified bit-identical to the original after the FP32 cast; CUDA is
  unchanged.

- **FFmpeg frame extraction.** FFmpeg 8+ removed the legacy `-vsync` option
  (current distros ship FFmpeg 9), so `exmr_preprocess` failed before inference
  on them. It now uses `-fps_mode passthrough`, matching the other video code.

## GEM-X (optional)

GEM-X has a Linux/ROCm setup on this branch. From the app folder, after
`./install.sh`:

```sh
runtime/bin/python3.10 -I -X utf8 -B tools/setup_gemx.py
```

This builds an isolated Python 3.12 venv over the ExMR CPython base and
installs the pinned wheels from `installer/gemx-runtime-lock-linux-amd.json`,
including torch 2.9.0+rocm6.3 (the same rocm6.3 flavor as the other runtimes)
and SOMA-X 0.3.3. Warp kernels target NVIDIA GPUs only, so this runtime runs
SOMA-X skinning in dense PyTorch mode (`skin_mode: "dense"` in that lock); the
pinned GEM-X engine files are otherwise unchanged. The nine model files are
still obtained separately through Model Manager (about 7.1 GiB).

## Known limitations

- PEAR live capture and camera alignment are Windows-only on this branch.
- MAMMA and PromptHMR remain optional CUDA setups (see their guides).
- GEM-X runs SOMA-X in dense PyTorch skinning mode; geometry evaluation is
  slower than the Warp path on NVIDIA hardware.
- Some ops may be slower on RDNA 3 than on the validated RTX 5090; the batch
  sizing in `mocap/compute_policy.py` is VRAM-based and works unchanged.
