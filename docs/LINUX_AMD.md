# Linux with an AMD GPU (ROCm)

This branch ports the experimental Linux installation to AMD GPUs. The base
pipelines (ExMR, FlowHMR, GVHMR) run on `torch` ROCm wheels; every pinned
package version stays identical to upstream — only the wheel *flavor* changes
from `+cu128` to `+rocm6.3`.

Verified on: Arch Linux, AMD Radeon RX 7900 XTX (gfx1100), system ROCm 10.1,
X11 session. The torch 2.7.1/2.8.0 `+rocm6.3` wheels work against the newer
system ROCm without changing any system package.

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
is CPU-only C++ and builds from source on Linux as usual (CMake ≥ 3.15 plus a
C++17 compiler; FFmpeg must be available for video preparation).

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

## Known limitations

- PEAR live capture and camera alignment are Windows-only on this branch.
- MAMMA, PromptHMR and GEM-X remain optional CUDA setups (see their guides).
- Some ops may be slower on RDNA 3 than on the validated RTX 5090; the batch
  sizing in `mocap/compute_policy.py` is VRAM-based and works unchanged.
