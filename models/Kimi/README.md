# Kimi K3.1 KDA

This directory contains single-device Kimi Delta Attention (KDA) kernels
for Ascend 950. The measured region begins with the input projections of
a tensor-parallel shard and ends at its local output projection. The
caller supplies gathered activations and owns the surrounding collectives,
attention residual and MoE. The kernels use CCE C++ and a PyTorch launcher.

## Development priorities

- **Performance target** — Minimize local projection-to-projection device
  time on a full 950DT with 32 Cube cores and 64 Vector cores. Smaller
  devices reuse workers across multiple tiles. Grid size follows the
  physical device core count up to 32 Cube and 64 Vector cores.
- **Compatibility requirements** — TP16, hidden width 7168, six local
  heads of 128 channels each and a four-tap causal convolution. Static
  projection matrices use BF16 in NZ order. State is FP32 with value
  rows and key columns.
- **Deferred performance work** — Cross-rank scheduling and operations
  beyond the local KDA boundary are outside this kernel suite.

## Running a kernel

Use the repository root as the working directory and load the CANN
environment for `bisheng` and `dav-3510`. The README files in each stage
subdirectory document the input shapes and validation options. Build the
matching implementation with `bash models/Kimi/build.sh <stage>`.
Generated libraries and saved fixtures belong in `build_output/Kimi`.

The Python entry points call the current NPU stream directly. Launch them
with `TASK_QUEUE_ENABLE=0` set before importing Torch. Keep all inputs,
outputs and scratch buffers live on that stream until the work completes.
With a CPU-only build of Torch the validation entry uses CANN runtime
copies on the requested device. Use contiguous ND tensors, including
the explicitly packed weight buffers.
For a functional run with the CANN PV simulator, put the matching CANN
simulator library directory first in `LD_LIBRARY_PATH` and use `--sim`.
PV execution checks precision only.
