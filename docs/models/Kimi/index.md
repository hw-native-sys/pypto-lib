# Kimi K3.1 KDA

This directory contains single-device Kimi Delta Attention (KDA) kernels
for Ascend 950. The measured region begins with the input projections of
a tensor-parallel shard and ends at its local output projection. The
caller supplies gathered activations and owns the surrounding collectives,
attention residual and MoE. [MegaKDA Verify](decode.md) uses a single mixed CCE C++ kernel.
The PyPTO task and the direct Torch stream launcher share the same
projection, convolution and recurrent code.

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

> One shard receives the gathered inputs. The measurements exclude
> communication, Commit and the proposal model.

## Verify entry points

Run from the repository root with CANN configured for `bisheng` and
`dav-3510`. The [decode entry](../../../models/Kimi/decode.py) uses the
[Golden harness](../../run-and-validate/golden-harness.md) by default.
It launches one synchronized mixed task on the available clusters.
Device CI prepares the program, binaries, inputs and Torch reference
on the host and requests one A5 for dispatch.

Generate the PyPTO program on the host with
`python -m models.Kimi.decode --compile-only`. Inside a device
allocation, run `python -m models.Kimi.decode -p a5 -d "$TASK_DEVICE"`.
Use `--runtime-dir` to reuse one generated program across the supported
batch range. The batch and convolution pool lengths are dynamic.
The caller still supplies one extra block in the convolution pool.
Use `--golden-data` to replay a saved CPU fixture.

The [standalone entry](decode.md#precision-check) takes `--library`.
It accepts contiguous ND buffers, including physical NZ weights.
For direct Torch NPU launches, set `TASK_QUEUE_ENABLE=0` before
importing Torch and keep all buffers alive on the current stream until
completion. With CPU-only Torch the launcher uses CANN runtime copies.
For a functional run with the CANN PV simulator, put its matching
library directory first in `LD_LIBRARY_PATH` and pass `--sim`.
PV execution checks precision only.
