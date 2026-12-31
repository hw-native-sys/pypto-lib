---
name: npu-arch
description: Look up Ascend NPU hardware constraints for PyPTO kernels. Use for A2/A3 vs A5 architecture differences, per-core UB/L1/L0 capacity, Cube/Vector data paths, MTE, or SIMT limits.
---

# Ascend NPU architecture lookup

Identify the target from the question or the kernel's platform selection.
Search only the relevant local reference and read the matching section.

| Question | Reference and search terms |
| --- | --- |
| Which chip, core count, memory budget, or SKU? | [Hardware parameters](references/npu-hardware-params.md) — product map in §0, A2/A3 `DAV_2201` in §2.3, A5 `DAV_3510` in §2.5, then SKU examples. |
| Can Cube and Vector exchange data on chip? Which engine, synchronization mechanism, or format applies? | [Architecture guide](references/npu-arch-guide.md) — search for `MTE`, `FixPipe`, `BufferID`, `Regbase`, or `MXFP`. Check the generation heading. |
| How do SIMT threads, registers, or cache reservations affect the tile? | [SIMT guide](references/simt-arch-guide.md) — search for `Warp`, `LAUNCH_BOUND`, or `DCache` when the target kernel uses SIMT. |

Keep per-AIV usable UB separate from group physical capacity. Check the
actual device and SDK for SKU-dependent limits. Flag estimates and unverified
claims when citing a section. Check the selected PyPTO version and generated
code before assuming an Ascend C feature is available in PyPTO.

The three Chinese source documents are bundled from
[CANNBot npu-arch](https://gitcode.com/cann/cannbot-skills/tree/master/ops/npu-arch)
at [snapshot 158cdfed](https://github.com/Atlas-Ascend-Fork/cannbot-skills/tree/158cdfed2165fa651c049fd4f5d297f718578431/ops/npu-arch/references)
under the [CANN Open Software License Agreement v2.0](references/LICENSE).
