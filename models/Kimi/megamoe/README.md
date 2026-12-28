# Kimi K3.1 LatentMoE for two, four or eight devices

The input to `mega_moe` is the post-attention normalized local BF16
matrix with shape [S, 7168]. The output is the FFN delta in the same
layout. The caller applies attention residuals and owns the next layer.
Use `ExpertGroup` for one single-host HCCL group of two, four or eight
physical ranks. The existing Kimi TP `Pair` also works for two ranks.
Both use the Simpler peer windows from the TP dependency in PR #2371.

## Execution

`mega_moe` enqueues one mixed `kimi_megamoe` kernel on the caller's NPU
stream. It takes the BF16 input all the way through the router, Top-16,
both expert branches, distributed exchanges and the final addition.
Call `mega_moe_from_routes` with logical IDs and probabilities to skip
the router inside the same kernel.

The router computes 896 FP32 logits per row. Cube splits K in contiguous
groups of 128 channels and Vector adds the partial scores in order. The
split depends on the original input length, including for tail blocks.
It uses eight slices for 17 to 256 rows, four for 257 to 512, two for
513 to 1024 and one elsewhere. Vector sorts groups of 32 and merges
their leading candidates. The correction bias affects selection only.
The normalized weights use the original sigmoid values.

1. Vector workers quantize the input while Cube computes router scores.
   Below 224 rows the initial TP8 gather can also overlap scoring.
   Vector selects Top-16 while Cube projects the input to 3584 latent
   channels. The TP8 shared expert uses E4M3 data and E8M0 scales.
2. The shared gate/up projection runs alongside EP dispatch and stable
   expert ordering. Shared SiTU rounds each branch to BF16, multiplies
   and quantizes the 768-channel shard for the shared down projection.
3. The shared ReduceScatter returns eight BF16 contributions. Vector
   workers add them in fixed slot order in FP32 and round to BF16.
   They can transfer the shared partials while Cube workers perform
   the first grouped GEMM. On short inputs both Vector workers of a
   pair can expand FP4 weights. On larger inputs one worker can expand
   weights while its partner transfers data or processes ready rows.
4. Routed experts have 3072 intermediate channels. The first grouped
   GEMM produces gate and up values. Vector workers apply SiTU and
   requantize. The second grouped GEMM feeds the return exchange.
   Vector workers combine in fixed Top-16 order in FP32. Matrix
   storage uses 16-row alignment. Reads, GEMM sizes, Vector work,
   FIX writes and return messages use live row counts.
5. Keep the combined BF16 row in UB for RMSNorm with the checkpoint
   epsilon (default 1e-5). Quantize, project back to 7168 channels and
   add the shared branch.

A single launch handles 1 to 3200 local rows. It reuses scratch across
device-side blocks of 400 rows. With sufficient peer window space,
the last full block absorbs a tail of up to 64 rows. A 401-row request
then uses one block and a 3200-row prompt uses eight. Smaller windows
that can fit 400 rows keep the tail separate when necessary. Keep the
weights, process group and captured graph alive through replay.

`prefill=True` selects fused routed SiTU arithmetic. Decode rounds
both branches to BF16 before multiplication. The shared expert always
uses separate rounding.

### Scheduling within a launch

Decode and prefill share one mixed kernel. Each block selects its
schedule from the local input length, rank count and available cores.
The SiTU rounding mode follows the caller's `prefill` argument, including
on short final blocks.

Short blocks share the Cube grid between the two projections in turn.
Both Vector workers can expand weights for the first projection even
when the second projection overlaps EP return. A single Cube pair
also uses this schedule.

With two or more Cube pairs, the expert pipeline starts at 64 local
rows on two ranks, 128 on four ranks and 144 on eight ranks. A full
32-Cube grid assigns 21 Cubes to Gate/Up and 11 to Down. Smaller grids
scale the split and keep both groups active.

* AIV0 streams MXFP4 weights, expands them to E4M3 and feeds L1 in
  both groups. Gate/Up Cubes send paired 128-column BF16 tiles directly
  from L0C to AIV1's UB. AIV1 applies SiTU and stores the quantized
  activation and its scales in a ring.
* A Down Cube can start a row tile as soon as its 24 activation panels
  are ready. Its AIV1 reads and reduces the shared TP results. After
  all peers release the TP window, these workers return each completed
  row tile to its original Top-16 slots as later tiles are computed.
  Each output slot is released only after all senders have read it.
* Each row tile holds up to 288 rows. The rings hold eight tiles on
  two or eight ranks and sixteen on four ranks. The host queries the
  compiled library for the largest scratch layout across all blocks,
  including the tail. The standalone routed call uses the same pipeline.
* On blocks of at least 224 local rows, the shared down projection starts
  on the first 128 rows per rank while Vector activates the remainder.
  Gate/Up Cubes can compute the next block's router scores while Down
  and the current EP return are still in progress.

On eight ranks, workers that finish Gate/Up can gather the next full
block's first TP slice into the retired dispatch region. Cube can start
the next latent down projection during EP return and finish the previous
latent up projection during the next gather. The FP32 reduction order
and the size of the symmetric window stay fixed.

## Input and weight contracts

* `pack_projection(matrix, scales, device)` takes contiguous output-major
  E4M3 [N, K] data and byte-encoded E8M0 [N, K/32] scales. Use it once
  for each of `latent_down` [3584, 7168], `latent_up` [7168, 3584],
  `shared.gate_up` [1536, 7168] and `shared.down` [7168, 768].
  It returns 128-output panels with adjacent K fragments and paired scales.
* `Weights` also holds BF16 router weights [896, 7168], an FP32 correction
  bias [896], the BF16 post-combine RMSNorm weight [3584] and the four
  packed expert tensors.
* `pack_experts` accepts 28 contiguous experts in output-major order,
  with [28, N, K/2] packed FP4 bytes and [28, N, K/32] E8M0 bytes.
  Adjacent K elements share one byte, low nibble first. Gate precedes
  up. Set (N, K) to (6144, 3584) and (3584, 3072), respectively.
* Each rank provides the same S and invokes the same operations in order.
  For Verify with one to 32 requests per rank, S is 8 times the request
  count. A 102400-token TP16/CP2 prompt has S = 3200. Provide logical
  `int32` IDs in [0, 896) and FP32 weights of shape [S, 16].
* The deployment has 896 experts on 32 ranks. With W physical ranks,
  keep 28 distinct experts on each, or 56, 112 and 224 experts in total.
  For ID e, the logical owner is g = e // 28 and the local slot is e % 28.
  Keep g when g < W. Otherwise assign the input from rank r to
  (r + 1 + (g - W) % (W - 1)) % W. Aliases keep separate return slots.
  Each source row has at most one packet per peer with 3584 E4M3 bytes
  and 112 scale bytes. The original 16 positions each have an independent
  BF16 return row. The input packet storage has a 3712-byte pitch.
  At eight ranks the large-input path omits unused destinations.
  The stable sort first compacts the local descriptors in Vector registers.
  Dispatch packets and return slots occupy separate window regions. Allow
  64 MiB per rank for all supported sizes, including when using a TP pair.
* At eight ranks each TP8 slot has a distinct physical owner. At two
  and four ranks the seven remote contributions are distributed
  cyclically over the other physical ranks. The reverse exchange uses
  the inverse permutation. HCCL initializes the group and the peer
  windows. All timed TP and EP exchanges use Vector workers and direct
  peer reads/writes through the windows. The fused kernel launches no
  separate HCCL collective. The gather slab is reused first for shared
  return and then for routed return after every prior reader finishes.
  These layouts preserve local matrix dimensions and exercise
  communication. They cannot establish latency on a full EP32 topology.
* The launch grid uses up to 32 Cube and 64 Vector workers and respects
  the smallest device allocation in the group. Use `group.check()` after
  graph replay to check for peer and expert-ID errors.

## Integrate

Create the group after setting the device, selecting the main NPU stream and
initializing the HCCL process group. All ranks use the same fresh rendezvous
path. Open before graph capture and keep the group and weights alive until the
last replay finishes. Close it before destroying the process group.

```python
from models.Kimi.megamoe.group import ExpertGroup
from models.Kimi.megamoe.layer import Experts, mega_moe

group = ExpertGroup(rendezvous_path, group=hccl_group)
try:
    op = Experts(group)
    delta = mega_moe(op, local_input, weights, prefill=is_prefill)
    group.check()
finally:
    group.close()
```

`ExpertGroup` defaults to `overlap=False`. The fused entry needs no
auxiliary streams or events. For comparison, `multistream_moe` accepts
the prior `pack_linear` layout and can overlap host-launched TP collectives
with separate kernels using `overlap=True`. Its `Experts.routed` kernel
contains only EP and the routed experts. First-layer Dense uses
`feed_forward` and a 4224-channel shard with the earlier linear layout.

## Run

Build with the Kimi TP source present. Separate worktrees can share a
build directory by setting `PYPTO_PROG_BUILD_DIR`, adding both roots
to `PYTHONPATH`, and setting `KIMI_TP_DIR` to the TP source directory.
Use the Simpler A5 onboard host runtime and a CANN-compatible torch_npu.
The standalone router used for validation needs a Torch build that
supports `torch.mm(..., out_dtype=torch.float32)`.
Set `KIMI_HOST_RUNTIME` to the A5 onboard `libhost_runtime.so` when it is
installed outside the Simpler source tree.
The build generates `megamoe.so`, `megamoe_ep4.so` and `megamoe_ep8.so`.
Prepare the inputs, packed weights and Torch references on the CPU before
requesting devices. Use a separate fixture directory for each group size
and a fresh output directory for each run.

```bash
bash "${KIMI_TP_DIR:-models/Kimi/tp}/build.sh"
bash models/Kimi/megamoe/build.sh
export TASK_QUEUE_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
RANKS=2  # 2, 4 or 8
python -m models.Kimi.megamoe.validate --prepare "$FIXTURE_DIR" --world-size "$RANKS"
```

The default checks cover five routing cases and the complete FFN on
8 Verify rows and 401 Prefill rows. Add `--check-limits` to `--prepare`
to include 256 Verify rows and 3200 Prefill rows per rank. Both CPU steps
work without the TP module or torch_npu.

Inside a matching allocation, run the following command once. Each worker
maps its fixture and saves its device results for later comparison.

```bash
python -m models.Kimi.megamoe.validate --device "$TASK_DEVICE" --prepared "$FIXTURE_DIR" \
    --save-outputs "$OUTPUT_DIR"
```

After releasing the devices, check every rank on the host. Only this step
reports the numerical verdict for a saved run.

```bash
python -m models.Kimi.megamoe.validate --prepared "$FIXTURE_DIR" --world-size "$RANKS" \
    --check-outputs "$OUTPUT_DIR"
```

Both public entry points must agree bit for bit. Each complete FFN result
and each 400-row validation slice must have relative L2 error below
1%, including the last row of the 401-row case. The CPU reference
accumulates the router dot products in FP64 and rounds to FP32 before
sigmoid and bias correction. The Top-16 expert set must match exactly.
Dense projection inputs and weights use group-32 MXFP8 quantization.

The CPU reference uses distinct expert prototypes and repeats output
channels while retaining all K columns. It checks expert row counts,
stable order, weighted outputs and complete FFN deltas.

Omit `--save-outputs` for inline validation. For the optional benchmark,
pass `--rounds 100` to both preparation and inline validation and add
`--output build_output/Kimi/ffn.json` to the latter. Timing excludes
upload and graph capture. It uses MXFP8 shared and latent weights and the median
of the per-replay maxima across ranks. Its contents and folded routing
are synthetic. Production topology, expert diversity and load balance
require a separate full-scale evaluation.
