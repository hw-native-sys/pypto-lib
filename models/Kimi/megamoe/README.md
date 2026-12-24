# Kimi K3.1 two-rank LatentMoE

The input to `mega_moe` is the post-attention normalized local BF16
matrix with shape [S, 7168]. The output is the FFN delta in the same
layout. The caller applies attention residuals and owns the next layer.
All work runs on the ordered stream of the Kimi TP pair. This component
depends on the TP peer windows and collectives in PR #2371.

## Execution

1. The BF16 router produces 896 FP32 logits. Select 16 experts using
   sigmoid scores plus the FP32 correction bias. Normalize the selected
   scores without that bias.
2. The shared expert uses a TP8 AllGather, a 768-channel local SiTU MLP
   and a BF16 ReduceScatter. First-layer Dense can use the same
   `feed_forward` with a 4224-channel shard.
3. Project the local input to 3584 latent channels. Process at most 400
   local rows per call, preserving the EP32 global chunk limit of 12800.
4. `Experts.routed` issues one mixed CCE launch per chunk. Quantize in
   groups of 32, dispatch, perform a stable counting sort, run the
   gate/up grouped GEMM, apply SiTU and requantize, run the down grouped
   GEMM, return the rows and accumulate in fixed top-k order in FP32.
   Each Cube has two Vector workers expanding successive panels from
   E2M1 into E4M3. The routed intermediate dimension is 3072.
5. Apply RMSNorm with the checkpoint epsilon, project back to 7168 and
   add the shared delta. The default epsilon is 1e-5.

The default Decode SiTU rounds both branches to BF16 before multiplying.
Set `prefill=True` to use the fused Prefill arithmetic on the routed
path. The shared branch uses separate rounding in both phases.

## Input and weight contracts

* `pack_linear` takes BF16 [N, K], or E4M3 [N, K] plus byte-encoded
  E8M0 [N, K/32]. It packs the transpose in NZ order. Shared and latent
  projections also accept unpacked contiguous BF16 weights.
* `pack_experts` accepts 28 contiguous experts in output-major order,
  with [28, N, K/2] packed FP4 bytes and [28, N, K/32] E8M0 bytes.
  Adjacent K elements share one byte, low nibble first. Gate precedes
  up. Set (N, K) to (6144, 3584) and (3584, 3072), respectively.
* Both ranks supply the same S and invoke the same operations in order.
  Use S = 8R for Verify with one to 32 requests per rank. For a single
  102400-token TP16/CP2 prompt S is 3200. Provide valid logical IDs
  in [0, 896), with `int32` IDs and FP32 weights of shape [S, 16].
* For physical rank r, the owner of expert e is local when
  `e // 28 == r`. All other routes use slot `e % 28` on the peer.
  Colliding slots keep separate input and return positions. The
  implementation holds 56 distinct physical experts. This is a
  transport and compute model of EP32, with two physical endpoints.
* Per chunk, each rank sends 4 bytes per top-k position for descriptors.
  Each remote position adds 3584 E4M3 bytes and 112 scale bytes to
  dispatch and 7168 BF16 bytes to combine. There is no compression of
  repeated destinations. The required window holds all BF16 returns
  or the largest TP transfer, whichever is larger. Call `pair.check()`
  after execution to check the peer protocol and route ID errors.

## Run

Build with the Kimi TP source present. Separate worktrees can share a
build directory by setting `PYPTO_PROG_BUILD_DIR`, adding both roots
to `PYTHONPATH`, and setting `KIMI_TP_DIR` to the TP source directory.
Use the Simpler A5 onboard host runtime and a CANN-compatible torch_npu.

```bash
bash models/Kimi/tp/build.sh
bash models/Kimi/megamoe/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.megamoe.validate --device "$TASK_DEVICE"
python -m models.Kimi.megamoe.validate --device "$TASK_DEVICE" \
    --rounds 100 --output build_output/Kimi/ffn.json
```

The CPU reference uses distinct expert prototypes and repeats output
channels while retaining all K columns. It checks expert row counts,
stable order, weighted outputs and complete FFN deltas, including a
401-row chip-local input with a one-row tail. The optional benchmark
uses the same fixture, BF16 shared and latent weights, and the median
of the two-rank maxima on each replay. Its contents and folded routing
are synthetic. Production topology, expert diversity and load balance
require a separate full-scale evaluation.
