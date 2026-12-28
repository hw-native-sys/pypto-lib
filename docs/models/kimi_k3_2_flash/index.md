# Kimi K3.2 Flash

[Decode](../../../models/kimi_k3_2_flash/decode.py) is a single-shard
reference implementation of MegaKDA Verify on Ascend 950. One mixed CCE
kernel starts with gathered MXFP8 activations and ends at the BF16 local
projection. The caller owns Commit, collectives, residuals and MoE.

## Development priorities

- **Performance target** — Minimize device time from input projections
  through output projection on a 950DT. Size the grid to the stream's
  available Cube and Vector cores, up to 32 pairs of one Cube and two
  Vector cores.
- **Compatibility requirements** — Preserve the K3.2 Flash Verify tensor
  shapes, independent paged state pitches and replay dtypes below.
- **Deferred performance work** — Distributed scheduling and end-to-end
  generation are outside this local operator.

## Supported inputs

| TP | Heads per shard N | Requests per rank | Gathered batch B | Positions S |
| --- | --- | --- | --- | --- |
| 1 | 64 | 16, 32, 64, 96, 120 | Requests per rank | 8 |
| 8 | 8 | 16 through 120 in steps of 8 | 8 × requests per rank | 4 or 8 |

Let M = B × S and W = N × 128. The hidden width is 4352 and the latent
width is 960. Each head has 64 key channels and 128 value channels.

The public MegaKDA v2 interface specifies the storage contract, with
Meta inference only in the available source. This implementation makes
the following numerical choices for the intermediate computations.

1. Project the external MXFP8 activation to an FP32 latent and FP32 V.
   Apply latent RMSNorm with the supplied epsilon. Round to BF16 for
   the two decay matrices and beta. Quantize the normalized latent to
   MXFP8 for the FP32 Q/K and BF16 output-gate projections.
2. Apply a four-tap depthwise convolution. The current tap uses FP32,
   earlier taps use BF16. Round SiLU to BF16 and normalize Q/K with
   a squared-norm offset of 1e-6. Scale Q by the supplied scale.
3. Apply exponential decay and sigmoid beta, then compute all positions
   from the read-only checkpoint. The kernel uses a triangular solve.
   The independent Torch reference updates the FP32 state token by token.
4. Apply RMSNorm and sigmoid output gating, round to BF16 and quantize
   to MXFP8 for the local projection. Internal MXFP8 uses the OCP
   exponent floor(log2(amax)) − 8 per 32 channels and saturates to
   ±448. The validation defaults are scale 0.125, lower bound −5 and
   RMSNorm epsilon 1e-5.

## Calling Verify

Build with CANN 9.3 and a compiler supporting dav-3510. Run from the
repository root. For Torch NPU integration set `TASK_QUEUE_ENABLE=0`
before importing Torch. Create `Kernel(path_to_library)` once, then call
`verify(kernel, args, out, scratch)` on the current stream. Keep the
library and tensors live until that stream completes. Allocate a contiguous
BF16 output [M,4352] and private UINT8 scratch of `scratch_bytes(M, N)`
elements. All buffers must be disjoint and on one device.

`args` is a dictionary. For each matrix use `pack_nz` once on its
output-major [Nout,K] tensor. This produces a contiguous physical
[K/C0,round_up(Nout,16),C0] tensor with C0 = 32 bytes in elements.
The following table lists logical shapes before packing.

| Keys | Dtype | Shape and meaning |
| --- | --- | --- |
| x | E4M3FN | [M,4352] ND activations |
| wc, wqk, wv | E4M3FN | [960,4352], [W,960] in Q then K order, [W,4352] |
| wg, wo | E4M3FN | [W,960] output gate, [4352,W] output projection |
| xs, wcs, wqks, wvs, wgs, wos | UINT8 | ND E8M0 codes with K divided by 32. View E8M0 storage as UINT8 |
| wa, wb, wbet | BF16 | [64,960], [N × 64,64], [N,960] |
| gain, norm | BF16, FP32 | [960], [128]. Convert BF16 output gain once to FP32 |
| filter | FP32 | [4,2W]. Transpose and materialize the channel-major [2W,4] weights once |
| a, bias | FP32 | [N] log decay, [N,64] offset |
| ids, counts | INT32 | [B] block indices and [B] accepted counts |
| pool | BF16 | [blocks,L,2W] convolution state, L ≥ S + 2 |
| state | FP32 | [blocks,N,128,64] checkpoint |
| u, k, d | FP32, FP16, FP32 | [blocks,N,S,128] updates and [blocks,N,S,64] keys and decay |

Every block is internally contiguous. The five pools can have different
strides between blocks. Live indices are unique and in [1,blocks).
Zero can repeat and denotes padding. A padded row has zero output.
Counts in [0,S] select three history rows starting at max(count − 1, 0).
Verify retains the last two rows and appends S projections. It leaves
the rest of the block and all unused blocks intact. The return value
is `(out, pool, u, k, d)`, with the original state objects.

## Validation

The default entry uses the [Golden harness](../../run-and-validate/golden-harness.md).
One PyPTO task dispatches the CCE function on the available clusters.
Device CI builds the program and supplies the Torch reference before
requesting an A5. Both launchers use the same per-element and storage
checks. The PyPTO entry exposes the BF16 latent as a separate output.

Generate the PyPTO program on the host with
`python -m models.kimi_k3_2_flash.decode --compile-only`.
Inside an A5 allocation, run
`python -m models.kimi_k3_2_flash.decode -p a5 -d "$TASK_DEVICE"`.
Use `--runtime-dir` for a generated program with the same shape and
`--golden-data` for a saved CPU fixture.

### Standalone CCE launcher

To exercise independent strides between state blocks, build the
standalone library and prepare a padded fixture on the host.

```bash
bash models/kimi_k3_2_flash/build.sh
python -m models.kimi_k3_2_flash.decode --save-data build_output/verify.pt --tp 8 --steps 4 --requests-per-rank 16 --padded
```

Run only the following step inside an A5 allocation. Use the device
assigned by the scheduler.

```bash
python -m models.kimi_k3_2_flash.decode --device "$TASK_DEVICE" --library build_output/kimi_k3_2_flash/mega.so --golden-data build_output/verify.pt --save-result build_output/result.pt
```

After releasing the device, compare on the host.

```bash
python -m models.kimi_k3_2_flash.decode --golden-data build_output/verify.pt --check-result build_output/result.pt
```

The standalone validation entry uses Torch CPU tensors and a private ACL stream.
Omit `--padded` for all-live requests. The padded fixture exercises
repeated null slots, extra history and gaps between blocks. The checker
requires exact preservation of the checkpoint, untouched slots, gaps,
unused rows and zero output for padding.

Validation keeps an independent Torch reference for the output, replay
records and the relative L2 error of every updated tensor (limit 0.5%).
A small FP32 reduction difference can cross both a BF16 rounding midpoint
and an E4M3 quantization boundary. The elementwise check of Q/K history
therefore also checks the normalized BF16 latent saved in scratch. Each
value must be reachable by rounding the CPU FP32 value within ±5e-6.
For rows that change MX codes, the host projects Q/K again from that
verified latent using the unpacked weights. The history check uses
atol 0.005 and rtol 0.01. This adjustment never uses the returned history
as an input and does not change the end-to-end Torch outputs.
