# Kimi K3.2 Flash

[Verify](../../../models/kimi_k3_2_flash/decode.py) and
[Prefill](../../../models/kimi_k3_2_flash/prefill.py) each run one mixed
CCE kernel on an Ascend 950 shard. Both start with gathered MXFP8
activations and end at the BF16 local projection. The caller owns
Commit, collectives, residuals and MoE.

## Development priorities

- **Performance target** — Minimize device time from input projections
  through output projection on a 950DT. Size the grid to the stream's
  available Cube and Vector cores, up to 32 pairs of one Cube and two
  Vector cores.
- **Compatibility requirements** — Preserve the Verify tensor shapes,
  independent paged state pitches and replay dtypes below. Prefill
  accepts a nonempty sequence of runtime length on TP1 or TP8 and
  returns the convolution history and FP32 state for continuation.
- **Deferred performance work** — Distributed scheduling and end-to-end
  generation are outside this local operator.

## Supported inputs

Verify uses the following gathered batches.

| TP | Heads per shard N | Requests per rank | Gathered batch B | Positions S |
| --- | --- | --- | --- | --- |
| 1 | 64 | 16, 32, 64, 96, 120 | Requests per rank | 8 |
| 8 | 8 | 16 through 120 in steps of 8 | 8 × requests per rank | 4 or 8 |

Let M = B × S for Verify and M = T for Prefill, where T is the
number of live tokens in one contiguous sequence. Both use W = N × 128,
a hidden width of 4352 and a latent width of 960. Each head has 64 key
channels and 128 value channels.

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
3. Apply exponential decay and sigmoid beta to the recurrent update.
   Verify computes a proposal from a read-only checkpoint with a
   triangular solve. Prefill consumes every live token in order and
   returns the updated state. Both independent Torch references
   update the FP32 state token by token.
4. Apply RMSNorm and sigmoid output gating, round to BF16 and quantize
   to MXFP8 for the local projection. Internal MXFP8 uses the OCP
   exponent floor(log2(amax)) − 8 per 32 channels and saturates to
   ±448. The validation defaults are scale 0.125, lower bound −5 and
   RMSNorm epsilon 1e-5.

### Verify data flow

Cube sends Q, K and the gate directly to its two Vector workers.
TP8 also sends V through this path. TP1 stages V in the workspace.
Each worker reads only the live request's state. Workers write the
MXFP8 values and scales for the local output projection together.
When a complete prefix is ready across all heads, Cube can start
that projection while Vector finishes the remaining requests.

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

## Calling Prefill

Build the direct launcher with
`bash models/kimi_k3_2_flash/build.sh prefill`. Import `prefill` and
`scratch_bytes` from `models.kimi_k3_2_flash.prefill`. Use
`Kernel` from `models.kimi_k3_2_flash.utils` with
`build_output/kimi_k3_2_flash/prefill.so`. The stream and lifetime
requirements are the same as for Verify.

Call `prefill(kernel, args, out, history, final, scratch)`. Supply the
same weights, MX codes, normalization parameters, filter, `a` and
`bias` as Verify. Replace the paged pools, IDs and accepted counts
with the two incoming states below. Allocate separate contiguous
buffers on the same device.

| Tensor | Dtype | Shape | Contents |
| --- | --- | --- | --- |
| `args["x"]`, `args["xs"]` | E4M3FN, UINT8 | [T,4352], [T,136] | Gathered live rows and MX codes |
| `args["previous"]` | BF16 | [3,2W] | Three preceding raw QKV rows, oldest first |
| `args["initial"]` | FP32 | [N,128,64] | Incoming state with value rows and key columns |
| `out` | BF16 | [T,4352] | Local output before any collective |
| `history` | BF16 | [3,2W] | Last three raw QKV rows after appending this segment |
| `final` | FP32 | [N,128,64] | State after the last live token |
| `scratch` | UINT8 | [scratch_bytes(T, N)] | Private workspace |

Use zero states to begin a sequence. The return value is
`(out, history, final)`. To continue, pass `history` as `previous`
and `final` as `initial` for the next call. Both incoming states
remain unchanged. Segments of one or two tokens retain the required
suffix of the incoming history. Pass views of just the live rows
when the input allocation is larger than T. A zero-valued input row
is a token and advances both states.

One binary handles both head counts, partial panels and multiple
windows. The direct interface accepts positive signed 32-bit lengths
subject to available memory. It exposes one local causal segment per
call. The caller handles prefix exchange across ranks and chooses
the initial state. Prefill does not generate speculative replay data.

To start Verify from this prompt, copy `final` to the request's
checkpoint slot. Copy the three rows of `history` into that slot's
convolution pool at the offset selected by the count. With no previous
proposal, set the count to zero and start at row zero. Use the same
projection weights, normalization parameters and scale. Verify leaves
the checkpoint unchanged and produces the records for Commit.

### Prefill schedule

The kernel overlaps input projections, the preceding window's scan
and an earlier window's output projection. The scan carries its FP32
state in UB when the same Vector worker owns it across windows.
Long prompts start with a half window to bring the scan forward.
Any padding on the last input panel is private to the kernel.
The recurrence advances once per live token.

TP8 uses windows of up to 1,024 tokens. Each Vector worker holds
16 value rows as 8 × 8 FP32 blocks. The output gate reads the
assembled head after the workers finish their slices. TP1 uses up
to 512 tokens per window. Each worker keeps a full head transposed
in UB and forms the next key product while finishing the current
query product. It applies the output gate in UB and writes MXFP8
directly for the output projection. The public state layout is
identical in both cases. The two FP32 reduction orders can give
different last bits.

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
Use `--golden-data` for a saved CPU fixture. With `--runtime-dir`,
reuse a generated program for the same TP layout and, for Verify,
the same proposal length and convolution block layout. The PyPTO
graph reads the live row count at runtime. Verify also allows the
request and block counts to vary. Prefill takes a separate BF16
latent output of shape [round_up(T,128),960].

For Prefill, use `models.kimi_k3_2_flash.prefill` as the module in
these commands. Select `--tp 1` or `--tp 8` and `--tokens T` when
generating data. The reference starts from nonzero states and
checks all live outputs, the new history and the final state.
The separate BF16 latent must be zero beyond the live rows.

Prefill compares every output and final-state element against the
independent reference with atol 5e-5 and rtol 0.01. It also requires
relative L2 error at most 0.5% for output, history and state. The
two tests are independent.

Weak decay can preserve rounding differences across many tokens.
A small FP32 projection error can change a BF16 midpoint decision
and then an MXFP8 code. In a 513-token TP1 stress case with a nonzero
initial state and some zero input rows, the elementwise output check
passed at lower bounds of -5 and -1, but failed at -0.1, -0.01 and
0. The output L2 check and state checks passed throughout. These
observations are specific to that input. The validator keeps the
same thresholds at every lower bound.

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
