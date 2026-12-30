# Kimi K3.1 Pro on A5

Kimi uses attention over residuals at different depths for each token.
**Prepare** scores the completed history once for all sublayers in a block.
**Update** merges the running residual into one sublayer's history and
applies the receiving sublayer's input RMSNorm. **Output AttnRes** aggregates
the eight block inputs and the last exit, then applies the final model RMSNorm.

## Development priorities

- **Performance target** — Single-card A5 latency for decode and verification,
  with a complete hidden vector on each rank.
- **Deferred performance work** — Prefill and integration with the attention
  and FFN kernels require their own measurements.
- **Compatibility requirements** — Contiguous rows of width 7168, an FP32
  running residual, and a BF16 rounding step before output normalization.

## Preparing one block

Write the block input into the next history position before calling
[`block_attn_res_prepare`](../../../models/Kimi/attn_res/prepare.py).
The caller supplies the folded queries in attention, FFN order. A full
block has 24 slots and the final block has 18. A smaller contiguous query
slice can be prepared separately. All tensor arguments use contiguous FP32
storage with local token count `T`, slot count `S` and width `D = 7168`.

| Argument | Shape and type | Meaning |
| --- | --- | --- |
| `history` | `[T,8,D]` | Block inputs including the current block entry |
| `queries` | `[S,D]` | Scoring RMSNorm weights folded into each projection vector |
| `valid_blocks` | INT32 scalar | One-based block count, from 1 through 8 in the model |
| `score_eps` | FP32 scalar | Same stabilizer used to score the running residual in Update |
| `numerator` | `[S,T,D]` | Unnormalized weighted sum of the original history vectors |
| `logit_max`, `exp_sum` | Each `[S,T]` | History maximum and sum of shifted exponentials |

For a fixed token and query `q`, each valid history vector `vᵢ` contributes
one score. Entries beyond the valid prefix are never read.

```text
cᵢ = dot(vᵢ, q) / sqrt(mean(vᵢ²) + score_eps)
M = max(cᵢ)
wᵢ = exp(cᵢ - M)
Z = sum(wᵢ)
O = sum(wᵢ * vᵢ)
```

The [A5 kernel](../../../models/Kimi/attn_res/prepare_rows.h) computes
`O, M, Z` in FP32 from the valid history. A single candidate gives `O = v₀`,
`M = c₀` and `Z = 1`. The standalone zero-history case returns zero,
the lowest finite FP32 value and one, respectively.

For the first attention sublayer, use `bf16(O[0] / Z[0, :, None])` followed
by its input RMSNorm. The caller initializes the running residual to zero.
For each subsequent slot `s`, pass `queries[s]`, `O[s]`, `M[s]` and `Z[s]`
to Update with the previous sublayer's delta. These slices are contiguous.

## Calling the update

Use `block_attn_res_update_rms_norm` in
[`update.py`](../../../models/Kimi/attn_res/update.py) for composition.
The standalone `attn_res_update` entry declares the tensor types.
`T` is the number of local token rows and `D = 7168`. Supply the prepared
history and the folded query **for the receiving sublayer**. Each tensor
occupies its own contiguous storage.

| Argument | Shape and type | Meaning |
| --- | --- | --- |
| `delta` | `[T,D]` BF16 | Previous attention or FFN output |
| `query` | `[D]` FP32 | Product of the scoring RMSNorm weight and projection vector |
| `numerator` | `[T,D]` FP32 | Sum of unnormalized history vectors weighted by shifted exponentials |
| `logit_max`, `exp_sum` | Each `[T]` FP32 | Maximum history score and positive sum of shifted exponentials |
| `gamma` | `[D]` BF16 | Receiving sublayer's input RMSNorm weight |
| `partial` | `[T,D]` FP32, in/out | Sum of sublayer outputs since the start of this block |
| `y` | `[T,D]` BF16, output | Normalized input to the next sublayer |
| `score_eps`, `norm_eps` | Two FP32 scalars | Stabilizers for scoring and output normalization |

## Following one row

Start with `golden_update`, then follow `update_rows` in the
[shared A5 vector kernel](../../../models/Kimi/attn_res/update_rows.h).
For a prepared history with maximum score `M`, exponential sum `Z` and
weighted sum `O`, the new candidate changes the maximum to `r`. Scaling
**both** history sums by `exp(M - r)` puts every candidate on the same scale.

```text
p = partial + float(delta)
c = dot(p, query) / sqrt(mean(p²) + score_eps)
r = max(M, c)
a = exp(M - r)
b = exp(c - r)
h = bf16((a * O + b * p) / (a * Z + b))
y = bf16(float(h) * float(gamma) / sqrt(mean(float(h)²) + norm_eps))
```

The kernel writes `p` back to `partial` and keeps the rounded mixture `h`
on chip. For example, if the history contains one vector and the new score
ties its score, then `Z = a = b = 1`. The mixture is the average of the two
vectors, while the next update still receives the original FP32 sum `p`.

Each AIV owns complete rows. When every worker has just one row, it can
skip buffer reuse. For inputs below 2,048 tokens, worker `i` starts at
row `i` and advances by the worker count. From 2,048 tokens onward,
each worker processes a contiguous range. The first workers take one
extra row each to cover any remainder. At 2,048 tokens, `delta`,
`numerator`, `partial` and `y` occupy 168 MiB together. For this schedule
the A5 kernel avoids allocating new L2 lines for `delta` and `numerator`
and keeps `partial` cacheable.

In standalone Update, each AIV queues `query`, the first `partial` and
`delta` before signaling MTE2 event 0. The vector unit can then compute
`p` and `c` while MTE2 loads `gamma` once for the worker. Event 1 makes the
prepared history and `gamma` available for the merge. Later rows alternate between two
on-chip buffers. Before reusing either buffer, MTE2 waits for MTE3 to
finish writing the previous `partial` and `y` from that buffer.

After a fused update the receiving sublayer skips its usual input RMSNorm.
A caller that needs to capture the pre-normalization mixture must use a
separate path.

## Running the AttnRes part of a block

[`attn_res_block`](../../../models/Kimi/attn_res/block.py) runs one Prepare
and consumes the results in slot order. The caller supplies `history` and
`queries` as above, plus BF16 sublayer outputs `deltas[S,T,D]` and RMSNorm
weights `gammas[S,D]`. The block requires a current entry in history
(`1 <= valid_blocks <= 8`) and supports `1 <= S <= 24`.

1. Prepare computes the normalized input for slot zero directly from history.
   Adding a zero candidate would change the denominator.
2. For `S > 1`, the first Update starts the FP32 residual with
   `float(deltas[0])`. Later Updates add `deltas[s-1]` in FP32. Each Update
   merges the residual with the history for its slot and applies RMSNorm.
3. The last delta completes `partial[T,D]`. The block returns this FP32 sum,
   all normalized BF16 inputs `y[S,T,D]` and `carry[T,D] = bf16(partial)`.
   The single-slot case still includes the last delta.

The block keeps `O`, `M` and `Z` together in a private workspace for slots
`1..S-1`. Slot zero is consumed on chip. Standalone Prepare and Update still
exchange the three separate tensors described above.

Regular block Updates round each FP32 query product before accumulation
on both the A5 host graph and the Torch direct path. In the host graph,
when two or more tokens each have a dedicated AIV, the merge starts
once the prepared history arrives. Only the final scaling pass waits
for `gamma`. The kernel reuses the consumed score in UB for the inverse
RMS and writes the updated partial in parallel with the merge. A single
token keeps the merge and scaling in one vector function.

For a single token, a change of one BF16 rounding step in the mixture
can shift the RMS scale enough to affect several outputs. Cached Prepare
interleaves query products and squares in 32 pairs of FP32 lanes and
reduces them in groups of 512 elements. Update assigns adjacent vectors
to four accumulators. Both use reciprocal exponentials for the shifted
weights. Update refines the reciprocal of the shared denominator once
per row. It retains the residual correction as a second FP32 term.
Both terms are scaled by 2³² to protect the small product from underflow.
Each lane computes the small product first, adds the main product with
a fused multiply-add and scales back by 2⁻³² before rounding to BF16.
If the scaled quotient overflows, the FP32 sum of squares would already
overflow at the original scale. The normalization pass masks the
multiply when the inverse RMS is zero to avoid producing a NaN.

The Torch launcher sends regular single-token Updates to a dedicated
kernel. The regular multi-token kernel can omit this branch. The first
Update in a block and the host graph still accept both row counts.

Use the A5 `host_build_graph` runtime for this entry. Prepare refreshes
task metadata on every available AIV. Its dependent tasks share that refresh
within the same invocation. Standalone Prepare and Update refresh separately.
Regular block Updates rely on the A5 executor to initialize the vector
registers before dispatch. Direct Torch launches initialize their own state.

The five top-level graph entries use `pl.system.set_outer_calendar_hash`
to select a schedule for each token count. Prepare and Block also include
the slot count in the key because it can change the launch width or the
number of Updates. The valid history length only changes work inside the
kernels. When composing the inline functions, set the key once in the
enclosing orchestration.

The block and forward scripts size the graph heap for the requested shape.
For a persistent worker, set `ring_heap` when creating the worker using
`block_ring_heap(max_tokens, max_slots)` from `block.py`. For the eight-block
forward, use `block_ring_heap(max_tokens, 24, include_partial=True)` to allow
for the FP32 residual. A return value of `None` keeps the runtime default.

## Managing history across 93 layers

[`attn_res_forward`](../../../models/Kimi/attn_res/forward.py) runs the
AttnRes part of the [Kimi text model](https://gitcode.com/cann/cann-recipes-infer/blob/7bef572ad84c594e0a7faf55f8089bb135c6d36c/models/kimi_k3_1/models/modeling_kimi_k3.py)
on the local token shard. It takes seven blocks of 24 slots and a final
block of 18. Each layer uses two slots in attention, FFN order.

| Input | Shape and type | Meaning |
| --- | --- | --- |
| `embedding` | `[T,D]` BF16 | Entry to block 0 |
| `queries` | `[186,D]` FP32 | Folded scoring weights in slot order |
| `deltas` | `[186,T,D]` BF16 | Supplied attention and FFN outputs |
| `gammas` | `[186,D]` BF16 | Weights for the 186 input RMSNorms |
| `output_query` | `[D]` FP32 | Folded scoring weight for Output AttnRes |
| `output_gamma` | `[D]` BF16 | Final model RMSNorm weight |
| `history` | `[T,8,D]` FP32, in-place | Caller-owned contiguous storage |
| `score_eps`, `norm_eps` | FP32 scalars | Stabilizers used throughout the forward |

For a fixed token, let `exit[b]` be the BF16-rounded FP32 sum of all deltas
in block `b`. No residual crosses the block boundary in FP32.

```text
history = float([embedding, exit[0], exit[1], ..., exit[6]])
carry   = exit[7]
```

Each call starts by overwriting entry zero. Block `b` reads only entries
`0..b`. The next entry becomes valid after the preceding block finishes.
The buffer can therefore be reused without clearing its unused suffix.
Use separate buffers for concurrent forwards.

The full graph [closes the first seven blocks](../../../models/Kimi/attn_res/end_rows.h)
by adding the last FFN delta in FP32, rounding to BF16 and widening that
rounded value into the next FP32 history entry. This saves a separate
carry write, read and scatter at each boundary. For manual composition,
`append_history(entry, history, index)` writes one BF16 entry at a zero-based
index. Pass `index + 1` as the subsequent block's valid count.

The forward returns the updated history, all 186 normalized BF16 sublayer
inputs `y[186,T,D]`, the final `carry`, the output mixture and the normalized
output. The last three tensors each have shape `[T,D]` and BF16 elements.
The supplied deltas let the harness exercise the full residual path without
running the attention and FFN networks, communication or the LM head.

## Output AttnRes

[`attn_res_output`](../../../models/Kimi/attn_res/output.py) also runs on
its own. Its `query` is the elementwise FP32 product of the output scoring
norm's weight and the output projection vector. Its `gamma` is the separate
weight for the final model RMSNorm. Given `n = valid_blocks` in `0..8`,
the last carry is always included exactly once.

```text
v        = [history[:, 0], ..., history[:, n-1], float(carry)]
score[i] = dot(v[i], query) / sqrt(mean(v[i]²) + score_eps)
mixture  = bf16(sum(softmax(score)[i] * v[i]))
output   = bf16(rms_norm(float(mixture), float(gamma), norm_eps))
```

With zero valid entries, `mixture` equals `carry`. With eight entries and
equal scores, the mixture is the BF16-rounded average of nine vectors.
The last exit never replaces a history entry.

The [Output kernel](../../../models/Kimi/attn_res/output_rows.h) assigns a
whole token to one AIV. It [streams the valid history](../../../models/Kimi/attn_res/prepare_stream.h)
through two on-chip buffers. The running maximum, denominator and weighted
sum stay in the unified buffer until the final merge. The caller receives
both the rounded mixture and its normalized value from one launch.

## Consuming live sublayer outputs on Torch NPU

Use [`AttnRes`](../../../models/Kimi/attn_res/torch_api.py) when the next
attention or FFN delta depends on the normalized input just computed.
The Torch and PyPTO entries share the vector kernels. The Torch entry
passes device addresses directly on the current stream. Build its CCE
library once with `bash models/Kimi/attn_res/build.sh` in a CANN 9.3
environment. It loads `Kimi/attn_res.so` under `PYPTO_PROG_BUILD_DIR`
(default `build_output` at the repository root).

Set `TASK_QUEUE_ENABLE=0` before importing `torch_npu`. On the target
device and stream, allocate a contiguous FP32 history of shape
`[T,8,7168]` and construct one instance outside graph capture. Local
tensors use contiguous dense storage. Each rank holds the full width
for its own tokens. Provide the BF16 delta after ReduceScatter in the
same local row order. AttnRes performs no collective.

```python
from models.Kimi.attn_res.torch_api import AttnRes

residual = AttnRes(history)


def run_block(queries, gammas, valid_blocks, sublayers, *, append):
    x = residual.prepare(queries, gammas, valid_blocks)
    for slot, sublayer in enumerate(sublayers):
        delta = sublayer(x)
        if slot + 1 < len(sublayers):
            x = residual.update(delta, slot=slot + 1)
    return residual.end(delta, append=append)
```

Call `residual.append_history(embedding)` at the start of each forward.
Supply one folded query and input RMSNorm weight per sublayer, in
attention then FFN order. Each sublayer receives a normalized input
and returns a BF16 delta with shape `[T,7168]`. Skip the sublayer's
own input RMSNorm. For blocks 0 through 6, use `valid_blocks=block+1`
and `append=True`. The rounded exit goes into the next history column.
For block 7, use `append=False` and pass the returned carry to
`residual.output(carry, output_query, output_gamma)`.

The instance owns the FP32 partial and packed scratch for 24 slots.
Each call to Prepare or Update returns a distinct normalized tensor.
Keep the workspace, captured input buffers, weights and outputs alive
through replay. Update inputs in place on the owning stream. Capture
a separate graph for a different token count, slot sequence or set of
scalar arguments. The supported local token range is 1 through 3200.

## Validation

Prepare checks all three outputs against a direct Torch reduction with
`rtol=atol=1e-5`. Update checks FP32 residuals exactly and permits up to
0.1% of BF16 values to exceed relative error `1e-3` with zero absolute
tolerance. The block applies this budget separately to each slot and
checks `partial` and `carry` exactly. The full forward also checks history
exactly. Both output tensors have their own BF16 error budget. The direct
Torch output reference stacks the active candidates and applies softmax.
The A5 kernels use CCE vector intrinsics.

The forward validation entry accepts separate `--score-eps` and `--norm-eps`
values. Pass `--poison-history` to start with NaNs in every history entry
and check that each block reads only the initialized prefix.

The CPU commands below check code generation only. Device execution also
requires the compiled kernel, orchestration binary and prepared input data.

```bash
python models/Kimi/attn_res/prepare.py -p a5 --tokens 8 --slots 24 --valid-blocks 4 --compile-only
python models/Kimi/attn_res/prepare.py -p a5 --tokens 8 --slots 18 --valid-blocks 8 --compile-only
python models/Kimi/attn_res/update.py -p a5 --tokens 8 --compile-only
python models/Kimi/attn_res/block.py -p a5 --tokens 8 --slots 24 --valid-blocks 4 --compile-only
python models/Kimi/attn_res/block.py -p a5 --tokens 1 --slots 18 --valid-blocks 8 --compile-only
python models/Kimi/attn_res/output.py -p a5 --tokens 8 --valid-blocks 8 --compile-only
python models/Kimi/attn_res/forward.py -p a5 --tokens 8 --compile-only
```

### Two-device Torch replay

The [pair validation entry](../../../models/Kimi/attn_res/validate_pair.py)
uses the transport and timing utilities from
[Kimi TP](https://github.com/hw-native-sys/pypto-lib/pull/2371). Make
its source available on `PYTHONPATH` and build `models/Kimi/tp/build.sh`
into the same `PYPTO_PROG_BUILD_DIR`. Set `SIMPLER_ROOT` to the matching
A5 runtime checkout. The Torch operator itself has no TP dependency.

Generate inputs and Torch references on CPU before requesting devices.
The default case is eight local tokens. Set the same row list on all
three commands for a sweep. Use a separate data directory for each run.

```bash
export TASK_QUEUE_ENABLE=0
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export DATA="$PWD/build_output/Kimi/pair"
export ENTRY=models.Kimi.attn_res.validate_pair
export ROWS="1 2 8 16 32 64 128 256"
python -m "$ENTRY" prepare --data "$DATA" --rows $ROWS
task-submit --device auto --device-num 2 --run \
    'python -m "$ENTRY" device --data "$DATA" --device "$TASK_DEVICE" --rows $ROWS --rounds 100'
python -m "$ENTRY" check --data "$DATA" --rows $ROWS --rounds 100
```

The eight-token case also exercises live deltas between Torch operations
and CCE kernels, swaps the two input shards in place and checks the
restored graph output against eager execution. Each rank uses the same
weights and its own history. The full replay uses supplied BF16 deltas
for all 186 slots. It excludes attention, FFN and communication. A
32-byte peer exchange aligns each round before the first NPU event.
The timed sweep covers the complete residual path, block 4 with 24
slots and block 8 with 18 slots. Both isolated blocks read prefilled
history and return a carry. After ten warmups, `results.json` records
both ranks' event durations and the median of the per-round maxima in
microseconds.
