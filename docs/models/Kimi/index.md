# Kimi K3.1 Pro on A5

The current implementation covers one **Block Attention Residuals update with
fused RMSNorm**. It consumes the previous sublayer's output and prepares the
input of the next attention or FFN sublayer in the same block. Each token
attends over residuals at different depths. Tokens never attend to each other
in this operation.

## Development priorities

- **Performance target** — Single-card A5 latency for decode and verification,
  with a complete hidden vector on each rank.
- **Deferred performance work** — The current entry covers one operator.
  Full-block scheduling and prefill require their own measurements.
- **Compatibility requirements** — Contiguous rows of width 7168, an FP32
  running residual, and a BF16 rounding step before output normalization.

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

Start with `golden_update`, then follow `kernel_entry` in the
[A5 vector kernel](../../../models/Kimi/attn_res/update.cpp).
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

The [model reference](https://gitcode.com/cann/cann-recipes-infer/blob/7bef572ad84c594e0a7faf55f8089bb135c6d36c/models/kimi_k3_1/models/modeling_kimi_k3.py)
also needs block entry, preparation of history statistics, block exit and
final aggregation. Those operations belong to the caller. At block entry a
zero candidate would still contribute to the softmax denominator, so the
first attention input must come from history alone. After a fused update the
receiving sublayer skips its usual input RMSNorm. A caller that needs to
capture the pre-normalization mixture must use a separate path.

## Validation

The entry uses a Torch reference for both outputs. It checks FP32 residuals
exactly and permits up to 0.1% of BF16 values to exceed relative error
`1e-3` with zero absolute tolerance. The A5 kernel uses CCE vector intrinsics.
The CPU command below checks code generation only. Device execution also
requires the compiled kernel, orchestration binary and prepared input data.

```bash
python models/Kimi/attn_res/update.py -p a5 --tokens 8 --compile-only
```
