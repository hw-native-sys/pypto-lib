# Kimi K3.1 two-device tensor-parallel transport

The CCE Vector kernel moves real data through two mapped Simpler A5
communication windows. It implements row AllGather, BF16 ReduceScatter,
packed AllToAll and a same-sized byte exchange for CP and other peers.
All calls use one ordered stream per rank. Use identical operation order,
shape and group size on both ranks. Keep graphs, inputs and the window
alive until both streams have completed. A failed rank invalidates the pair.

## Workload

For a logical group of size P and B bytes per destination, each physical
rank writes and receives exactly (P - 1) B bytes of tensor payload. This
excludes control words, protocol headers and physical link overhead. Every
worker also signals two 32-bit words to its peer and polls local memory.
The worker cap is the smaller Vector allocation on the two devices, up to
64. A device-resident generation advances on each invocation, including
graph replay. Each worker waits for peer entry before reusing a region and
for completion of peer writes before consuming the matching stripe.

With P = 2, the results are exact two-rank collectives. For P = 8 or 16,
slots 0 and 1 belong to physical ranks 0 and 1. Each rank sends its other
P - 1 logical streams to the single physical peer. At receiver r, block r
comes from its own block r, block 1 - r comes from the peer's block r, and
blocks 2 to P - 1 come from those same numbered blocks on the peer. For
AllGather every send block carries the source's local activation. For
ReduceScatter the receiver sums its own contribution followed by the
peer streams in that order in FP32, then rounds once to BF16. This
reproduces per-rank tensor volume. It does not reproduce distinct weights,
fanout, contention, topology or rounding trees of a large deployment.

| Use | P | B |
| --- | ---: | --- |
| Attention AllGather or ReduceScatter | 16 | S x 7168 x 2 |
| Shared or dense FFN AllGather or ReduceScatter | 8 | S x 7168 x 2 |
| Decode DSA packed AllToAll | 16 | S x 768 x 2 |

S is the local number of rows. At DSpark width eight, S = 8R for R
requests per rank. With TP16 and CP2, a prefill of 102400 tokens has
S = 3200. The window must fit the maximum payload of one collective.

## Validation

Use a matched Simpler checkout and its A5 onboard host runtime. By
default the loader uses the host_build_graph library under SIMPLER_ROOT.
KIMI_HOST_RUNTIME can select an equivalent build with the same
communication ABI. Load the compiler's matching C++ runtime before
importing Torch. Use a torch_npu build compatible with CANN and with
support for the 950 series. No model weights are needed.

From the repository root, build offline and run on two assigned devices.

```bash
bash models/Kimi/tp/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.tp.validate --device "$TASK_DEVICE"
python -m models.Kimi.tp.validate --device "$TASK_DEVICE" \
    --rows 8 16 32 64 128 256 3200 --rounds 100 --output build_output/Kimi/tp.json
```

Both devices check all output slots against an independent source map.
The optional benchmark captures one graph per shape. A 32-byte exchange
before each interval aligns the ranks outside timing. After ten warmups,
take the maximum across ranks in each round and the median of these
maxima. JSON includes both raw device-event series in microseconds.
Throughput calculated from these samples describes a two-device link
carrying the folded payload. Extrapolation to a larger machine requires a
separate transport model.
