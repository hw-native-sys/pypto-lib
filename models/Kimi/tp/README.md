# Kimi K3.1 tensor-parallel communication

The two-device harness moves real activations on Ascend 950. Both ranks
must issue the same operations in the same order with matching shapes,
on the stream that owns their `Pair`. Keep the pair, input tensors and
captured graphs alive until both streams finish. A transport error
invalidates the pair.

## Operations

| Call | Input on each rank | Output on each rank | Arithmetic |
| --- | --- | --- | --- |
| `gather(x, P)` | [S, D] | [P × S, D] | Copy |
| `scatter(x, P)` | [P × S, D] | [S, D] | Sum in FP32, round once to BF16 |
| `transpose(x, P)` | [P, S, D] | [P × S, D] | Copy prepacked destination blocks |
| `all_reduce(x)` | [S, D] | [S, D] | Sum two BF16 inputs in FP32 and round to BF16 |
| `exchange(x)` | Contiguous tensor | Same shape | Copy from the other rank |

HCCL provides rank discovery, channel allocation and memory registration.
The transport uses UB_CTP. CCU programs submit remote writes and local
copies for short messages. For larger transfers, Vector workers issue
batched Ascend C writes over the channels discovered on the two devices.
The reduction runs on Vector cores in a fixed order. AllReduce and
two-rank ReduceScatter use one FP32 add per element. TP8 and TP16
ReduceScatter start with the local row, add the peer row and then the
remaining logical rows in order, and round once to BF16.

After a separate transfer, reduction workers rotate through four UB
slots so reads, Vector adds and output writes can overlap. Each slot
holds every input slice and one output slice. The maximum slice is
8192 bytes for TP2, 7040 for TP8 and 3584 for TP16. The mapped path
keeps the same tile assignment on the sender and receiver.

CP exchange uses the mapped Simpler windows, which also handle
transfers outside the CCU loop limits. Control words protect the reuse
of each window. The TP communicator is separate from the Simpler
communicator.
Each batch writes disjoint ranges. The final write waits for the earlier
writes on the same channel and produces the completion record. The sender
waits for this record before signalling the peer.

`borrow_gather` is reserved for fused KDA Decode. It lends the registered
receive buffer for the immediate consumer on the same stream. A later
collective may overwrite the buffer. The public collectives above return
independent output tensors.

## Workload

For a logical group of size P and B bytes per destination, each physical
rank sends and receives (P - 1) × B bytes of tensor payload. The count
excludes notifications, protocol headers and local copies.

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

## Physical process groups

`groups.AttentionGroups` borrows existing HCCL input TP and output TP
process groups, plus an optional CP2 process group. These groups follow
the deployed rank layout and use PyTorch collectives. Their members
provide distinct inputs. The caller owns initialization and teardown.
Use this interface separately from the two-device volume experiment.

## Validation

Build with CANN 9.3 headers that expose `hcomm::ccu` and `asc::asccomm`
(tested with weekly-20261223.01). Use a matched Simpler checkout and
its A5 onboard host runtime. By default the loader uses the host_build_graph library under SIMPLER_ROOT.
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
The validation includes fractional BF16 inputs, graph replay with changed
inputs, bitwise replay after restoring the inputs and byte exchange.
The optional benchmark captures one graph per shape. A 32-byte exchange
before each interval aligns the ranks outside timing. After ten warmups,
take the maximum across ranks in each round and the median of these
maxima. JSON includes both raw device-event series in microseconds.
Throughput calculated from these samples describes a two-device link
carrying the folded payload. Extrapolation to a larger machine requires a
separate transport model.
