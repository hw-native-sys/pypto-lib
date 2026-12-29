# Kimi K3.2 Flash MegaMoE

This Decode operator takes a normalized BF16 block of shape [T, 4352]
and returns the FFN delta in the same layout. The caller owns the residual
addition. All ranks use the same T, from 4 to 512 in steps of four. Use
eight Ascend 950 devices in a single peer memory domain with identical
EP8 and TP8 rank order.

The [K3.2 Flash interface](https://gitcode.com/cann/ops-megakernel/tree/564aa249d107ff13f254f2fc3688b7a6ed615fd8/models/kimi_k3_2_flash/mega_moe_kimi3_v2)
defines the shapes, data types and Decode range. This implementation
uses the Kimi TP peer windows from PR #2371, the same
[weight packer](../../Kimi/megamoe/packing.py) as K3.1 Pro and a Python
object bound to the process group. A single mixed kernel on the
group's current stream includes router scoring, Top-16, both
latent projections, shared and routed experts, TP and EP exchange,
RMSNorm and the final sum. HCCL initializes the group before capture.

## Prepare weights once

Provide contiguous tensors in the following logical layouts. Use a
single dtype for each pair of dense projections. The two pairs can
choose independently between BF16 and MXFP8 E4M3. The standard
configuration uses MXFP8 latent and BF16 shared projections.

| Input | Weight shape | Weight type | E8M0 scale shape |
|---|---|---|---|
| Router `wg` | [576, 4352] | BF16 | None |
| Router correction `bias` | [576] | FP32 | None |
| Post-combine `norm_weight` | [2048] | FP32 | None |
| Latent Down `w_latent_down` | [4352, 2048] | BF16 or MXFP8 | [68, 2048, 2] for MX |
| Latent Up `w_latent_up` | [2048, 4352] | BF16 or MXFP8 | [32, 4352, 2] for MX |
| Shared Gate/Up `sw1` | [4352, 1024] | BF16 or MXFP8 | [68, 1024, 2] for MX |
| Shared Down `sw2` | [512, 4352] | BF16 or MXFP8 | [8, 4352, 2] for MX |
| Routed Gate/Up `w1` | [72, 4096, 1024] | packed E2M1 | [72, 4096, 32, 2] |
| Routed Down `w2` | [72, 2048, 1024] | packed E2M1 | [72, 2048, 32, 2] |

* Use `pack_projection(matrix, scale)` with a [K, N] dense matrix.
  MX scales use [K/64, N, 2] or [N, K/64, 2]. Pass `None` for BF16.
* Use `pack_experts(w1, w2, descale_w1, descale_w2)` for all 72 local
  experts. Each [E, N, K/2] weight stores the earlier K value in the
  low nibble. Gate precedes Up in both branches. The [E, N, K/64, 2]
  scales describe consecutive groups of 32 channels. Pass uint8 or
  E8M0 scales and uint8, int8 or E4M3 carriers for the FP4 bytes.
* Both packers accept CPU tensors or TorchNPU carriers on one device.
  They convert formats 29 and 50 back to ND at load time and rearrange
  the bytes into 128-column NZ panels. Move every packed tensor to the rank's
  device before binding the operator. Keep weights and group alive
  while a captured graph can reference them.

## Run the operator

After selecting the rank's device and stream and initializing HCCL,
open the group using a fresh rendezvous path shared by all ranks.
The default 64 MiB window covers all allowed shapes. `window_bytes(T)`
returns the payload size without the control header. The largest case
needs 43,450,368 bytes per rank. Set `TASK_QUEUE_ENABLE=0` before
importing TorchNPU.

```python
from models.Kimi.megamoe.group import ExpertGroup
from models.kimi_k3_2_flash.mega_moe import MegaMoE, Weights, pack_experts, pack_projection

weights = Weights(
    wg, bias, norm_weight,
    pack_projection(w_latent_down, w_latent_down_scale),
    pack_projection(w_latent_up, w_latent_up_scale),
    pack_projection(sw1, sw1_scale),
    pack_projection(sw2, sw2_scale),
    pack_experts(w1, w2, descale_w1, descale_w2),
)
group = ExpertGroup(rendezvous_path, group=hccl_group)
try:
    op = MegaMoE(group, weights, norm_eps=1.0e-6, route_scale=1.0)
    delta = op(x)
    group.check()
finally:
    group.close()
```

`op.with_routes(x)` returns the delta, global int32 IDs and FP32
weights from that same launch. `op.from_routes(x, ids, probability)`
skips scoring and consumes the caller's contiguous [T, 16] tensors
verbatim. IDs must be in [0, 576). By default rank r owns
[72r, 72r + 72).
The router uses the correction bias only for selection, normalizes the
original sigmoid values and applies `route_scale`.

The default `eplb_mode="no_eplb"` preserves the selected experts. For
load balancing tests only, `"eplb"` preserves the slot weights and
replaces IDs by `((token * 8 + rank) * 16 + slot) % 576`. This is the
local deterministic choice of balanced assignment. It changes the FFN
output. Use the same mode on all ranks.

## Optional expert placement

When a layer repeatedly routes more tokens to some ranks than others,
load the routed weights in a different physical order. Keep one copy
of every expert. Provide the **same** CPU int32 or int64 permutation
`expert_order[8, 72]` to all ranks. Entry `[r, i]` is the logical expert
whose weights and scales occupy local slot `i` on rank `r`.

For example, collect counts across all ranks on a representative
calibration batch. The helper sorts experts by decreasing count and
alternates the rank order for consecutive groups of eight.

```python
import torch

from models.kimi_k3_2_flash.mega_moe import plan_expert_order

counts = torch.bincount(calibration_ids.cpu().long().reshape(-1), minlength=576)
order = plan_expert_order(counts)
local_ids = order[group.rank].long()
tensors = (all_w1, all_w2, all_descale_w1, all_descale_w2)
experts = pack_experts(*(t.index_select(0, local_ids).to(group.device) for t in tensors))
op = MegaMoE(group, weights._replace(experts=experts), expert_order=order)
```

Here the four CPU tensors are indexed by logical ID. A sharded loader
can read just the selected 72 experts in that order. Keep the router and
its bias in logical order. The operator inverts the permutation once
before capture. During each launch it translates only the dispatch IDs.
Both entry points keep the original Top-16 order and probabilities.
Do not combine an explicit permutation with synthetic `eplb` routing.
The benefit depends on how well calibration represents the traffic.
Use the default layout when a different order does not improve latency.

## Scheduling

Cube computes router logits during the first TP gather. Vector
selects the experts while Cube starts the latent projection. The two
shared experts have a combined TP8 shard width of 512. Both shared and
routed branches compute SiLU(gate) times Up before rounding to BF16.

* After dispatch, all cores refresh the cached row counts for the 72
  local experts. Gate/Up and Down reuse the same counts. The kernel
  rebuilds this table on every call, including graph replays with new
  routes. Progress counters and peer notifications use direct loads.
* Short inputs use both Vector lanes to expand MXFP4 panels. On a
  32-Cube grid, four pairs reduce the shared TP output while the other
  28 start Gate/Up. The four pairs join after two waves for up to 32
  local rows. For larger inputs they skip one wave per eight rows,
  rounded up. The split scales down with the available cores. At 152
  rows AIV1 starts returning groups of nine experts while AIV0 feeds
  the next Down tiles.
* From 224 rows, when there are at least two Cube pairs, Gate/Up and
  Down use separate Cube groups. AIV0 expands FP4 into FP8. Gate/Up
  hands tiles directly from L0C to AIV1 in UB for activation and MX
  quantization. Down's AIV1 reduces the shared partials and returns
  completed routed rows through the peer windows. A ring of 16 tiles
  bounds the intermediate storage.
* On a 32-Cube grid, Down uses 11 pairs below 304 rows, 12 up to 415
  and 13 thereafter. Starting at 320 rows, shared Down consumes the
  first 96 rows per peer while the remaining activations are prepared.
  Vector can start activating these rows during the second Gate/Up
  projection. Local dispatch packets stay outside the activation buffer.
* The split TP gather sends two adjacent rows at a time. Vector batches
  up to eight shared activations per worker and handles partial batches
  with their live row count. All schedules combine the original Top-16
  slots in order and keep the BF16 result in UB for RMSNorm. FIX adds
  the rounded latent projection to the shared result once per element.

## Build and validate

Rebuild the four shared libraries with this version of the Python
wrapper. Its C entry point accepts an optional expert placement
pointer even when using the default layout. After loading shards or
copying large outputs on the host, synchronize ranks outside capture
before starting the next peer exchange.

Use CANN with the A5 compiler, Simpler's onboard host runtime and a
compatible TorchNPU. If #2371 is in a separate checkout, include it
in `PYTHONPATH` and set `KIMI_TP_DIR` to its `models/Kimi/tp` directory.
Set `KIMI_HOST_RUNTIME` to `libhost_runtime.so` if needed. The build
specializes four projection dtype pairs once. Each model uses one
of the four libraries. Set `PYPTO_PROG_BUILD_DIR` to share a build
directory between checkouts.

Prepare a fresh fixture on CPU. The default uses 32 local rows. Use
`--rows 512` for the largest case. The fixture includes all 576
independently generated experts and requires about 4.4 GiB on disk.

```bash
bash "${KIMI_TP_DIR:-models/Kimi/tp}/build.sh"
bash models/kimi_k3_2_flash/mega_moe/build.sh
export TASK_QUEUE_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m models.kimi_k3_2_flash.mega_moe.validate --fixture "$FIXTURE_DIR" --prepare --rows 512
```

Run the device step once inside an eight-device allocation. Use a
fresh output directory.

```bash
python -m models.kimi_k3_2_flash.mega_moe.validate --fixture "$FIXTURE_DIR" \
    --devices "$TASK_DEVICE" --output "$OUTPUT_DIR"
```

After releasing the devices, check all ranks on CPU.

```bash
python -m models.kimi_k3_2_flash.mega_moe.validate --fixture "$FIXTURE_DIR" \
    --check --output "$OUTPUT_DIR"
```

The CPU reference derives all projections from the input and weights.
For MX latent Down it aligns groups of 16 products and accumulates
pairs in FP32 before BF16 rounding. This models the A5 reduction at the
point where rounding can change the next MX packet for all 16 experts.
Validation covers the minimum and requested row counts, both projection
dtypes in each branch, balanced slots, routing to one owner and the
fixed-route entry. A second run moves every expert shard to its previous
rank. Both entry points must reproduce the original outputs, IDs and
probabilities bit for bit. The selected expert set must agree exactly and the
probability tolerance is 2e-6 absolute. The fixed-route delta must be
bitwise identical. Relative L2 error against the full Torch FFN must
be below 1% on each rank in every case.
