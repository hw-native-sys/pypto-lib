# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind request state and immutable parameters to the two DSpark decode kernels."""

from pathlib import Path

import pypto.torch
import torch
import torch.distributed as dist
from config import DECODE_BATCH, DECODE_SEQ, NATIVE_DECODE
from dspark_inputs import CACHE_LAYOUT, ROUTED_BANKS, decode_inputs, load_checkpoint_weights, scratch_shapes
from dspark_kernel import DSparkRankKernel, dspark_ring_heap, load_dspark_kernel, rank_local_stage
from dspark_weights import PackedNZStager, ResidentWeightBanks, upload_packed_nz
from pypto.ir.param_info import _to_torch_dtype
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime.kernel.context import get_process_kernel_state


class DSparkDecode:
    """Own both kernels, weights and SHMEM windows for one native-to-decode transition."""

    def __init__(
        self, model: Path, kernels: Path, scratch: Path, group: dist.ProcessGroup, local_rank: int,
        *, capture_decode: bool = False,
    ) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = torch.device("npu", local_rank)
        with rank_local_stage(group, "restore DSpark kernels"):
            torch.npu.empty_cache()
            artifacts = [load_dspark_kernel(kernels / phase, scratch / phase, phase) for phase in ("bootstrap", "decode")]
            runtime = artifacts[0].runtime_name
            if runtime != artifacts[1].runtime_name or runtime not in {"host_build_graph", "tensormap_and_ringbuffer"}:
                raise ValueError(f"Incompatible DSpark kernel runtimes: {[a.runtime_name for a in artifacts]}")
            self.capture_decode = capture_decode
            self.graph = None
            self.replays = 0
            pypto.torch.init(
                device=local_rank,
                platform="a2a3",
                runtime=runtime,
                ring_task_window=131072,
                ring_dep_pool=131072,
                ring_heap=dspark_ring_heap(runtime),
            )
            self.state = get_process_kernel_state()
        self.bootstrap, self.decode = (DSparkRankKernel(artifact, group, local_rank) for artifact in artifacts)
        with rank_local_stage(group, "load DSpark checkpoint"):
            from pypto_serving.model.deepseek_dspark.npu_runner import DSparkCacheLayout  # noqa: PLC0415

            try:
                self.stager = PackedNZStager(self.device, 64 << 20)
            except torch.OutOfMemoryError:
                self.stager = None
            layout = DSparkCacheLayout.for_ranks(
                dist.get_world_size(group), tp_size=NATIVE_DECODE.tp_size, lm_head_tp_size=NATIVE_DECODE.lm_head_tp_size,
                num_speculative_tokens=NATIVE_DECODE.draft_tokens,
            )
            self.shapes = scratch_shapes(layout)
            boot, target = load_checkpoint_weights(model, self.rank, layout)
            self.boot_values = {"rank": self.rank}
            self._bind_inputs(self.bootstrap, self.boot_values, boot)
            del boot
            banks = {key: tensor for key, tensor in target.items() if key in self.decode.inputs}
            self.banks = ResidentWeightBanks(
                banks,
                frozenset(key for key in banks if self.decode.info[key].layout == "NZ"),
                self.device,
                self._upload_nz,
            )
            del banks, target
            available = torch.tensor([torch.npu.mem_get_info()[0]], dtype=torch.int64)
        dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group)
        with rank_local_stage(group, "preload DSpark weights"):
            self.banks.load(min(3 << 30, max(0, int(available.item()) - (9 << 30))))
            self.static_inputs = {}
            self._bind_inputs(self.decode, self.static_inputs, decode_inputs(self.rank))

    def _upload_nz(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.stager.upload(tensor) if self.stager else upload_packed_nz(tensor, self.device)

    def _bind_inputs(self, kernel, values, tensors):
        for key, tensor in tensors.items():
            if key in values or key not in kernel.inputs:
                raise ValueError(f"Unexpected or duplicate DSpark parameter {key}")
            values[key] = self._upload_nz(tensor) if kernel.info[key].layout == "NZ" else tensor.to(self.device)

    def _allocate_state(self, phase, kernel, values):
        for key in sorted(kernel.inputs - values.keys()):
            param = kernel.info[key]
            if param.direction == ParamDirection.In and not key.startswith("eplb_"):
                raise ValueError(f"Missing {phase} input {key}")
            shape = self.shapes[phase].get(key, param.shape)
            if not shape or min(shape) <= 0:
                raise ValueError(f"Missing concrete {phase} scratch shape for {key}: {shape}")
            values[key] = torch.zeros(shape, device=self.device, dtype=_to_torch_dtype(param.dtype))

    def pack_cache(self, rows):
        cache = {}
        group_base = self.rank - self.rank % NATIVE_DECODE.tp_size
        for key, (layers, blocks) in CACHE_LAYOUT.items():
            if group_base == NATIVE_DECODE.owner_group_base and len(rows[key]) != layers:
                raise ValueError(f"Expected {layers} native layers for {key}, got {len(rows[key])}")
            param = self.decode.info[key]
            pool = torch.zeros(
                (layers * (blocks + DECODE_BATCH), *param.shape[1:]),
                device=self.device,
                dtype=_to_torch_dtype(param.dtype),
            )
            for ordinal, row in enumerate(rows[key]):
                start = ordinal * (blocks + DECODE_BATCH)
                row.copy_into(pool[start : start + blocks])
            cache[key] = pool
        return cache

    def start(self, tail: torch.Tensor, token: int, cache: dict, experts: dict) -> None:
        with rank_local_stage(self.group, "prepare DSpark bootstrap"):
            if set(experts) != ROUTED_BANKS or any(
                tuple(t.shape) != tuple(self.decode.info[k].shape) for k, t in experts.items()
            ):
                raise ValueError("Native expert banks do not match the DSpark decode layout")
            tp_rank = self.rank % NATIVE_DECODE.tp_size
            group_base = self.rank - tp_rank
            target = {
                "group_base": group_base,
                "tp_rank": tp_rank,
                "my_rank": self.rank,
                **cache,
                **experts,
            }
            target.update(self.static_inputs)
            boot = self.boot_values
            prompt = NATIVE_DECODE.prompt_tokens
            descriptors = torch.full((self.shapes["bootstrap"]["num_sampled"][0], 11), -1, dtype=torch.int32)
            if group_base == NATIVE_DECODE.owner_group_base:
                descriptors[0] = torch.tensor([0, 1, 0, 0, prompt, prompt, 0, prompt, 0, 0, 3], dtype=torch.int32)
            sampled = torch.zeros(self.bootstrap.info["sampled_ids"].shape, dtype=torch.int32)
            sampled[0, 0] = token
            boot.update(
                full_cos=target["swa_rope_cos_table"],
                full_sin=target["swa_rope_sin_table"],
                state_meta=torch.tensor([[0, 1, 0, 0, 0, NATIVE_DECODE.max_model_len]], device=self.device, dtype=torch.int32),
                tail=tail.to(self.device),
                positions=torch.arange(prompt, device=self.device, dtype=torch.int32).unsqueeze(0),
                sampled_ids=sampled.to(self.device),
                descriptors=descriptors.to(self.device),
            )
            self._allocate_state("bootstrap", self.bootstrap, boot)
        self.bootstrap.submit(boot)
        with rank_local_stage(self.group, "synchronize DSpark bootstrap"):
            torch.npu.synchronize()
        with rank_local_stage(self.group, "load DSpark decode weights and state"):
            for key, value in boot.items():
                if "draft_" + key in self.decode.inputs and key not in {
                    "draft_token_ids",
                    "confidence_probs",
                    "head_hidden",
                }:
                    target["draft_" + key] = value
            target.update(embed_weight=boot["embedding_weight"], lm_head_weight=boot["lm_head_weight"])
            target.update(self.banks.load())
            self._allocate_state("decode", self.decode, target)
            for key in ("state_meta", "state_tokens"):
                target[key][0].copy_(boot[key][0])
            torch.npu.synchronize()
        self.values = target

    def _submit_decode(self):
        if not self.capture_decode:
            self.decode.submit(self.values)
            return
        if self.graph is None:
            with rank_local_stage(self.group, "record DSpark decode"):
                self.state.drain()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    self.decode.submit(self.values)
                torch.npu.synchronize()
            self.graph = graph
        with rank_local_stage(self.group, "replay DSpark decode"):
            self.graph.replay()
        self.replays += 1

    def close(self):
        torch.npu.synchronize()
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
        self.state.close()

    def step(self) -> list[int]:
        self._submit_decode()
        with rank_local_stage(self.group, "synchronize DSpark decode"):
            torch.npu.synchronize()
        with torch.inference_mode(False):
            payload = [None]
            if self.rank == NATIVE_DECODE.owner_rank:
                try:
                    count = int(self.values["accepted_counts"][0].item())
                    if not 1 <= count <= DECODE_SEQ:
                        raise ValueError(f"invalid acceptance count {count}")
                    payload[0] = self.values["accepted_token_ids"][0, :count].cpu().tolist()
                except Exception as exc:
                    # Peers are waiting for this same broadcast even if the device read failed.
                    payload[0] = f"DSpark result read failed on rank {self.rank}: {type(exc).__name__}: {exc}"
            dist.broadcast_object_list(payload, src=NATIVE_DECODE.owner_rank, group=self.group)
        if isinstance(payload[0], str):
            raise RuntimeError(payload[0])
        return payload[0]
