# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One-request vLLM Ascend prefill followed by rank-local DSpark KERNEL decode."""

import gc
from collections import defaultdict, deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import dspark_loader  # noqa: F401 -- register the loader in each spawned worker
import torch
import torch.distributed as dist
from config import NATIVE_DECODE
from dspark_decode import DSparkDecode
from dspark_handoff import capture_prompt_tail, native_cache_rows, validate_request_shape
from dspark_kernel import rank_local_stage
from dspark_weights import consume_native_expert_weights, native_nz_kernels, physical_byte_view
from vllm import SamplingParams
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group, get_world_group
from vllm.forward_context import get_forward_context
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_ascend.worker.worker import NPUWorker


def validate_sampling(params: SamplingParams | None) -> None:
    if params is None:
        raise ValueError("PyPTO worker requires generation sampling parameters")
    allowed = {
        "temperature": 0.0,
        "n": 1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "min_tokens": 0,
        "logprobs": None,
        "prompt_logprobs": None,
        "logprob_token_ids": None,
        "structured_outputs": None,
        "logit_bias": None,
        "allowed_token_ids": None,
        "thinking_token_budget": None,
    }
    unsupported = [name for name, value in allowed.items() if getattr(params, name) != value]
    if params.bad_words:
        unsupported.append("bad_words")
    if unsupported:
        raise ValueError(f"PyPTO worker supports greedy generation with default modifiers: {unsupported}")


class DSparkWorker(NPUWorker):
    """Retire the native backbone after one complete 128-token prompt."""

    def compile_or_warm_up_model(self):
        config = self.vllm_config
        scheduler = config.scheduler_config
        if (
            config.parallel_config.tensor_parallel_size != NATIVE_DECODE.ranks
            or config.parallel_config.world_size != NATIVE_DECODE.ranks
            or not config.parallel_config.enable_expert_parallel
            or (
                not config.model_config.enforce_eager
                and config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            )
            or config.model_config.max_model_len != NATIVE_DECODE.max_model_len
            or config.model_config.enable_sleep_mode
            or config.cache_config.enable_prefix_caching
            or scheduler.enable_chunked_prefill
            or scheduler.async_scheduling
            or config.speculative_config is not None
        ):
            raise ValueError("DSpark requires eager prefill, TP8/EP8, length 256 and one unsplit request")
        kernels = config.additional_config.get("dspark_bundle")
        if not kernels:
            raise ValueError("Set additional_config['dspark_bundle'] to the compiled DSpark kernels directory")
        result = super().compile_or_warm_up_model()
        self._group = get_world_group().cpu_group
        if dist.get_backend(self._group) != "gloo" or dist.get_world_size(self._group) != NATIVE_DECODE.ranks:
            raise ValueError("DSpark requires a Gloo group containing all eight ranks")
        staging = config.additional_config.get("dspark_expert_staging", "handoff")
        self._resident_experts = None
        with rank_local_stage(self._group, "prepare resident decode experts"):
            if staging not in ("handoff", "device", "host"):
                raise ValueError(f"Unknown DSpark expert staging mode: {staging}")
            if staging != "handoff":
                self._prepare_resident_experts(staging)
        self._scratch = TemporaryDirectory(prefix="pypto-dspark-")
        with torch.inference_mode(False):
            self._dspark = DSparkDecode(
                Path(config.model_config.model),
                Path(kernels),
                Path(self._scratch.name),
                self._group,
                self.local_rank,
                capture_decode=config.additional_config.get("dspark_decode_capture", False),
            )
        if self._resident_experts is not None:
            with rank_local_stage(self._group, "prepare remaining decode weights"):
                self._dspark.banks.load()
                torch.npu.synchronize()
        with rank_local_stage(self._group, "prepare native expert transpose"):
            nz = native_nz_kernels()
            if nz is not None:
                experts = self.model_runner.get_model().model.layers[0].mlp.experts
                nz.warm_expert_transpose(experts.w2_weight, experts.w13_weight)
        self._active_request = None
        self._decoding = False
        self._handoff_failed = False
        self._decode_steps = 0
        self._pending = deque()
        return result

    def _observe_cache(self, layer, args, result):
        # Ascend patches the DeepSeek model at startup. Resolve DSA after native model loading.
        from vllm_ascend.ops.dsa import _build_kv_cache, filter_metadata  # noqa: PLC0415

        ctx = get_forward_context()
        metadata = filter_metadata(ctx.attn_metadata, layer.prefix)
        tables = [item.prefill.block_table[0] for item in metadata]
        # Native execution owns these pools until the first decode on this single-request worker.
        self._cache_layers.append((layer.compress_ratio, _build_kv_cache(layer, ctx), tables))

    def _pack_native_cache(self):
        rows = defaultdict(list)
        indices = {}
        for ratio, caches, tables in self._cache_layers:
            for row in native_cache_rows(ratio, caches, tables, prompt_length=NATIVE_DECODE.prompt_tokens, indices=indices):
                rows[row.pool].append(row)
        return self._dspark.pack_cache(rows)

    def _record_first(self, output):
        if self.rank == 0:
            if output.req_ids != [self._active_request] or len(output.sampled_token_ids[0]) != 1:
                raise ValueError("Expected one native sample for the active DSpark request")
            self._first_token = int(output.sampled_token_ids[0][0])

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        self._record_first(output)
        return output

    def execute_model(self, scheduler_output):
        if self._handoff_failed:
            raise RuntimeError("DSpark handoff failed; start a new engine")
        scheduled = scheduler_output.num_scheduled_tokens
        if not scheduled:
            return EMPTY_MODEL_RUNNER_OUTPUT
        if len(scheduled) != 1:
            raise ValueError("DSpark accepts exactly one active request")
        rid, count = next(iter(scheduled.items()))
        if scheduler_output.scheduled_new_reqs:
            if self._active_request is not None:
                raise ValueError(
                    "DSpark released the native backbone; start a new engine for the next prompt"
                )
            (req,) = scheduler_output.scheduled_new_reqs
            validate_sampling(req.sampling_params)
            validate_request_shape(req.prompt_token_ids, count, req.sampling_params.max_tokens)
            self._active_request = rid
            self._cache_layers = []
            model = self.model_runner.get_model().model
            with ExitStack() as hooks:
                if self.rank - self.rank % NATIVE_DECODE.tp_size == NATIVE_DECODE.owner_group_base:
                    for layer in model.layers:
                        hooks.callback(
                            layer.self_attn.dsa_attn.register_forward_hook(self._observe_cache).remove
                        )
                tail = hooks.enter_context(
                    capture_prompt_tail(
                        model.layers,
                        model.config.dspark_target_layer_ids,
                        prompt_length=count,
                        chunk_length=count,
                        chunk_start=0,
                        tp_rank=get_tp_group().rank_in_group,
                    )
                )
                output = super().execute_model(scheduler_output)
                self._tail = (tail.first_position, tail.hidden().cpu())
            if isinstance(output, ModelRunnerOutput):
                self._record_first(output)
            return output
        if (
            rid != self._active_request
            or count != 1
            or scheduler_output.scheduled_cached_reqs.req_ids != [rid]
        ):
            raise ValueError("DSpark requires a single decode token for the same native request")
        if not self._decoding:
            try:
                self._handoff()
            except Exception:
                self._handoff_failed = True
                raise
            self._decoding = True
        if not self._pending:
            self._pending.extend(self._dspark.step())
            self._decode_steps += 1
        return ModelRunnerOutput(
            req_ids=[rid],
            req_id_to_index={rid: 0},
            sampled_token_ids=[[self._pending.popleft()]],
            pooler_output=[],
        )

    def dspark_decode_steps(self) -> int:
        """Return this rank's completed fused decode submissions for the smoke check."""
        return self._decode_steps

    def dspark_runtime_stats(self):
        return self._dspark.state.require_config().runtime, self._dspark.replays

    def _prepare_resident_experts(self, staging):
        """Reuse two layer-sized native projections during the single eager prefill."""
        nz = native_nz_kernels()
        if nz is None:
            raise ValueError("Resident DSpark expert weights require Ascend Triton")
        # Native graph warmup is complete. Its decode graph owns the old parameter addresses.
        native = self.model_runner.get_model()
        wrapper = self.model_runner.model
        if native is not wrapper:
            torch.npu.synchronize()
            self.model_runner.model = native
            wrapper.concrete_aclgraph_entries.clear()
            del wrapper
            gc.collect()
            torch.npu.empty_cache()
        layers = self.model_runner.get_model().model.layers
        modules = [layer.mlp.experts for layer in layers]
        if any(module.expert_placement_strategy != "linear" for module in modules):
            raise ValueError("DSpark requires contiguous expert ownership")
        down_weights = [module.w2_weight.detach() for module in modules]
        gate_weights = [module.w13_weight.detach() for module in modules]
        experts, intermediate, hidden = down_weights[0].shape
        device = down_weights[0].device

        def scratch(shape):
            return torch.ops.npu.empty_with_format(list(shape), dtype=torch.int8, device=device, acl_format=29)

        down = scratch((experts, intermediate, hidden))
        gate_up = scratch((experts, hidden, intermediate * 2))
        for module in modules:
            module.w2_weight.data = down
            module.w13_weight.data = gate_up
        torch.npu.synchronize()
        torch.npu.empty_cache()
        weights = consume_native_expert_weights(down_weights, gate_weights, stage_on_host=staging == "host")
        torch.npu.empty_cache()
        self._resident_experts = weights
        size = down.numel()
        dst_down = physical_byte_view(down, 0, size)
        dst_gate_up = physical_byte_view(gate_up, 0, 2 * size)

        def prepare_layer(index, module, args):
            bank = physical_byte_view(weights["routed_w2"], index * size, size)
            nz.transpose_nz(bank, dst_down, (experts, hidden, intermediate), intermediate, 0)
            for name, shift in (("routed_w1", 0), ("routed_w3", intermediate)):
                bank = physical_byte_view(weights[name], index * size, size)
                nz.transpose_nz(bank, dst_gate_up, (experts, intermediate, hidden), hidden, 0,
                                target_columns=2 * intermediate, target_offset=shift)

        self._expert_hooks = [layer.register_forward_pre_hook(partial(prepare_layer, i))
                              for i, layer in enumerate(layers)]

    def _consume_experts(self):
        if self._resident_experts is not None:
            for hook in self._expert_hooks:
                hook.remove()
            self._expert_hooks.clear()
            self.model_runner.kv_caches.clear()
            self.model_runner.model = None
            self.model_runner = None
            self.vllm_config.compilation_config.static_forward_context.clear()
            self.vllm_config.compilation_config.static_all_moe_layers.clear()
            return self._resident_experts
        down, gate_up = [], []
        layers = self.model_runner.get_model().model.layers
        for layer in layers:
            experts = layer.mlp.experts
            if experts.expert_placement_strategy != "linear":
                raise ValueError("DSpark requires contiguous expert ownership")
            down.append(experts.w2_weight.detach())
            gate_up.append(experts.w13_weight.detach())
        for layer in layers:
            del layer.mlp.experts.w2_weight, layer.mlp.experts.w13_weight
        del layers, layer, experts
        self.model_runner = None
        compilation = self.vllm_config.compilation_config
        compilation.static_forward_context.clear()
        compilation.static_all_moe_layers.clear()
        gc.collect()
        torch.npu.empty_cache()
        return consume_native_expert_weights(down, gate_up)

    def _handoff(self):
        with torch.inference_mode(False):
            parts = [None] * NATIVE_DECODE.ranks
            dist.all_gather_object(parts, self._tail, group=self._group)
            token = torch.tensor([getattr(self, "_first_token", -1)], dtype=torch.long)
            dist.broadcast(token, src=0, group=self._group)
        prompt = NATIVE_DECODE.prompt_tokens
        if token.item() < 0 or [pos for pos, _ in parts] != list(range(0, prompt, prompt // NATIVE_DECODE.ranks)):
            raise ValueError("Expected the native sample and eight ordered FlashComm1 prompt shards")
        with rank_local_stage(self._group, "pack native cache"):
            cache = self._pack_native_cache()
            self._cache_layers.clear()
            torch.npu.synchronize()
        with rank_local_stage(self._group, "convert native experts"):
            experts = self._consume_experts()
            torch.npu.empty_cache()
            tail = torch.cat([v for _, v in parts]).unsqueeze(0)
        self._dspark.start(tail, int(token.item()), cache, experts)

    def shutdown(self):
        if getattr(self, "_dspark", None) is not None:
            self._dspark.close()
            self._dspark = None
            self._scratch.cleanup()
        super().shutdown()


class NativeReferenceWorker(NPUWorker):
    """Use Ascend's native worker with the same registered W8A8 checkpoint loader."""
