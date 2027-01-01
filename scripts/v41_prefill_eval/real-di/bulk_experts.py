# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Transfer each checkpoint expert bank in one H2D copy per tensor."""

import inspect


def install():
    from pathlib import Path

    from deepinfer.hugging_face import weights

    staged_dir = Path((Path(__file__).resolve().parent / "real-dense-dir").read_text().strip())
    base_reader = weights._TensorReader

    class HostReader(base_reader):
        def __init__(self, hf_dir, index):
            super().__init__(staged_dir, index)

    weights._TensorReader = HostReader
    print(f"[INPUT] Loading dense and draft tensors from {staged_dir}", flush=True)
    original = weights._load_expert_params
    text = inspect.getsource(original)
    before = """        with _TensorReader(hf_dir, index) as reader:
            for local, expert in enumerate(ids):
                names = per_expert[expert]
                weight = reader.read_concat(names, param.device)
                scale = reader.read_concat((scale_name(name) for name in names), param.device)"""
    after = """        cpu = torch.device("cpu")
        bank = torch.empty(param.shape, dtype=param.dtype, device=cpu)
        sf_bank = torch.empty(param.sf.shape, dtype=param.sf.dtype, device=cpu)
        with _TensorReader(hf_dir, index) as reader:
            for local, expert in enumerate(ids):
                names = per_expert[expert]
                weight = reader.read_concat(names, cpu)
                scale = reader.read_concat((scale_name(name) for name in names), cpu)"""
    before_copy = """                param.data[local].copy_(weight)
                param.sf[local].copy_(packed_sf)
                experts_loaded += 1"""
    after_copy = """                bank[local].copy_(weight)
                sf_bank[local].copy_(packed_sf)
                experts_loaded += 1
        param.data.copy_(bank)
        param.sf.copy_(sf_bank)"""
    assert text.count(before) == text.count(before_copy) == 1
    text = text.replace(before, after).replace(before_copy, after_copy)
    marker = '        cpu = torch.device("cpu")'
    assert text.count(marker) == 1
    text = text.replace(
        marker,
        """        weight_path = os.getenv("DI_PYPTO_PACKED_EXPERTS")
        if weight_path:
            from deepinfer.model_executor.parallel_utils.parallel_state import PG
            staged = load_from_pack(weight_path, per_expert[ids[0]],
                                    PG.expert_parallel_group().rank(), ids)
            if staged is not None:
                weight, scale = staged
                assert tuple(weight.shape) == tuple(param.data.shape)
                staged_scales = scale.view(param.sf.dtype)
                assert staged_scales.shape == param.sf.shape
                param.data.copy_(weight)
                param.sf.copy_(staged_scales)
                param.mxfp4 = True
                experts_loaded += len(ids)
                params_loaded += 1
                continue
"""
        + marker,
    )
    import os

    from read_staged_experts import layer_bank

    env = dict(vars(weights), os=os, load_from_pack=layer_bank)
    exec(compile(text, __file__, "exec"), env)
    weights._load_expert_params = env["_load_expert_params"]
    if os.getenv("DI_ACCURACY_ONLY") == "1":
        from lookup_runtime import install_weights

        install_weights(weights)
    elif os.getenv("DI_SHARED_ENGRAM_FIXTURE") == "1":

        def initialize_lookup_tables(params, coverage, hf_dir):
            import torch

            rows = tables = 0
            with torch.no_grad():
                for name in sorted(coverage.engram_tables):
                    if name not in params:
                        continue
                    param = params[name]
                    assert param.is_engram and param.data.element_size() == 1
                    rows_per_chunk = max(1, (256 << 20) // param.data[0].numel())
                    for begin in range(0, len(param), rows_per_chunk):
                        end = min(begin + rows_per_chunk, len(param))
                        param.data[begin:end].view(torch.uint8).fill_(32)
                        param.sf[begin:end].fill_(1.0)
                    rows += param.shape[0]
                    tables += 1
            print(f"[INPUT] Fixed Engram lookup fixture: {tables} tables, {rows} local rows", flush=True)
            return {"engram_tables": tables, "engram_rows": rows}

        weights._load_engram_tables = initialize_lookup_tables


def install_fixed_kv_budget():
    """Apply the historical trace KV budget while loading a real checkpoint."""
    import os

    import torch
    from deepinfer import PLATFORM
    from deepinfer.worker.base import WorkerBase
    from deepinfer.worker.cache_engine import CacheEngine

    gib = int(os.environ["DI_SYNTHETIC_TRACE_KV_GIB"])

    @torch.inference_mode()
    def configure(worker):
        torch.cuda.empty_cache()
        cache = worker.cache_config
        runner = worker.model_runner
        runner.set_block_size(cache.block_size)
        budget = gib << 30
        free = PLATFORM.get_free_1g_bytes()
        if not 0 < budget <= free:
            raise RuntimeError(f"Fixed trace KV budget {budget} exceeds available huge-page memory {free}")
        block_bytes = CacheEngine.get_cache_block_size(cache.block_size, runner.model.cfg)
        blocks = budget // block_bytes
        cache.num_gpu_blocks = blocks - blocks % 2
        print(f"[INPUT] Fixed trace KV budget: {gib} GiB, {cache.num_gpu_blocks} blocks", flush=True)
        return cache.num_gpu_blocks

    WorkerBase.profile_num_available_blocks = configure
