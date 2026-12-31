# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import ast
import importlib.util
import inspect
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from contract.registry import find_contract_for_model_config, get_contract


def _has_real_pypto() -> bool:
    """True only for a real install — conftest stands in a stub when absent."""
    module = sys.modules.get("pypto")
    if module is not None:
        return not getattr(module, "__pypto_stub__", False)
    return importlib.util.find_spec("pypto") is not None


HAS_PYPTO = _has_real_pypto()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_DIR = _REPO_ROOT / "models" / "qwen3_14b"

# Each serving stage: the module holding its kernel, and the kernel's name.
_STAGE_KERNELS = {
    "prefill": ("prefill_fwd", "prefill_fwd"),
    "decode": ("decode_fwd", "decode_fwd"),
    "decode_logits": ("decode_fwd", "decode_logits"),
    "decode_feedback": ("decode_fwd", "decode_feedback_fwd"),
    "greedy_sample": ("greedy_sample", "greedy_sample_fwd"),
}

# Per-stage host-parameter renames. decode_fwd distinguishes its two sampled-id
# buffers by direction; the serving ABI calls the output half "sampled_ids".
_HOST_TO_KERNEL_NAME = {
    "decode": {"sampled_ids": "sampled_ids_out"},
    "decode_feedback": {"sampled_ids": "sampled_ids_out"},
}


def _function_def(source_path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(source_path.read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _kernel_params(stage: str) -> tuple[str, ...]:
    """Parameter names of a stage's kernel, read from source (no pypto)."""
    module_stem, func_name = _STAGE_KERNELS[stage]
    func = _function_def(_QWEN3_DIR / f"{module_stem}.py", func_name)
    return tuple(arg.arg for arg in func.args.args)


def _host_params(contract: object, stage: str) -> tuple[str, ...]:
    """Parameter names of a stage's ``@pl.jit.host`` serving wrapper."""
    host_fn = contract.kernels[stage].host_jit_fn
    return tuple(inspect.signature(getattr(host_fn, "_func", host_fn)).parameters)


def _host_call_args(stage: str) -> tuple[str, ...]:
    """Names the host wrapper forwards to its kernel, in call order."""
    _module_stem, func_name = _STAGE_KERNELS[stage]
    wrapper = _function_def(_QWEN3_DIR / "contract.py", f"qwen3_{stage}_host")
    call = next(
        node
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == func_name
    )
    assert all(isinstance(arg, ast.Name) for arg in call.args), (
        f"qwen3_{stage}_host must forward bare parameter names to {func_name}"
    )
    return tuple(arg.id for arg in call.args)


def _tiny_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=17,
    )


def _runtime_config() -> SimpleNamespace:
    return SimpleNamespace(
        max_batch_size=16,
        max_seq_len=2,
        page_size=128,
        vocab_pad_multiple=512,
        total_kv_pages=16,
    )


def test_registry_resolves_explicit_qwen3_14b_contract() -> None:
    contract = get_contract("qwen3", "14b")

    assert contract.model.family == "qwen3"
    assert contract.model.variant == "14b"
    assert sorted(contract.kernels) == ["decode", "decode_feedback", "decode_logits", "greedy_sample", "prefill"]
    assert contract.execution == {"prefill": ("prefill",), "decode": ("decode",)}
    assert contract.abi_fingerprint()


def test_registry_matches_qwen3_14b_model_config() -> None:
    model_config = SimpleNamespace(
        model_id="local-served-name",
        architecture="Qwen3ForCausalLM",
        architectures=("Qwen3ForCausalLM",),
        model_type="qwen3",
        vocab_size=151936,
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=40,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
    )

    contract = find_contract_for_model_config(model_config)

    assert contract.model.family == "qwen3"
    assert contract.model.variant == "14b"


def test_registry_matches_qwen3_14b_model_config_with_null_architectures() -> None:
    model_config = SimpleNamespace(
        model_id="local-served-name",
        architecture="Qwen3ForCausalLM",
        architectures=None,
        model_type="qwen3",
        vocab_size=151936,
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=40,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
    )

    contract = find_contract_for_model_config(model_config)

    assert contract.model.family == "qwen3"
    assert contract.model.variant == "14b"


@pytest.mark.skipif(not HAS_PYPTO, reason="load_kernels() imports the pypto kernels")
def test_loaded_kernel_modules_match_current_qwen3_files() -> None:
    contract = get_contract("qwen3", "14b")
    loaded = contract.load_kernels()
    model = _qwen3_14b_model()

    assert sorted(loaded.functions) == ["decode_feedback_fwd", "decode_fwd", "decode_logits", "greedy_sample_fwd", "prefill_fwd"]
    assert sorted(contract.kernels) == ["decode", "decode_feedback", "decode_logits", "greedy_sample", "prefill"]
    contract.validate_kernels(contract, loaded, model)


def test_contract_host_and_kernel_signatures_agree() -> None:
    """Check the positional serving ABI from its stage spec through the forwarded kernel call."""
    contract = get_contract("qwen3", "14b")

    for stage_name, stage in contract.kernels.items():
        declared = tuple(arg.name for arg in stage.args)
        host_params = _host_params(contract, stage_name)
        assert declared == host_params, f"{stage_name}: declared args vs host wrapper"

        wrapper = _function_def(_QWEN3_DIR / "contract.py", f"qwen3_{stage_name}_host")
        annotations = {"in": "pl.Tensor", "inout": "pl.InOut[pl.Tensor]", "out": "pl.Out[pl.Tensor]"}
        assert [ast.unparse(arg.annotation) for arg in wrapper.args.args] == [
            annotations[spec.direction] for spec in stage.args
        ]
        if stage_name != "greedy_sample":
            assert ast.unparse(wrapper.returns) == "None"
        forwarded = _host_call_args(stage_name)
        assert forwarded == host_params

        # Positional, so forwarded[i] binds kernel_params[i]: comparing the
        # names as tuples catches a swapped pair, which a multiset would not.
        renames = _HOST_TO_KERNEL_NAME.get(stage_name, {})
        expected = tuple(renames.get(name, name) for name in forwarded)
        assert expected == _kernel_params(stage_name), (
            f"{stage_name}: host wrapper forwarding vs kernel signature"
        )


def test_fused_attention_extern_abi() -> None:
    func = _function_def(_QWEN3_DIR / "paged_attention_cce.py", "paged_attention_rope_cce")
    assert tuple(arg.arg for arg in func.args.args) == (
        "block_table", "q_proj", "k_proj", "v_proj", "q_norm_w", "k_norm_w",
        "rope_cos", "rope_sin", "inv_rms_states", "slot_mapping", "seq_lens",
        "query", "key_cache", "value_cache", "workspace", "metadata", "out",
        "cache_row_offset", "batch_offset",
    )
    annotations = [ast.unparse(arg.annotation) for arg in func.args.args]
    assert annotations == (
        ["pl.Tensor"] * 11 + ["pl.InOut[pl.Tensor]"] * 5
        + ["pl.Out[pl.Tensor]"] + ["pl.Scalar[pl.INDEX]"] * 2
    )
    assert ast.unparse(func.returns) == "None"


def test_fused_attention_uses_standalone_rope_worker_count() -> None:
    decode_source = _REPO_ROOT / "models" / "qwen3_14b" / "decode_fwd.py"
    decode_tree = ast.parse(decode_source.read_text())
    rope_cores = next(
        node.value.value
        for node in decode_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "ROPE_CORES"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
    )

    kernel_dir = (
        _REPO_ROOT
        / "models"
        / "qwen3_14b"
        / "kernels"
        / "paged_attention_cce"
        / "kernel"
    )
    fai_body = (kernel_dir / "fai_body.hpp").read_text()
    assert f"constexpr uint32_t kQwenRopeCores = {rope_cores};" in fai_body
    # Match the lane guard and the guarded call, but NOT the call's trailing
    # arguments: regenerating the RoPE body can change the parameter list (e.g.
    # adding a dynamic-dim scalar), and that is a legitimate change this test
    # should not block. The arg mapping itself is covered by the static_assert
    # on the function-pointer type in fai_body.hpp.
    guarded_call = re.search(
        r"uint32_t rope_lane = block_idx \* 2 \+ sub_block_idx;\s*"
        r"if \(rope_lane < kQwenRopeCores\) \{\s*"
        r"qwen_rope_gen::rope_qkv\(",
        fai_body,
        flags=re.DOTALL,
    )
    assert guarded_call is not None

    # Anchor on the hand-written provenance banner, not on a generated
    # `const int64_t vNN = 32;` line -- SSA constants are renumbered by every
    # regeneration, so pinning one makes any regen look like a real failure.
    generated_rope = (kernel_dir / "rope_qkv_generated.hpp").read_text()
    assert f"// ROPE_CORES: {rope_cores}" in generated_rope, (
        "update the ROPE_CORES provenance banner in rope_qkv_generated.hpp's "
        "hand-written preamble when regenerating the specialized RoPE body"
    )


def test_compile_arg_builders_follow_loaded_stage_specs() -> None:
    contract = get_contract("qwen3", "14b")
    model_config = _tiny_model_config()
    runtime_config = _runtime_config()

    prefill_args = contract.kernels["prefill"].compile_args_builder(model_config, runtime_config)
    decode_args = contract.kernels["decode"].compile_args_builder(model_config, runtime_config)
    greedy_args = contract.kernels["greedy_sample"].compile_args_builder(model_config, runtime_config)

    assert len(prefill_args) == len(contract.kernels["prefill"].args)
    assert len(prefill_args) == len(_kernel_params("prefill"))
    assert prefill_args[0].shape == (32,)
    assert prefill_args[-1].shape == (16, 512)
    assert prefill_args[-1].dtype == torch.float32

    assert len(decode_args) == len(contract.kernels["decode"].args)
    assert len(decode_args) == len(_kernel_params("decode"))
    assert decode_args[0].shape == (2, 8)
    assert decode_args[-3].shape == (16, 512)
    assert decode_args[-2].shape == (16, 8)
    assert decode_args[-1].shape == (16, 8)

    assert [tuple(arg.shape) for arg in greedy_args] == [(16, 512), (16, 8)]
    assert len(greedy_args) == len(_kernel_params("greedy_sample"))


def _rope_qkv_function_body() -> str:
    path = (
        _REPO_ROOT / "models" / "qwen3_14b" / "kernels" / "paged_attention_cce"
        / "kernel" / "rope_qkv_generated.hpp"
    )
    src = path.read_text()
    start = src.index("static __aicore__ void rope_qkv(")
    depth, idx = 0, src.index("{", start)
    while True:
        if src[idx] == "{":
            depth += 1
        elif src[idx] == "}":
            depth -= 1
            if depth == 0:
                return src[start:idx + 1]
        idx += 1


_FLAG_RE = re.compile(r"(set_flag|wait_flag)\((\w+),\s*(\w+),\s*(\w+)\)")


def _flag_balance(text: str) -> tuple[Counter, Counter]:
    sets: Counter = Counter()
    waits: Counter = Counter()
    for kind, src_pipe, dst_pipe, event in _FLAG_RE.findall(text):
        (sets if kind == "set_flag" else waits)[(src_pipe, dst_pipe, event)] += 1
    return sets, waits


def test_generated_rope_every_feasible_path_is_sync_safe() -> None:
    """Every executable path through the guarded RoPE items must not deadlock.

    The generated body runs two guarded item blocks per pipeline iteration:
    ``if (item < NUM_KV_HEADS * batch) { ... }``. At the padded batch both
    guards are always true (max item id 127 < 128), so the skip path never runs
    today -- but a runtime batch < BATCH_PAD makes it live, and a skipped block
    owning a ``set_flag`` whose ``wait_flag`` still executes would hang the AIV.

    Model the feasible paths rather than asserting per-block balance: the two
    blocks handle items ``L`` and ``L + ROPE_CORES``, so the guard can only ever
    drop the *later* one. Executing block 1 without block 0 is unreachable, and
    a future codegen where block 0 legitimately hands a credit to block 1 must
    not be rejected. Simulate each reachable path in source order and require
    that no wait ever runs without an outstanding set, and that the epilogue
    drains every credit.
    """
    body = _rope_qkv_function_body()
    lines = body.split("\n")

    blocks: list[tuple[int, int]] = []
    for n, line in enumerate(lines):
        if not re.match(r"\s*if \(v\d+ < v\d+\) \{", line):
            continue
        depth = 0
        for end in range(n, len(lines)):
            depth += lines[end].count("{") - lines[end].count("}")
            if depth == 0 and end > n:
                blocks.append((n, end))
                break
    assert len(blocks) == 2, f"expected 2 guarded item blocks, found {len(blocks)}"

    def line_block(index: int) -> int | None:
        for b, (start, end) in enumerate(blocks):
            if start <= index <= end:
                return b
        return None

    # Reachable prefixes only: item L+ROPE_CORES cannot pass a guard that item L
    # failed, so {block 1 alone} is not a reachable state.
    for taken in ((), (0,), (0, 1)):
        credits: Counter = Counter()
        for index, line in enumerate(lines):
            owner = line_block(index)
            if owner is not None and owner not in taken:
                continue
            for kind, src_pipe, dst_pipe, event in _FLAG_RE.findall(line):
                key = (src_pipe, dst_pipe, event)
                if kind == "set_flag":
                    credits[key] += 1
                else:
                    assert credits[key] > 0, (
                        f"path {taken or '(no guarded block)'}: wait_flag{key} at "
                        f"generated line {index} has no outstanding set_flag -- "
                        f"this path would hang the AIV at a runtime batch < BATCH_PAD"
                    )
                    credits[key] -= 1
        outstanding = {k: v for k, v in credits.items() if v}
        assert not outstanding, (
            f"path {taken or '(no guarded block)'} leaves undrained sync credits "
            f"{outstanding}; the epilogue must consume exactly what the prologue set"
        )


def test_decode_contract_uses_dynamic_batch() -> None:
    """decode serves any public batch >= 1 from one compiled program.

    Every host-visible batch axis is the same ``BATCH`` dim (prefill uses it too,
    so the two stages no longer spell the same concept differently), and
    ``limits["batch"]`` is the padded pipeline WIDTH -- one decode row window --
    not a required exact value and no longer decode's ceiling.
    """
    contract = get_contract("qwen3", "14b")
    decode_args = {arg.name: arg.shape for arg in contract.kernels["decode"].args}

    assert contract.limits["batch"] == 16
    assert decode_args["seq_lens"] == ("BATCH",)
    assert decode_args["slot_mapping"] == ("BATCH",)
    assert decode_args["out"] == ("BATCH", "VOCAB")
    assert decode_args["sampled_ids_in"] == ("BATCH", "SAMPLED_IDS_PAD")
    assert decode_args["sampled_ids"] == ("BATCH", "SAMPLED_IDS_PAD")
    assert decode_args["next_hidden"] == ("BATCH", "H")

    # prefill already used a dynamic batch axis; decode must now name it the same.
    prefill_args = {arg.name: arg.shape for arg in contract.kernels["prefill"].args}
    assert prefill_args["seq_lens"] == ("BATCH",)

    # Compile-time dummies stay sized at the padded width -- they bound buffer
    # capacity, not the runtime shape.
    compile_args = contract.kernels["decode"].compile_args_builder(
        _tiny_model_config(),
        _runtime_config(),
    )
    assert compile_args[6].shape == (16,)
    assert compile_args[-1].shape == (16, 8)


@pytest.mark.parametrize("batch", [1, 2, 8, 15, 16, 17, 32, 33, 100])
def test_decode_contract_accepts_any_batch(batch: int) -> None:
    runtime = _runtime_config()
    runtime.max_batch_size = batch
    contract = get_contract("qwen3", "14b")
    # Must not raise at ANY batch: decode_fwd runs a batch above the padded width
    # as ceil(batch / batch_pad) row windows, so limits["batch"] bounds one window,
    # not the public batch.
    contract.kernels["decode"].compile_args_builder(_tiny_model_config(), runtime)


@pytest.mark.parametrize("batch", [0, -1])
def test_decode_contract_rejects_empty_batch(batch: int) -> None:
    runtime = _runtime_config()
    runtime.max_batch_size = batch
    contract = get_contract("qwen3", "14b")
    with pytest.raises(ValueError, match="max_batch_size"):
        contract.kernels["decode"].compile_args_builder(_tiny_model_config(), runtime)


@pytest.mark.parametrize("batch", [17, 32])
def test_prefill_and_greedy_sample_stay_capped_at_pad(batch: int) -> None:
    """Only decode chunks. The other two stages still bound the batch by the pad."""
    runtime = _runtime_config()
    runtime.max_batch_size = batch
    contract = get_contract("qwen3", "14b")
    for stage in ("prefill", "greedy_sample"):
        with pytest.raises(ValueError, match="max_batch_size"):
            contract.kernels[stage].compile_args_builder(_tiny_model_config(), runtime)


def test_runtime_arg_builders_follow_host_order() -> None:
    contract = get_contract("qwen3", "14b")
    static = SimpleNamespace(
        decode_weights={
            "decode_input_rms_weight": "input_rms_weight",
            "decode_wq": "wq",
            "decode_wk": "wk",
            "decode_wv": "wv",
            "decode_q_norm_weight": "q_norm_weight",
            "decode_k_norm_weight": "k_norm_weight",
            "decode_wo": "wo",
            "decode_w_gate": "w_gate",
            "decode_w_up": "w_up",
            "decode_w_down": "w_down",
            "decode_post_rms_weight": "post_rms_weight",
        },
        rope_cos="rope_cos",
        rope_sin="rope_sin",
        final_norm_weight="final_norm_weight",
        padded_lm_head_weight="lm_head",
        padded_embed_weight="embed",
    )
    prefill_inputs = SimpleNamespace(
        token_ids="token_ids",
        seq_lens="seq_lens",
        chunk_lens="chunk_lens",
        chunk_offsets="chunk_offsets",
        block_table="block_table",
        slot_mapping="slot_mapping",
    )
    decode_inputs = SimpleNamespace(
        seq_lens="seq_lens",
        block_table="block_table",
        slot_mapping="slot_mapping",
        logits="logits",
        token_ids="token_ids",
    )

    prefill_args = contract.kernels["prefill"].runtime_args_builder(
        prefill_inputs,
        static,
        k_cache="k_cache",
        v_cache="v_cache",
        logits="logits",
    )
    decode_args = contract.kernels["decode"].runtime_args_builder(
        decode_inputs,
        static,
        k_cache="k_cache",
        v_cache="v_cache",
        sampled_ids_buffer="sampled_ids",
        next_hidden_buffer="next_hidden",
    )

    assert prefill_args[:6] == ("token_ids", "seq_lens", "chunk_lens", "chunk_offsets", "input_rms_weight", "wq")
    assert prefill_args[-6:] == ("final_norm_weight", "lm_head", "embed", "k_cache", "v_cache", "logits")
    assert decode_args[:4] == ("input_rms_weight", "wq", "wk", "wv")
    assert decode_args[-7:] == ("embed", "token_ids", "k_cache", "v_cache", "logits", "sampled_ids", "next_hidden")


def test_prepare_weights_rejects_oversized_lm_head_vocab() -> None:
    contract = get_contract("qwen3", "14b")
    model = SimpleNamespace(
        lm_head=torch.zeros((5, 3)),
        embed_tokens=torch.zeros((4, 3)),
        layers=(),
        final_norm_weight=torch.ones(3),
    )

    with pytest.raises(ValueError, match=r"Model vocabulary size 5 exceeds"):
        contract.prepare_weights(model, lambda tensor: tensor, padded_vocab=4)


def test_prepare_weights_rejects_oversized_embedding_vocab() -> None:
    contract = get_contract("qwen3", "14b")
    model = SimpleNamespace(
        lm_head=torch.zeros((4, 3)),
        embed_tokens=torch.zeros((5, 3)),
        layers=(),
        final_norm_weight=torch.ones(3),
    )

    with pytest.raises(ValueError, match=r"Model embedding vocabulary size 5 exceeds"):
        contract.prepare_weights(model, lambda tensor: tensor, padded_vocab=4)


def test_prepare_weights_exports_stacked_decode_weights_once() -> None:
    contract = get_contract("qwen3", "14b")
    layer = SimpleNamespace(
        input_rms_weight=torch.ones(3),
        wq=torch.ones((3, 3)),
        wk=torch.ones((2, 3)),
        wv=torch.ones((2, 3)),
        q_norm_weight=torch.ones(2),
        k_norm_weight=torch.ones(2),
        wo=torch.ones((3, 3)),
        post_rms_weight=torch.ones(3),
        w_gate=torch.ones((4, 3)),
        w_up=torch.ones((4, 3)),
        w_down=torch.ones((3, 4)),
    )
    model = SimpleNamespace(
        lm_head=torch.zeros((4, 3)),
        embed_tokens=torch.zeros((4, 3)),
        layers=(layer,),
        final_norm_weight=torch.ones(3),
    )
    exported = []

    def export(tensor: torch.Tensor) -> torch.Tensor:
        exported.append(tensor)
        return tensor

    contract.prepare_weights(model, export, padded_vocab=5, release_layers=False)

    assert len(exported) == 14


def _qwen3_14b_model() -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=5120,
            intermediate_size=17408,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        ),
        runtime=SimpleNamespace(
            max_batch_size=16,
            max_seq_len=4096,
            page_size=128,
            vocab_pad_multiple=512,
            total_kv_pages=16,
        ),
    )


def test_feedback_stage_adds_an_independent_host_mirror(monkeypatch) -> None:
    contract = get_contract("qwen3", "14b")
    assert "device_token_feedback" in contract.capabilities
    decode = contract.kernels["decode"]
    feedback = contract.kernels["decode_feedback"]
    monkeypatch.setattr(sys.modules[contract.kernel_binder.__module__], "decode_feedback_fwd", object())
    assert feedback.args[:-1] == decode.args
    assert feedback.args[-1].name == "host_ids"
    assert feedback.args[-1].direction == "out"
    args = feedback.compile_args_builder(_tiny_model_config(), _runtime_config())
    assert len(args) == len(feedback.args) == 26
    assert args[-1].dtype == args[-3].dtype == torch.int32
    assert args[-1].shape == args[-3].shape
    assert args[-1] is not args[-3]
    assert tuple(inspect.signature(getattr(feedback.host_jit_fn, "_func", feedback.host_jit_fn)).parameters)[-1] == "host_ids"


def test_feedback_host_cache_directions_and_composed_entry_binding() -> None:
    contract = get_contract("qwen3", "14b")
    wrapper = _function_def(_QWEN3_DIR / "contract.py", "qwen3_decode_feedback_host")
    annotations = {arg.arg: ast.unparse(arg.annotation) for arg in wrapper.args.args}
    assert annotations["k_cache"] == annotations["v_cache"] == "pl.InOut[pl.Tensor]"
    binder = contract.kernel_binder
    contract_module = sys.modules[binder.__module__]
    previous = {name: getattr(contract_module, name)
                for name in ("prefill_fwd", "decode_fwd", "greedy_sample_fwd", "decode_feedback_fwd", "decode_logits")}
    try:
        feedback_entry = object()
        binder(prefill_fwd=object(), decode_fwd=object(), greedy_sample_fwd=object(),
               decode_feedback_fwd=feedback_entry)
        assert contract_module.decode_feedback_fwd is feedback_entry
        ordinary_entry = object()
        binder(prefill_fwd=object(), decode_fwd=ordinary_entry, greedy_sample_fwd=object())
        assert contract_module.decode_fwd is ordinary_entry
        assert contract_module.decode_feedback_fwd is None
        assert len(contract.kernels["decode"].compile_args_builder(_tiny_model_config(), _runtime_config())) == 25
        with pytest.raises(ValueError, match="single-L2 decode feedback binding"):
            contract.kernels["decode_feedback"].compile_args_builder(_tiny_model_config(), _runtime_config())
        # Rebinding the three-function ABI must not retain another loader's feedback entry.
        binder(prefill_fwd=object(), decode_fwd=object(), greedy_sample_fwd=object(), decode_feedback_fwd=None)
        with pytest.raises(ValueError, match="single-L2 decode feedback binding"):
            contract.kernels["decode_feedback"].runtime_args_builder(
                None, None, k_cache=None, v_cache=None, sampled_ids_buffer=None,
                next_hidden_buffer=None, host_ids_buffer=None,
            )
    finally:
        for name, value in previous.items():
            setattr(contract_module, name, value)


@pytest.mark.skipif(not HAS_PYPTO, reason="feedback codegen requires a real PyPTO installation")
@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize("entry", ["typed", "contract"])
def test_feedback_compiles_to_one_chip_submission(monkeypatch, tmp_path, runtime, entry) -> None:
    import json

    from golden.runner import _strip_ssa_suffix
    from pypto import CacheConfig
    from pypto.ir.distributed_compiled_program import DistributedConfig
    from pypto.runtime import RunConfig
    from pypto.pypto_core import passes

    contract = get_contract("qwen3", "14b")
    loaded = contract.load_kernels()
    module = sys.modules[loaded.functions["decode_feedback_fwd"]._func.__module__]
    previous_graph = module.USE_LAYER_GRAPH
    binder_module = sys.modules[contract.kernel_binder.__module__]
    previous_bindings = {name: getattr(binder_module, name) for name in loaded.functions}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("pypto.jit.decorator.find_ptoas_binary", lambda: Path("cpu-ptoas-leaf"))
    monkeypatch.setattr("pypto.backend.pto_backend._compile_pto_module",
                        lambda *_args, **_kwargs: '__global__ AICORE void cpu_external_tool_leaf() {}')
    config = RunConfig(codegen_only=True, cache_config=CacheConfig(enabled=False),
                       distributed_config=DistributedConfig(runtime=runtime, device_ids=[0]))
    try:
        module.configure_layer_graph(runtime == "host_build_graph")
        with passes.PassContext([], runtime=passes.runtime_kind_from_name(runtime)):
            if entry == "typed":
                compiled = module.qwen3_decode_feedback_host.compile(config=config)
            else:
                contract.kernel_binder(**loaded.functions)
                model = _qwen3_14b_model()
                with torch.device("meta"):
                    args = contract.kernels["decode_feedback"].compile_args_builder(model.config, model.runtime)
                compiled = contract.kernels["decode_feedback"].host_jit_fn.compile(*args, config=config)
        root = Path(compiled.output_dir)
        meta = json.loads((root / "distributed_meta.json").read_text())
        assert len(meta["params"]) == 26
        directions = {_strip_ssa_suffix(p["name"]): p["direction"] for p in meta["params"]}
        assert directions["k_cache"] == directions["v_cache"] == "InOut"
        assert directions["host_ids"] == "Out"
        host_ids = next(p for p in meta["params"] if _strip_ssa_suffix(p["name"]) == "host_ids")
        assert host_ids["shape"] == [-1, module.SAMPLED_IDS_PAD]
        assert [p.name for p in (root / "next_levels").iterdir() if p.is_dir()] == ["decode_feedback_fwd"]
        host = _function_def(root / "orchestration" / "host_orch.py", "qwen3_decode_feedback_host")
        submits = [
            call for call in ast.walk(host)
            if isinstance(call, ast.Call) and ast.unparse(call.func) in {"_submit_chip", "orch.submit_next_level"}
        ]
        assert len(submits) == 1
        submit = submits[0]
        # Older PyPTO passes the worker as the fifth argument to _submit_chip.
        if ast.unparse(submit.func) == "_submit_chip" and len(submit.args) == 5:
            worker = submit.args[4]
        else:
            (worker,) = [kw.value for kw in submit.keywords if kw.arg == "worker"]
        assert ast.literal_eval(worker) == 0
        has_graph = any("rt_submit_graph(" in p.read_text()
                        for p in (root / "next_levels").rglob("orchestration/*.cpp"))
        assert has_graph == (runtime == "host_build_graph")
        has_root_prestage = any(".set_prestage_roots(true);" in p.read_text()
                               for p in (root / "next_levels").rglob("orchestration/*.cpp"))
        assert has_root_prestage == (runtime == "host_build_graph")
    finally:
        module.configure_layer_graph(previous_graph)
        for name, value in previous_bindings.items():
            setattr(binder_module, name, value)


@pytest.mark.parametrize("mirror", ["correct", "omitted", "before_sampling", "ordinary", "embedding", "padding"])
def test_decode_replays_validate_composed_sampling_order(mirror) -> None:
    # A standalone copy test cannot detect a copy before sampling or a dropped copy.
    source = _QWEN3_DIR / "decode_fwd.py"
    namespace = {"torch": torch}
    for name in ("_validate_decode_observation", "_run_decode_replays"):
        function = _function_def(source, name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    logits = torch.empty((1, 2), dtype=torch.float32)
    sampled = torch.empty((1, 16), dtype=torch.int32)
    host = torch.empty_like(sampled)
    hidden = torch.empty((1, 1))
    args = [torch.tensor([[2.0], [3.0]]), torch.tensor([[1]]), torch.zeros(1), torch.zeros(1), logits, sampled, hidden]
    if mirror not in ("ordinary", "embedding", "padding"):
        args.append(host)

    def dispatch(*args, config):
        if mirror == "before_sampling":
            host.copy_(sampled)
        logits.copy_(torch.tensor([[0.0, 1.0]]))
        hidden.fill_(2 if mirror == "embedding" else 3)
        sampled.fill_(1 if mirror == "padding" else 0)
        sampled[:, 0] = 1
        if mirror == "correct":
            host.copy_(sampled)

    replay = namespace["_run_decode_replays"]
    if mirror in ("omitted", "before_sampling"):
        with pytest.raises(AssertionError, match="Host token mirror differs"):
            replay(dispatch, args, None, 2, False, True)
    elif mirror in ("embedding", "padding"):
        with pytest.raises(AssertionError, match="token embedding" if mirror == "embedding" else "padding"):
            replay(dispatch, args, None, 2, False)
    elif mirror == "ordinary":
        assert len(replay(dispatch, args, None, 2, False)) == 2
    else:
        assert len(replay(dispatch, args, None, 2, False, True)) == 2


@pytest.mark.parametrize("mirror", ["correct", "omitted", "before_sampling"])
def test_default_feedback_comparison_rejects_missing_or_early_mirror(mirror):
    source = _QWEN3_DIR / "decode_fwd.py"
    namespace = {"torch": torch}
    for name in ("_validate_decode_observation", "_compare_feedback_ids"):
        function = _function_def(source, name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    sampled = torch.full((1, 16), 1, dtype=torch.int32)
    host = sampled.clone() if mirror == "correct" else torch.full_like(sampled, -2 if mirror == "omitted" else -1)
    outputs = {"out": torch.tensor([[0.0, 1.0]]), "sampled_ids_out": sampled, "host_ids": host}
    passed, _ = namespace["_compare_feedback_ids"](
        host, sampled, actual_outputs=outputs, expected_outputs=outputs,
    )
    assert passed == (mirror == "correct")


def test_default_feedback_validation_uploads_device_sentinels():
    function = _function_def(_QWEN3_DIR / "decode_fwd.py", "_feedback_validation_host")
    annotations = {arg.arg: ast.unparse(arg.annotation) for arg in function.args.args}
    assert annotations["sampled_ids_out"] == annotations["host_ids"] == "pl.InOut[pl.Tensor]"


@pytest.mark.parametrize("batch", [1, 16, 17])
def test_logits_only_compile_contract(batch):
    contract = get_contract("qwen3", "14b")
    stage = contract.kernels["decode_logits"]
    runtime = _runtime_config()
    runtime.max_batch_size = batch
    with torch.device("meta"):
        values = stage.compile_args_builder(_tiny_model_config(), runtime)
    assert len(values) == len(stage.args) == 24
    assert "sampled_ids" not in [arg.name for arg in stage.args]
    assert values[-2].shape[0] == values[-1].shape[0] == batch
    assert [arg.name for arg in stage.args if arg.direction == "inout"] == ["k_cache", "v_cache"]
    assert [(arg.name, arg.direction) for arg in stage.args[-2:]] == [("out", "out"), ("next_hidden", "out")]
    assert len(contract.kernels["decode"].args) == 25
    assert len(contract.kernels["decode_feedback"].args) == 26


def test_logits_only_runtime_arguments_use_the_public_order(monkeypatch):
    contract = get_contract("qwen3", "14b")
    stage = contract.kernels["decode_logits"]
    monkeypatch.setattr(sys.modules[contract.kernel_binder.__module__], "decode_logits", object())
    weights = {name: object() for name in (
        "decode_input_rms_weight", "decode_wq", "decode_wk", "decode_wv",
        "decode_q_norm_weight", "decode_k_norm_weight", "decode_wo",
        "decode_w_gate", "decode_w_up", "decode_w_down", "decode_post_rms_weight",
    )}
    inputs = SimpleNamespace(**{name: object() for name in ("seq_lens", "block_table", "slot_mapping", "token_ids", "logits")})
    static = SimpleNamespace(
        decode_weights=weights, rope_cos=object(), rope_sin=object(),
        final_norm_weight=object(), padded_lm_head_weight=object(), padded_embed_weight=object(),
    )
    k_cache, v_cache, next_hidden = object(), object(), object()
    args = stage.runtime_args_builder(inputs, static, k_cache=k_cache, v_cache=v_cache, next_hidden_buffer=next_hidden)
    expected = {
        **{name.removeprefix("decode_"): value for name, value in weights.items()},
        "seq_lens": inputs.seq_lens, "block_table": inputs.block_table, "slot_mapping": inputs.slot_mapping,
        "rope_cos": static.rope_cos, "rope_sin": static.rope_sin,
        "final_norm_weight": static.final_norm_weight, "lm_head_weight": static.padded_lm_head_weight,
        "embed_weight": static.padded_embed_weight, "sampled_ids_in": inputs.token_ids,
        "k_cache": k_cache, "v_cache": v_cache, "out": inputs.logits, "next_hidden": next_hidden,
    }
    assert args == tuple(expected[arg.name] for arg in stage.args)


def test_logits_binding_is_cleared_when_rebinding_ordinary_entries(monkeypatch):
    contract = get_contract("qwen3", "14b")
    module = sys.modules[contract.kernel_binder.__module__]
    for name in ("prefill_fwd", "decode_fwd", "decode_logits", "greedy_sample_fwd", "decode_feedback_fwd"):
        monkeypatch.setattr(module, name, getattr(module, name))
    entry = object()
    ordinary = dict(prefill_fwd=object(), decode_fwd=object(), greedy_sample_fwd=object())
    contract.kernel_binder(**ordinary, decode_logits=entry)
    assert module.decode_logits is entry
    contract.kernel_binder(**ordinary)
    assert module.decode_logits is None
    with pytest.raises(ValueError, match="requires a decode_logits binding"):
        contract.kernels["decode_logits"].runtime_args_builder(
            None, None, k_cache=None, v_cache=None, next_hidden_buffer=None,
        )
