# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cube-only Gated DeltaNet triangular inverse with FP32 accumulators and FP16 operands."""
import pypto.language as pl
import torch

from models.qwen3_8_27b_w8a8.chunk_cumsum import cumsum_ref
from models.qwen3_8_27b_w8a8.config import QWEN3_8_27B
from models.qwen3_8_27b_w8a8.delta_rule_reference import solve_tril_ref
from models.qwen3_8_27b_w8a8.reference import REF_DTYPE, frob_ok, make_inputs
from models.qwen3_8_27b_w8a8.scaled_dot_kkt import CHUNK_TILE, kkt_ref

# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")                 # tokens

# model config
H = QWEN3_8_27B.linear_num_value_heads      # value heads
HG = QWEN3_8_27B.linear_num_key_heads       # QK heads; H // HG value heads share one
D = QWEN3_8_27B.linear_value_head_dim       # head dimension; unused here, drawn inputs match the pipeline

# tiling
A_WIDTH = H * CHUNK_TILE
BLOCK_TILE = 16         # diagonal inversion tile
MERGE_LEVELS = (CHUNK_TILE // BLOCK_TILE).bit_length() - 1

# validation
# One chunk, the cross-chunk recurrence, then eight chunks. The token count must be a
# multiple of CHUNK_TILE.
DEFAULT_CASES = (128, 256, 1024)
EXACT_INPUT_CASES = ("bidiagonal", "ones", "block-ones")
INPUT_CASES = ("random", "correlated", *EXACT_INPUT_CASES)
BENCH_SEQ = 8192        # prefill tokens, selected explicitly with --seq-len


# Diagonal doubling and pairwise merges require power-of-two tile sizes.
if BLOCK_TILE & (BLOCK_TILE - 1) or CHUNK_TILE & (CHUNK_TILE - 1) or not 4 <= BLOCK_TILE < CHUNK_TILE:
    raise ValueError(f"Expected power-of-two tiles with 4 <= {BLOCK_TILE} < {CHUNK_TILE}")
ND_IN = BLOCK_TILE.bit_length() - 2          # X updates for (I + A_diag)^-1


def build_kernel(heads: int = H, *, inline: bool = False):
    A_WIDTH = heads * CHUNK_TILE

    @(pl.jit.inline if inline else pl.jit)
    def _gdn_solve_tril(
        a_in: pl.Tensor[[T_DYN, heads, CHUNK_TILE], pl.FP16],
        neg_eye_block: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        t_out: pl.Out[pl.Tensor[[T_DYN, heads, CHUNK_TILE], pl.FP16]],
    ):
        """Invert I + A per chunk and head, with A strictly lower triangular."""
        a_in.bind_dynamic(0, T_DYN)
        t_out.bind_dynamic(0, T_DYN)
        t_dim = pl.tensor.dim(a_in, 0)
        chunks = t_dim // CHUNK_TILE
        workers = pl.min(chunks, pl.cast(pl.system.available_cluster_count(), pl.INDEX))
        a_flat = pl.reshape(a_in, [t_dim, A_WIDTH])
        t_flat = pl.reshape(t_out, [t_dim, A_WIDTH])
        inverse = pl.create_tensor([t_dim, A_WIDTH], dtype=pl.FP16)

        for worker in pl.spmd(workers, name_hint="solve_diag"):
            neg_eye = pl.tile.load(neg_eye_block, [0, 0], [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat)
            neg_left = pl.tile.move(neg_eye, pl.Mem.Left)
            neg_right = pl.tile.move(neg_eye, pl.Mem.Right)
            stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for chunk in pl.range(worker, chunks, stride):
                t0 = chunk * CHUNK_TILE
                for hh in pl.range(heads):
                    col = hh * CHUNK_TILE
                    for b0 in pl.range(0, CHUNK_TILE, BLOCK_TILE):
                        row0 = t0 + b0
                        col0 = col + b0
                        block = pl.tile.load(a_flat, [row0, col0], [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat)
                        block_left = pl.tile.move(block, pl.Mem.Left)
                        block_right = pl.tile.move(block, pl.Mem.Right)

                        # Seed X = I - A_diag with (-I) @ (-I) + (-I) @ A_diag.
                        x = pl.tile.matmul(neg_left, neg_right)
                        x = pl.tile.matmul_acc(x, neg_left, block_right)
                        y = pl.tile.matmul(block_left, block_right)
                        for _ in pl.unroll(ND_IN - 1):
                            x_mat = pl.tile.extract(x, 0, 0, [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat, dtype=pl.FP16)
                            x_left = pl.tile.move(x_mat, pl.Mem.Left)
                            y_mat = pl.tile.extract(y, 0, 0, [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat, dtype=pl.FP16)
                            y_right = pl.tile.move(y_mat, pl.Mem.Right)
                            x = pl.tile.matmul_acc(x, x_left, y_right)
                            y_left = pl.tile.move(y_mat, pl.Mem.Left)
                            y = pl.tile.matmul(y_left, y_right)
                        x_mat = pl.tile.extract(x, 0, 0, [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat, dtype=pl.FP16)
                        x_left = pl.tile.move(x_mat, pl.Mem.Left)
                        y_mat = pl.tile.extract(y, 0, 0, [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat, dtype=pl.FP16)
                        y_right = pl.tile.move(y_mat, pl.Mem.Right)
                        x = pl.tile.matmul_acc(x, x_left, y_right)

                        # Refine the inverse with X @ (2I - (I + A_diag) @ X).
                        x_mat = pl.tile.extract(x, 0, 0, [BLOCK_TILE, BLOCK_TILE], target_memory=pl.Mem.Mat, dtype=pl.FP16)
                        x_left = pl.tile.move(x_mat, pl.Mem.Left)
                        x_right = pl.tile.move(x_mat, pl.Mem.Right)
                        neg_block = pl.tile.matmul(neg_left, block_right)
                        neg_mat = pl.tile.assemble(block, neg_block, [0, 0])
                        neg_block_left = pl.tile.move(neg_mat, pl.Mem.Left)
                        residual = pl.tile.matmul(neg_left, neg_right)
                        residual = pl.tile.matmul_acc(residual, neg_left, neg_right)
                        residual = pl.tile.matmul_acc(residual, neg_left, x_right)
                        residual = pl.tile.matmul_acc(residual, neg_block_left, x_right)
                        residual_mat = pl.tile.assemble(neg_mat, residual, [0, 0])
                        residual_right = pl.tile.move(residual_mat, pl.Mem.Right)
                        x = pl.tile.matmul(x_left, residual_right)
                        pl.tile.store(x, [row0, col0], inverse)
                        pl.tile.store(x, [row0, col0], t_flat)

        # The lower-left quadrant of each pair is inv_bottom @ (-A21) @ inv_top.
        for level in pl.unroll(MERGE_LEVELS):
            merge_tile = BLOCK_TILE << level
            for worker in pl.spmd(workers, name_hint="solve_merge"):
                merge_neg_eye = pl.tile.load(neg_eye_block, [0, 0], [merge_tile, merge_tile], target_memory=pl.Mem.Mat)
                merge_neg_left = pl.tile.move(merge_neg_eye, pl.Mem.Left)
                zero = pl.tile.load(neg_eye_block, [0, merge_tile], [merge_tile, merge_tile], target_memory=pl.Mem.Mat)
                zero_right = pl.tile.move(zero, pl.Mem.Right)
                upper = pl.tile.matmul(merge_neg_left, zero_right)
                stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
                for chunk in pl.range(worker, chunks, stride):
                    t0 = chunk * CHUNK_TILE
                    for hh in pl.range(heads):
                        col = hh * CHUNK_TILE
                        for b0 in pl.range(0, CHUNK_TILE, 2 * merge_tile):
                            row0 = t0 + b0
                            col0 = col + b0
                            row1 = row0 + merge_tile
                            col1 = col0 + merge_tile
                            off_diag = pl.tile.load(a_flat, [row1, col0], [merge_tile, merge_tile], target_memory=pl.Mem.Mat)
                            off_right = pl.tile.move(off_diag, pl.Mem.Right)
                            neg_off = pl.tile.matmul(merge_neg_left, off_right)
                            neg_off_mat = pl.tile.assemble(off_diag, neg_off, [0, 0])
                            neg_off_right = pl.tile.move(neg_off_mat, pl.Mem.Right)
                            bottom = pl.tile.load(inverse, [row1, col1], [merge_tile, merge_tile], target_memory=pl.Mem.Mat)
                            bottom_left = pl.tile.move(bottom, pl.Mem.Left)
                            product = pl.tile.matmul(bottom_left, neg_off_right)
                            product_mat = pl.tile.assemble(neg_off_mat, product, [0, 0])
                            product_left = pl.tile.move(product_mat, pl.Mem.Left)
                            top = pl.tile.load(inverse, [row0, col0], [merge_tile, merge_tile], target_memory=pl.Mem.Mat)
                            top_right = pl.tile.move(top, pl.Mem.Right)
                            lower = pl.tile.matmul(product_left, top_right)
                            if level < MERGE_LEVELS - 1:
                                pl.tile.store(upper, [row0, col1], inverse)
                                pl.tile.store(lower, [row1, col0], inverse)
                            pl.tile.store(upper, [row0, col1], t_flat)
                            pl.tile.store(lower, [row1, col0], t_flat)
        return t_out

    return _gdn_solve_tril


gdn_solve_tril = build_kernel(inline=True)
gdn_solve_tril_test = build_kernel()


def neg_eye_block(chunk: int):
    """The negative chunk identity shared by diagonal inversion and recursive merges."""
    return -torch.eye(chunk, dtype=torch.float16)


_INPUTS: dict = {}


def _bidiagonal_input(t: int) -> torch.Tensor:
    """Signed subdiagonal chains with an exactly representable inverse."""
    chunks = t // CHUNK_TILE
    generator = torch.Generator().manual_seed(42)
    signs = torch.randint(0, 2, (chunks, H, CHUNK_TILE - 1), generator=generator)
    subdiagonal = (2 * signs - 1).to(torch.float16)
    # Each cross-tile link halves the chain product. Head 0 has an identity inverse.
    subdiagonal[..., BLOCK_TILE - 1 :: BLOCK_TILE] *= 0.5
    subdiagonal[:, 0, :] = 0
    blocks = torch.diag_embed(subdiagonal, offset=-1)
    return blocks.transpose(1, 2).reshape(t, H, CHUNK_TILE)


def _ones_input(t: int, block_size: int) -> torch.Tensor:
    """Strictly lower triangular ones within each diagonal block."""
    row = torch.arange(CHUNK_TILE)[:, None]
    col = row.T
    in_block = row // block_size == col // block_size
    matrix = ((row > col) & in_block).to(torch.float16)
    return matrix[:, None, :].repeat(t // CHUNK_TILE, H, 1)


def _inputs(t: int, input_case: str = "random") -> dict:
    """Validation inputs cached by case and token extent."""
    if input_case not in INPUT_CASES:
        raise ValueError(f"unknown solve input case: {input_case}")
    key = (t, input_case)
    if key not in _INPUTS:
        if input_case == "correlated":
            rows = torch.arange(CHUNK_TILE, dtype=REF_DTYPE)
            lag = rows[:, None] - rows[None, :]
            decay = torch.linspace(0.001, 0.08, H, dtype=REF_DTYPE)[:, None, None]
            beta = torch.linspace(0.5, 0.99, H, dtype=REF_DTYPE)[:, None, None]
            a = beta * torch.exp(-decay * lag)
            a = torch.where(lag > 0, a, 0.0).permute(1, 0, 2)
            a = a.repeat(t // CHUNK_TILE, 1, 1).to(torch.float16)
            _INPUTS[key] = {"a16": a}
        elif input_case == "bidiagonal":
            _INPUTS[key] = {"a16": _bidiagonal_input(t)}
        elif input_case in ("ones", "block-ones"):
            block_size = CHUNK_TILE if input_case == "ones" else BLOCK_TILE
            _INPUTS[key] = {"a16": _ones_input(t, block_size)}
        else:
            st = make_inputs(t, H, D, HG)
            g_sum = cumsum_ref(st["g"], CHUNK_TILE)
            st["a16"] = kkt_ref(st["k"], st["beta"], g_sum, CHUNK_TILE).to(torch.float16)
            _INPUTS[key] = st
    return _INPUTS[key]


def build_tensor_specs(t: int = BENCH_SEQ, input_case: str = "random"):
    from golden import TensorSpec

    def draw(key, transform=None):
        def make():
            value = _inputs(t, input_case)[key]
            return transform(value) if transform is not None else value

        return make

    eye_shape = [CHUNK_TILE, CHUNK_TILE]
    return [
        TensorSpec("a_in", [t, H, CHUNK_TILE], torch.float16,
                   init_value=draw("a16")),
        TensorSpec("neg_eye_block", eye_shape, torch.float16, init_value=lambda: neg_eye_block(CHUNK_TILE)),
        TensorSpec("t_out", [t, H, CHUNK_TILE], torch.float16),
    ]


def golden_gdn_solve_tril(tensors):
    chunk = tensors["a_in"].shape[-1]
    tensors["t_out"].copy_(solve_tril_ref(tensors["a_in"], chunk))


def _compare_inverse(actual: torch.Tensor, expected: torch.Tensor, **kwargs) -> tuple[bool, str]:
    """Check the exact diagonal and upper triangle and the full inverse's accuracy."""
    from golden import ratio_allclose

    chunk = actual.shape[-1]
    blocks = actual.reshape(-1, chunk, H, chunk).transpose(1, 2)
    upper = torch.triu(blocks)
    identity = torch.eye(chunk, dtype=actual.dtype, device=actual.device)
    exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
    ok, detail = exact(upper, identity.expand_as(upper), **kwargs)
    if not ok:
        return False, f"    expected ones on the diagonal and zeros above it\n{detail}"
    return frob_ok(ftol=5e-4, pct_thd=0.0)(actual, expected, **kwargs)


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None, help="one shape instead of DEFAULT_CASES")
    parser.add_argument("--input-case", choices=INPUT_CASES, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    if args.seq_len:
        cases = [(args.input_case or "random", args.seq_len)]
    elif args.input_case:
        cases = [(args.input_case, t) for t in DEFAULT_CASES]
    else:
        cases = [("random", t) for t in DEFAULT_CASES]
        cases.extend((case, 256) for case in ("correlated", *EXACT_INPUT_CASES))
    if args.seq_len and args.seq_len % CHUNK_TILE:
        parser.error(f"--seq-len must be a multiple of CHUNK_TILE={CHUNK_TILE}")
    if len(cases) > 1 and (args.golden_data or args.runtime_dir):
        parser.error("--golden-data and --runtime-dir carry one shape; name it with --seq-len")

    exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
    for input_case, t in cases:
        print(f"[case] solve_tril {input_case} T={t}", flush=True)
        compare = exact if input_case in EXACT_INPUT_CASES else _compare_inverse
        result = run(
            fn=gdn_solve_tril_test,
            specs=build_tensor_specs(t=t, input_case=input_case),
            golden_fn=golden_gdn_solve_tril,
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
            compare_fn={"t_out": compare},
        )
        if not result.passed:
            if result.error:
                print(result.error)
            # Stop at the first failure: one device failure poisons the chip run lane, so
            # every later case in this process reports a failure it did not cause.
            raise SystemExit(f"FAILED {input_case} at T={t}")
