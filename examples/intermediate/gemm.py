# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""GEMM — tiled matrix multiply with M/N/K blocking.

    C[m, n] = A[m, k] @ B[k, n]

M and N are tiled across core-groups via nested pl.parallel; K is reduced with
pl.matmul on the first K-tile then pl.matmul_acc over the rest. FP32 in/out.
"""
import pypto.language as pl

M = 256         # total rows of A / C
N = 256         # total cols of B / C
K = 256         # total cols of A / rows of B
M_TILE = 64     # tile size along M dimension
N_TILE = 64     # tile size along N dimension
K_TILE = 64     # tile size along K dimension (reduction)


@pl.jit
def gemm(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
):
    for mb in pl.parallel(0, M, M_TILE):
        for nb in pl.parallel(0, N, N_TILE):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="gemm_tile"):
                acc = pl.create_tensor([M_TILE, N_TILE], dtype=pl.FP32)
                for kb in pl.range(K // K_TILE):
                    k0 = kb * K_TILE
                    tile_a = a[mb : mb + M_TILE, k0 : k0 + K_TILE]
                    tile_b = b[k0 : k0 + K_TILE, nb : nb + N_TILE]
                    acc = pl.matmul_acc(acc, tile_a, tile_b, init_cond=(kb == 0))
                c[mb : mb + M_TILE, nb : nb + N_TILE] = acc
    return c


def build_tensor_specs(
    m: int = M,
    n: int = N,
    k: int = K,
):
    import torch
    from golden import TensorSpec

    return [
        TensorSpec("a", [m, k], torch.float32, init_value=torch.randn),
        TensorSpec("b", [k, n], torch.float32, init_value=torch.randn),
        TensorSpec("c", [m, n], torch.float32),
    ]


def golden_gemm(tensors):
    tensors["c"][:] = tensors["a"] @ tensors["b"]


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()

    result = run(
        fn=gemm,
        specs=build_tensor_specs(),
        golden_fn=golden_gemm,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
