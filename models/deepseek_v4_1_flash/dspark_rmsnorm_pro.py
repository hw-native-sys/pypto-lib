# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PTO Pro RMSNorm for the DSpark context projection."""

import pypto_pro.language as pro

WIDTH = 5120
EPS = 1e-6
BF16_ROW_BYTES = WIDTH * 2
FP32_ROW_BYTES = WIDTH * 4


@pro.jit(arch="3510", auto_mutex=True)
def dspark_rmsnorm_pro(
    source: pro.Ptr[pro.DT_BF16],
    weight: pro.Ptr[pro.DT_BF16],
    output: pro.Ptr[pro.DT_BF16],
    rows: pro.DT_INT32,
    worker: pro.DT_INT32,
    workers: pro.DT_INT32,
):
    """Normalize the live BF16 rows assigned to one AIV worker."""
    bf16_row = pro.TileType(shape=[1, WIDTH], dtype=pro.DT_BF16, target_memory=pro.MemorySpace.Vec)
    fp32_row = pro.TileType(shape=[1, WIDTH], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
    fp32_scalar = pro.TileType(shape=[8, 1], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec, layout=pro.DN)
    bf16 = pro.make_tile_group(type=bf16_row, addrs=0, mutex_ids=[0])
    gain = pro.make_tile_group(type=fp32_row, addrs=BF16_ROW_BYTES, mutex_ids=[1])
    value = pro.make_tile_group(type=fp32_row, addrs=BF16_ROW_BYTES + FP32_ROW_BYTES, mutex_ids=[2])
    square = pro.make_tile_group(type=fp32_row, addrs=BF16_ROW_BYTES + 2 * FP32_ROW_BYTES, mutex_ids=[3])
    scratch = pro.make_tile_group(type=fp32_row, addrs=BF16_ROW_BYTES + 3 * FP32_ROW_BYTES, mutex_ids=[4])
    variance = pro.make_tile_group(type=fp32_scalar, addrs=BF16_ROW_BYTES + 4 * FP32_ROW_BYTES, mutex_ids=[5])

    with pro.section_vector():
        x = pro.make_tensor(source, [rows, WIDTH])
        gamma = pro.make_tensor(weight, [1, WIDTH])
        y = pro.make_tensor(output, [rows, WIDTH])
        bf16_tile = bf16.current()
        gain_tile = gain.current()
        value_tile = value.current()
        square_tile = square.current()
        scratch_tile = scratch.current()
        variance_tile = variance.current()
        scalar_tile = pro.reinterpret(variance_tile, shape=[1, 8], layout=pro.ND)
        pro.set_validshape(variance_tile, [1, 1])
        pro.set_validshape(scalar_tile, [1, 1])
        pro.load(bf16_tile, gamma, [0, 0])
        pro.cast(gain_tile, bf16_tile)
        for row in pro.range(worker, rows, workers):
            pro.load(bf16_tile, x, [row, 0])
            pro.cast(value_tile, bf16_tile)
            pro.mul(square_tile, value_tile, value_tile)
            pro.sum(variance_tile, square_tile, scratch_tile)
            pro.muls(scalar_tile, scalar_tile, 1.0 / WIDTH)
            pro.adds(scalar_tile, scalar_tile, EPS)
            pro.rsqrt(scalar_tile, scalar_tile)
            pro.expand_mul(square_tile, value_tile, variance_tile)
            pro.mul(value_tile, square_tile, gain_tile)
            pro.cast(bf16_tile, value_tile, mode=pro.RoundMode.CAST_RINT)
            pro.store(y, bf16_tile, [row, 0])


def _check(device_id):
    import torch
    import torch_npu  # noqa: F401

    device = f"npu:{device_id}"
    torch.npu.set_device(device)
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(WIDTH, generator=generator).bfloat16()
    for capacity, rows, workers in ((1, 1, 1), (8, 5, 3), (129, 129, 4)):
        x = torch.randn(capacity, WIDTH, generator=generator).bfloat16()
        if rows > 1:
            x[0].zero_()
            x[1] *= 1e-4
        expected = torch.full_like(x, -7)
        live = x[:rows].float()
        inverse = torch.rsqrt(live.square().mean(dim=-1, keepdim=True) + EPS)
        expected[:rows] = (live * inverse * weight.float()).bfloat16()

        source = x.to(device)
        gamma = weight.to(device)
        output = torch.full_like(source, -7)
        for worker in range(workers):
            dspark_rmsnorm_pro[1](source, gamma, output, rows, worker, workers)
        actual = output.cpu()
        torch.testing.assert_close(actual[:rows], expected[:rows], rtol=2**-7, atol=1e-6)
        torch.testing.assert_close(actual[rows:], expected[rows:], rtol=0, atol=0)
        print(f"PTO Pro RMSNorm passed: {rows} live rows, capacity {capacity}, {workers} workers")


if __name__ == "__main__":
    import argparse
    import shutil
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build or check the DSpark PTO Pro RMSNorm on A5")
    parser.add_argument("--emit", type=Path, help="export generated device source and PTO Pro headers to this directory")
    parser.add_argument("-d", "--device", type=int)
    args = parser.parse_args()
    if args.emit is not None:
        import pypto_pro

        compiled = dspark_rmsnorm_pro._compile_for_key()
        bundled = Path(__file__).with_name("kernels") / "dspark_rmsnorm_pro"
        if args.emit.resolve() != bundled.resolve():
            headers = Path(pypto_pro.__file__).with_name("include")
            shutil.copytree(headers, args.emit, dirs_exist_ok=True)
            shutil.copy(bundled / "dspark_rmsnorm_pro_generated.h", args.emit)
        source = args.emit / "kernel.cpp"
        shutil.copyfile(Path(compiled.build_dir, "kernel.cpp"), source)
        print(source.resolve())
    elif args.device is None:
        parser.error("--device is required for on-device validation")
    else:
        _check(args.device)
