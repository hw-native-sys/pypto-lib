// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/hc_scale.hpp>
#include <dsv41_k7/mla_local_contract.hpp>

#include "reuse_attention.hpp"
namespace dsv41_k7::runtime::reuse {
using QBPipe = TPipe<C2V, Direction::DIR_C2V, 4096, 2, 2, true>;
#include "reuse_projection_hc.hpp"
#include "reuse_projection_cube.hpp"
#include "reuse_projection_vector.hpp"
} // namespace dsv41_k7::runtime::reuse
