#pragma once

#include <dsv41_k7/mla_local_contract.hpp>

// Named output-projection phase seam. The implementation remains in
// reuse_s8.hpp so the v56 call ABI and instruction layout stay unchanged.
namespace dsv41_k7::runtime::reuse {
enum class ReuseOutProjectionPhase : uint8_t { OaQuantize, ObProject, Publish };
static_assert(ReuseMlaContract::Geometry::ob_width == 160);
}
