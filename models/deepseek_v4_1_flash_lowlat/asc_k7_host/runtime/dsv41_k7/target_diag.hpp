#pragma once

#include <dsv41_k7/config.hpp>

namespace dsv41_k7 {

enum TargetDiagField : uint32_t {
    kDiagAttentionResidual,
    kDiagAttentionNorm,
    kDiagH0Wire,
    kDiagH0Residual,
    kDiagFfnNorm,
    kDiagH1Wire,
    kDiagH1Residual,
    kTargetDiagFields,
};

inline constexpr uint32_t kTargetDiagWireBytes = kStepRows * kHiddenSize * 2;
inline constexpr uint32_t kTargetDiagResidualBytes = kStepRows * 4 * kHiddenSize * 4;
inline constexpr uint32_t kTargetDiagFieldBytes[kTargetDiagFields] = {
    kTargetDiagResidualBytes, kTargetDiagWireBytes, kTargetDiagWireBytes,
    kTargetDiagResidualBytes, kTargetDiagWireBytes, kTargetDiagWireBytes, kTargetDiagResidualBytes,
};
inline constexpr uint32_t kTargetDiagLayerBytes = 3 * kTargetDiagResidualBytes + 4 * kTargetDiagWireBytes;
inline constexpr uint64_t kTargetDiagTensorBytes = uint64_t{kTargetLayers} * kTargetDiagLayerBytes;
inline constexpr uint64_t kTargetDiagBytes = kTargetDiagTensorBytes + 2 * sizeof(uint32_t);
inline constexpr uint32_t kTargetDiagQueryColumn = 954;
inline constexpr uint32_t kTargetDiagKvColumn = 449;

struct TargetDiagLayer {
    uint64_t address[kTargetDiagFields];
};

struct TargetDiagPacket {
    TargetDiagLayer layers[kTargetLayers];
    uint64_t output;
    uint64_t raw_query;
    uint64_t raw_kv;
};

}  // namespace dsv41_k7
