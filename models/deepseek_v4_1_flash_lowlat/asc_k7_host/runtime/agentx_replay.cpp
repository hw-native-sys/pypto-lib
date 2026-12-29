#include "agentx_replay.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace dsv41_k7::runtime {
namespace {
constexpr int32_t kContext = 16384;
constexpr char kDigest[] = "b46a581365905b9247de54673933fb0998529d38f0bc044850f0c2e6353372cf";
constexpr char kCheckpoint[] = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8";
constexpr int32_t kVocab = kTpWorldSize * draft::kVocabPerRank;

nlohmann::json read_json(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot read AgentX replay input " + path.string());
    return nlohmann::json::parse(stream);
}

std::string receipt_difference(const StepReceipt& a, const StepReceipt& b)
{
    struct Field {
        const char *name;
        int64_t expected;
        int64_t actual;
    };
    const Field fields[]{
        {"live", a.live, b.live}, {"position", a.position, b.position}, {"accepted", a.accepted, b.accepted},
        {"can_draft", a.can_draft, b.can_draft}, {"active_rows", a.active_rows, b.active_rows},
        {"active_u_sum", a.active_u_sum, b.active_u_sum}, {"comm_fault_mask", a.comm_fault_mask, b.comm_fault_mask},
    };
    for (const auto &field : fields) {
        if (field.expected != field.actual)
            return std::string(field.name) + " expected " + std::to_string(field.expected) +
                   " got " + std::to_string(field.actual);
    }
    for (uint32_t row = 0; row < kStepRows; ++row) {
        if (a.draft_tokens[row] != b.draft_tokens[row])
            return "draft_tokens[" + std::to_string(row) + "] expected " + std::to_string(a.draft_tokens[row]) +
                   " got " + std::to_string(b.draft_tokens[row]);
    }
    return {};
}
}  // namespace

AgentXReplay::AgentXReplay(const std::filesystem::path& cache_manifest, const std::filesystem::path& reference)
{
    const auto cache = read_json(cache_manifest);
    const auto golden = read_json(reference);
    if (cache.at("prompt_sha256") != kDigest || golden.at("prompt_sha256") != kDigest ||
        cache.at("checkpoint_index") != kCheckpoint || golden.at("checkpoint_index") != kCheckpoint ||
        cache.at("position") != kContext || golden.at("position") != kContext ||
        cache.at("active_rows") != kStepRows || golden.at("case") != "agentx-sample0" ||
        golden.at("ranks_checked") != kTpWorldSize || cache.at("verification_ids") != golden.at("seed_verification_ids"))
        throw std::invalid_argument("AgentX committed cache and token reference differ in lineage");

    expected_ = golden.at("ids").get<std::vector<int32_t>>();
    verification_ = cache.at("verification_ids").get<std::array<int32_t, kStepRows>>();
    if (expected_.size() <= kStepRows ||
        !std::equal(verification_.begin(), verification_.end(), expected_.begin()) ||
        std::any_of(expected_.begin(), expected_.end(), [](int32_t id) { return id < 0 || id >= kVocab; }))
        throw std::invalid_argument("AgentX reference has invalid vocabulary or seed IDs");
    position_ = kContext;
}

void AgentXReplay::verify(const std::array<EngineRankResult, kTpWorldSize>& ranks)
{
    const auto& receipts = ranks.front().steps;
    if (receipts.empty()) throw std::invalid_argument("AgentX replay returned an empty batch");
    for (const auto& rank : ranks)
        if (rank.steps.size() != receipts.size())
            throw std::runtime_error("AgentX ranks returned different step counts");

    auto verification = verification_;
    auto accepted = accepted_tokens_;
    auto position = position_;
    for (size_t index = 0; index < receipts.size(); ++index) {
        const auto& receipt = receipts[index];
        for (size_t rank = 1; rank < ranks.size(); ++rank) {
            const auto difference = receipt_difference(receipt, ranks[rank].steps[index]);
            if (!difference.empty())
                throw std::runtime_error("AgentX rank " + std::to_string(rank) + " disagrees at step " +
                                         std::to_string(steps_ + index) + " " + difference);
        }
        if (receipt.active_rows != kStepRows || receipt.comm_fault_mask || receipt.accepted < 1 ||
            receipt.accepted > kStepRows || receipt.position != position + receipt.accepted ||
            accepted + static_cast<size_t>(receipt.accepted) > expected_.size())
            throw std::runtime_error("AgentX invalid S8 receipt at step " + std::to_string(steps_ + index));
        for (int32_t row = 0; row < receipt.accepted; ++row) {
            if (verification[row] != expected_[accepted])
                throw std::runtime_error("AgentX token parity failed at generated index " + std::to_string(accepted) +
                                         " got " + std::to_string(verification[row]) +
                                         " expected " + std::to_string(expected_[accepted]));
            ++accepted;
        }
        if (receipt.live && (accepted == expected_.size() || receipt.draft_tokens[0] != expected_[accepted])) {
            const auto expected = accepted < expected_.size() ? std::to_string(expected_[accepted]) : "end-of-reference";
            throw std::runtime_error("AgentX next-anchor parity failed at generated index " + std::to_string(accepted) +
                                     " got " + std::to_string(receipt.draft_tokens[0]) + " expected " + expected);
        }
        std::copy(std::begin(receipt.draft_tokens), std::end(receipt.draft_tokens), verification.begin());
        position = receipt.position;
    }
    verification_ = verification;
    accepted_tokens_ = accepted;
    position_ = position;
    steps_ += receipts.size();
}

void compare_agentx_modes(const std::array<EngineRankResult, kTpWorldSize>& mode_a,
                          const std::array<EngineRankResult, kTpWorldSize>& mode_b)
{
    for (size_t rank = 0; rank < mode_a.size(); ++rank) {
        const auto& a = mode_a[rank].steps;
        const auto& b = mode_b[rank].steps;
        if (a.empty() || a.size() != b.size())
            throw std::runtime_error("AgentX Mode A/B step count differs");
        for (size_t step = 0; step < a.size(); ++step) {
            const auto difference = receipt_difference(a[step], b[step]);
            if (!difference.empty())
                throw std::runtime_error("AgentX Mode A/B diverged on rank " + std::to_string(rank) +
                                         " at step " + std::to_string(step) + " " + difference);
        }
    }
}
}  // namespace dsv41_k7::runtime
