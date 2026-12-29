#pragma once

#include <dsv41_k7/prof_trace.hpp>
#include <dsv41_k7/reuse_mla.hpp>
#include <stdexcept>
#include <string>

namespace dsv41_k7::runtime {

// Reuse emits nested Gather records before its single primed frontier.
// Its Attend tags also have bit 7 set, as do legacy Source window jobs.
// Validate in emission order so an extra record cannot cover a later gap.
class ReuseFrontTrace {
public:
    void record(unsigned lane, const ProfEvent& event) {
        const unsigned layer = event.layer_or_meta & 255;
        const unsigned aux = event.layer_or_meta >> 8;
        const bool vector = lane >= kNumClusters;
        const unsigned cluster = vector ? (lane - kNumClusters) / kAivPerCluster : lane;
        const unsigned local = cluster & 7;
        const unsigned inner = vector ? 3 : 1;
        constexpr unsigned phases[] = {0xb0, 0xb2, 0xb1, 0x65};
        const bool attend = index_ == inner + 1;
        const unsigned expected = attend ? (local == 4 || local == 5 ? 0xb1 : 0xb0)
                                         : phases[3 - inner + index_];
        if (!reuse_mla(layer) || event.stage_id != (attend ? kStageMk1Attend : kStageMk1Gather) ||
            aux != expected)
            throw std::runtime_error("Unexpected Reuse front event on lane " + std::to_string(lane) +
                                     " layer " + std::to_string(layer) + " aux " + std::to_string(aux));
        if (attend) {
            ++completed_;
            index_ = 0;
        } else {
            ++index_;
        }
    }

    bool complete(unsigned steps) const { return !index_ && completed_ == steps; }

private:
    unsigned index_{}, completed_{};
};

// Reuse v2 records one ordered stream per role. Every AIV owns a head,
// all V0s combine both OA halves. Eight V1s retire coefficients before their head.
class ReuseStreamTrace {
public:
    void record(unsigned lane, const ProfEvent& event) {
        const bool cube = lane < kNumClusters;
        const unsigned sub = cube ? 0 : lane - kNumClusters;
        const bool oa = !cube && !(sub & 1);
        const bool coeff = !cube && (sub & 1) && (sub & 12) == 12;
        constexpr unsigned stages[] = {kStageMlaFrontV7, kStageMk1Gather, kStageMk1Attend,
            kStageMk1Back, kStageMk1Back, kStageMk1Gather, kStageMk1Attend, kStageMk1Back,
            kStageMk1Back, kStageHcCoeff};
        constexpr unsigned coefficient_slots[] = {5, 9, 7};
        const unsigned slot = cube ? index_ : coeff ? coefficient_slots[index_] : 5 + index_;
        if (event.stage_id != stages[slot] || (event.layer_or_meta >> 8) != 0xd0u + slot ||
            !reuse_mla(event.layer_or_meta & 255u))
            throw std::runtime_error("Unexpected Reuse v2 role event on lane " + std::to_string(lane));
        if (++index_ == (cube ? 5u : oa ? 4u : 3u)) {
            index_ = 0;
            ++completed_;
        }
    }
    bool complete(unsigned steps) const { return !index_ && completed_ == steps; }
private:
    unsigned index_{}, completed_{};
};

} // namespace dsv41_k7::runtime
