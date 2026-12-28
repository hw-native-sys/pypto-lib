// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "moe_draft_local_contract.hpp"
#include "moe_p5.hpp"
#include <cstdint>
#ifndef __CCE_AICORE__
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#endif

namespace dsv41_k7::moe::hybrid {
using LocalContract = dsv41_k7::TargetMoeContract;
inline constexpr int Owners=32, Slots=48, Rows=LocalContract::kW2BatchRows, K=LocalContract::kW2K,
                    N=LocalContract::kOwnerN;
inline constexpr int PlanArg=31, ScheduleArg=36, RecordArg=37;
inline constexpr int MaxJobs=6, MaxPackets=56, MaxFragments=12;
inline constexpr int PrivateResultCap=176128;
inline constexpr int W13SecondReady=LocalContract::Intra::kW13SecondReady,
                    W13SecondFree=LocalContract::Intra::kW13SecondFree,
                    W2Ready=LocalContract::Intra::kW2Ready, W2Free=LocalContract::Intra::kW2Free;
inline constexpr int WeightL1=130560, WeightSlab=64*1024, WeightDepth=5;
inline constexpr int Record=WeightSlab*17/16;
inline constexpr int W2Packet=27648, W2PreloadFlag=10;
static_assert(WeightL1+WeightDepth*Record<=512*1024);
struct Job { int slot, col, width, step, first_row, m, packet_begin, result_base; };
struct Plan {
    // V1 writes (live routes << 16) | physical row. The second
    // table stays reserved to preserve the padded_rows offset and ABI.
    alignas(64) int row[Slots];
    alignas(64) int reserved[Slots];
    alignas(64) int padded_rows[8];
    alignas(64) float restore[Slots][16];
};

struct Packet {
    uint32_t offset;
    uint16_t bytes32;
    uint16_t slot;
};
static_assert(sizeof(Packet)==8);
inline constexpr int EarlySlots=12;
struct alignas(64) OwnerSchedule {
    Job jobs[MaxJobs];
    Packet packets[MaxPackets];
    int count, packet_count;
    int early_jobs; // fits the original 56-byte padding
};
static_assert(sizeof(OwnerSchedule)==704);
struct RankSchedule {
    OwnerSchedule shape[Slots][Owners];
};

#ifdef __CCE_AICORE__
#define HYBRID_FN __aicore__ constexpr
#else
#define HYBRID_FN constexpr
#endif
// V1 fills the first six contiguous slots. The next eight belong to
// Cube, beginning at the final W13 extraction. All subsequent refills
// recycle exactly one adjacent pair on its own MTE1 credit.
inline constexpr int W2Head=6, W2Batch=384*1024;
HYBRID_FN int w2_address(int index) { return index*W2Packet; }
static_assert(14*W2Packet <= W2Batch && W2Batch+Rows*170<=512*1024);

// Compact FIX outputs remain private until H1. A VF reads 64 floats
// at column 128 of the final row. Its last 32 lanes are inactive but
// their reads must not race the first write of the next group.
inline constexpr int GroupSlots=4, GroupGuard=256, RawRelease=12;
inline constexpr int ContributionBytes=6*N*sizeof(float);
inline constexpr int TotalStart=Slots*ContributionBytes+(Slots/GroupSlots)*GroupGuard;
HYBRID_FN int result_address(int slot,int routes_before) {
    return routes_before*ContributionBytes+(slot/GroupSlots)*GroupGuard;
}
HYBRID_FN bool close_group(int slot,int count) {
    return (slot+1)%GroupSlots==0 || slot+1==count;
}
static_assert(Slots/GroupSlots==RawRelease && GroupGuard>=32*sizeof(float));
static_assert(TotalStart==187392 && TotalStart>=PrivateResultCap);

inline constexpr int Panels=3;
inline constexpr int PrefixSlots=6;
inline constexpr int PrefixOwnerFirst=14, PrefixOwners=PrefixSlots*Panels;
static_assert(PrefixOwnerFirst+PrefixOwners==Owners);
HYBRID_FN int panel_width(int part) { return part==0 ? 96 : part==1 ? 128 : 64; }
HYBRID_FN int panel_col(int part) { return part==0 ? 0 : part==1 ? 96 : 224; }
// Weight offsets keep the original full records. Logical output columns
// now place the only partial K64 at the end of the 288 live columns.
HYBRID_FN int activation_col(int width) { return width==128 ? 0 : width==64 ? 128 : 192; }
static_assert(activation_col(128)==0 && activation_col(64)==128 &&
              activation_col(96)==192 && activation_col(96)+96==288);
HYBRID_FN int packet_k(int width,int step) { return WeightSlab/width/step*step; }
// Each projection bank occupies half the L0B. The combined form keeps
// two banks only when both projections together fit in one bank.
HYBRID_FN bool joint_mmad(int width,int step) {
    return width*step<=32768;
}
// Each panel has one geometry for every U. Two consecutive joint
// products are paired in each record with their scale groups.
// K64 order in both physical projection banks is unchanged.
HYBRID_FN int panel_step(int width) {
    return width==128 ? 256 : width==96 ? 320 : 512;
}
HYBRID_FN int original_step(int, int, int part) { return panel_step(panel_width(part)); }
HYBRID_FN int job_step(int, int, int part) { return panel_step(panel_width(part)); }
// Stable first occurrence fixes the first six experts on C14..31.
// Leave the selectors and Shared activation owners out of pre-Plan issue.
struct PrefixSpec {
    int slot, part, col, width, step, packet_bytes;
    uint32_t offset0, offset1;
};
HYBRID_FN bool is_prefix_owner(int owner) {
    return owner>=PrefixOwnerFirst && owner<PrefixOwnerFirst+PrefixOwners;
}
HYBRID_FN int prefix_owner(int slot,int part) {
    const int group = part==1 ? 0 : (part==0 ? 1 : 2);
    return PrefixOwnerFirst + group*PrefixSlots + slot;
}
HYBRID_FN PrefixSpec prefix_spec(int owner) {
    const int idx = owner - PrefixOwnerFirst;
    const int group = idx / PrefixSlots;
    const int slot = idx % PrefixSlots;
    const int part = group==0 ? 1 : (group==1 ? 0 : 2);
    const int width = panel_width(part);
    const int col = panel_col(part);
    const int step = panel_step(width);
    const int span = packet_k(width, step);
    const int bytes = span * width;
    const uint32_t base = static_cast<uint32_t>(col) * 5120u;
    return {slot, part, col, width, step, bytes, base, base + static_cast<uint32_t>(bytes)};
}
static_assert(packet_k(64,512)==1024 && packet_k(96,320)==640 && packet_k(128,256)==512);

#ifndef __CCE_AICORE__
struct CandidateJob {
    int slot, part, width, step, frags;
    double cost;
    bool fixed;
};

// Within-layer fit of the *last ND store* on the joint panels. This
// includes admission, W13 service and the ordered vector epilogue.
// Prefix credit is already included in each measured cohort.
inline double owner_lateness_penalty(int owner) {
    if (owner < 8) return 0.03;
    if (owner < 14) return 0.0;
    if (owner < 18) return 0.13;
    return 0.23;
}

inline double panel_job_cost(int width, int step, int& frags_out) {
    const int span = packet_k(width, step);
    frags_out = (5120 + span - 1) / span;
    return width==128 ? 4.11 : width==96 ? 3.22 : 2.13;
}

inline CandidateJob make_candidate_job(int slot, int part, int step, bool fixed) {
    const int width = panel_width(part);
    int frags = 0;
    const double cost = panel_job_cost(width, step, frags);
    return {slot, part, width, step, frags, cost, fixed};
}

inline bool private_cap_ok(const std::array<CandidateJob, MaxJobs>& jobs, int n, int u) {
    std::array<int, Slots> expert_widths{};
    int bytes = 0;
    for (int j = 0; j < n; ++j) {
        expert_widths[jobs[j].slot] += jobs[j].width;
        bytes += 2 * 32 * jobs[j].width * static_cast<int>(sizeof(float));
    }
    std::sort(expert_widths.rbegin(), expert_widths.rend());
    for (int extra = 0; extra < Slots - u; ++extra)
        bytes += 2 * 16 * expert_widths[extra] * static_cast<int>(sizeof(float));
    return bytes <= PrivateResultCap;
}

inline bool private_cap_counts_ok(int fix_w, int n128, int n96, int n64, int u) {
    // Assumes distinct slots for each job (enforced during materialization for U>=12,
    // and conservative/exact for U<12 since all widths sum <= 384 -> <= 147456 B).
    const int c128 = n128 + (fix_w == 128 ? 1 : 0);
    const int c96  = n96  + (fix_w == 96  ? 1 : 0);
    const int c64  = n64  + (fix_w == 64  ? 1 : 0);
    const int n = c128 + c96 + c64;
    if (n > MaxJobs) return false;
    int bytes = (c128 * 128 + c96 * 96 + c64 * 64) * 2 * 32 * static_cast<int>(sizeof(float));
    int extra = std::min(n, Slots - u);
    const int e128 = std::min(extra, c128); extra -= e128;
    const int e96  = std::min(extra, c96);  extra -= e96;
    const int e64  = std::min(extra, c64);
    bytes += (e128 * 128 + e96 * 96 + e64 * 64) * 2 * 16 * static_cast<int>(sizeof(float));
    return bytes <= PrivateResultCap;
}

// Exact global minimax DP for U in [6..32], where every remaining slot s in [6..U-1]
// shares identical step per panel part. Finds the exact global minimum makespan T*
// and minimum sum-of-squares tie-breaker across all 32 owners.
inline bool solve_exact_minimax_dp(int u, bool weighted, int out_asgn[Owners][Panels]) {
    if (u < PrefixSlots || u > 32) return false;
    const int rem = u - PrefixSlots;
    if (rem == 0) {
        for (int c = 0; c < Owners; ++c) out_asgn[c][0] = out_asgn[c][1] = out_asgn[c][2] = 0;
        return true;
    }
    int f128 = 0, f96 = 0, f64 = 0;
    const double c128 = panel_job_cost(128, original_step(u, PrefixSlots, 1), f128);
    const double c96  = panel_job_cost(96,  original_step(u, PrefixSlots, 0), f96);
    const double c64  = panel_job_cost(64,  original_step(u, PrefixSlots, 2), f64);

    struct Opt { int n128, n96, n64; double cost; };
    std::array<std::vector<Opt>, Owners> opts;
    std::vector<double> vals;
    vals.reserve(1024);

    for (int c = 0; c < Owners; ++c) {
        int fw = 0, fpk = 0;
        double base_cost = weighted ? owner_lateness_penalty(c) : 0.0;
        if (is_prefix_owner(c)) {
            const auto sp = prefix_spec(c);
            fw = sp.width;
            base_cost += panel_job_cost(fw, sp.step, fpk);
        }
        const int max_add = MaxJobs - (fw ? 1 : 0);
        for (int a = 0; a <= std::min(rem, max_add); ++a) {
            for (int b = 0; b <= std::min(rem, max_add - a); ++b) {
                for (int d = 0; d <= std::min(rem, max_add - a - b); ++d) {
                    const int pk = fpk + a * f128 + b * f96 + d * f64;
                    if (pk > MaxPackets) continue;
                    if (!private_cap_counts_ok(fw, a, b, d, u)) continue;
                    const double cs = base_cost + a * c128 + b * c96 + d * c64;
                    opts[c].push_back({a, b, d, cs});
                    vals.push_back(cs);
                }
            }
        }
    }
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end(),
               [](double x, double y) { return std::abs(x - y) < 1e-6; }), vals.end());

    const int S = rem + 1;
    const int N = S * S * S;
    auto idx = [S](int a, int b, int d) { return (a * S + b) * S + d; };
    const float INF = 1e30f;
    std::vector<float> dp(N, INF), ndp(N, INF);
    std::vector<int> active, nactive;
    active.reserve(N);
    nactive.reserve(N);
    std::vector<std::vector<uint8_t>> parent;

    auto feasible = [&](double T, bool trace) -> bool {
        std::array<std::vector<int>, Owners> ok;
        std::array<int, Owners + 1> s_a{}, s_b{}, s_d{}, s_tot{};
        for (int c = 0; c < Owners; ++c) {
            for (int o = 0; o < static_cast<int>(opts[c].size()); ++o)
                if (opts[c][o].cost <= T + 1e-6) ok[c].push_back(o);
            if (ok[c].empty()) return false;
        }
        for (int c = Owners - 1; c >= 0; --c) {
            int ma = 0, mb = 0, md = 0, mt = 0;
            for (int oi : ok[c]) {
                const auto& o = opts[c][oi];
                ma = std::max(ma, o.n128);
                mb = std::max(mb, o.n96);
                md = std::max(md, o.n64);
                mt = std::max(mt, o.n128 + o.n96 + o.n64);
            }
            s_a[c] = s_a[c + 1] + ma;
            s_b[c] = s_b[c + 1] + mb;
            s_d[c] = s_d[c + 1] + md;
            s_tot[c] = s_tot[c + 1] + mt;
        }
        if (s_a[0] < rem || s_b[0] < rem || s_d[0] < rem || s_tot[0] < 3 * rem) return false;
        if (trace) parent.assign(Owners, std::vector<uint8_t>(N, 255));

        active.clear();
        active.push_back(0);
        dp[0] = 0.0f;

        for (int c = 0; c < Owners; ++c) {
            nactive.clear();
            const int lim_a = s_a[c + 1], lim_b = s_b[c + 1], lim_d = s_d[c + 1], lim_t = s_tot[c + 1];
            for (int st : active) {
                const float cur = dp[st];
                dp[st] = INF;
                const int a = st / (S * S);
                const int b = (st / S) % S;
                const int d = st % S;
                for (int oi : ok[c]) {
                    const auto& o = opts[c][oi];
                    const int na = a + o.n128, nb = b + o.n96, nd = d + o.n64;
                    if (na > rem || nb > rem || nd > rem) continue;
                    const int ra = rem - na, rb = rem - nb, rd = rem - nd;
                    if (ra > lim_a || rb > lim_b || rd > lim_d || ra + rb + rd > lim_t) continue;
                    const int nid = idx(na, nb, nd);
                    const float nc = cur + static_cast<float>(o.cost * o.cost);
                    if (ndp[nid] >= INF * 0.5f) nactive.push_back(nid);
                    if (nc < ndp[nid]) {
                        ndp[nid] = nc;
                        if (trace) parent[c][nid] = static_cast<uint8_t>(oi);
                    }
                }
            }
            dp.swap(ndp);
            active.swap(nactive);
            if (active.empty()) return false;
        }
        const int goal = idx(rem, rem, rem);
        const bool ok_goal = dp[goal] < INF * 0.5f;
        for (int st : active) dp[st] = INF;
        if (!ok_goal) return false;
        if (trace) {
            int a = rem, b = rem, d = rem;
            for (int c = Owners - 1; c >= 0; --c) {
                const auto& o = opts[c][parent[c][idx(a, b, d)]];
                out_asgn[c][1] = o.n128;
                out_asgn[c][0] = o.n96;
                out_asgn[c][2] = o.n64;
                a -= o.n128; b -= o.n96; d -= o.n64;
            }
        }
        return true;
    };

    int lo = 0, hi = static_cast<int>(vals.size()) - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (feasible(vals[mid], false)) hi = mid;
        else lo = mid + 1;
    }
    return feasible(vals[lo], true);
}

inline RankSchedule make_rank_schedule(bool packed = true, bool wave = false)
{
    RankSchedule schedule{};
    constexpr double eps = 1e-6;
    const bool weighted = packed && wave;
    for (int count = 1; count <= Slots; ++count) {
        auto& work = schedule.shape[count - 1];
        std::array<std::array<CandidateJob, MaxJobs>, Owners> jobs{};
        std::array<int, Owners> nj{}, pkts{}, widths{};
        std::array<double, Owners> cost{};
        for (int c = 0; c < Owners; ++c) {
            cost[c] = weighted ? owner_lateness_penalty(c) : 0.0;
        }
        auto add_job = [&](int c, const CandidateJob& jb) {
            jobs[c][nj[c]++] = jb;
            pkts[c] += jb.frags;
            widths[c] += jb.width;
            cost[c] += jb.cost;
        };
        auto fits_add = [&](int c, const CandidateJob& jb) {
            if (nj[c] >= MaxJobs || pkts[c] + jb.frags > MaxPackets) return false;
            auto tmp = jobs[c];
            tmp[nj[c]] = jb;
            return private_cap_ok(tmp, nj[c] + 1, count);
        };

        // 1. Place the U-invariant joint prefix jobs (slots 0..min(count,6)-1) on C14..31.
        const int fixed_slots = std::min(count, PrefixSlots);
        for (int slot = 0; slot < fixed_slots; ++slot) {
            for (int part : {1, 0, 2}) {
                const int c = prefix_owner(slot, part);
                add_job(c, make_candidate_job(slot, part, panel_step(panel_width(part)), true));
            }
        }

        // 2. For U in [6..32], solve exact global minimax DP and materialize with distinct slots.
        int dp_asgn[Owners][Panels]{};
        if (count >= PrefixSlots && count <= 32 && solve_exact_minimax_dp(count, weighted, dp_asgn)) {
            std::array<uint64_t, Owners> used_slots{};
            for (int c = 0; c < Owners; ++c)
                for (int j = 0; j < nj[c]; ++j)
                    used_slots[c] |= uint64_t{1} << jobs[c][j].slot;
            for (int part : {1, 0, 2}) {
                const int st = original_step(count, PrefixSlots, part);
                // Build list of owners needing a slot for this part
                std::vector<int> need;
                need.reserve(count - PrefixSlots);
                for (int c = 0; c < Owners; ++c)
                    for (int k = 0; k < dp_asgn[c][part]; ++k)
                        need.push_back(c);
                if (static_cast<int>(need.size()) != count - PrefixSlots)
                    throw std::logic_error("W13 DP panel count mismatch");
                std::vector<bool> slot_taken(count, false);
                for (int owner : need) {
                    int chosen = -1;
                    // Prefer an unused slot that this owner does not already hold
                    for (int s = PrefixSlots; s < count; ++s) {
                        if (slot_taken[s]) continue;
                        if (!(used_slots[owner] & (uint64_t{1} << s))) { chosen = s; break; }
                    }
                    if (chosen < 0) {
                        for (int s = PrefixSlots; s < count; ++s)
                            if (!slot_taken[s]) { chosen = s; break; }
                    }
                    slot_taken[chosen] = true;
                    used_slots[owner] |= uint64_t{1} << chosen;
                    add_job(owner, make_candidate_job(chosen, part, st, false));
                }
            }
        } else {
            // 3. For U in [33..48] (large union), place heaviest-first + minimax local search.
            std::array<CandidateJob, Slots * Panels> rem{};
            int nrem = 0;
            for (int part : {1, 0, 2}) {
                for (int slot = fixed_slots; slot < count; ++slot) {
                    rem[nrem++] = make_candidate_job(slot, part, original_step(count, slot, part), false);
                }
            }
            std::stable_sort(rem.begin(), rem.begin() + nrem, [](const CandidateJob& a, const CandidateJob& b) {
                if (a.cost != b.cost) return a.cost > b.cost;
                if (a.width != b.width) return a.width > b.width;
                return a.slot < b.slot;
            });
            for (int r = 0; r < nrem; ++r) {
                const auto& jb = rem[r];
                int best = -1;
                for (int c = 0; c < Owners; ++c) {
                    if (!fits_add(c, jb)) continue;
                    const double nc = cost[c] + jb.cost;
                    const double diff = best < 0 ? -1.0 : (nc - (cost[best] + jb.cost));
                    if (best < 0 || diff < -eps ||
                        (diff <= eps &&
                         (pkts[c] + jb.frags < pkts[best] + jb.frags ||
                          (pkts[c] == pkts[best] && (widths[c] < widths[best] ||
                           (widths[c] == widths[best] && c > best)))))) {
                        best = c;
                    }
                }
                if (best < 0 || jb.frags > MaxFragments)
                    throw std::runtime_error("Scatter W13 capacity for U=" + std::to_string(count));
                add_job(best, jb);
            }

            auto better_pair = [](double a1, double b1, double a0, double b0) {
                const double m1 = std::max(a1, b1), m0 = std::max(a0, b0);
                if (m1 < m0 - eps) return true;
                if (m1 > m0 + eps) return false;
                return (a1 * a1 + b1 * b1) < (a0 * a0 + b0 * b0) - 1e-5;
            };
            for (int iter = 0; iter < 500; ++iter) {
                bool improved = false;
                std::array<int, Owners> order{};
                for (int c = 0; c < Owners; ++c) order[c] = c;
                std::sort(order.begin(), order.end(), [&](int a, int b) { return cost[a] > cost[b]; });
                for (int oi = 0; oi < Owners && !improved; ++oi) {
                    const int hi = order[oi];
                    const int sh = (nj[hi] > 0 && jobs[hi][0].fixed) ? 1 : 0;
                    for (int j = sh; j < nj[hi] && !improved; ++j) {
                        const auto jb = jobs[hi][j];
                        for (int lo = 0; lo < Owners; ++lo) {
                            if (lo == hi || !fits_add(lo, jb)) continue;
                            if (!better_pair(cost[hi] - jb.cost, cost[lo] + jb.cost, cost[hi], cost[lo])) continue;
                            for (int k = j + 1; k < nj[hi]; ++k) jobs[hi][k - 1] = jobs[hi][k];
                            --nj[hi]; pkts[hi] -= jb.frags; widths[hi] -= jb.width; cost[hi] -= jb.cost;
                            add_job(lo, jb);
                            improved = true;
                            break;
                        }
                    }
                    for (int j = sh; j < nj[hi] && !improved; ++j) {
                        const auto j1 = jobs[hi][j];
                        for (int lo = 0; lo < Owners && !improved; ++lo) {
                            if (lo == hi) continue;
                            const int sl = (nj[lo] > 0 && jobs[lo][0].fixed) ? 1 : 0;
                            for (int k = sl; k < nj[lo]; ++k) {
                                const auto j2 = jobs[lo][k];
                                const double nh = cost[hi] - j1.cost + j2.cost;
                                const double nl = cost[lo] - j2.cost + j1.cost;
                                if (!better_pair(nh, nl, cost[hi], cost[lo])) continue;
                                if (pkts[hi] - j1.frags + j2.frags > MaxPackets ||
                                    pkts[lo] - j2.frags + j1.frags > MaxPackets) continue;
                                auto th = jobs[hi]; th[j] = j2;
                                auto tl = jobs[lo]; tl[k] = j1;
                                if (!private_cap_ok(th, nj[hi], count) || !private_cap_ok(tl, nj[lo], count)) continue;
                                jobs[hi][j] = j2; jobs[lo][k] = j1;
                                cost[hi] = nh; cost[lo] = nl;
                                pkts[hi] += j2.frags - j1.frags; pkts[lo] += j1.frags - j2.frags;
                                widths[hi] += j2.width - j1.width; widths[lo] += j1.width - j2.width;
                                improved = true;
                                break;
                            }
                        }
                    }
                    for (int a = sh; a < nj[hi] && !improved; ++a) {
                        for (int b = a + 1; b < nj[hi] && !improved; ++b) {
                            const auto ja = jobs[hi][a], jb = jobs[hi][b];
                            for (int lo = 0; lo < Owners && !improved; ++lo) {
                                if (lo == hi || nj[lo] + 1 > MaxJobs) continue;
                                const int sl = (nj[lo] > 0 && jobs[lo][0].fixed) ? 1 : 0;
                                for (int k = sl; k < nj[lo]; ++k) {
                                    const auto jk = jobs[lo][k];
                                    const double nh = cost[hi] - ja.cost - jb.cost + jk.cost;
                                    const double nl = cost[lo] - jk.cost + ja.cost + jb.cost;
                                    if (!better_pair(nh, nl, cost[hi], cost[lo])) continue;
                                    if (pkts[hi] - ja.frags - jb.frags + jk.frags > MaxPackets ||
                                        pkts[lo] - jk.frags + ja.frags + jb.frags > MaxPackets) continue;
                                    std::array<CandidateJob, MaxJobs> th{}, tl{};
                                    int nh_cnt = 0, nl_cnt = 0;
                                    for (int i = 0; i < nj[hi]; ++i)
                                        if (i != a && i != b) th[nh_cnt++] = jobs[hi][i];
                                    th[nh_cnt++] = jk;
                                    for (int i = 0; i < nj[lo]; ++i)
                                        if (i != k) tl[nl_cnt++] = jobs[lo][i];
                                    tl[nl_cnt++] = ja; tl[nl_cnt++] = jb;
                                    if (!private_cap_ok(th, nh_cnt, count) || !private_cap_ok(tl, nl_cnt, count)) continue;
                                    jobs[hi] = th; nj[hi] = nh_cnt;
                                    jobs[lo] = tl; nj[lo] = nl_cnt;
                                    cost[hi] = nh; cost[lo] = nl;
                                    pkts[hi] += jk.frags - ja.frags - jb.frags;
                                    pkts[lo] += ja.frags + jb.frags - jk.frags;
                                    widths[hi] += jk.width - ja.width - jb.width;
                                    widths[lo] += ja.width + jb.width - jk.width;
                                    improved = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!improved) break;
            }
        }

        // 4. Relabel non-fixed slots in [6..min(count,32)-1] per part so slots 6..7
        // (EarlyActivation) land on owners without a slot<8 job (preferring C8..13
        // over slow C0..7) while keeping distinct slots per owner whenever possible.
        if (wave && count > PrefixSlots) {
            const int relabel_end = std::min(count, 32);
            std::array<int, Owners> act_load{};
            std::array<uint64_t, Owners> assigned_mask{};
            for (int c = 0; c < Owners; ++c) {
                for (int j = 0; j < nj[c]; ++j) {
                    if (jobs[c][j].fixed) {
                        act_load[c] += jobs[c][j].width;
                        assigned_mask[c] |= uint64_t{1} << jobs[c][j].slot;
                    } else if (jobs[c][j].slot >= relabel_end) {
                        assigned_mask[c] |= uint64_t{1} << jobs[c][j].slot;
                    }
                }
            }
            for (int part : {1, 0, 2}) {
                struct Ref { int owner, j; };
                std::array<Ref, Slots> refs{};
                int nref = 0;
                for (int c = 0; c < Owners; ++c) {
                    for (int j = 0; j < nj[c]; ++j) {
                        if (!jobs[c][j].fixed && jobs[c][j].part == part && jobs[c][j].slot < relabel_end)
                            refs[nref++] = {c, j};
                    }
                }
                if (nref != relabel_end - PrefixSlots) throw std::logic_error("W13 relabel count");
                for (int s = PrefixSlots; s < relabel_end; ++s) {
                    int best = s - PrefixSlots;
                    for (int i = best + 1; i < nref; ++i) {
                        const int ca = refs[i].owner, cb = refs[best].owner;
                        auto rank_of = [&](int c) -> std::array<int, 4> {
                            const int dup = (assigned_mask[c] & (uint64_t{1} << s)) ? 1 : 0;
                            const int busy = (s < 8 && act_load[c] > 0) ? 1 : 0;
                            const int cohort = (s < 8) ? (c < 8 ? 2 : (c < 14 ? 0 : 1)) : 0;
                            return {dup, busy, cohort, act_load[c]};
                        };
                        if (rank_of(ca) < rank_of(cb)) best = i;
                    }
                    std::swap(refs[s - PrefixSlots], refs[best]);
                    const auto chosen = refs[s - PrefixSlots];
                    auto& jb = jobs[chosen.owner][chosen.j];
                    if (jb.step != original_step(count, s, part)) throw std::logic_error("W13 relabel step");
                    jb.slot = s;
                    assigned_mask[chosen.owner] |= uint64_t{1} << s;
                    if (s < EarlySlots) act_load[chosen.owner] += jb.width;
                }
            }
        }

        // 5. Sort each owner's jobs (fixed prefix first, then slot<8, then slot<12,
        // then slot>=12) and emit flat OwnerSchedule + Packet array.
        for (int c = 0; c < Owners; ++c) {
            auto& cj = jobs[c];
            const int n = nj[c];
            const int start = (n > 0 && cj[0].fixed) ? 1 : 0;
            std::stable_sort(cj.begin() + start, cj.begin() + n, [](const CandidateJob& a, const CandidateJob& b) {
                const int ga = a.slot < 8 ? 0 : (a.slot < EarlySlots ? 1 : 2);
                const int gb = b.slot < 8 ? 0 : (b.slot < EarlySlots ? 1 : 2);
                if (ga != gb) return ga < gb;
                if (a.slot != b.slot) return a.slot < b.slot;
                return a.width > b.width;
            });
            if (!private_cap_ok(cj, n, count))
                throw std::runtime_error("Scatter W13 private results exceed capacity for U=" + std::to_string(count));
            auto& out = work[c];
            int pcur = 0, early = 0;
            for (int j = 0; j < n; ++j) {
                const auto& jb = cj[j];
                if (jb.slot < EarlySlots) ++early;
                out.jobs[j] = {jb.slot, panel_col(jb.part), jb.width, jb.step, 0, 0, pcur, 0};
                const int span = packet_k(jb.width, jb.step);
                for (int k = 0; k < 5120; k += span) {
                    const uint32_t offset = static_cast<uint32_t>(panel_col(jb.part) * 5120 + k * jb.width);
                    const int bytes = std::min(5120 - k, span) * jb.width;
                    out.packets[pcur++] = {offset, static_cast<uint16_t>(bytes / 32), static_cast<uint16_t>(jb.slot)};
                }
            }
            out.count = n;
            out.packet_count = pcur;
            out.early_jobs = early;
            if (n > MaxJobs || pcur > MaxPackets)
                throw std::runtime_error("Scatter W13 overflow for U=" + std::to_string(count));
            if (count >= PrefixSlots && is_prefix_owner(c)) {
                const auto spec = prefix_spec(c);
                if (n < 1 || pcur < 2 || out.jobs[0].slot != spec.slot || out.jobs[0].col != spec.col ||
                    out.jobs[0].width != spec.width || out.jobs[0].step != spec.step ||
                    out.jobs[0].packet_begin != 0 ||
                    out.packets[0].slot != spec.slot || out.packets[0].offset != spec.offset0 ||
                    out.packets[0].bytes32 * 32 != spec.packet_bytes ||
                    out.packets[1].slot != spec.slot || out.packets[1].offset != spec.offset1 ||
                    out.packets[1].bytes32 * 32 != spec.packet_bytes) {
                    throw std::logic_error("W13 prefix invariance violation");
                }
            }
        }
    }
    return schedule;
}
#endif
#undef HYBRID_FN
} // namespace dsv41_k7::moe::hybrid
