#pragma once
#include "prof_trace.hpp"

namespace dsv41_k7 {
enum SourceLocalWork : uint16_t {
    kSrcWK=100, kSrcKV=101, kSrcWaitWK=102, kSrcIndexNorm=103, kSrcIndexFP4=104,
    kSrcScanFactors=110, kSrcScanLoad=111, kSrcScanScale=112, kSrcScanCBUF=113,
    kSrcWaitScore=114, kSrcScoreWeight=115, kSrcScorePack=116, kSrcProducerSort=117,
    kSrcProducerStore=118, kSrcCommittedPanel=119, kSrcTopLoad=120, kSrcTopMerge=121, kSrcIdSort=122, kSrcTopStore=123, kSrcTopCertificate=124, kSrcTopFullRead=125, kSrcLocalPair=126,
    kSrcPageMap=130, kSrcDescriptors=131, kSrcPublish=132, kSrcCausalTail=133
};

#ifdef __CCE_AICORE__
struct SourceWorkProbe {
#if DSV41_PROFILE_MODE == 1
    CoreTracer* trace = nullptr;
    uint16_t site = 0;
    __aicore__ uint64_t begin() const { return trace ? trace->begin() : 0; }
    __aicore__ void mark(uint64_t t, SourceLocalWork part) const {
        if (trace) trace->end(t, part, site);
    }
    __aicore__ void vector_done() const {
#ifdef __DAV_VEC__
        if (trace) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        }
#endif
    }
    __aicore__ void stores_done() const {
#ifdef __DAV_VEC__
        if (trace) {
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        }
#endif
    }
#else
    __aicore__ uint64_t begin() const { return 0; }
    __aicore__ void mark(uint64_t, SourceLocalWork) const {}
    __aicore__ void vector_done() const {}
    __aicore__ void stores_done() const {}
#endif
};
#endif
} // namespace dsv41_k7
