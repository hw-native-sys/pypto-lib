// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
// Draft retains its compact weight carrier and scratch format. Isolate the
// device helpers so linking Target's burst leaf cannot replace their bodies.
#define DSV41_MOE_DRAFT_LEAF
#define track3 track3_draft_compact
#define grouped_w13 draft_grouped_w13
#define mk2_fused draft_mk2_fused
#include "ascend_kernels/moe/mk2_tp8_s8.hpp"
#endif
