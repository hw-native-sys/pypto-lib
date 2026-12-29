#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 8
namespace resident::draft_gather {
#define kernel_entry resident_draft_gather
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/draft_main_gather.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 16
namespace resident::draft_rms {
#define kernel_entry resident_draft_rms
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/draft_main_full_rms.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) ((get_block_idx() - 16))
#define get_block_num(args) 16
namespace resident::draft_rms_ahead {
#define kernel_entry resident_draft_rms_ahead
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/draft_main_full_rms.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 5
namespace resident::draft_embed {
#define kernel_entry resident_draft_embed
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/embed_tokens.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 1
namespace resident::draft_identity {
#define kernel_entry resident_draft_identity
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/embed_identity_mix_0.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
