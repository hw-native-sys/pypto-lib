#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 24
namespace dsv41::aux::engram_squares {
#define kernel_entry resident_engram_squares
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_key_squares.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 24
namespace dsv41::aux::engram_dot {
#define kernel_entry resident_engram_dot
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_dot.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 24
namespace dsv41::aux::engram_gate {
#define kernel_entry resident_engram_gate
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_gate.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace dsv41::aux::engram_apply {
#define kernel_entry resident_engram_apply
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_apply.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 24
namespace dsv41::aux::engram_gate_1 {
#define kernel_entry resident_engram_gate_1
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_gate_0.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace dsv41::aux::engram_apply_1 {
#define kernel_entry resident_engram_apply_1
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "/data/disk2/pyptouser/zzjc/work/dsv41-scratch/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2/next_levels/dspark_cycle_rank/kernels/aiv/engram_apply_0.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
