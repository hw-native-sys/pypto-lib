#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 6
namespace dsv41::aux::cycle_embed {
#define kernel_entry resident_cycle_embed
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "aiv/embed_tokens.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 1
namespace dsv41::aux::cycle_identity {
#define kernel_entry resident_cycle_identity
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "aiv/embed_identity_mix.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (get_block_idx())
#define get_block_num(args) 6
namespace dsv41::aux::cycle_tap {
#define kernel_entry resident_cycle_tap
#ifdef DSV41_K7_RESIDENT
extern "C" __aicore__ inline void kernel_entry(__gm__ int64_t*);
#endif
#include "aiv/target_hidden_tap.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
