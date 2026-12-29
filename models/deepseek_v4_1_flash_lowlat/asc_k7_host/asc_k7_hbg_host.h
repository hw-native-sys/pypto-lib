#ifndef ASC_K7_HBG_HOST_H
#define ASC_K7_HBG_HOST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t engine_pkt;
    uint64_t engine_run;
    uint64_t target_inputs;
    uint64_t markov_w1;
    uint64_t markov_w2;
    uint64_t markov_table;
} AscK7RankHandles;

typedef struct {
    uint32_t live;
    int32_t position;
    int32_t accepted;
    int32_t can_draft;
    int32_t draft_tokens[8];
    uint32_t active_u_sum;
    uint32_t active_rows;
    uint32_t comm_fault_mask;
} AscK7HostReceipt;

/* The dispatch workers must share the process and primary ACL contexts
 * that own these addresses. Retire submitted work before restore or destroy.
 * Except for the finite check, integer functions return 0 on success or -1 on error. */
void *asc_k7_host_create(const int32_t devices[8], const char *agentx_dir, const char *lut_path, int tail_pipeline);
int asc_k7_host_get_markov_handles(void *ctx, AscK7RankHandles out[8]);
int asc_k7_host_restore_agentx(void *ctx, uint32_t max_steps, int32_t position_limit, AscK7RankHandles out[8]);
int asc_k7_host_set_zh_ctrl(void *ctx, int32_t prefill_flag);
int asc_k7_host_set_zh_inputs(void *ctx, int32_t anchor_tok, const int32_t drafts[7], int write_anchor);
int asc_k7_host_read_receipt(void *ctx, int rank, uint32_t step_idx, AscK7HostReceipt *out);
/* Returns 1 for finite logits and 0 for nonfinite logits or an error. */
int asc_k7_host_check_logits_finite(void *ctx, int rank);
void asc_k7_host_destroy(void *ctx);

#ifdef __cplusplus
}
#endif

#endif
