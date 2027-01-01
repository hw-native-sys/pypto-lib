# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static real-weight performance contract, shared by preparation, execution and reports."""

TP = 8
BATCH = 1
CONTEXTS = (16384, 131072)
SUPPORTED_CONTEXTS = (16384, 131072, 262144)
DRAFT_TOKENS = 7
WIDTH = DRAFT_TOKENS + 1
ACCEPT = 5
VALID_ACCEPTS = (5, 6)
PLAN = "v41_lowlat_fixed_plan_v2"
RESULT = "v41_lowlat_fixed_v2"

# These are the only rank-major outputs copied back on every step.
STEP_OUTPUTS = ("accepted_ids", "accepted_counts", "active_widths", "last_sampled", "draft_ids",
                "confidences", "committed")
HOST_FEEDBACK = (*STEP_OUTPUTS, "first_query_positions")


def _check_accept(fixed_accept):
    if type(fixed_accept) is not int or fixed_accept not in VALID_ACCEPTS:
        raise ValueError("Expected fixed acceptance 5 or 6")


def scenario_fields(fixed_accept=ACCEPT):
    _check_accept(fixed_accept)
    return dict(tp=TP, batch=BATCH, mode="real", draft_tokens=DRAFT_TOKENS, verify_width=WIDTH,
                fixed_accept=fixed_accept, runtime="host_build_graph")


def check_scenario(record):
    accept = record.get("fixed_accept")
    if (type(accept) is not int or accept not in VALID_ACCEPTS
            or any(record.get(k) != v or type(record[k]) is not type(v)
                   for k, v in scenario_fields(accept).items())):
        raise ValueError("Expected real TP8, batch 1, K=7, verification width 8 and fixed acceptance 5 or 6")
    if record.get("engram_storage") not in ("device", "host"):
        raise ValueError("Expected full Engram on device or host")
    if record.get("warmup", 0) < 1 or record.get("rounds", 0) < 1:
        raise ValueError("Reserve at least one warmup step for the initial anchor and one measured step")


def check_counts(counts, warmup, rounds, *, accept=ACCEPT):
    _check_accept(accept)
    # The first call consumes the serving anchor and primes seven real proposals.
    if (warmup < 1 or rounds < 1 or not isinstance(counts, list) or len(counts) != warmup + rounds
            or any(type(value) is not int or value != (1 if i == 0 else accept)
                   for i, value in enumerate(counts))):
        raise ValueError(f"Expected one anchor token on the first warmup and exactly {accept} tokens on each later step")
