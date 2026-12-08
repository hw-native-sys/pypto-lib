# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stable Kernel metadata staging and capture replay observation."""


def validate_active_batch(num_reqs, *, batch, async_scheduling, capture):
    """Reject unsupported partial execution before staging or model submission."""
    if (async_scheduling or capture) and num_reqs not in (0, batch):
        raise ValueError("Kernel async or capture cannot continue a partial active batch")


def stage_inputs(values, input_ids, metadata):
    """Copy active decode metadata and initialize the uncovered page-table suffix."""
    batch = values["seq_lens"].shape[0]
    source = metadata.block_tables
    table = values["block_table"].view(batch, -1)
    if input_ids.shape != (batch,) or source.ndim != 2 or source.shape[0] != batch:
        raise ValueError("expected a complete 16-request decode batch")
    width = source.shape[1]
    if width > table.shape[1]:
        raise ValueError("block table exceeds the Kernel staging capacity")
    values["sampled_ids_in"][:, 0].copy_(input_ids)
    values["seq_lens"].copy_(metadata.seq_lens[:batch])
    values["slot_mapping"].copy_(metadata.slot_mapping[:batch])
    if width < table.shape[1]:
        table[:, width:].fill_(-1)
    table[:, :width].copy_(source)
    return table


class ReplayCounter:
    """Observe successful replay submissions for one captured graph."""

    def __init__(self, graph):
        self.graph = graph
        self.native = graph.replay
        self.had_instance_replay = "replay" in vars(graph)
        self.calls = 0
        self.failures = 0
        graph.replay = self

    def check(self, graph):
        if graph is not self.graph or graph.replay is not self:
            raise RuntimeError("captured graph or replay method was replaced")

    def check_submission(self, graph, previous_calls, previous_failures):
        self.check(graph)
        if self.calls - previous_calls != 1 or self.failures != previous_failures:
            raise RuntimeError("vLLM did not replay the recorded decode graph")

    def __call__(self, *args, **kwargs):
        if self.native is None:
            raise RuntimeError("replay counter is closed")
        try:
            result = self.native(*args, **kwargs)
        except BaseException:
            self.failures += 1
            raise
        self.calls += 1
        return result

    def close(self):
        if self.graph is not None and self.graph.replay is self:
            if self.had_instance_replay:
                self.graph.replay = self.native
            else:
                del self.graph.replay
        self.graph = None
        self.native = None
