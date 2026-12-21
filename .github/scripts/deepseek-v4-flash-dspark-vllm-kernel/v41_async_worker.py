# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Optional pre-recorded and asynchronous variants of the V4.1 worker."""

from v41_pipeline import AsyncRank, PreRecordedRank
from v41_worker import V41Worker
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput


class _DecodeOutput(AsyncModelRunnerOutput):
    def __init__(self, request_id, future):
        self.output = ModelRunnerOutput(req_ids=[request_id], sampled_token_ids=[[]], pooler_output=[])
        self.future = future

    def get_kv_connector_output(self):
        return self.output.kv_connector_output

    def get_output(self):
        self.output.sampled_token_ids[0] = list(self.future.result())
        return self.output


class PreRecordedWorker(V41Worker):
    rank_type = PreRecordedRank


class AsyncWorker(V41Worker):
    rank_type = AsyncRank

    def _output(self, result):
        return _DecodeOutput(self.request_id, result)
