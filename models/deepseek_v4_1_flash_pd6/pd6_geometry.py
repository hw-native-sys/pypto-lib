# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Process-wide DSpark geometry for the PD6 compiler and worker."""

import os


def draft_width():
    value = os.environ.get("PYPTO_V41_DSPARK_K", "5")
    if value not in ("3", "5"):
        raise ValueError("PYPTO_V41_DSPARK_K must be 3 or 5")
    return int(value)


def serving_geometry():
    """The two native graph profiles have different padded row counts."""
    width = draft_width()
    batch = 8 if width == 3 else 10
    if os.environ.get("PYPTO_V41_DECODE_BATCH", str(batch)) != str(batch):
        raise ValueError(f"PD6 K={width} requires PYPTO_V41_DECODE_BATCH={batch}")
    return width, batch
