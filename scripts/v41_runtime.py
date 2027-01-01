# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bridge PyPTO's short-lived Python orchestrations to Simpler's registered L3 API."""

from contextlib import contextmanager
import inspect
from threading import Lock


@contextmanager
def _registered(worker_type, run_type):
    submit, wait = worker_type.submit, run_type.wait
    param = inspect.signature(submit).parameters.get("callable")
    if not param or getattr(param.annotation, "__name__", param.annotation) != "CallableHandle":
        yield
        return

    # Hold registrations over asynchronous execution. Keep the real RunHandle
    # so PyPTO can recover accepted submissions and preserve two in-flight steps.
    registered = {}
    lock = Lock()
    callbacks = {
        ("pypto.runtime.comm_domain", "create"),
        ("pypto.runtime.distributed_runner", "orch_fn"),
    }

    def dispatch(worker, callable, *args, **kwargs):
        if worker.level != 3 or not inspect.isfunction(callable) or (callable.__module__, callable.__name__) not in callbacks:
            return submit(worker, callable, *args, **kwargs)
        token = worker.register(callable, kind="orch")
        # On a failed submit the native worker may still own accepted work.
        # Worker shutdown then owns reclamation, just as for a failed wait.
        run = submit(worker, token, *args, **kwargs)
        with lock:
            registered[run] = worker, token
        return run

    def retire(run, *args, **kwargs):
        result = wait(run, *args, **kwargs)
        with lock:
            item = registered.pop(run, None)
        if item:
            worker, token = item
            worker.unregister(token)
        return result

    worker_type.submit = dispatch
    run_type.wait = retire
    try:
        yield
    finally:
        worker_type.submit = submit
        run_type.wait = wait
        registered.clear()


@contextmanager
def registered_orchestration():
    """Apply only during device execution in this process. Leave older APIs untouched."""
    from simpler import worker

    if not hasattr(worker, "RunHandle") or not hasattr(worker.Worker, "submit"):
        yield
        return
    with _registered(worker.Worker, worker.RunHandle):
        yield
