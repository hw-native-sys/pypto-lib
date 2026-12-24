#!/usr/bin/env bash
# Activate the same Python and runtime environment on the host and the allocated device.
set -eo pipefail
if [[ ${1:-} == --submit ]]; then
  ndev=$2
  shift 2
  flags=()
  if (( ndev > 1 )); then
    flags+=(--device-num "$ndev" --ignore-whitelist)
  fi
  max_time=${PYPTO_CI_DEVICE_MAX_TIME:-900}
  printf -v command 'cd %q && PYPTO_PROG_BUILD_DIR=%q PYPTO_CI_DEVICE_MAX_TIME=%q bash .github/scripts/run_device_tests.sh' \
    "$PWD" "${PYPTO_PROG_BUILD_DIR:-}" "$max_time"
  printf -v args ' %q' "$@"
  exec task-submit --device auto "${flags[@]}" --timeout 3600 --max-time "$max_time" --run "$command$args"
fi

SECONDS=0
source activate.sh
export PYPTO_BENCH=0 PYPTO_LOG_LEVEL=error PYPTO_WARNING_LEVEL=none PYPTO_RUNTIME_LOG=error
export PYTHONPATH="$PWD"
if (( $# )); then
  unset PYPTO_CI_DEVICE_COUNT
  # Activation runs inside the queue's execution limit.
  export PYPTO_CI_DEVICE_MAX_TIME=$((PYPTO_CI_DEVICE_MAX_TIME - SECONDS))
  exec python "$@" -d "${TASK_DEVICE:?task-submit must allocate the devices}"
fi
# Host case processes import the dispatch helper when golden.run enters device CI.
export PYTHONPATH="$PYTHONPATH:$PWD/.github/scripts"
exec python .github/scripts/run_device_tests.py
