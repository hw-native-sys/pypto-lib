#!/usr/bin/env bash
# Activate the same Python and runtime environment on the host and the allocated device.
set -eo pipefail
if [[ ${1:-} == --submit ]]; then
  ndev=$2
  directory=$3
  limit=$4
  flags=()
  if (( ndev > 1 )); then
    flags+=(--device-num "$ndev" --ignore-whitelist)
  fi
  # task-submit may truncate the environment. Replay with the host toolchain.
  printf -v command 'cd %q &&' "$PWD"
  for key in PYPTO_PROG_BUILD_DIR PYPTO_SRC PTO_ISA_COMMIT PTOAS_ROOT; do
    if [[ -v $key ]]; then
      printf -v command '%s %s=%q' "$command" "$key" "${!key}"
    fi
  done
  printf -v command '%s bash .github/scripts/run_device_tests.sh --replay %q' "$command" "$directory"
  exec task-submit --device auto "${flags[@]}" --timeout 3600 --max-time "$limit" --run "$command"
fi

if [[ ${1:-} == --replay ]]; then
  directory=$2
  date +%s%N > "$directory/replay-times"
  trap 'date +%s%N >> "$directory/replay-times"' EXIT
fi
source activate.sh
export PYPTO_BENCH=0 PYPTO_LOG_LEVEL=error PYPTO_WARNING_LEVEL=none PYPTO_RUNTIME_LOG=error
export PYTHONPATH="$PWD"
if [[ ${1:-} == --replay ]]; then
  unset PYPTO_CI_DEVICE_COUNT
  python .github/scripts/ci_device.py "$directory" -d "${TASK_DEVICE:?task-submit must allocate the devices}"
else
  # Host case processes import the dispatch helper when golden.run enters device CI.
  export PYTHONPATH="$PYTHONPATH:$PWD/.github/scripts"
  exec python .github/scripts/run_device_tests.py
fi
