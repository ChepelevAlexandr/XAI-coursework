#!/usr/bin/env bash
# From a clean checkout with Python 3.12.16 and the locked Linux environment.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_CORETYPE=Haswell LOKY_MAX_CPU_COUNT=1 PYTHONHASHSEED=0
(cd results/alarm && sha256sum --check --quiet SHA256SUMS)
case "${1:-verify}" in
  verify)
    python -B -m scripts.alarm_stats --check
    python -B -m scripts.check_alarm
    python -B -m scripts.alarm_transfer --out results/alarm/old --check
    python -B -m scripts.alarm_controls --out results/alarm/controls --check
    python -B -m unittest discover -s tests -p 'test_alarm*.py'
    exit 0 ;;
  demo)
    python -B -m scripts.alarm_demo --scenario uniform --rep 0
    python -B -m scripts.alarm_demo --scenario uncertain2 --rep 62
    python -B -m scripts.alarm_demo --scenario uniform --rep 84
    exit 0 ;;
  smoke) ids=(10003 10004) ;;
  full) ids=(1 107 110 146 148 149 165 176 186 242 267 285 291 294 464 545 602 850 10003 10004 275 357 864) ;;
  subset)
    shift
    if (( $# == 0 )); then echo 'Specify dataset IDs' >&2; exit 2; fi
    ids=("$@") ;;
  controls)
    mkdir -p runs
    tmp=$(mktemp -d runs/controls-XXXXXXXX)
    python -B -m scripts.alarm_controls 1 107 110 146 148 149 165 176 186 242 267 285 291 294 464 545 602 850 10003 10004 --out "$tmp"
    python -B -m scripts.alarm_controls --out "$tmp"
    for path in results/alarm/controls/*; do cmp "$path" "$tmp/$(basename "$path")"; done
    exit 0 ;;
  old)
    mkdir -p runs
    tmp=$(mktemp -d runs/old-XXXXXXXX)
    python -B -m scripts.alarm_transfer 2 222 372 468 94 159 327 350 --out "$tmp"
    python -B -m scripts.alarm_transfer --out "$tmp"
    for path in results/alarm/old/*; do cmp "$path" "$tmp/$(basename "$path")"; done
    exit 0 ;;
  *) echo 'Expected verify | demo | smoke | full | subset ID ... | old | controls' >&2; exit 2 ;;
esac
mkdir -p runs
tmp=$(mktemp -d runs/alarm-XXXXXXXX)
echo "$tmp"
python -B -m scripts.alarm_run signals "${ids[@]}" --out "$tmp"
python -B -m scripts.alarm_run evaluate "${ids[@]}" --out "$tmp"
python -B -m scripts.alarm_pack --verify "$tmp/public"
