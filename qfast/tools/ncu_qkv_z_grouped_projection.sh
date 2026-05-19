#!/usr/bin/env bash
set -euo pipefail

if ! command -v ncu >/dev/null 2>&1; then
  echo "ncu not found in PATH" >&2
  exit 127
fi

batch="${1:-1}"
repeat="${2:-50}"
warmup="${3:-5}"
layer="${4:-0}"
pack="${5:-qfast/qwen35_4b.qfast}"

sections=(
  --section SpeedOfLight
  --section SchedulerStats
  --section MemoryWorkloadAnalysis
)
metrics="gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__pcsamp_warps_issue_stalled_long_scoreboard.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sector_hit_rate.pct"

for variant in baseline v1 v2; do
  ncu \
    --target-processes all \
    "${sections[@]}" \
    --metrics "$metrics" \
    --kernel-name regex:qfast_int4_tile8x64_.* \
    .venv312/bin/python qfast/bench/bench_qkv_z_grouped_projection.py \
      --variant "$variant" \
      --batches "$batch" \
      --repeat "$repeat" \
      --warmup "$warmup" \
      --layer "$layer" \
      --pack "$pack"
done
