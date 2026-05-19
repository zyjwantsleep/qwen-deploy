#!/usr/bin/env bash
set -euo pipefail

NVCC="${NVCC:-nvcc}"
OUT="qfast/libqfast_kernels.so"

"${NVCC}" -O3 -lineinfo -std=c++17 --default-stream per-thread -Xcompiler -fPIC -shared \
  -I. \
  qfast/runtime/qfast.cpp \
  qfast/kernels/int4_gemv.cu \
  qfast/kernels/int4_tile8x64_gemv.cu \
  qfast/kernels/rmsnorm.cu \
  qfast/kernels/attention.cu \
  qfast/kernels/logits.cu \
  -o "${OUT}"

echo "built ${OUT}"
