#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker run --rm --network none --runtime=runc --pull=never --cpuset-cpus 2-5 \
  --user "$(id -u):$(id -g)" -v "$PWD:/src/ext/keeper" -v "$(cd ../../include && pwd):/src/include:ro" -w /src/ext/keeper --entrypoint nvcc \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 -std=c++17 -O2 -arch=sm_120 \
  -Xcompiler=-Wall keeper.cu -ldl -l:libcrypto.so.3 -o keeper-standalone
