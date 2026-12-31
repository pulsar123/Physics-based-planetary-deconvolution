#!/bin/bash
# builds the CUDA kernels of the fast solver (needs nvcc; RTX 40xx = sm_89, "native" picks the installed GPU)
cd "$(dirname "$0")" || exit 1; mkdir -p ../../data/scratch_s15 ../../data/scratch_s16 ../../out/s15          # folders the programs write to
command -v nvcc > /dev/null || PATH=$PATH:/usr/local/cuda/bin; command -v nvcc > /dev/null || { echo "nvcc not found: install the CUDA toolkit, or add its bin folder to PATH"; exit 1; }
nvcc -O3 -std=c++17 --use_fast_math -arch=${CUDA_ARCH:-native} -shared -Xcompiler -fPIC fk.cu pupil.cu lbfgs.cu warp2.cu admm.cu slope.cu stack.cu sites.cu turn.cu -o libfk_new.so && mv libfk_new.so libfk.so && echo "built $(pwd)/libfk.so"
