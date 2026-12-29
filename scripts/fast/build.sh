#!/bin/bash
# builds the CUDA kernels of the fast solver (needs nvcc; RTX 40xx = sm_89, "native" picks the installed GPU)
cd "$(dirname "$0")" && nvcc -O3 -std=c++17 --use_fast_math -arch=${CUDA_ARCH:-native} -shared -Xcompiler -fPIC fk.cu pupil.cu lbfgs.cu warp2.cu admm.cu slope.cu stack.cu sites.cu turn.cu -o libfk_new.so && mv libfk_new.so libfk.so && echo "built $(pwd)/libfk.so"
