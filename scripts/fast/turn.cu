// turn.cu: the picture of a turning globe (derotate.py).  Every pixel of the globe looks up the place where its cloud was in a slot, on the 16 pixels around it (cubic convolution), and the transpose of that.
// Positions come as a corner pixel (int) and two fractions (float) per pixel and slot: 12 bytes instead of 200 for the table of indices and weights.
#include <cuda_runtime.h>
#include <cstdio>
__device__ inline void cubic(double f, double* w) { w[0] = ((-.5*f + 1)*f - .5)*f; w[1] = (1.5*f - 2.5)*f*f + 1; w[2] = ((-1.5*f + 2)*f + .5)*f; w[3] = (.5*f - .5)*f*f; }
__global__ void k_look(const double* v, const int* at, const float* fy, const float* fx, double* out, long n, int W) {          // out[i] = sum of 16 weights x v
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return; double a[4], b[4], s = 0; cubic(fy[i], a); cubic(fx[i], b); const double* q = v + at[i];
    for (int y = 0; y < 4; y++, q += W) s += a[y]*(b[0]*q[0] + b[1]*q[1] + b[2]*q[2] + b[3]*q[3]); out[i] = s;
}
__global__ void k_drop(const double* v, const int* at, const float* fy, const float* fx, double* out, long n, int W) {          // transpose: v[i] is spread over the 16 pixels
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= n || v[i] == 0) return; double a[4], b[4]; cubic(fy[i], a); cubic(fx[i], b); double* q = out + at[i];
    for (int y = 0; y < 4; y++, q += W) for (int x = 0; x < 4; x++) atomicAdd(q + x, v[i]*a[y]*b[x]);
}
extern "C" int fk_turn_look(const double* v, const int* at, const float* fy, const float* fx, double* out, long n, int W, void* st) { k_look<<<(unsigned)((n + 255)/256), 256, 0, (cudaStream_t)st>>>(v, at, fy, fx, out, n, W); int e = cudaGetLastError(); if (e) fprintf(stderr, "turn.cu: %s\n", cudaGetErrorString((cudaError_t)e)); return e; }
extern "C" int fk_turn_drop(const double* v, const int* at, const float* fy, const float* fx, double* out, long n, int W, void* st) { k_drop<<<(unsigned)((n + 255)/256), 256, 0, (cudaStream_t)st>>>(v, at, fy, fx, out, n, W); int e = cudaGetLastError(); if (e) fprintf(stderr, "turn.cu: %s\n", cudaGetErrorString((cudaError_t)e)); return e; }
