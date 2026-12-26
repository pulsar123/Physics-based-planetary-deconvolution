// lbfgs.cu: one step of L-BFGS for many independent problems at once (rows), one thread block per row: Armijo test of the trial point, update of the history, two-loop recursion, next trial point.
// S, Y (hist, n, d), rho (hist, n), gam, alpha, gtp (n), f, ft (n) double; x, g: accepted point; xt, gt: trial point; p: direction.  start: only the first direction and trial point
#include <cuda_runtime.h>
template<int NT> static __device__ __forceinline__ float total(float a, float* red, int t) {          // sum over all threads of the block
    for (int k = 16; k; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    if (NT == 32) return a;
    if (!(t & 31)) red[t >> 5] = a;
    __syncthreads(); float s = 0; for (int i = 0; i < NT/32; i++) s += red[i]; __syncthreads(); return s; }
template<int NT> static __global__ void k_step(float* __restrict__ S, float* __restrict__ Y, float* __restrict__ rho, float* __restrict__ gam, float* __restrict__ alpha, float* __restrict__ gtp, double* __restrict__ f, const double* __restrict__ ft,
        float* __restrict__ x, float* __restrict__ g, float* __restrict__ xt, const float* __restrict__ gt, float* __restrict__ p, int hist, int n, int d, float c1, int start) {
    extern __shared__ float q[]; float* red = q + d; const int b = blockIdx.x, t = threadIdx.x; const long o = (long)b*d, st = (long)n*d; float al[16], G = gam[b], A = alpha[b]; bool ok = start != 0;
    #define EACH for (int j = t; j < d; j += NT)
    if (!start) { ok = ft[b] <= f[b] + (double)c1*(double)(A*gtp[b]);
        if (ok) { float sy = 0, yy = 0; EACH { float s = xt[o + j] - x[o + j], y = gt[o + j] - g[o + j]; sy += s*y; yy += y*y; } sy = total<NT>(sy, red, t); yy = total<NT>(yy, red, t);
            if (sy > 1e-10f*yy) { EACH { float s = xt[o + j] - x[o + j], y = gt[o + j] - g[o + j]; for (int i = 0; i + 1 < hist; i++) { S[i*st + o + j] = S[(i + 1)*st + o + j]; Y[i*st + o + j] = Y[(i + 1)*st + o + j]; } S[(hist - 1)*st + o + j] = s; Y[(hist - 1)*st + o + j] = y; }
                __syncthreads(); if (!t) { for (int i = 0; i + 1 < hist; i++) rho[i*n + b] = rho[(i + 1)*n + b]; rho[(hist - 1)*n + b] = 1/fmaxf(sy, 1e-30f); } __syncthreads(); G = sy/fmaxf(yy, 1e-30f); }
            EACH { x[o + j] = xt[o + j]; g[o + j] = gt[o + j]; } A = 1; if (!t) f[b] = ft[b]; }
        else A *= 0.3f; }
    if (ok) { EACH q[j] = g[o + j];
        for (int i = hist - 1; i >= 0; i--) { float r = rho[i*n + b], a = 0; if (r == 0) { al[i] = 0; continue; } EACH a += S[i*st + o + j]*q[j]; a = r*total<NT>(a, red, t); al[i] = a; EACH q[j] -= a*Y[i*st + o + j]; }
        EACH q[j] *= G;
        for (int i = 0; i < hist; i++) { float r = rho[i*n + b], a = 0; if (r == 0) continue; EACH a += Y[i*st + o + j]*q[j]; a = al[i] - r*total<NT>(a, red, t); EACH q[j] += a*S[i*st + o + j]; }
        EACH p[o + j] = -q[j]; }
    float gp = 0, gg = 0; EACH { gp += g[o + j]*p[o + j]; gg += g[o + j]*g[o + j]; } gp = total<NT>(gp, red, t); gg = total<NT>(gg, red, t);
    if (gp >= 0) { EACH p[o + j] = -g[o + j]*G; gp = -gg*G; }
    EACH xt[o + j] = x[o + j] + A*p[o + j];
    __syncthreads(); if (!t) { gam[b] = G; alpha[b] = A; gtp[b] = gp; } }
extern "C" int lb_step(float* S, float* Y, float* rho, float* gam, float* alpha, float* gtp, double* f, const double* ft, float* x, float* g, float* xt, const float* gt, float* p, int hist, int n, int d, float c1, int start, void* st) {
    if (hist > 16 || d > 11000) return -1;
    if (d <= 256) k_step<32><<<n, 32, (d + 16)*4, (cudaStream_t)st>>>(S, Y, rho, gam, alpha, gtp, f, ft, x, g, xt, gt, p, hist, n, d, c1, start);
    else k_step<256><<<n, 256, (d + 16)*4, (cudaStream_t)st>>>(S, Y, rho, gam, alpha, gtp, f, ft, x, g, xt, gt, p, hist, n, d, c1, start);
    return (int)cudaGetLastError(); }
