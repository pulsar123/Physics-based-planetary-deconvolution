// admm.cu: element-wise steps of the object solver (image.py) in single precision.
//   minimise  data(x) + lam sum_pixels ( sqrt( sum_colours |grad x_c|^2 + eps^2 ) - eps ),  x >= 0
// split variables v = grad x, w = x with scaled duals u; stored per pixel: u (3 numbers) and a = v - u, w - uw (3 numbers).  Images (np problems, nc colours, H, W), periodic.
#include <cuda_runtime.h>
#include <cstdio>
__global__ void k_prox(const float* x, float* u, float* a, const float* kap, float eps, int pos, int np, int nc, int H, int W) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; long N = (long)H*W; if (i >= N) return; int p = blockIdx.y; int yy = i/W, xx = i - yy*W; long iy = (long)(yy + 1 < H ? yy + 1 : 0)*W + xx, ix = (long)yy*W + (xx + 1 < W ? xx + 1 : 0);
    float ty[4], tx[4], s2 = 0, xc[4];
    for (int c = 0; c < nc; c++) { const float* q = x + ((long)p*nc + c)*N; const float* v = u + ((long)p*nc + c)*3*N; xc[c] = q[i]; ty[c] = q[iy] - q[i] + v[i]; tx[c] = q[ix] - q[i] + v[N + i]; s2 += ty[c]*ty[c] + tx[c]*tx[c]; }
    float tn = sqrtf(s2), k = kap[p], s = fmaxf(tn - k, tn*eps/(eps + k)*0.5f);       // s + k s/sqrt(s^2 + eps^2) = tn
    for (int it = 0; it < 7; it++) { float q = sqrtf(s*s + eps*eps); float g = s + k*s/q - tn; s = fmaxf(s - g/(1.0f + k*eps*eps/(q*q*q)), 0.0f); }
    s = fminf(s, tn); float r = tn > 1e-30f ? s/tn : 0.0f;
    for (int c = 0; c < nc; c++) {
        float* U = u + ((long)p*nc + c)*3*N; float* A = a + ((long)p*nc + c)*3*N; float vy = ty[c]*r, vx = tx[c]*r, t = xc[c] + U[2*N + i], w = pos ? fmaxf(t, 0.0f) : t;
        U[i] = ty[c] - vy; U[N + i] = tx[c] - vx; U[2*N + i] = t - w; A[i] = 2*vy - ty[c]; A[N + i] = 2*vx - tx[c]; A[2*N + i] = 2*w - t;
    }
}
__global__ void k_rhs(const float* a, float* out, const float* rv, const float* rw, int nc, int H, int W) {     // rv D'(v - u) + rw (w - uw)
    int i = blockIdx.x*blockDim.x + threadIdx.x; long N = (long)H*W; if (i >= N) return; int j = blockIdx.y; int yy = i/W, xx = i - yy*W; long iy = (long)(yy > 0 ? yy - 1 : H - 1)*W + xx, ix = (long)yy*W + (xx > 0 ? xx - 1 : W - 1);
    const float* A = a + (long)j*3*N; int p = j/nc; out[(long)j*N + i] = rv[p]*((A[iy] - A[i]) + (A[N + ix] - A[N + i])) + rw[p]*A[2*N + i];
}
__global__ void k_div(const float* F, const float* Aq, const float* Bq, const float* DD, float* X, const float* rv, const float* rw, int nc, long nk) {      // (Aq + F)/(Bq + rv DD + rw), complex
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= nk) return; int j = blockIdx.y; int p = j/nc; long o = (long)j*nk + i; float d = 1.0f/(Bq[o] + rv[p]*DD[i] + rw[p]); X[2*o] = (Aq[2*o] + F[2*o])*d; X[2*o + 1] = (Aq[2*o + 1] + F[2*o + 1])*d;
}
extern "C" int fk_prox(const float* x, float* u, float* a, const float* kap, float eps, int pos, int np, int nc, int H, int W, void* st) { k_prox<<<dim3((H*W + 255)/256, np), 256, 0, (cudaStream_t)st>>>(x, u, a, kap, eps, pos, np, nc, H, W); return cudaGetLastError(); }
extern "C" int fk_rhs(const float* a, float* out, const float* rv, const float* rw, int np, int nc, int H, int W, void* st) { k_rhs<<<dim3((H*W + 255)/256, np*nc), 256, 0, (cudaStream_t)st>>>(a, out, rv, rw, nc, H, W); return cudaGetLastError(); }
extern "C" int fk_div(const float* F, const float* Aq, const float* Bq, const float* DD, float* X, const float* rv, const float* rw, int np, int nc, long nk, void* st) { k_div<<<dim3((unsigned)((nk + 255)/256), np*nc), 256, 0, (cudaStream_t)st>>>(F, Aq, Bq, DD, X, rv, rw, nc, nk); return cudaGetLastError(); }
