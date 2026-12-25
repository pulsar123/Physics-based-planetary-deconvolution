// fk.cu: CUDA kernels of the fast multi-frame solver (fmfbd.py).  Called from Python through ctypes with torch tensor pointers (same CUDA context).
// Warp model: every window column x of frame b is displaced by its own (uy, ux):  frame(y, x) = m(y + py - uy, x + px - ux),
// m = band-limited model image on the full-resolution grid, evaluated with a Kaiser-Bessel kernel of NT taps (NUFFT style; the caller divides the
// spectrum by the kernel's transform, so the displacement is exact to ~1e-6 for signals below 0.25 cycles/px).
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include "pixel.h"
#define NT 6
static __device__ __forceinline__ float kb(float t, float beta, float i0b) { float s = 1.0f - (2.0f*t/NT)*(2.0f*t/NT); return s > 0 ? cyl_bessel_i0f(beta*sqrtf(s))/i0b : 0.0f; }
static __device__ __forceinline__ float dkb(float t, float beta, float i0b) {   // d/dt
    float s = 1.0f - (2.0f*t/NT)*(2.0f*t/NT); if (s <= 1e-7f) return 0.0f; float r = sqrtf(s); return cyl_bessel_i1f(beta*r)/i0b*beta*(-4.0f*t/(NT*NT))/r; }
// one thread per (frame, window column): interpolate the model along the column, compare with the raw sites, accumulate the shift normal equations,
// and spread the innovation back vertically (adjoint) -> q(b, row on the full grid, window column)
static __global__ void k_fwd(const float* __restrict__ m, const float* __restrict__ U, const uint8_t* __restrict__ D, const float* __restrict__ isd,
                      int B, int Hf, int Wf, int H, int W, int py, int px, int nsub, int sbits, Cam cam, float beta, float i0b, float* __restrict__ q, float* __restrict__ S, int adj) {
    long id = (long)blockIdx.x*blockDim.x + threadIdx.x; if (id >= (long)B*W) return; int b = id/W, x = id%W; const int Hs = H/2, Ws = W/2;
    // which sub-lattices have sites in this column (offsets packed as 2 bits (sy, sx) each)
    int sub[2] = {-1, -1};           // sub[parity of y] = lattice index
    for (int s = 0; s < nsub; s++) { int sy = (sbits >> (2*s + 1)) & 1, sx = (sbits >> (2*s)) & 1; if ((x & 1) == sx) sub[sy] = s; }
    const float uy = U[(b*(long)W + x)*2], ux = U[(b*(long)W + x)*2 + 1]; const float* mb = m + (long)b*Hf*Wf; float* qb = q + (long)b*Hf*W + x;
    float fx = x + px - ux; int x0 = (int)floorf(fx) - NT/2 + 1; float wx[NT], dx[NT], wy[NT], dy[NT];
    for (int j = 0; j < NT; j++) { float t = fx - (x0 + j); wx[j] = kb(t, beta, i0b); dx[j] = dkb(t, beta, i0b); }
    float oy = py - uy; int y0 = (int)floorf(oy) - NT/2 + 1;
    for (int j = 0; j < NT; j++) { float t = oy - (y0 + j); wy[j] = kb(t, beta, i0b); dy[j] = dkb(t, beta, i0b); }
    if (x0 < 0) x0 += Wf; bool wrap = x0 + NT > Wf;
    float h[NT], hd[NT], acc[NT]; for (int j = 0; j < NT; j++) acc[j] = 0;
    float s_[6] = {0, 0, 0, 0, 0, 0}; double nll = 0;
    if (adj) for (int r = 0; r < (y0 > 0 ? y0 : 0) && r < Hf; r++) qb[(long)r*W] = 0;
    for (int y = -(NT - 1); y < H; y++) {
        int r = y + y0 + NT - 1; int rr = r < 0 ? r + Hf : (r >= Hf ? r - Hf : r); const float* mr = mb + (long)rr*Wf; float a = 0, ad = 0;      // newest row of the 6-row stencil
        for (int j = 0; j < NT; j++) { int c = x0 + j; if (wrap && c >= Wf) c -= Wf; float v = mr[c]; a += wx[j]*v; ad += dx[j]*v; }
        for (int j = 0; j < NT - 1; j++) { h[j] = h[j + 1]; hd[j] = hd[j + 1]; } h[NT - 1] = a; hd[NT - 1] = ad;
        if (y < 0) continue;
        int l = sub[y & 1];
        if (l >= 0) {
            float mu = 0, gy = 0, gx = 0; for (int j = 0; j < NT; j++) { mu += wy[j]*h[j]; gy += dy[j]*h[j]; gx += wy[j]*hd[j]; }     // gx, gy: d mu / d(position)
            long k = ((long)l*Hs + (y >> 1))*Ws + (x >> 1); float w = isd[k], e, g, cu, nl; pixel(cam, D + ((long)b*nsub + l)*Hs*Ws, y >> 1, x >> 1, Hs, Ws, mu, w, e, g, cu, nl); nll += nl;
            gx = -gx; gy = -gy;                      // d mu / d u
            s_[0] += cu*gy*gy; s_[1] += cu*gy*gx; s_[2] += cu*gx*gx; s_[3] += g*gy; s_[4] += g*gx;
            if (adj) for (int j = 0; j < NT; j++) acc[j] += wy[j]*e;
        }
        if (adj) { int r0 = y + y0; if (r0 >= 0 && r0 < Hf) qb[(long)r0*W] = acc[0]; for (int j = 0; j < NT - 1; j++) acc[j] = acc[j + 1]; acc[NT - 1] = 0; }
    }
    if (adj) for (int j = 0; j < NT - 1; j++) { int r0 = H + y0 + j; if (r0 >= 0 && r0 < Hf) qb[(long)r0*W] = acc[j]; }
    if (adj) for (int r = H + y0 + NT - 1; r < Hf; r++) if (r >= 0) qb[(long)r*W] = 0;
    float* So = S + ((long)b*W + x)*6; for (int j = 0; j < 5; j++) So[j] = s_[j]; So[5] = (float)nll;
}
// horizontal adjoint: one thread per (frame, grid column) -> e(b, row, col) = sum_x phi(x + px - ux(x) - col) q(b, row, x)
static __global__ void k_adjx(const float* __restrict__ q, const float* __restrict__ U, int B, int Hf, int Wf, int W, int px, float beta, float i0b, float* __restrict__ e) {
    long id = (long)blockIdx.x*blockDim.x + threadIdx.x; if (id >= (long)B*Wf) return; int b = id/Wf, c = id%Wf; const float* Ub = U + (long)b*W*2; const float* qb = q + (long)b*Hf*W;
    int xc = c - px; xc = xc < 0 ? 0 : (xc >= W ? W - 1 : xc); float u0 = Ub[2*xc + 1]; int x0 = (int)floorf(c - px + u0) - NT/2 - 1; const int NC = NT + 4; float w[NC]; int n0 = NC, n1 = 0;
    for (int j = 0; j < NC; j++) { int x = x0 + j; w[j] = 0; if (x >= 0 && x < W) { float t = x + px - Ub[2*x + 1] - c; w[j] = kb(t, beta, i0b); if (w[j] != 0) { if (j < n0) n0 = j; n1 = j + 1; } } }
    float* eb = e + (long)b*Hf*Wf + c;
    for (int r = 0; r < Hf; r++) { const float* qr = qb + (long)r*W + x0; float a = 0; for (int j = n0; j < n1; j++) a += w[j]*qr[j]; eb[(long)r*Wf] = a; }
}
extern "C" {
double fk_i0(double x) { double s = 1, t = 1; for (int k = 1; k < 200; k++) { t *= (x/2/k)*(x/2/k); s += t; if (t < 1e-17*s) break; } return s; }
int fk_warp(const float* m, const float* U, const uint8_t* D, const float* isd, int B, int Hf, int Wf, int H, int W, int py, int px, int nsub, int sbits, const float* tab, int nm, int rule, const float* cp, float beta, float* q, float* S, float* e, void* stream) {
    cudaStream_t st = (cudaStream_t)stream; Cam cam = {tab, nm, rule, cp[0], cp[1], cp[2], cp[3]}; float i0b = (float)fk_i0(beta); long n1 = (long)B*W; int adj = e != nullptr;
    k_fwd<<<(unsigned)((n1 + 127)/128), 128, 0, st>>>(m, U, D, isd, B, Hf, Wf, H, W, py, px, nsub, sbits, cam, beta, i0b, q, S, adj);
    if (adj) { long n2 = (long)B*Wf; k_adjx<<<(unsigned)((n2 + 127)/128), 128, 0, st>>>(q, U, B, Hf, Wf, W, px, beta, i0b, e); }
    return (int)cudaGetLastError(); }
}
