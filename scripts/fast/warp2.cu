// warp2.cu: raw sites of a frame against a model image seen through a smooth 2-D displacement field (seeing-induced image warp).
//   frame(y, x) = m(y + py - uy(y, x), x + px - ux(y, x));   u: bilinear on a coarse lattice (spacing CELL px), one lattice per frame.
// m is band-limited (< 0.23 cycles/px), evaluated with a 4 x 4 Kaiser-Bessel kernel (error ~1e-4).  Likelihood: Gaussian, censored below the black level.
// One thread block per 32 x 32 px tile of a frame; the innovation is spread back (adjoint) into on-chip memory, then added to the full grid.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "pixel.h"
#define NT 4
#define TILE 32
#define CELL 16
#define DU 5
#define SG (TILE + NT + 2*DU + 1)
static __device__ __forceinline__ void kbw(float f, float beta, float i0b, float* w, float* d) {      // f = distance to the first tap; weights and d/d(position)
    for (int j = 0; j < NT; j++) { float t = f - j, s = 1.0f - (2.0f*t/NT)*(2.0f*t/NT); if (s <= 1e-7f) { w[j] = s > 0 ? 1.0f/i0b : 0.0f; d[j] = 0; continue; } float r = sqrtf(s); w[j] = cyl_bessel_i0f(beta*r)/i0b; d[j] = cyl_bessel_i1f(beta*r)/i0b*beta*(-4.0f*t/(NT*NT))/r; } }
static __global__ void k_warp2(const float* __restrict__ m, const float* __restrict__ U, const uint8_t* __restrict__ D, const float* __restrict__ isd, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx,
                        int nsub, int sbits, Cam cam, float beta, float i0b, float* __restrict__ S, float* __restrict__ e, int adj) {
    __shared__ float G[SG*SG]; __shared__ float A[256][6]; const int TX = (W + TILE - 1)/TILE, TY = (H + TILE - 1)/TILE, NC = TX*TY; const int b = blockIdx.x/NC, tl = blockIdx.x%NC, ty = tl/TX, tx = tl%TX, t = threadIdx.x, i = t >> 4, j = t & 15, Hs = H/2, Ws = W/2;
    const float* Ub = U + (long)b*Cy*Cx*2; const float* mb = m + (long)b*Hf*Wf; float s_[6] = {0, 0, 0, 0, 0, 0};
    // base of the on-chip sub-grid from the displacement at the tile centre
    int ccy = min(2*ty + 1, Cy - 1), ccx = min(2*tx + 1, Cx - 1); int Y0 = (int)floorf(ty*TILE + py - Ub[(ccy*Cx + ccx)*2]) - DU - NT/2, X0 = (int)floorf(tx*TILE + px - Ub[(ccy*Cx + ccx)*2 + 1]) - DU - NT/2;
    if (adj) { for (int k = t; k < SG*SG; k += 256) G[k] = 0; __syncthreads(); }
    for (int l = 0; l < nsub; l++) {
        int y = ty*TILE + 2*i + ((sbits >> (2*l + 1)) & 1), x = tx*TILE + 2*j + ((sbits >> (2*l)) & 1); if (y >= H || x >= W) continue;
        int cy = y/CELL, cx = x/CELL; float fy = (y - cy*CELL)*(1.0f/CELL), fx = (x - cx*CELL)*(1.0f/CELL); const float* u0 = Ub + (cy*Cx + cx)*2; const float* u1 = u0 + 2*Cx;
        float uy = (1 - fy)*((1 - fx)*u0[0] + fx*u0[2]) + fy*((1 - fx)*u1[0] + fx*u1[2]), ux = (1 - fy)*((1 - fx)*u0[1] + fx*u0[3]) + fy*((1 - fx)*u1[1] + fx*u1[3]);
        float gy_ = y + py - uy, gx_ = x + px - ux; int r0 = (int)floorf(gy_) - NT/2 + 1, c0 = (int)floorf(gx_) - NT/2 + 1; float wy[NT], dy[NT], wx[NT], dx[NT]; kbw(gy_ - r0, beta, i0b, wy, dy); kbw(gx_ - c0, beta, i0b, wx, dx);
        float mu = 0, gy = 0, gx = 0; for (int p = 0; p < NT; p++) { int r = r0 + p; r = r < 0 ? r + Hf : (r >= Hf ? r - Hf : r); const float* mr = mb + (long)r*Wf; float a = 0, ad = 0; for (int q = 0; q < NT; q++) { int c = c0 + q; c = c < 0 ? c + Wf : (c >= Wf ? c - Wf : c); float v = mr[c]; a += wx[q]*v; ad += dx[q]*v; } mu += wy[p]*a; gy += dy[p]*a; gx += wy[p]*ad; }
        long k = ((long)l*Hs + (y >> 1))*Ws + (x >> 1); float ei, g, cu, nl; pixel(cam, D + ((long)b*nsub + l)*Hs*Ws, y >> 1, x >> 1, Hs, Ws, mu, isd[k], ei, g, cu, nl); s_[5] += nl;
        gx = -gx; gy = -gy; s_[0] += cu*gy*gy; s_[1] += cu*gy*gx; s_[2] += cu*gx*gx; s_[3] += g*gy; s_[4] += g*gx;                 // derivatives with respect to u
        if (adj) { int rs = r0 - Y0, cs = c0 - X0; if (rs >= 0 && cs >= 0 && rs + NT <= SG && cs + NT <= SG) { for (int p = 0; p < NT; p++) for (int q = 0; q < NT; q++) atomicAdd(&G[(rs + p)*SG + cs + q], ei*wy[p]*wx[q]); }
            else { float* eb = e + (long)b*Hf*Wf; for (int p = 0; p < NT; p++) { int r = r0 + p; r = r < 0 ? r + Hf : (r >= Hf ? r - Hf : r); for (int q = 0; q < NT; q++) { int c = c0 + q; c = c < 0 ? c + Wf : (c >= Wf ? c - Wf : c); atomicAdd(&eb[(long)r*Wf + c], ei*wy[p]*wx[q]); } } } } }
    for (int q = 0; q < 6; q++) A[t][q] = s_[q]; __syncthreads();
    // sums per 16 x 16 px cell (8 x 8 threads each)
    if (t < 24) { int c = t/6, q = t%6, cy = c >> 1, cx = c & 1; float a = 0; for (int p = 0; p < 8; p++) for (int r = 0; r < 8; r++) a += A[(cy*8 + p)*16 + cx*8 + r][q]; int gy = 2*ty + cy, gx = 2*tx + cx; if (gy < Cy - 1 && gx < Cx - 1) S[(((long)b*(Cy - 1) + gy)*(Cx - 1) + gx)*6 + q] = a; }
    if (adj) { float* eb = e + (long)b*Hf*Wf; for (int k = t; k < SG*SG; k += 256) { float v = G[k]; if (v == 0) continue; int r = Y0 + k/SG, c = X0 + k%SG; r = r < 0 ? r + Hf : (r >= Hf ? r - Hf : r); c = c < 0 ? c + Wf : (c >= Wf ? c - Wf : c); atomicAdd(&eb[(long)r*Wf + c], v); } } }
// forward only: light mu expected at the raw sites, (n, nsub, H/2, W/2); one thread per site
static __global__ void k_model2(const float* __restrict__ m, const float* __restrict__ U, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, int nsub, int sbits, float beta, float i0b, float* __restrict__ out) {
    const long id = (long)blockIdx.x*blockDim.x + threadIdx.x; const int Hs = H/2, Ws = W/2; if (id >= (long)B*nsub*Hs*Ws) return; const int b = id/((long)nsub*Hs*Ws), k = id%((long)nsub*Hs*Ws), l = k/(Hs*Ws), i = (k/Ws)%Hs, j = k%Ws; const int y = 2*i + ((sbits >> (2*l + 1)) & 1), x = 2*j + ((sbits >> (2*l)) & 1);
    const float* Ub = U + (long)b*Cy*Cx*2; const float* mb = m + (long)b*Hf*Wf; int cy = y/CELL, cx = x/CELL; float fy = (y - cy*CELL)*(1.0f/CELL), fx = (x - cx*CELL)*(1.0f/CELL); const float* u0 = Ub + (cy*Cx + cx)*2; const float* u1 = u0 + 2*Cx;
    float uy = (1 - fy)*((1 - fx)*u0[0] + fx*u0[2]) + fy*((1 - fx)*u1[0] + fx*u1[2]), ux = (1 - fy)*((1 - fx)*u0[1] + fx*u0[3]) + fy*((1 - fx)*u1[1] + fx*u1[3]);
    float gy_ = y + py - uy, gx_ = x + px - ux; int r0 = (int)floorf(gy_) - NT/2 + 1, c0 = (int)floorf(gx_) - NT/2 + 1; float wy[NT], dy[NT], wx[NT], dx[NT]; kbw(gy_ - r0, beta, i0b, wy, dy); kbw(gx_ - c0, beta, i0b, wx, dx);
    float mu = 0; for (int p = 0; p < NT; p++) { int r = r0 + p; r = r < 0 ? r + Hf : (r >= Hf ? r - Hf : r); const float* mr = mb + (long)r*Wf; float a = 0; for (int q = 0; q < NT; q++) { int c = c0 + q; c = c < 0 ? c + Wf : (c >= Wf ? c - Wf : c); a += wx[q]*mr[c]; } mu += wy[p]*a; } out[id] = mu; }
extern "C" double fk_i0(double x);
extern "C" int fk_warp2(const float* m, const float* U, const uint8_t* D, const float* isd, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, int nsub, int sbits, const float* tab, int nm, int rule, const float* cp, float beta, float* S, float* e, void* st) { Cam cam = {tab, nm, rule, cp[0], cp[1], cp[2], cp[3]};
    int TX = (W + TILE - 1)/TILE, TY = (H + TILE - 1)/TILE; k_warp2<<<(unsigned)B*TX*TY, 256, 0, (cudaStream_t)st>>>(m, U, D, isd, B, Hf, Wf, H, W, py, px, Cy, Cx, nsub, sbits, cam, beta, (float)fk_i0(beta), S, e, e != nullptr); return (int)cudaGetLastError(); }

extern "C" int fk_model2(const float* m, const float* U, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, int nsub, int sbits, float beta, float* out, void* st) {
    long n = (long)B*nsub*(H/2)*(W/2); k_model2<<<(unsigned)((n + 255)/256), 256, 0, (cudaStream_t)st>>>(m, U, B, Hf, Wf, H, W, py, px, Cy, Cx, nsub, sbits, beta, (float)fk_i0(beta), out); return (int)cudaGetLastError(); }

// the pixel likelihood alone, for given light mu at every site: out (n, Hs, Ws, 3) = score, curvature, nll   (diagnostics, information tables)
static __global__ void k_pixels(const uint8_t* __restrict__ D, const float* __restrict__ mu, int n, int Hs, int Ws, Cam cam, float* __restrict__ out) {
    long id = (long)blockIdx.x*blockDim.x + threadIdx.x; if (id >= (long)n*Hs*Ws) return; int b = id/((long)Hs*Ws), k = id%((long)Hs*Ws); float e, g, cu, nl; pixel(cam, D + (long)b*Hs*Ws, k/Ws, k%Ws, Hs, Ws, mu[id], 1.0f, e, g, cu, nl); out[3*id] = -g; out[3*id + 1] = cu; out[3*id + 2] = nl; }
extern "C" int fk_pixels(const uint8_t* D, const float* mu, int n, int Hs, int Ws, const float* tab, int nm, int rule, const float* cp, float* out, void* st) { Cam cam = {tab, nm, rule, cp[0], cp[1], cp[2], cp[3]}; k_pixels<<<(unsigned)(((long)n*Hs*Ws + 255)/256), 256, 0, (cudaStream_t)st>>>(D, mu, n, Hs, Ws, cam, out); return (int)cudaGetLastError(); }
