// sites.cu: the kernels of warp2.cu for pixels of any size.  The picture lives on a working grid whose pitch belongs to the telescope (lambda/D is always about the same number of grid px, fmfbd.ZOOM); the raw sites of
// one colour lattice lie on it at y = oy + P*r, x = ox + P*c with any real pitch P: coarse pixels (P > 2, fewer sites than the grid could hold) and fine ones (P < 2, more sites than needed).  Nothing is interpolated in the
// raw frames: the model is evaluated at the true places of the pixels, exactly as before.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "pixel.h"
#define NT 4
#define TILE 32
#define CELL 16
#define DU 5
#define SG (TILE + NT + 2*DU + 1)
struct Lat { float P; int n, Hs, Ws; float o[8]; };         // pitch, lattices, sites per lattice, offsets (y, x) of up to 4 lattices
static __device__ __forceinline__ void kbw(float f, float beta, float i0b, float* w, float* d) {
    for (int j = 0; j < NT; j++) { float t = f - j, s = 1.0f - (2.0f*t/NT)*(2.0f*t/NT); if (s <= 1e-7f) { w[j] = s > 0 ? 1.0f/i0b : 0.0f; d[j] = 0; continue; } float r = sqrtf(s); w[j] = cyl_bessel_i0f(beta*r)/i0b; d[j] = cyl_bessel_i1f(beta*r)/i0b*beta*(-4.0f*t/(NT*NT))/r; } }
static __device__ __forceinline__ int wrap(int r, int n) { return r < 0 ? r + n : (r >= n ? r - n : r); }
static __device__ __forceinline__ void place(const float* Ub, int Cx, float y, float x, float& uy, float& ux) {
    int cy = (int)(y/CELL), cx = (int)(x/CELL); float fy = y/CELL - cy, fx = x/CELL - cx; const float* u0 = Ub + (cy*Cx + cx)*2; const float* u1 = u0 + 2*Cx;
    uy = (1 - fy)*((1 - fx)*u0[0] + fx*u0[2]) + fy*((1 - fx)*u1[0] + fx*u1[2]); ux = (1 - fy)*((1 - fx)*u0[1] + fx*u0[3]) + fy*((1 - fx)*u1[1] + fx*u1[3]); }
static __global__ void k_sites(const float* __restrict__ m, const float* __restrict__ U, const uint8_t* __restrict__ D, const float* __restrict__ isd, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx,
                        Lat L, Cam cam, float beta, float i0b, float* __restrict__ S, float* __restrict__ e, int adj) {
    __shared__ float G[SG*SG]; __shared__ float A[256][24]; const int TX = (W + TILE - 1)/TILE, TY = (H + TILE - 1)/TILE, NC = TX*TY; const int b = blockIdx.x/NC, tl = blockIdx.x%NC, ty = tl/TX, tx = tl%TX, t = threadIdx.x, Hs = L.Hs, Ws = L.Ws;
    const float* Ub = U + (long)b*Cy*Cx*2; const float* mb = m + (long)b*Hf*Wf; float s_[24]; for (int q = 0; q < 24; q++) s_[q] = 0;
    int ccy = min(2*ty + 1, Cy - 1), ccx = min(2*tx + 1, Cx - 1); int Y0 = (int)floorf(ty*TILE + py - Ub[(ccy*Cx + ccx)*2]) - DU - NT/2, X0 = (int)floorf(tx*TILE + px - Ub[(ccy*Cx + ccx)*2 + 1]) - DU - NT/2;
    if (adj) { for (int k = t; k < SG*SG; k += 256) G[k] = 0; __syncthreads(); }
    for (int l = 0; l < L.n; l++) {
        const float oy = L.o[2*l], ox = L.o[2*l + 1]; const int r0_ = max(0, (int)ceilf((ty*TILE - oy)/L.P - 1e-4f)), r1_ = min(Hs, (int)ceilf(((ty + 1)*TILE - oy)/L.P - 1e-4f)), c0_ = max(0, (int)ceilf((tx*TILE - ox)/L.P - 1e-4f)), c1_ = min(Ws, (int)ceilf(((tx + 1)*TILE - ox)/L.P - 1e-4f)), nr = r1_ - r0_, nc = c1_ - c0_;
        if (nr <= 0 || nc <= 0) continue;
        for (int k_ = t; k_ < nr*nc; k_ += 256) {
            const int r_ = r0_ + k_/nc, c_ = c0_ + k_%nc; const float y = fmaxf(oy + L.P*r_, ty*(float)TILE), x = fmaxf(ox + L.P*c_, tx*(float)TILE); if (y > H - 1 + 1e-3f || x > W - 1 + 1e-3f) { if (y >= H || x >= W) continue; }
            float uy, ux; place(Ub, Cx, y, x, uy, ux); const int cell = (min((int)(y/CELL) - 2*ty, 1))*2 + min((int)(x/CELL) - 2*tx, 1);
            float gy_ = y + py - uy, gx_ = x + px - ux; int r0 = (int)floorf(gy_) - NT/2 + 1, c0 = (int)floorf(gx_) - NT/2 + 1; float wy[NT], dy[NT], wx[NT], dx[NT]; kbw(gy_ - r0, beta, i0b, wy, dy); kbw(gx_ - c0, beta, i0b, wx, dx);
            float mu = 0, gy = 0, gx = 0; for (int p = 0; p < NT; p++) { const float* mr = mb + (long)wrap(r0 + p, Hf)*Wf; float a = 0, ad = 0; for (int q = 0; q < NT; q++) { float v = mr[wrap(c0 + q, Wf)]; a += wx[q]*v; ad += dx[q]*v; } mu += wy[p]*a; gy += dy[p]*a; gx += wy[p]*ad; }
            const long k = ((long)l*Hs + r_)*Ws + c_; float ei, g, cu, nl; pixel(cam, D + ((long)b*L.n + l)*Hs*Ws, r_, c_, Hs, Ws, mu, isd[k], ei, g, cu, nl); float* s = s_ + 6*cell; s[5] += nl;
            gx = -gx; gy = -gy; s[0] += cu*gy*gy; s[1] += cu*gy*gx; s[2] += cu*gx*gx; s[3] += g*gy; s[4] += g*gx;
            if (adj) { int rs = r0 - Y0, cs = c0 - X0; if (rs >= 0 && cs >= 0 && rs + NT <= SG && cs + NT <= SG) { for (int p = 0; p < NT; p++) for (int q = 0; q < NT; q++) atomicAdd(&G[(rs + p)*SG + cs + q], ei*wy[p]*wx[q]); }
                else { float* eb = e + (long)b*Hf*Wf; for (int p = 0; p < NT; p++) for (int q = 0; q < NT; q++) atomicAdd(&eb[(long)wrap(r0 + p, Hf)*Wf + wrap(c0 + q, Wf)], ei*wy[p]*wx[q]); } } } }
    for (int q = 0; q < 24; q++) A[t][q] = s_[q]; __syncthreads();
    if (t < 24) { float a = 0; for (int r = 0; r < 256; r++) a += A[r][t]; int c = t/6, gy = 2*ty + (c >> 1), gx = 2*tx + (c & 1); if (gy < Cy - 1 && gx < Cx - 1) S[(((long)b*(Cy - 1) + gy)*(Cx - 1) + gx)*6 + t%6] = a; }
    if (adj) { float* eb = e + (long)b*Hf*Wf; for (int k = t; k < SG*SG; k += 256) { float v = G[k]; if (v == 0) continue; atomicAdd(&eb[(long)wrap(Y0 + k/SG, Hf)*Wf + wrap(X0 + k%SG, Wf)], v); } } }
static __global__ void k_light(const float* __restrict__ m, const float* __restrict__ U, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, Lat L, float beta, float i0b, float* __restrict__ out) {
    const long id = (long)blockIdx.x*blockDim.x + threadIdx.x, ns = (long)L.n*L.Hs*L.Ws; if (id >= B*ns) return; const int b = id/ns, k = id%ns, l = k/(L.Hs*L.Ws), i = (k/L.Ws)%L.Hs, j = k%L.Ws; const float y = L.o[2*l] + L.P*i, x = L.o[2*l + 1] + L.P*j;
    const float* mb = m + (long)b*Hf*Wf; float uy, ux; place(U + (long)b*Cy*Cx*2, Cx, y, x, uy, ux); float gy_ = y + py - uy, gx_ = x + px - ux; int r0 = (int)floorf(gy_) - NT/2 + 1, c0 = (int)floorf(gx_) - NT/2 + 1; float wy[NT], dy[NT], wx[NT], dx[NT]; kbw(gy_ - r0, beta, i0b, wy, dy); kbw(gx_ - c0, beta, i0b, wx, dx);
    float mu = 0; for (int p = 0; p < NT; p++) { const float* mr = mb + (long)wrap(r0 + p, Hf)*Wf; float a = 0; for (int q = 0; q < NT; q++) a += wx[q]*mr[wrap(c0 + q, Wf)]; mu += wy[p]*a; } out[id] = mu; }
extern "C" double fk_i0(double x);
static Lat lat(float P, int n, int Hs, int Ws, const float* o) { Lat L; L.P = P; L.n = n; L.Hs = Hs; L.Ws = Ws; for (int i = 0; i < 8; i++) L.o[i] = i < 2*n ? o[i] : 0.0f; return L; }
extern "C" int fk_sites(const float* m, const float* U, const uint8_t* D, const float* isd, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, float P, int n, int Hs, int Ws, const float* o, const float* tab, int nm, int rule, const float* cp, float beta, float* S, float* e, void* st) {
    Cam cam = {tab, nm, rule, cp[0], cp[1], cp[2], cp[3]}; int TX = (W + TILE - 1)/TILE, TY = (H + TILE - 1)/TILE; k_sites<<<(unsigned)B*TX*TY, 256, 0, (cudaStream_t)st>>>(m, U, D, isd, Hf, Wf, H, W, py, px, Cy, Cx, lat(P, n, Hs, Ws, o), cam, beta, (float)fk_i0(beta), S, e, e != nullptr); return (int)cudaGetLastError(); }
extern "C" int fk_light(const float* m, const float* U, int B, int Hf, int Wf, int H, int W, int py, int px, int Cy, int Cx, float P, int n, int Hs, int Ws, const float* o, float beta, float* out, void* st) {
    long N = (long)B*n*Hs*Ws; k_light<<<(unsigned)((N + 255)/256), 256, 0, (cudaStream_t)st>>>(m, U, B, Hf, Wf, H, W, py, px, Cy, Cx, lat(P, n, Hs, Ws, o), beta, (float)fk_i0(beta), out); return (int)cudaGetLastError(); }
