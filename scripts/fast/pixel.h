// pixel.h: what one raw pixel says about the light that fell on it.  Shared by the warp kernels.
//   original value  x = g*Poisson(mu/g) + read noise - b        (exact probabilities from tables made by detector.py; no Gaussian approximation)
//   camera          x clipped to 0..255;  if x exceeds all four same-colour neighbours (up, down, left, right) by more than thr, it is replaced by
//                   min(max(up, down), max(left, right))   (hot-pixel removal inside the SV705C; rule = 0: camera without it)
// A pixel that differs from this replacement value is certainly original; one that equals it is a mixture: original, or a censored value above max + thr.
// Two neighbours cannot both have been replaced (each would have to exceed the other): competing candidates share the probability.
// Tables: P[d][i] = (log P(original = d | mu_i), its slope in mu, -curvature),  Q[v][i] = the same for P(original > v + thr | mu_i);  mu grid uniform in the noise-stabilised
// coordinate u = us*sqrt(g mu + v0) - u0.  Returns the innovation e = score/W (W = w^2: weight used by the object step), g = d nll/d mu, cu = curvature, nll (absolute).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
struct Cam { const float* tab; int nm, rule; float g, v0, us, u0; };
struct Node { int i; float f; };
static __device__ __forceinline__ Node node(const Cam& c, float mu) { float u = c.us*sqrtf(c.g*(mu > 0 ? mu : 0.0f) + c.v0) - c.u0; u = fminf(u, c.nm - 1.001f); if (u < 0) u = 0; Node n; n.i = (int)u; n.f = u - n.i; return n; }
static __device__ __forceinline__ float lgP(const Cam& c, const Node& n, int d) { const float* t = c.tab + ((long)d*c.nm + n.i)*4; return t[0] + n.f*(t[4] - t[0]); }
static __device__ __forceinline__ void full(const Cam& c, const Node& n, int d, float& l, float& s, float& i) { const float* t = c.tab + ((long)d*c.nm + n.i)*4; l = t[0] + n.f*(t[4] - t[0]); s = t[1] + n.f*(t[5] - t[1]); i = t[2] + n.f*(t[6] - t[2]); }
// odds (censored : original) of the pixel at (r, c), 0 if it cannot have been replaced; v: its brightest neighbour
static __device__ __forceinline__ float odds(const Cam& C, const Node& nd, const uint8_t* __restrict__ L, int r, int c, int Hs, int Ws, int& v) {
    const int k = r*Ws + c, d = L[k]; int n = L[r > 0 ? k - Ws : k], o = L[r < Hs - 1 ? k + Ws : k], p = L[c > 0 ? k - 1 : k], q = L[c < Ws - 1 ? k + 1 : k]; int mv = n > o ? n : o, mh = p > q ? p : q; if (d != (mv < mh ? mv : mh)) return 0.0f;
    v = mv > mh ? mv : mh; float x = lgP(C, nd, 256 + v) - lgP(C, nd, d); return x < -7.0f ? 0.0f : expf(fminf(x, 40.0f)); }
static __device__ __forceinline__ void pixel(const Cam& C, const uint8_t* __restrict__ L, int r, int c, int Hs, int Ws, float mu, float w, float& e, float& g, float& cu, float& nll) {
    const Node nd = node(C, mu); const int d = L[r*Ws + c]; float l, s, i; full(C, nd, d, l, s, i); nll = -l;
    if (C.rule) { int v, u_; float o = odds(C, nd, L, r, c, Hs, Ws, v);
        if (o > 0) {
            const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
            for (int j = 0; j < 4; j++) { int r1 = r + dr[j], c1 = c + dc[j]; if (r1 < 0 || c1 < 0 || r1 >= Hs || c1 >= Ws) continue; float oj = odds(C, nd, L, r1, c1, Hs, Ws, u_); if (oj == 0) continue;
                for (int m = 0; m < 4; m++) { int r2 = r1 + dr[m], c2 = c1 + dc[m]; if (r2 < 0 || c2 < 0 || r2 >= Hs || c2 >= Ws || (r2 == r && c2 == c)) continue; oj /= 1.0f + odds(C, nd, L, r2, c2, Hs, Ws, u_); }
                o /= 1.0f + oj; }
            float p2 = o/(1.0f + o), p1 = 1.0f - p2, l2, s2, i2; full(C, nd, 256 + v, l2, s2, i2); i = p1*i + p2*i2; s = p1*s + p2*s2; nll -= log1pf(o); } }
    e = s/(w*w); g = -s; cu = i; }
