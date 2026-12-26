// pupil.cu: per-frame pupil <-> in-band PSF spectrum, one frame per thread block, every FFT inside on-chip shared memory (own implementation).
// Forward:  v_i = w_i s_i FFT[ tap(x) sum_l nrm_l |FFT(A_l exp(i k_l phi_l))|^2 ](k_i)         Adjoint: d<g, v>/d phi  (per wavelength pupil map)
// 64-point FFTs as 8 x 8: decimation in frequency leaves base-8 digit-swapped order, decimation in time takes it back, so no reordering is needed.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
typedef float2 cf;
static const __constant__ float2 TW[64] = {{1.000000000f, -0.000000000f}, {0.995184727f, -0.098017140f}, {0.980785280f, -0.195090322f}, {0.956940336f, -0.290284677f}, {0.923879533f, -0.382683432f}, {0.881921264f, -0.471396737f}, {0.831469612f, -0.555570233f}, {0.773010453f, -0.634393284f}, {0.707106781f, -0.707106781f}, {0.634393284f, -0.773010453f}, {0.555570233f, -0.831469612f}, {0.471396737f, -0.881921264f}, {0.382683432f, -0.923879533f}, {0.290284677f, -0.956940336f}, {0.195090322f, -0.980785280f}, {0.098017140f, -0.995184727f}, {0.000000000f, -1.000000000f}, {-0.098017140f, -0.995184727f}, {-0.195090322f, -0.980785280f}, {-0.290284677f, -0.956940336f}, {-0.382683432f, -0.923879533f}, {-0.471396737f, -0.881921264f}, {-0.555570233f, -0.831469612f}, {-0.634393284f, -0.773010453f}, {-0.707106781f, -0.707106781f}, {-0.773010453f, -0.634393284f}, {-0.831469612f, -0.555570233f}, {-0.881921264f, -0.471396737f}, {-0.923879533f, -0.382683432f}, {-0.956940336f, -0.290284677f}, {-0.980785280f, -0.195090322f}, {-0.995184727f, -0.098017140f}, {-1.000000000f, -0.000000000f}, {-0.995184727f, 0.098017140f}, {-0.980785280f, 0.195090322f}, {-0.956940336f, 0.290284677f}, {-0.923879533f, 0.382683432f}, {-0.881921264f, 0.471396737f}, {-0.831469612f, 0.555570233f}, {-0.773010453f, 0.634393284f}, {-0.707106781f, 0.707106781f}, {-0.634393284f, 0.773010453f}, {-0.555570233f, 0.831469612f}, {-0.471396737f, 0.881921264f}, {-0.382683432f, 0.923879533f}, {-0.290284677f, 0.956940336f}, {-0.195090322f, 0.980785280f}, {-0.098017140f, 0.995184727f}, {-0.000000000f, 1.000000000f}, {0.098017140f, 0.995184727f}, {0.195090322f, 0.980785280f}, {0.290284677f, 0.956940336f}, {0.382683432f, 0.923879533f}, {0.471396737f, 0.881921264f}, {0.555570233f, 0.831469612f}, {0.634393284f, 0.773010453f}, {0.707106781f, 0.707106781f}, {0.773010453f, 0.634393284f}, {0.831469612f, 0.555570233f}, {0.881921264f, 0.471396737f}, {0.923879533f, 0.382683432f}, {0.956940336f, 0.290284677f}, {0.980785280f, 0.195090322f}, {0.995184727f, 0.098017140f}};
#define NTH 256
static __device__ __forceinline__ cf mul(cf a, cf b) { return make_float2(fmaf(a.x, b.x, -a.y*b.y), fmaf(a.x, b.y, a.y*b.x)); }
static __device__ __forceinline__ cf add(cf a, cf b) { return make_float2(a.x + b.x, a.y + b.y); }
static __device__ __forceinline__ cf sub(cf a, cf b) { return make_float2(a.x - b.x, a.y - b.y); }
template<int S> static __device__ __forceinline__ cf rot(cf a) { return S < 0 ? make_float2(a.y, -a.x) : make_float2(-a.y, a.x); }        // times -i (forward) / +i (inverse)
template<int S> static __device__ __forceinline__ cf tw(cf a, int k) { cf t = TW[k & 63]; if (S > 0) t.y = -t.y; return mul(a, t); }
template<int S> static __device__ __forceinline__ void dft4(cf& a, cf& b, cf& c, cf& d) { cf t0 = add(a, c), t1 = sub(a, c), t2 = add(b, d), t3 = rot<S>(sub(b, d)); a = add(t0, t2); b = add(t1, t3); c = sub(t0, t2); d = sub(t1, t3); }
template<int S> static __device__ __forceinline__ void dft8(cf* a) {
    const float h = 0.70710678118f; cf b[8]; for (int i = 0; i < 4; i++) { b[i] = add(a[i], a[i + 4]); b[i + 4] = sub(a[i], a[i + 4]); }
    { cf t = b[5]; b[5] = S < 0 ? make_float2(h*(t.x + t.y), h*(t.y - t.x)) : make_float2(h*(t.x - t.y), h*(t.x + t.y)); } b[6] = rot<S>(b[6]);
    { cf t = b[7]; b[7] = S < 0 ? make_float2(h*(t.y - t.x), h*(-t.x - t.y)) : make_float2(h*(-t.x - t.y), h*(t.x - t.y)); }
    dft4<S>(b[0], b[1], b[2], b[3]); dft4<S>(b[4], b[5], b[6], b[7]); for (int m = 0; m < 4; m++) { a[2*m] = b[m]; a[2*m + 1] = b[m + 4]; } }
// stage of a batch of 64-point lines in the shared array: line l at base l*ls, element stride es; nin: only the first nin elements are non-zero (natural-order input)
template<int S, bool DIF> static __device__ __forceinline__ void stage1(cf* a, int nl, int ls, int es, int t, int nin) {
    for (int j = t; j < nl*8; j += NTH) { int l = j >> 3, n2 = j & 7; cf* p = a + l*ls; cf z[8];
        for (int n1 = 0; n1 < 8; n1++) { int n = 8*n1 + n2; if (DIF) z[n1] = n < nin ? p[n*es] : make_float2(0, 0); else z[n1] = p[(8*n2 + n1)*es]; }
        dft8<S>(z); for (int k1 = 0; k1 < 8; k1++) p[(DIF ? 8*k1 + n2 : 8*n2 + k1)*es] = tw<S>(z[k1], n2*k1); } }
template<int S, bool DIF> static __device__ __forceinline__ void stage2(cf* a, int nl, int ls, int es, int t) {
    for (int j = t; j < nl*8; j += NTH) { int l = j >> 3, k1 = j & 7; cf* p = a + l*ls; cf z[8]; for (int n2 = 0; n2 < 8; n2++) z[n2] = p[(DIF ? 8*k1 + n2 : 8*n2 + k1)*es];
        dft8<S>(z); for (int k2 = 0; k2 < 8; k2++) p[(DIF ? 8*k1 + k2 : 8*k2 + k1)*es] = z[k2]; } }
static __device__ __forceinline__ int swp(int k) { return ((k & 7) << 3) | (k >> 3); }
struct Tab { const float *A, *kl, *nrm, *tap, *w; const int* idx; int L, n0, nk, np; const int* pm; };           // L pupil patterns (partially coherent exposure) on np phase maps (one per wavelength); pm[l]: map of pattern l, +256 for the first pattern of a map; A (L, n0*n0); tap (4096) in digit-swapped order; idx: ky*64 + kx (natural)
static __device__ __forceinline__ void pupil_rows(cf* a, const float* ph, const float* A, float kl, int n0, int t) {      // field + row FFTs (forward, DIF)
    for (int j = t; j < n0*8; j += NTH) { int l = j >> 3, n2 = j & 7; cf z[8];
        for (int n1 = 0; n1 < 8; n1++) { int n = 8*n1 + n2; if (n < n0) { float s, c, am = A[l*n0 + n]; sincosf(kl*ph[l*n0 + n], &s, &c); z[n1] = make_float2(am*c, am*s); } else z[n1] = make_float2(0, 0); }
        dft8<-1>(z); for (int k1 = 0; k1 < 8; k1++) a[l*64 + 8*k1 + n2] = tw<-1>(z[k1], n2*k1); }
    __syncthreads(); stage2<-1, true>(a, n0, 64, 1, t); __syncthreads(); }
static __global__ void k_fwd(const float* __restrict__ ph, Tab T, const float* __restrict__ sm, float* __restrict__ v, float* __restrict__ pout) {
    extern __shared__ char sh[]; cf* a = (cf*)sh; float* P = (float*)(a + 4096); int b = blockIdx.x, t = threadIdx.x; const int n0 = T.n0;
    for (int i = t; i < 4096; i += NTH) P[i] = 0;
    for (int l = 0; l < T.L; l++) { __syncthreads(); pupil_rows(a, ph + ((long)b*T.np + (T.pm[l] & 255))*n0*n0, T.A + l*n0*n0, T.kl[l], n0, t); stage1<-1, true>(a, 64, 1, 64, t, n0); __syncthreads();
        const float nr = T.nrm[l]; for (int j = t; j < 512; j += NTH) { int c = j >> 3, k1 = j & 7; cf z[8]; for (int n2 = 0; n2 < 8; n2++) z[n2] = a[c + (8*k1 + n2)*64]; dft8<-1>(z);
            for (int k2 = 0; k2 < 8; k2++) P[c + (8*k1 + k2)*64] += nr*(z[k2].x*z[k2].x + z[k2].y*z[k2].y); } }
    __syncthreads();
    if (pout) { float* po = pout + (long)b*4096; for (int i = t; i < 4096; i += NTH) po[swp(i >> 6)*64 + swp(i & 63)] = P[i]*T.tap[i]; }
    if (!v) return;
    for (int i = t; i < 4096; i += NTH) a[i] = make_float2(P[i]*T.tap[i], 0);
    __syncthreads(); stage1<-1, false>(a, 64, 64, 1, t, 64); __syncthreads(); stage2<-1, false>(a, 64, 64, 1, t); __syncthreads(); stage1<-1, false>(a, 64, 1, 64, t, 64); __syncthreads(); stage2<-1, false>(a, 64, 1, 64, t); __syncthreads();
    float* vo = v + (long)b*2*T.nk; const float* s_ = sm + (long)b*T.nk; for (int i = t; i < T.nk; i += NTH) { cf o = a[T.idx[i]]; float w = T.w[i]*s_[i]; vo[i] = o.x*w; vo[T.nk + i] = o.y*w; } }
static __global__ void k_adj(const float* __restrict__ ph, Tab T, const float* __restrict__ sm, const float* __restrict__ g, float* __restrict__ im) {
    extern __shared__ char sh[]; cf* a = (cf*)sh; float* G = (float*)(a + 4096); int b = blockIdx.x, t = threadIdx.x; const int n0 = T.n0; const float* go = g + (long)b*2*T.nk; const float* s_ = sm + (long)b*T.nk;
    for (int i = t; i < 4096; i += NTH) a[i] = make_float2(0, 0); __syncthreads();
    for (int i = t; i < T.nk; i += NTH) { float w = T.w[i]*s_[i]; a[T.idx[i]] = make_float2(go[i]*w, go[T.nk + i]*w); } __syncthreads();
    stage1<1, true>(a, 64, 1, 64, t, 64); __syncthreads(); stage2<1, true>(a, 64, 1, 64, t); __syncthreads(); stage1<1, true>(a, 64, 64, 1, t, 64); __syncthreads(); stage2<1, true>(a, 64, 64, 1, t); __syncthreads();
    for (int i = t; i < 4096; i += NTH) G[i] = a[i].x*T.tap[i];
    for (int l = 0; l < T.L; l++) { const float* p = ph + ((long)b*T.np + (T.pm[l] & 255))*n0*n0; const float* A = T.A + l*n0*n0; const float kl = T.kl[l], nr = T.nrm[l]; __syncthreads(); pupil_rows(a, p, A, kl, n0, t); stage1<-1, true>(a, 64, 1, 64, t, n0); __syncthreads();
        stage2<-1, true>(a, 64, 1, 64, t); __syncthreads(); for (int i = t; i < 4096; i += NTH) { float q = G[i]*nr; a[i].x *= q; a[i].y *= q; } __syncthreads();
        stage1<1, false>(a, 64, 1, 64, t, 64); __syncthreads(); stage2<1, false>(a, 64, 1, 64, t); __syncthreads(); stage1<1, false>(a, n0, 64, 1, t, 64); __syncthreads();
        float* o = im + ((long)b*T.np + (T.pm[l] & 255))*n0*n0; const bool first = T.pm[l] & 256;
        for (int j = t; j < n0*8; j += NTH) { int r = j >> 3, k1 = j & 7; cf z[8]; for (int n2 = 0; n2 < 8; n2++) z[n2] = a[r*64 + 8*n2 + k1]; dft8<1>(z);
            for (int k2 = 0; k2 < 8; k2++) { int c = 8*k2 + k1; if (c < n0) { float s, co, am = A[r*n0 + c]; sincosf(kl*p[r*n0 + c], &s, &co); const float u = 2*kl*am*(co*z[k2].y - s*z[k2].x); o[r*n0 + c] = first ? u : o[r*n0 + c] + u; } } } } }
// derivatives of the in-band spectrum with respect to every wavefront coefficient.  k_foc: focal field of every frame and pattern (order of the forward transform); k_jac, one block per frame and
// mode: field of the derivative i k Z_j E -> focal plane, 2 Re(conj(F) dF) -> spectrum.  J (B, 2 nk, nz)
static __global__ void k_foc(const float* __restrict__ ph, Tab T, cf* __restrict__ F) {
    extern __shared__ char sh[]; cf* a = (cf*)sh; int b = blockIdx.x, t = threadIdx.x; const int n0 = T.n0;
    for (int l = 0; l < T.L; l++) { __syncthreads(); pupil_rows(a, ph + ((long)b*T.np + (T.pm[l] & 255))*n0*n0, T.A + l*n0*n0, T.kl[l], n0, t); stage1<-1, true>(a, 64, 1, 64, t, n0); __syncthreads(); stage2<-1, true>(a, 64, 1, 64, t); __syncthreads();
        cf* o = F + ((long)b*T.L + l)*4096; for (int i = t; i < 4096; i += NTH) o[i] = a[i]; } }
static __global__ void k_jac(const float* __restrict__ ph, Tab T, const float* __restrict__ Z, int nz, const cf* __restrict__ F, const float* __restrict__ sm, float* __restrict__ J) {
    extern __shared__ char sh[]; cf* a = (cf*)sh; float* P = (float*)(a + 4096); int b = blockIdx.x/nz, m = blockIdx.x % nz, t = threadIdx.x; const int n0 = T.n0;
    for (int i = t; i < 4096; i += NTH) P[i] = 0;
    for (int l = 0; l < T.L; l++) { __syncthreads(); const int w = T.pm[l] & 255; const float *p = ph + ((long)b*T.np + w)*n0*n0, *A = T.A + l*n0*n0, *z_ = Z + ((long)m*T.np + w)*n0*n0; const float kl = T.kl[l];
        for (int j = t; j < n0*8; j += NTH) { int r = j >> 3, n2 = j & 7; cf z[8];
            for (int n1 = 0; n1 < 8; n1++) { int n = 8*n1 + n2; if (n < n0) { float s, c, am = A[r*n0 + n]*kl*z_[r*n0 + n]; sincosf(kl*p[r*n0 + n], &s, &c); z[n1] = make_float2(-am*s, am*c); } else z[n1] = make_float2(0, 0); }
            dft8<-1>(z); for (int k1 = 0; k1 < 8; k1++) a[r*64 + 8*k1 + n2] = tw<-1>(z[k1], n2*k1); }
        __syncthreads(); stage2<-1, true>(a, n0, 64, 1, t); __syncthreads(); stage1<-1, true>(a, 64, 1, 64, t, n0); __syncthreads();
        const float nr = 2*T.nrm[l]; const cf* f = F + ((long)b*T.L + l)*4096;
        for (int j = t; j < 512; j += NTH) { int c = j >> 3, k1 = j & 7; cf z[8]; for (int n2 = 0; n2 < 8; n2++) z[n2] = a[c + (8*k1 + n2)*64]; dft8<-1>(z);
            for (int k2 = 0; k2 < 8; k2++) { int i = c + (8*k1 + k2)*64; cf q = f[i]; P[i] += nr*(z[k2].x*q.x + z[k2].y*q.y); } } }
    __syncthreads(); for (int i = t; i < 4096; i += NTH) a[i] = make_float2(P[i]*T.tap[i], 0);
    __syncthreads(); stage1<-1, false>(a, 64, 64, 1, t, 64); __syncthreads(); stage2<-1, false>(a, 64, 64, 1, t); __syncthreads(); stage1<-1, false>(a, 64, 1, 64, t, 64); __syncthreads(); stage2<-1, false>(a, 64, 1, 64, t); __syncthreads();
    float* o_ = J + (long)b*2*T.nk*nz + m; const float* s_ = sm + (long)b*T.nk; for (int i = t; i < T.nk; i += NTH) { cf o = a[T.idx[i]]; float w = T.w[i]*s_[i]; o_[(long)i*nz] = o.x*w; o_[(long)(T.nk + i)*nz] = o.y*w; } }
extern "C" {
int pk_jac(const float* ph, const float* A, const float* kl, const float* nrm, const float* tap, const float* w, const int* idx, int L, int n0, int nk, int np, const int* pm, const float* sm, const float* Z, int nz, int B, float* F, float* J, void* st) {
    Tab T = {A, kl, nrm, tap, w, idx, L, n0, nk, np, pm}; k_foc<<<B, NTH, 32768, (cudaStream_t)st>>>(ph, T, (cf*)F); k_jac<<<B*nz, NTH, 49152, (cudaStream_t)st>>>(ph, T, Z, nz, (cf*)F, sm, J); return (int)cudaGetLastError(); }
int pk_fwd(const float* ph, const float* A, const float* kl, const float* nrm, const float* tap, const float* w, const int* idx, int L, int n0, int nk, int np, const int* pm, const float* sm, int B, float* v, float* pout, void* st) {
    Tab T = {A, kl, nrm, tap, w, idx, L, n0, nk, np, pm}; k_fwd<<<B, NTH, 49152, (cudaStream_t)st>>>(ph, T, sm, v, pout); return (int)cudaGetLastError(); }
int pk_adj(const float* ph, const float* A, const float* kl, const float* nrm, const float* tap, const float* w, const int* idx, int L, int n0, int nk, int np, const int* pm, const float* sm, const float* g, int B, float* im, void* st) {
    Tab T = {A, kl, nrm, tap, w, idx, L, n0, nk, np, pm}; k_adj<<<B, NTH, 49152, (cudaStream_t)st>>>(ph, T, sm, g, im); return (int)cudaGetLastError(); }
}
