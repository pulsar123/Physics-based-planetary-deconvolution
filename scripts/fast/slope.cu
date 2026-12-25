// slope.cu: element-wise steps of the object solver with the slope rule (image.py, solve2), single precision.
//   minimise  data(x) + lam sum ( sqrt(|grad x - w|^2 + s^2 q(x)^2 + e1^2) - e1 ) + mu sum ( sqrt(|E w|^2 + s^2 q(w)^2 + e2^2) - e2 ),  x >= 0       (norms over directions and colours)
// w: free slope field, E w: symmetrised gradient of it.  All differences are taken on 2 x 2 cells: gx = mean of the two horizontal differences, gy = mean of the two vertical ones, q = a - b - c + d (with a small
// weight s: it only forbids checkerboards).  So an edge costs nearly the same in every direction (within 10 %; plain forward differences: 40 % more along one diagonal than along the other, which makes round disks angular)
// split variables v = (gy(x) - wy, gx(x) - wx, s q(x)), p = (yy, xx, xy*sqrt2, s q(wy), s q(wx)), z = x with scaled duals u; stored per pixel u (9) and a = v - u (9).  Images (np problems, nc colours, H, W), periodic.
#include <cuda_runtime.h>
#define R2 0.70710678f
#define NS 9
__device__ inline float shrink(float tn, float k, float eps) {          // s + k s/sqrt(s^2 + eps^2) = tn  ->  s/tn
    if (tn < 1e-30f) return 0.0f; float s = fmaxf(tn - k, tn*eps/(eps + k)*0.5f);
    for (int it = 0; it < 7; it++) { float q = sqrtf(s*s + eps*eps), g = s + k*s/q - tn; s = fmaxf(s - g/(1.0f + k*eps*eps/(q*q*q)), 0.0f); }
    return fminf(s, tn)/tn;
}
struct cell { float gy, gx, q; };
__device__ inline cell fwd(const float* f, long i, long r, long d, long dr) { float a = f[i], b = f[r], c = f[d], e = f[dr]; return {0.5f*((c - a) + (e - b)), 0.5f*((b - a) + (e - c)), (a - b) - (c - e)}; }        // cell with its upper left corner at i
__global__ void k_prox2(const float* x, const float* w, float* u, float* a, const float* k1, const float* k2, float e1, float e2, float sq, int pos, const float* lm, int nc, int H, int W) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; long N = (long)H*W; if (i >= N) return; int p = blockIdx.y; int yy = i/W, xx = i - yy*W; int yd = yy + 1 < H ? yy + 1 : 0, xr = xx + 1 < W ? xx + 1 : 0, yu = yy > 0 ? yy - 1 : H - 1, xl = xx > 0 ? xx - 1 : W - 1;
    long r = (long)yy*W + xr, d = (long)yd*W + xx, dr = (long)yd*W + xr, up = (long)yu*W + xx, l = (long)yy*W + xl, ul = (long)yu*W + xl; float t[4][NS], s1 = 0, s2 = 0;
    for (int c = 0; c < nc; c++) {
        const float* q = x + ((long)p*nc + c)*N; const float* wy = w + ((long)p*nc + c)*2*N; const float* wx = wy + N; const float* U = u + ((long)p*nc + c)*NS*N; float* T = t[c];
        cell g = fwd(q, i, r, d, dr), y = fwd(wy, ul, up, l, i), z = fwd(wx, ul, up, l, i);
        T[0] = g.gy - wy[i] + U[i]; T[1] = g.gx - wx[i] + U[N + i]; T[2] = sq*g.q + U[2*N + i]; T[3] = y.gy + U[3*N + i]; T[4] = z.gx + U[4*N + i]; T[5] = R2*(y.gx + z.gy) + U[5*N + i]; T[6] = sq*y.q + U[6*N + i]; T[7] = sq*z.q + U[7*N + i]; T[8] = q[i] + U[8*N + i];
        s1 += T[0]*T[0] + T[1]*T[1] + T[2]*T[2]; s2 += T[3]*T[3] + T[4]*T[4] + T[5]*T[5] + T[6]*T[6] + T[7]*T[7];
    }
    float m_ = lm ? lm[i] : 1.0f, r1 = shrink(sqrtf(s1), k1[p]*m_, e1), r2 = shrink(sqrtf(s2), k2[p]*m_, e2);          // lm: local strength of the smoothing
    for (int c = 0; c < nc; c++) {
        float* U = u + ((long)p*nc + c)*NS*N; float* A = a + ((long)p*nc + c)*NS*N; float* T = t[c];
        for (int j = 0; j < NS; j++) { float v = j < 3 ? T[j]*r1 : j < 8 ? T[j]*r2 : (pos ? fmaxf(T[8], 0.0f) : T[8]); U[(long)j*N + i] = T[j] - v; A[(long)j*N + i] = 2*v - T[j]; }
    }
}
__global__ void k_rhs2(const float* a, float* rx, float* rw_, const float* rv, const float* rq, const float* rw, float sq, int nc, int H, int W) {       // right-hand sides of the object and of the slope field (adjoint of the cell differences)
    int i = blockIdx.x*blockDim.x + threadIdx.x; long N = (long)H*W; if (i >= N) return; int j = blockIdx.y; int yy = i/W, xx = i - yy*W; int yd = yy + 1 < H ? yy + 1 : 0, xr = xx + 1 < W ? xx + 1 : 0, yu = yy > 0 ? yy - 1 : H - 1, xl = xx > 0 ? xx - 1 : W - 1;
    long r = (long)yy*W + xr, d = (long)yd*W + xx, dr = (long)yd*W + xr, up = (long)yu*W + xx, l = (long)yy*W + xl, ul = (long)yu*W + xl; const float* A = a + (long)j*NS*N; int p = j/nc; const float *C = A + 3*N;
    cell g0 = fwd(A, ul, up, l, i), g1 = fwd(A + N, ul, up, l, i), g2 = fwd(A + 2*N, ul, up, l, i); rx[(long)j*N + i] = rv[p]*(-g0.gy - g1.gx + sq*g2.q) + rw[p]*A[8*N + i];          // G' = -(backward cell difference), Q' = backward q
    cell yy_ = fwd(C, i, r, d, dr), xx_ = fwd(C + N, i, r, d, dr), xy_ = fwd(C + 2*N, i, r, d, dr), q1 = fwd(C + 3*N, i, r, d, dr), q2 = fwd(C + 4*N, i, r, d, dr);
    rw_[(long)j*2*N + i] = -rv[p]*A[i] + rq[p]*(-yy_.gy - R2*xy_.gx + sq*q1.q); rw_[(long)j*2*N + N + i] = -rv[p]*A[N + i] + rq[p]*(-xx_.gx - R2*xy_.gy + sq*q2.q);
}
struct cf { float r, i; };
__device__ inline cf mul(cf a, cf b) { return {a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r}; }
__device__ inline cf mulc(cf a, cf b) { return {a.r*b.r + a.i*b.i, a.r*b.i - a.i*b.r}; }         // conj(a) b
__device__ inline cf add(cf a, cf b) { return {a.r + b.r, a.i + b.i}; }
__device__ inline cf sc(float s, cf a) { return {s*a.r, s*a.i}; }
__global__ void k_div2(const cf* F, const cf* G, const cf* Aq, const float* Bq, const cf* dy, const cf* dx, const float* q2, cf* X, cf* V, const float* rv_, const float* rq_, const float* rw_, int nc, long nk) {      // the 3 x 3 system of one frequency
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= nk) return; int j = blockIdx.y, p = j/nc; long o = (long)j*nk + i, oy = (long)j*2*nk + i, ox = oy + nk; float rv = rv_[p], rq = rq_[p], rw = rw_[p], qq = q2[i]; cf Dy = dy[i], Dx = dx[i];
    float ay = Dy.r*Dy.r + Dy.i*Dy.i, ax = Dx.r*Dx.r + Dx.i*Dx.i, g11 = rq*(ay + 0.5f*ax + qq), g22 = rq*(ax + 0.5f*ay + qq); cf g = sc(0.5f*rq, mulc(Dy, Dx));        // rq (E'E + s^2 |q|^2) = [[g11, g], [conj g, g22]]
    float m11 = rv + g11, m22 = rv + g22, id = 1.0f/(rv*rv + rv*(g11 + g22) + (g11*g22 - (g.r*g.r + g.i*g.i)));
    cf py = sc(id, add(sc(m22, Dy), sc(-1.0f, mul(g, Dx)))), px = sc(id, add(sc(m11, Dx), sc(-1.0f, mulc(g, Dy))));          // M^-1 D
    cf hy = add(sc(g11, py), mul(g, px)), hx = add(sc(g22, px), mulc(g, py)); float s = Bq[o] + rw + rv*(qq + Dy.r*hy.r + Dy.i*hy.i + Dx.r*hx.r + Dx.i*hx.i);
    cf ry = G[oy], rx = G[ox], t = add(add(Aq[o], F[o]), sc(rv, add(mulc(py, ry), mulc(px, rx)))); cf x = sc(1.0f/s, t); X[o] = x;
    cf qy = sc(id, add(sc(m22, ry), sc(-1.0f, mul(g, rx)))), qx = sc(id, add(sc(m11, rx), sc(-1.0f, mulc(g, ry)))); V[oy] = add(qy, sc(rv, mul(py, x))); V[ox] = add(qx, sc(rv, mul(px, x)));
}
extern "C" int fk_prox2(const float* x, const float* w, float* u, float* a, const float* k1, const float* k2, float e1, float e2, float sq, int pos, const float* lm, int np, int nc, int H, int W, void* st) { k_prox2<<<dim3((H*W + 255)/256, np), 256, 0, (cudaStream_t)st>>>(x, w, u, a, k1, k2, e1, e2, sq, pos, lm, nc, H, W); return cudaGetLastError(); }
extern "C" int fk_rhs2(const float* a, float* rx, float* rw_, const float* rv, const float* rq, const float* rw, float sq, int np, int nc, int H, int W, void* st) { k_rhs2<<<dim3((H*W + 255)/256, np*nc), 256, 0, (cudaStream_t)st>>>(a, rx, rw_, rv, rq, rw, sq, nc, H, W); return cudaGetLastError(); }
extern "C" int fk_div2(const void* F, const void* G, const void* Aq, const float* Bq, const void* dy, const void* dx, const float* q2, void* X, void* V, const float* rv, const float* rq, const float* rw, int np, int nc, long nk, void* st) { k_div2<<<dim3((unsigned)((nk + 255)/256), np*nc), 256, 0, (cudaStream_t)st>>>((const cf*)F, (const cf*)G, (const cf*)Aq, Bq, (const cf*)dy, (const cf*)dx, q2, (cf*)X, (cf*)V, rv, rq, rw, nc, nk); return cudaGetLastError(); }
