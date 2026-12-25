// stack.cu: kernels of stack.py.  Displacement of a frame: whole shift + smooth field, bilinear on a grid of CELL px (centres of the cells).
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
static __device__ __forceinline__ void field(const float* U, int gh, int gw, float cell, float y, float x, int nc, float* o) {      // y, x: full px; U: (nc, gh, gw)
    float fy = (y + .5f)/cell - .5f, fx = (x + .5f)/cell - .5f; fy = fmaxf(0.f, fminf(fy, gh - 1.001f)); fx = fmaxf(0.f, fminf(fx, gw - 1.001f)); int i = (int)fy, j = (int)fx; fy -= i; fx -= j;
    for (int c = 0; c < nc; c++) { const float* p = U + ((long)c*gh + i)*gw + j; o[c] = (1 - fy)*((1 - fx)*p[0] + fx*p[1]) + fy*((1 - fx)*p[gw] + fx*p[gw + 1]); }
}
// normal equations of the local shift, one thread per cell: a, b, c (gradient products), ry, rx, and the sharpness sums  frame*ref, ref*ref  of the fine band
static __global__ void k_lk(const float* bp, const float* hp, const float* ref, const float* sh, const float* U, int h, int w, int gh, int gw, int hc, int nf, float* out) {      // ref: (5, h, w) rb, rh, gy, gx, inside
    long id = (long)blockIdx.x*blockDim.x + threadIdx.x; if (id >= (long)nf*gh*gw) return; int f = id/((long)gh*gw); long r = id - (long)f*gh*gw; int ci = r/gw, cj = r%gw; long hw = (long)h*w; float s[7] = {0, 0, 0, 0, 0, 0, 0}; const float* b = bp + f*hw; const float* q = hp + f*hw;
    for (int i = ci*hc; i < min((ci + 1)*hc, h); i++) for (int j = cj*hc; j < min((cj + 1)*hc, w); j++) {
        long k = (long)i*w + j; if (ref[4*hw + k] == 0) continue; float o[2]; field(U + (long)f*2*gh*gw, gh, gw, 2.f*hc, 2*i + .5f, 2*j + .5f, 2, o); float y = i + .5f*(sh[2*f] + o[0]), x = j + .5f*(sh[2*f + 1] + o[1]);
        int y0 = (int)floorf(y), x0 = (int)floorf(x); if (y0 < 0 || x0 < 0 || y0 > h - 2 || x0 > w - 2) continue; float fy = y - y0, fx = x - x0; long m = (long)y0*w + x0; float w0 = (1 - fy)*(1 - fx), w1 = (1 - fy)*fx, w2 = fy*(1 - fx), w3 = fy*fx;
        float v = w0*b[m] + w1*b[m + 1] + w2*b[m + w] + w3*b[m + w + 1], d = ref[k] - v, gy = ref[2*hw + k], gx = ref[3*hw + k], rh = ref[hw + k]; s[0] += gy*gy; s[1] += gy*gx; s[2] += gx*gx; s[3] += gy*d; s[4] += gx*d; s[5] += rh*(w0*q[m] + w1*q[m + 1] + w2*q[m + w] + w3*q[m + w + 1]); s[6] += rh*rh; }
    for (int c = 0; c < 7; c++) out[((long)f*7 + c)*gh*gw + r] = s[c];
}
// raw pixels laid down where they belong, one thread per pixel of the stack: num (3), den (3) for the plain and for the sharp stack
static __global__ void k_lay(const uint8_t* raw, const float* sh, const float* U, int n, int H, int W, int gh, int gw, float cell, int pat, int plain, float* acc) {      // U: (n, 3, gh, gw): field y, x, weight;  pat: 2 bits per site of the 2 x 2 cell
    int i = blockIdx.y*blockDim.y + threadIdx.y, j = blockIdx.x*blockDim.x + threadIdx.x; if (i >= H || j >= W) return; float a[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; long HW = (long)H*W;
    for (int f = 0; f < n; f++) { float o[3]; field(U + (long)f*3*gh*gw, gh, gw, cell, i, j, 3, o); float y = i + sh[2*f] + o[0], x = j + sh[2*f + 1] + o[1]; int y0 = (int)floorf(y), x0 = (int)floorf(x); if (y0 < 0 || x0 < 0 || y0 > H - 2 || x0 > W - 2) continue; float fy = y - y0, fx = x - x0; const uint8_t* p = raw + f*HW + (long)y0*W + x0;
        for (int q = 0; q < 4; q++) { int dy = q >> 1, dx = q & 1; float w = (dy ? fy : 1 - fy)*(dx ? fx : 1 - fx); int c = (pat >> (2*(((y0 + dy) & 1)*2 + ((x0 + dx) & 1)))) & 3; float v = p[(long)dy*W + dx]*w; a[c] += v; a[3 + c] += w; a[6 + c] += v*o[2]; a[9 + c] += w*o[2]; } }
    long k = (long)i*W + j; for (int c = plain ? 0 : 6; c < 12; c++) acc[c*HW + k] += a[c];
}
extern "C" void fk_stack_lk(const float* bp, const float* hp, const float* ref, const float* sh, const float* U, int n, int h, int w, int gh, int gw, int hc, float* out, cudaStream_t st) { long N = (long)n*gh*gw; k_lk<<<(unsigned)((N + 255)/256), 256, 0, st>>>(bp, hp, ref, sh, U, h, w, gh, gw, hc, n, out); }
extern "C" void fk_stack_lay(const uint8_t* raw, const float* sh, const float* U, int n, int H, int W, int gh, int gw, float cell, int pat, int plain, float* acc, cudaStream_t st) { k_lay<<<dim3((W + 15)/16, (H + 15)/16), dim3(16, 16), 0, st>>>(raw, sh, U, n, H, W, gh, gw, cell, pat, plain, acc); }
