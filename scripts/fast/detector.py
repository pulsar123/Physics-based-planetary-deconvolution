"""detector: how light becomes the numbers in a raw file, and back.  One object per capture and colour.  All levels in raw units (DN).
  x = s + noise - b,   noise variance = g s + (g r)^2         s: light incl. pixel box, g: DN per electron, r: read noise (electrons), b: offset (the camera clips below 0)
  hot-pixel rule of the SV705C, applied inside the camera before the white balance:  if x > max(up, down, left, right) + thr:  x = min(max(up, down), max(left, right))
      (the four neighbours of the same colour, 2 px away).  It touches ~15 % of all pixels, removes only bright excursions, and therefore darkens, smooths and correlates the raw data.
      Nothing is lost beyond those 15 %: the engine recognises possibly replaced pixels and treats them as censored values (pixel.h), so no blur has to be deconvolved.
  raw = floor(wb x), 0..255
  read noise: normally distributed (r), but a share of all reads (about 1 in 10, any pixel) is noisier (R2 = 1.7 electrons).  Next to the clipping level this decides everything: without it the
      dark sky of every capture looked as if 0.2-0.4 electrons per pixel fell on it, whatever the exposure.  dark() measures the share in the darkest corner of the capture itself.
Measured on the captures of 2026-11-20 (Session 15): the rule and thr = 4.0 DN reproduce all rank statistics of neighbouring pixels in every capture and colour;
the gain then agrees between R, G, B and follows the camera's setting (0.1 dB units)."""
import os
from concurrent.futures import ThreadPoolExecutor
import math, ctypes, functools, numpy as np, torch
import rawio
dev = 'cuda'; f32 = torch.float32; THR = 4.0; G484 = 1.76; R_E, B_E = 0.8, 2.6; R2, SHARE = 1.7, 0.10      # SV705C / IMX585, 8-bit mode; read noise and offset in electrons; the noisier reads: width (electrons) and usual share
def rule(x, thr):                  # the camera's hot-pixel rule on one Bayer lattice (last two axes)
    if thr is None or thr < 0: return x
    R = lambda d, k: torch.roll(x, (d, k), (-2, -1)); mv, mh = torch.maximum(R(1, 0), R(-1, 0)), torch.maximum(R(0, 1), R(0, -1)); return torch.where(x > torch.maximum(mv, mh) + thr, torch.minimum(mv, mh), x)
class Plain:                      # raw values taken at face value (unit weights): e = raw + 0.5 - mu;  for the first mean image
    def __init__(self, det=None): self.det = det
    def cargs(self):
        if not hasattr(self, 't'): mu = torch.arange(2, device=dev, dtype=f32); d = torch.arange(512, device=dev, dtype=f32); d = (d if self.det is None or self.det.edges is None else self.det.val[d.long() % 256])[:, None]; self.t = torch.stack([torch.zeros(512, 2, device=dev), (d + 0.5 - 0*mu[None]).expand(-1, 2), torch.ones(512, 2, device=dev), torch.zeros(512, 2, device=dev)], 2).contiguous()
        return ctypes.c_void_p(self.t.data_ptr()), 2, 0, (ctypes.c_float*4)(0.0, 0.0, 0.0, 0.0)
class Detector:
    def __init__(self, g, r=R_E, b=None, thr=-1.0, wb=1.0, share=0.0, edges=None):
        """edges: cameras with more than 8 bits.  The frames are kept as 256 codes (camera.py: finer steps than the noise, nothing is lost); code k stands for raw values from edges[k] up to edges[k + 1]"""
        self.edges = None if edges is None else np.asarray(edges, float); self.top = 255.0 if edges is None else float(self.edges[255]); self.share = float(share); self.g, self.r, self.b, self.wb = float(g), float(r), float(B_E*g if b is None else b), float(wb); self.thr = float(thr*wb) if thr is not None and thr >= 0 else -1.0       # g, b, thr in output DN (after white balance)
    @classmethod
    def sv705c(cls, setting, wb=128, r=R_E, b_e=B_E, g484=G484, share=0.0, rule=True): g = g484*10**((setting - 484)/200)*wb/128; return cls(g, r, b_e*g, THR if rule else -1.0, wb/128, share)          # b_e: electrons below zero (negative: bias above zero); rule: hot-pixel removal of the camera is on
    @functools.cached_property
    def val(self): e = torch.as_tensor(self.edges, device=dev, dtype=f32); return (e[1:] + e[:-1])/2 - 0.5          # raw value that a code stands for
    @functools.cached_property
    def _e(self): return torch.as_tensor(self.edges, device=dev, dtype=f32)
    def lin(self, D): return D.float() if self.edges is None else self.val[D.long()]          # raw numbers on a linear scale
    def q2(self, s):                 # variance of the rounding at the light level s
        if self.edges is None: return 1/12
        e = self._e; i = torch.bucketize((s - self.b).contiguous(), e[1:256]).clamp(0, 254) if torch.is_tensor(s) else int(np.clip(np.searchsorted(self.edges[1:256], s - self.b), 0, 254)); w = (e[1:] - e[:-1]) if torch.is_tensor(s) else np.diff(self.edges); return w[i]**2/12
    @property
    def parts(self): return [(1.0, self.r)] if self.share <= 0 else [(1 - self.share, self.r), (self.share, max(R2, self.r))]          # the read noise: shares and widths (electrons)
    @staticmethod
    def corner(raw, n=400, box=100):          # raw: capture (frames, rows, columns) -> the darkest corner of the frames (n, box, box)
        N, FH, FW = raw.shape; ix = np.unique(np.linspace(0, N - 1, n).astype(int)); y1, x1 = (FH - box)//2*2, (FW - box)//2*2; c = np.empty((4, len(ix), box, box), np.uint8)
        def get(i): f = np.asarray(raw[ix[i]]); top, bot = f[:box], f[y1:y1 + box]; return i, top, bot
        def read(i):          # only the rows that are needed, straight from the file (several frames at a time)
            q = np.empty((2, box, FW), np.uint8); [rawio.fill(fd, q[k], raw.offset + (int(ix[i])*FH + y)*FW) for k, y in enumerate((0, y1))]; return i, q[0], q[1]
        plain = isinstance(raw, np.memmap) and raw.base is not None and raw.dtype == np.uint8 and raw.flags.c_contiguous and raw.filename and raw.ndim == 3; fd = os.open(raw.filename, os.O_RDONLY) if plain else None
        with ThreadPoolExecutor(8) as ex:
            for i, top, bot in ex.map(read if plain else get, range(len(ix))): c[0, i], c[1, i], c[2, i], c[3, i] = top[:, :box], top[:, x1:x1 + box], bot[:, :box], bot[:, x1:x1 + box]
        if plain: os.close(fd)
        return c[int(np.argmin(c.mean((1, 2, 3))))]
    def dark(self, q, sub):       # q: corner(), sub: (row, column) of this colour in the 2 x 2 cell.  Share of noisier reads that explains the darkest corner of the frames
        best = q[:, sub[0]::2, sub[1]::2]
        self.zeros = float((best == 0).mean()); self.level = float(best.mean()) + 0.5*float(best.mean() > 1); q = best; c = q[:, 1:-1, 1:-1]; alone = np.maximum(np.maximum(q[:, :-2, 1:-1], q[:, 2:, 1:-1]), np.maximum(q[:, 1:-1, :-2], q[:, 1:-1, 2:])) == 0; self.hist = np.bincount(c[alone], minlength=256).astype(float); return self.tail()
    def tail(self):                # the share for the present offset
        h = getattr(self, 'hist', None); self._t = self._i = self._l = None
        if h is None or self.zeros < 0.9: self.share = SHARE if h is not None else self.share; return self           # no dark corner (target fills the frame, bright sky, or a camera that does not clip): the usual share
        from scipy.special import ndtr; top = self.thr if self.thr >= 0 else 255.0; v = np.arange(1, int(top) + 1); hi = np.minimum(v + 1.0, top) if self.thr >= 0 else v + 1.0
        P = [np.r_[0.0, ndtr((hi + self.b)/sr) - ndtr((v + self.b)/sr)] for sr in (math.sqrt((self.g*r)**2 + 1/12) for r in (self.r, max(R2, self.r)))]; P = [np.r_[1 - p.sum(), p[1:]] for p in P]; k = h[:len(P[0])]; f = 0.1
        for _ in range(300): a = f*P[1]; f = float((k*a/(a + (1 - f)*P[0] + 1e-300)).sum()/k.sum())          # expectation-maximisation for the share of a mixture
        self.share = min(f, 0.6); self.dark_fit = (k/k.sum(), f*P[1] + (1 - f)*P[0]); return self
    def offset(self, D, lo=2.0, hi=40.0, start=None):      # D: registered raw windows of this colour on the GPU (frames, h, w).  Offset (electrons) that explains how many pixels read zero at every light level around the target
        g1 = self.g; F = self.lin(D) + (0 if self.edges is None else .5*float(self.edges[1])); F = F if self.edges is None else F - F.min(); n = len(F); LO, HI = (0.5, 5.0) if start is None else (-3., 15.); k = torch.ones(1, 1, 3, 3, device=dev); k[0, 0, 1, 1] = 0; k /= 8; ed = torch.tensor(np.geomspace(lo, hi, 9), device=dev, dtype=f32)*max(1.0, g1/4); M = F.mean(0).contiguous()
        def zeros(q): i = torch.bucketize(torch.nn.functional.conv2d(q[:, None], k)[:, 0], ed).reshape(-1); w = torch.bincount(i, minlength=10).double()[1:9]; return torch.bincount(i, weights=(q[:, 1:-1, 1:-1] == 0).double().reshape(-1), minlength=10)[1:9]/w.clamp(min=1), w          # share of zeros in bins of the mean level of the eight neighbours
        z, w = zeros(F)
        def miss(be):
            self.b = float(be*g1); self.tail(); gen = torch.Generator(device=dev); gen.manual_seed(4); L = self.light(M); p_ = max(4, min(256, int(5e8/(16*L.numel())))); q = torch.cat([self.simulate(L.expand(min(p_, n - a), -1, -1).contiguous(), gen).float() if self.edges is None else self.val[self.simulate(L.expand(min(p_, n - a), -1, -1).contiguous(), gen).long()] - self.val[0] for a in range(0, n, p_)]); y, v = zeros(q); ok = (w > 500) & (v > 500) & (z > 0.005); return float(((y - z)*w)[ok].sum()/w[ok].sum()) if bool(ok.any()) else None
        a, b = (B_E - .5, B_E + .3) if start is None else (start - .4, start + .4); fa, fb = miss(a), miss(b)
        if fa is None or fb is None: return None if start is not None else b
        for _ in range(2):
            if fb == fa: break
            c = float(np.clip(b - fb*(b - a)/(fb - fa), LO, HI)); fc = miss(c) or 0.0; a, fa, b, fb = (b, fb, c, fc) if abs(fb) < abs(fa) else (a, fa, c, fc)
        return (b if abs(fb) <= abs(fa) else a)
    def var(self, s): return self.g*s.clamp(min=0) + (self.g*self.r)**2 + self.q2(s)           # of one original pixel
    def steps(self, nn, nm, most=4e7):          # numbers of electrons for the sums of `tables`: a fifth of the photon noise apart, but never coarser than the read noise.  Coarser steps beat against the borders of the raw numbers: false light of 1.5 % at some brightnesses, drawn as contour lines (Mars, red: 1.4 e read noise, 14 e per raw number)
        f = max(1., self.r, nn*nm/most); n = [float(v) for v in range(400)]          # most: table size (memory); where the steps have to be wider than the read noise they are smoothed over their own width
        while n[-1] < nn: n.append(n[-1] + max(1., min(round(.2*math.sqrt(n[-1])), math.floor(f))))
        return np.array(n)
    def tables(self, du=0.125):    # exact log probabilities on a grid of light levels: (512, nm, 4): rows 0..255 the original value d, rows 256.. "original > v + thr"
        if getattr(self, '_t', None) is not None: return self._t
        dd = torch.float64; g, b = self.g, self.b; v0 = (g*self.r)**2 + (1/12 if self.edges is None else float(np.diff(self.edges)[:8].mean())**2/12) + 0.02*g*g; us = 2/g/du; u0 = us*math.sqrt(v0); E = self.edges; mx = 1.3*(256 + b if E is None else self.top + b); nm = int(us*math.sqrt(g*mx + v0) - u0) + 2; u = torch.arange(nm, device=dev, dtype=dd); mu = (((u + u0)/us)**2 - v0)/g; lam = (mu/g).clamp(min=1e-12); nn = int(mx/g + 8*math.sqrt(mx/g) + 12)
        wide = nn > 5000             # many electrons: neighbouring numbers of electrons are equally likely, steps of a fifth of the photon noise are enough
        n = torch.arange(nn + 1, device=dev, dtype=dd) if not wide else torch.as_tensor(self.steps(nn, nm), device=dev, dtype=dd); n0 = n[:-1]; soft = (torch.where(n.diff(append=n[-1:]) > max(1.01, self.r), .6*g*n.diff(append=n[-1:]), 0.) if wide else 0.)**2; lp = n0*torch.log(lam)[:, None] - lam[:, None] - torch.lgamma(n0 + 1) + (torch.log(n[1:] - n0) if wide else 0.0); parts = [(math.log(w), torch.sqrt((g*r)**2 + (1/12 if E is None else 0.0) + soft) if wide else math.sqrt((g*r)**2 + (1/12 if E is None else 0.0))) for w, r in self.parts]                                      # log Poisson (nm, nn)
        ln = torch.special.log_ndtr
        def interval(lo, hi): f = lo > 0; a, c = torch.where(f, -hi, lo), torch.where(f, -lo, hi); return ln(c) + torch.log1p(-torch.exp((ln(a) - ln(c)).clamp(max=-1e-13)))                                    # log(Phi(hi) - Phi(lo))
        nn_ = n0.cpu().numpy(); out = []; ed = np.arange(257.) if E is None else E; mid = (ed[1:] + ed[:-1])/2
        for k in range(512):
            def camera(n, c=slice(None)):           # log probability of the raw value k (k < 256), or of anything above k - 256 + threshold, for n electrons
                lc = []
                for lw, sr in parts:
                    sr = sr[c] if wide else sr
                    if k < 256: lo, hi = (float(ed[k]) + b - g*n)/sr, (float(ed[k + 1]) + b - g*n)/sr; lc.append(lw + (ln(hi) if k == 0 else ln(-lo) if k == 255 else interval(lo, hi)))
                    else: lc.append(lw + ln(-(float(mid[k - 256]) + max(self.thr, 0) + b - g*n)/sr))
                return lc[0] if len(lc) == 1 else torch.logaddexp(*lc)
            if wide and k >= 256 and self.thr < 0: out.append(torch.zeros(nm, 4, device=dev, dtype=dd)); continue          # the hot-pixel rows are not read
            if wide:          # only the electrons that can give this number (14 read noises on both sides): the rest adds nothing
                far = 14*max(float(q.max()) for _, q in parts); v = (np.array([float(ed[k % 256]) - far, (float(ed[k + 1]) if k < 255 else 1e30) + far]) + b)/g; i0, i1 = np.searchsorted(nn_, v) if k < 256 else (max(0, np.searchsorted(nn_, v[0])), len(nn_)); i0 = 0 if k == 0 else min(int(i0), len(nn_) - 1); c = slice(i0, max(int(i1), i0 + 1)); l0, l1, l2 = [torch.logsumexp(lp[:, c] + camera(n0[c] + j, c), 1) for j in (0, 1, 2)]
            else: lc = camera(n); l0 = torch.logsumexp(lp + lc[:-1], 1); l1 = torch.logsumexp(lp + lc[1:], 1); l2 = torch.logsumexp(lp[:, :-1] + lc[2:], 1)
            r1, r2 = torch.exp((l1 - l0).clamp(max=60)), torch.exp((l2 - l0).clamp(max=60)); s = (r1 - 1)/g; c = s*s - (r2 - 2*r1 + 1)/g**2
            sd = torch.sqrt(g*mu + v0); out.append(torch.stack([l0.clamp(min=-60), torch.minimum(torch.maximum(s, -8/sd), 8/sd), torch.minimum(c.clamp(min=0), 1.5/sd**2), torch.zeros_like(s)], 1))
        self._t = (torch.stack(out).float().contiguous(), nm, (ctypes.c_float*4)(g, v0, us, u0)); return self._t
    def cargs(self): t, nm, cp = self.tables(); return ctypes.c_void_p(t.data_ptr()), nm, int(self.thr >= 0), cp
    def info(self, mu, nlev=40):   # Fisher information about the light carried by one raw pixel, by simulation of flat fields (exact camera, exact likelihood), interpolated in sqrt(light)
        if getattr(self, '_i', None) is None:
            import fmfbd as fm; gen = torch.Generator(device=dev); gen.manual_seed(9); q = np.linspace(0.05, math.sqrt(1.2*(self.top + self.b)), nlev); v = []
            for a in q: m = torch.full((16, 256, 256), float(a*a), device=dev); v.append(float((fm.pixels(self.simulate(m, gen), m, self)[:, 2:-2, 2:-2, 0]**2).mean(dtype=torch.float64)*(self.g*a*a + (self.g*self.r)**2 + float(self.q2(a*a)))))
            self._i = (torch.as_tensor(q, device=dev, dtype=f32), torch.as_tensor(v, device=dev, dtype=f32))
        q, v = self._i; t = torch.sqrt(mu.clamp(min=0)).clamp(float(q[0]), float(q[-1])); i = torch.searchsorted(q, t.contiguous()).clamp(1, len(q) - 1); f = (t - q[i - 1])/(q[i] - q[i - 1]); return (v[i - 1]*(1 - f) + v[i]*f)/self.var(mu)
    def light(self, raw, nlev=64):  # mean raw level -> light: inverse of the camera's mean response to flat fields (offset, clipping, hot-pixel rule, floor); start value of the solver
        if getattr(self, '_l', None) is None:
            gen = torch.Generator(device=dev); gen.manual_seed(8); q = np.linspace(0, math.sqrt(1.3*(self.top + self.b)), nlev); y = torch.cat([self.simulate(torch.as_tensor(q[a:a + 8]**2, device=dev, dtype=f32)[:, None, None, None].expand(-1, 8, 256, 256).contiguous(), gen)[..., 2:-2, 2:-2].float().mean((1, 2, 3), dtype=torch.float64) if self.edges is None else self.lin(self.simulate(torch.as_tensor(q[a:a + 8]**2, device=dev, dtype=f32)[:, None, None, None].expand(-1, 8, 256, 256).contiguous(), gen)[..., 2:-2, 2:-2]).mean((1, 2, 3), dtype=torch.float64) for a in range(0, nlev, 8)]).cpu().numpy(); y = np.maximum.accumulate(y) + 1e-5*np.arange(nlev)
            self._l = (torch.as_tensor(y, device=dev, dtype=f32), torch.as_tensor(q, device=dev, dtype=f32))
        y, q = self._l; r = raw.clamp(float(y[0]), float(y[-1])); i = torch.searchsorted(y, r.contiguous()).clamp(1, len(y) - 1); t = (r - y[i - 1])/(y[i] - y[i - 1]); return (q[i - 1] + t*(q[i] - q[i - 1]))**2          # no signal at all: no light
    def even(self, raw, cap=3.0):   # the same for the search of faint sources: in the dark the clipping makes the raw level nearly blind, and light() turns its noise into large and lopsided light; here one raw unit is never worth more than cap times its value in full light, and the scale goes on below the dark level
        self.light(raw.reshape(-1)[:1]); y, q = self._l; l = q**2; d = (l[1:] - l[:-1])/(y[1:] - y[:-1]); d = torch.minimum(d, cap*d[len(d)//2:].median()); e = torch.cat([l[:1]*0, torch.cumsum(d*(y[1:] - y[:-1]), 0)]); i = torch.searchsorted(y, raw.contiguous()).clamp(1, len(y) - 1); return e[i - 1] + (raw - y[i - 1])*d[i - 1]
    def simulate(self, s, gen=None, adu=1/16):       # raw values of one Bayer lattice (n, H, W) from the light s
        e = torch.randn(s.shape, device=s.device, generator=gen)*(self.r if self.share <= 0 else torch.where(torch.rand(s.shape, device=s.device, generator=gen) < self.share, max(R2, self.r), self.r)); x = self.g*torch.poisson(s.clamp(min=0)/self.g, generator=gen) + self.g*e - self.b; st = adu*self.wb; x = (torch.round(x/st)*st if self.edges is None else x).clamp(min=0)
        if self.edges is not None: return torch.bucketize(rule(x, self.thr).contiguous(), self._e[1:256], right=True).byte()
        return torch.floor(rule(x, self.thr)).clamp(max=255).byte()
    def __repr__(self): return f'gain {self.g:.2f} DN/e, read {self.r:.2f} e' + (f' ({100*self.share:.0f} % of the reads {R2} e)' if self.share > 0 else '') + f', offset {self.b:.2f} DN' + (f', hot-pixel rule {self.thr:.1f} DN' if self.thr >= 0 else '')
