"""fmfbd: fast multi-frame blind deconvolution engine (own method, Session 15).

One frame costs ~0.1-0.3 ms per round instead of ~7 ms, because the per-frame wavefront fit never touches an image:
  1. E-step (once per round): model image -> warped to the frame's raw sites (exact Kaiser-Bessel resampling, CUDA) -> censored innovation -> warped
     back.  Gives the frame's completed, undistorted, band-limited image y' and the normal equations of its image shifts (Gauss-Newton).
  2. Compression: with object x and noise weights W, everything frame i says about its PSF is  z_i = K^T W y'_i  and  R = K^T W K  (K: PSF -> image, linear).
     PSFs are band-limited, so R is only ~2000 x 2000 and is shared by all frames.  The compression is exact (no truncation, no PCA).
  3. Wavefront fit: Phi(c, f) = 1/2 f^2 h(c)^T R h(c) - f h(c)^T z_i + prior,  h(c) = polychromatic |FFT(pupil)|^2: small FFTs and one matrix product
     (a GEMM: the GPU's most efficient operation), preconditioned L-BFGS, thousands of frames per batch.
  4. Statistics A = sum conj(H_i) Y'_i, B = sum |H_i|^2 for the object step, as in mfbd.py (same normalisation).
The pupil carries a FIXED part: central obstruction and a static aberration s (nm OPD, common to all frames), which is estimated from the frames.
Units: px = sensor pixels, k = cycles/px, OPD in um."""
import report; import os, math, time, ctypes, numpy as np, torch
import memory
from concurrent.futures import ThreadPoolExecutor
import rawio
dev = 'cuda'; f32, c64 = torch.float32, torch.complex64; HERE = os.path.dirname(os.path.abspath(__file__))

if not os.path.exists(os.path.join(HERE, 'libfk.so')): raise SystemExit('The CUDA library is missing.  Build it first:  bash scripts/fast/build.sh')
if not torch.cuda.is_available(): raise SystemExit('No NVIDIA GPU found (or its driver does not work): this program needs one.  Test: nvidia-smi')
_lib = ctypes.CDLL(os.path.join(HERE, 'libfk.so')); _lib.fk_i0.restype = ctypes.c_double; _lib.fk_i0.argtypes = [ctypes.c_double]
NT, KMAX = 6, 0.225
_s = 1/(2*0.23); BETA = math.pi*math.sqrt((NT/_s)**2*(_s - 0.5)**2 - 0.8)
def _p(t): return ctypes.c_void_p(t.data_ptr())
FAST = int(os.environ.get("FASTK", 1))          # 0: the plain versions of the derivative and of L-BFGS (slower, for comparison)
def kb_ft(k):
    a = BETA**2 - (math.pi*NT*k)**2; r = torch.sqrt(torch.clamp(a, min=1e-12)); return NT*torch.sinh(r)/r/_lib.fk_i0(BETA)

def noll_nm(j):
    n = 0
    while (n + 1)*(n + 2)//2 < j: n += 1
    k = j - n*(n + 1)//2 - 1; am = 2*((k + 1)//2) if n % 2 == 0 else 2*(k//2) + 1
    return n, (0 if am == 0 else (am if j % 2 == 0 else -am))
def zernike(j, rho, th):
    n, m = noll_nm(j); a = abs(m); R = torch.zeros_like(rho)
    for s in range((n - a)//2 + 1): R = R + (-1)**s*math.factorial(n - s)/(math.factorial(s)*math.factorial((n + a)//2 - s)*math.factorial((n - a)//2 - s))*rho**(n - 2*s)
    return math.sqrt(n + 1)*R if m == 0 else math.sqrt(2*(n + 1))*R*(torch.cos(a*th) if m > 0 else torch.sin(a*th))

def wavelengths(band, n=291):    # nm range over which a colour band (centre, standard deviation) is summed.  Broad visible bands sit behind an UV/IR blocking filter (400-690 nm); any other filter has its own range
    c, s = band[:2]; return np.linspace(400, 690, n) if 420 < c < 670 and s > 10 else np.linspace(max(c - 4*s, 300), c + 4*s, n)
class Optics:
    """telescope + colour band: pupil samples per wavelength (area-weighted edges), Zernikes j = 2..J, PSF on the even pixels of a 128-px box"""
    def __init__(self, D=0.200, eps=0.46, pix=0.1054, band=(535., 45.), lams=5, J=36, scale=1.0, M=128, ptaper=56, nt=1, nev=0, basis=None):
        """lams: number of wavelengths (Gauss quadrature of the band) or explicit list.  nt snapshots per exposure (Gauss-Legendre times): the wavefront may
        evolve within the exposure, c(t) = c0 + c1 P1(t) + ... with nev evolving terms -> parameters (nev + 1)(J - 1).
        basis 'turbulence': the coefficients belong to modes that are independent in turbulence (turb.modes) instead of single Zernikes; enc, dec translate"""
        self.rel = torch.ones(J - 1, device=dev)
        if basis and basis != 'zernike': import turb; assert nev == 0; b_, r_ = turb.modes(D, eps, J); self.B, self.rel = torch.as_tensor(b_, device=dev, dtype=f32), torch.as_tensor(r_, device=dev, dtype=f32)
        self.D, self.eps, self.pix, self.J, self.M, self.scale = D, eps, pix, J, M, scale; prad = math.radians(pix/3600)/scale     # image magnified by `scale`: each pixel subtends less sky
        lam = wavelengths(band); c0, s0 = band; self.band = (float(c0), float(s0)); wl = np.exp(-0.5*((lam - c0)/s0)**2); wl /= wl.sum()
        if np.ndim(lams): LS = np.asarray(lams, float); ed = np.r_[lam[0] - 1, (LS[1:] + LS[:-1])/2, lam[-1] + 1]; AL = np.array([wl[(lam >= a) & (lam < b)].sum() for a, b in zip(ed[:-1], ed[1:])]); AL /= AL.sum()
        else:                        # Gauss nodes for the weight wl (Golub-Welsch on the discrete measure)
            x = (lam - c0)/s0; a, b, p0, p1, h0 = [], [], np.zeros_like(x), np.ones_like(x), 1.0
            for i in range(lams): h1 = (wl*p1*p1).sum(); a.append((wl*x*p1*p1).sum()/h1); b.append(h1/h0); p0, p1, h0 = p1, (x - a[-1])*p1 - (b[-1] if i else 0)*p0, h1
            ev, V = np.linalg.eigh(np.diag(a) + np.diag(np.sqrt(b[1:]), 1) + np.diag(np.sqrt(b[1:]), -1)); LS = c0 + s0*ev; AL = V[0]**2
        tn, tw = np.polynomial.legendre.leggauss(nt); self.nt, self.nev = nt, nev; self.LS0, self.tn = LS, tn; Lw = len(LS); LS = np.tile(LS, nt); AL = (tw[:, None]/2*AL[None]).ravel(); T = np.repeat(tn, Lw); self.lams = LS       # samples: time x wavelength
        du = LS*1e-9/(M*prad); n0 = int(np.ceil(D/du.min()/2 + 0.5))*2; self.n0 = n0; assert n0 <= M//2, f'pixels too coarse for the working grid: {n0} pupil samples ({D} m, {pix} arcsec per px, {LS.min():.0f} nm); the grid must be finer (ZOOM)'; ss = 8; A, Z = [], []
        for d in du[:Lw]:
            u = (torch.arange(n0, device=dev, dtype=torch.float64) - n0/2)*d; f = (torch.arange(ss, device=dev, dtype=torch.float64) + 0.5)/ss - 0.5; uf = (u[:, None] + f[None]*d).reshape(-1)
            rf = torch.sqrt(uf[:, None]**2 + uf[None]**2)/(D/2); a = ((rf <= 1) & (rf >= eps)).double().view(n0, ss, n0, ss).mean((1, 3))
            UY, UX = torch.meshgrid(u, u, indexing='ij'); rho = torch.sqrt(UX**2 + UY**2)/(D/2); th = torch.atan2(UY, UX); A.append(a)
            Z.append(torch.stack([zernike(j, torch.clamp(rho, max=1.05), th)*(a > 0) for j in range(2, J + 1)]))
        q = torch.arange(720, device=dev, dtype=torch.float64)*math.pi/360; e_ = lambda j, r: zernike(j, torch.full_like(q, r), q); self.cg = torch.stack([torch.stack([(e_(j, 1.0)*w).mean() - eps*(e_(j, eps)*w).mean() for w in (torch.cos(q), torch.sin(q))])/(1 - eps**2) for j in range(2, J + 1)]).float()          # image shift (centre of light) by every Zernike, in units of the tilts Z2, Z3
        self.A = torch.stack(A*nt).float().contiguous(); Z = torch.stack(Z*nt).float()                              # (L, n0, n0), (L, J-1, n0, n0)
        if self.B is not None: Z = torch.einsum('jk,ljyx->lkyx', self.B, Z); self.cg = self.B.T @ self.cg
        self._AL, self._LS, self._pt = AL, LS, ptaper
        if nev == 'nodal': Lz = torch.zeros(len(LS), nt, device=dev); Lz[torch.arange(len(LS), device=dev), torch.arange(nt, device=dev).repeat_interleave(Lw)] = 1; self.Z = torch.cat([Z*Lz[:, m, None, None, None] for m in range(nt)], 1); self.np_ = self.Z.shape[1]; self.Zg = self.Z.permute(1, 0, 2, 3).reshape(self.np_, -1).contiguous(); self.J1 = J - 1; return self._finish()
        from numpy.polynomial.legendre import legval
        ph = torch.as_tensor(np.stack([legval(T, np.eye(nev + 1)[m]) for m in range(nev + 1)], 1), device=dev, dtype=f32)               # temporal basis P_m(t), m = 0..nev
        self.Z = torch.cat([Z*ph[:, m, None, None, None] for m in range(nev + 1)], 1); self.np_ = self.Z.shape[1]; self.Zg = self.Z.permute(1, 0, 2, 3).reshape(self.np_, -1).contiguous(); self.J1 = J - 1; self._finish()
    def disperse(self, vec):         # the same optics behind an atmosphere that spreads the band: image shift vec (y, x) in px per unit refractivity x 1e6 (refraction.py)
        import copy, refraction; assert self.nm == 1, 'first disperse, then exposed'; o = copy.copy(self); d = refraction.shifts(vec, self.lams, self._AL)/self.tiltpx; Z = self.Z[:, :2]; o.ph0 = (Z[:, 1]*torch.as_tensor(d[:, 0], device=dev, dtype=f32)[:, None, None] + Z[:, 0]*torch.as_tensor(d[:, 1], device=dev, dtype=f32)[:, None, None]).reshape(-1).contiguous(); return o
    B = None                         # modes of the solver in Zernikes (columns)
    def enc(self, z): return z if self.B is None else z @ self.B          # Zernike coefficients (.., J-1) -> coefficients of the solver's modes
    def dec(self, c): return c if self.B is None else c @ self.B.T
    ph0 = None                       # fixed extra phase (um) of every pupil sample and wavelength
    nm = 1; pm = None                # pupil patterns; phase map (wavelength) that each of them belongs to
    def exposed(self, sd, nm=None):
        """the same optics when the wavefront keeps changing during the exposure (or over the target) by independent amounts of standard deviation sd (um OPD per mode).  The PSF averaged over these
        changes is exactly that of a partially coherent pupil, Gamma(u, u') = A(u) A(u') exp(-1/2 variance of the phase difference between u and u'); it is written as the sum over its nm strongest
        patterns.  The first one is the pupil with a weaker rim, for every wavelength; the others carry little light and are taken at the central wavelength only.  What the patterns miss (wide halo)
        is left to the static transfer (turb.py).  The changing modes are taken without the image shift that they cause (coma moves the image): the motion within the exposure is measured as a
        whole and applied on its own.  Compared with the exact average (r0 5 cm): 20 ms 0.4 %, 200 ms 3 % per frame, 1 % in the mean; a factor in the frequency plane instead: 3 % and 23 %"""
        import copy; assert self.nm == 1; sd = sd if sd.dim() == 3 else torch.diag(sd)[None]; var = float((sd.double()**2).sum((1, 2)).mean())*(2*math.pi/(float((self.al.cpu()*torch.as_tensor(self._LS)[:len(self.al)]).sum()/self.al.sum())/1000))**2          # sd (moments, modes, modes): roots of the covariance of the change; the wavefront is near its mean in the middle of the exposure and far from it at the ends, the coherence is averaged over the moments
        if var < 1e-4: return self
        nm = nm or (1 if var < 0.02 else 4 if var < 0.3 else 8); q = copy.copy(self); L = len(self.al); s_ = sd.double()[:, :self.J1, :self.J1]; lc = int(self.al.argmax()); A, nr, pm = [], [], []; cap = 0.0; at = float(self.al.sum())
        for l in range(L):
            a = self.A[l].reshape(-1).double(); m = a > 0; Q = self.Z[l, :self.J1].reshape(self.J1, -1)[:, m].double(); Q = (Q - self.cg.double() @ Q[:2])*float(self.kl[l]); G = 0
            for st in s_: q_ = st.T @ Q; d = (q_**2).sum(0); G = G + torch.exp(-0.5*(d[:, None] + d[None] - 2*q_.T @ q_))/len(s_)
            G = a[m][:, None]*G*a[m][None]; w, V = torch.linalg.eigh(G); w, V = w.flip(0)[:nm].clamp(min=0), V.flip(1)[:, :nm]
            f = torch.zeros(nm, len(a), device=dev, dtype=torch.float64); f[:, m] = (V*w.sqrt()[None]).T; k = nm if l == lc else 1; wt = torch.ones(k, device=dev, dtype=torch.float64); wt[1:] = at/float(self.al[l]); A.append(f[:k].view(k, self.n0, self.n0)); nr.append(self.nrm[l].double()*wt); pm += [l]*k; cap += float(self.al[l])*float((w[:k]*wt).sum()/(a**2).sum())
        q.A = torch.cat(A).float().contiguous(); q.nrm = (torch.cat(nr)*at/cap).float().contiguous(); q.pm = torch.tensor(pm, device=dev); q.kl = self.kl[q.pm].contiguous(); q.al = self.al[q.pm]; q.Z = self.Z[q.pm]; q.nm = nm; q.var = var; q.K2_ = None; q.pmi = q._pmi(); return q
    def _pmi(self):                  # for the kernels: map index of every pattern, + 256 where a map appears for the first time
        p = list(range(len(self.al))) if self.pm is None else self.pm.tolist(); return torch.tensor([v + (256 if v not in p[:i] else 0) for i, v in enumerate(p)], dtype=torch.int32, device=dev)
    @property
    def tiltpx(self): return 2e-6/(self.D/2)/math.radians(self.pix/3600)          # image shift (px) per um of the pupil tilts Z2, Z3
    def _finish(self):
        AL, LS, ptaper, M = self._AL, self._LS, self._pt, self.M
        self.al = torch.as_tensor(AL, device=dev, dtype=f32); self.kl = torch.as_tensor(2*math.pi/(LS/1000), device=dev, dtype=f32); N = M//2; self.N = N
        self.nrm = (self.al/(N*N*(self.A**2).sum((1, 2)))).float()                                                 # PSF sums to 1 over the even samples
        r = torch.minimum(torch.arange(M, device=dev), M - torch.arange(M, device=dev)).float(); t1 = torch.where(r < ptaper, torch.ones_like(r), 0.5 + 0.5*torch.cos(math.pi*(r - ptaper)/(M/2 - ptaper)))[::2]
        self.tap = t1[:, None]*t1[None]
        # in-band real coordinates of a PSF: independent half of its OTF samples (spacing 1/M cycles/px), orthonormal
        ky = torch.fft.fftfreq(N, device=dev)/2; kx = torch.fft.rfftfreq(N, device=dev)/2; self.kyc, self.kxc = ky, kx; m = (ky[:, None]**2 + kx[None]**2) < KMAX**2; m[ky < 0, 0] = False
        self.idx = torch.nonzero(m.reshape(-1)).ravel(); self.iy, self.ix = self.idx//(N//2 + 1), self.idx % (N//2 + 1); self.dc = int(torch.nonzero(self.idx == 0)[0]); self.nk = len(self.idx); self.nv = 2*self.nk
        self.w = torch.full((self.nk,), math.sqrt(2)/N, device=dev); self.w[self.dc] = 1/N; z0 = torch.nonzero((self.ix == 0) & (self.iy > 0)).ravel(); self.z0, self.z0y = z0, (N - self.iy[z0]) % N
        self.KY, self.KX = ky[self.iy], kx[self.ix]
        sw = (((torch.arange(64) & 7) << 3) | (torch.arange(64) >> 3)).to(dev); self.tsw = self.tap[sw][:, sw].contiguous(); self.idxi = (self.iy*64 + self.ix).int().contiguous(); self.kl = self.kl.contiguous(); self.nrm = self.nrm.contiguous(); self.one = None; self.pmi = self._pmi()
    def field(self, c):
        """(n, J-1) OPD -> pupil field E and focal field F (even pixels): (n, L, n0, n0), (n, L, N, N) complex64"""
        n = c.shape[0]; L, nz = len(self.al), self.Z.shape[1]; ph = torch.einsum('nj,ljq->nlq', c, self.Z.view(L, nz, -1)); ph = (ph if self.ph0 is None else ph + self.ph0.view(1, -1, self.n0**2)[:, slice(None) if self.pm is None else self.pm])*self.kl[None, :, None]
        E = torch.polar(self.A.view(1, L, -1).expand(n, -1, -1), ph).view(n, L, self.n0, self.n0); return E, torch.fft.fft2(E, s=(self.N, self.N))
    def _args(self): return _p(self.A), _p(self.kl), _p(self.nrm), _p(self.tsw), _p(self.w), _p(self.idxi), len(self.al), self.n0, self.nk, self.Zg.shape[1]//self.n0**2, _p(self.pmi)
    def fwd(self, c, sm, want_v=True, want_p=False):
        """parameters (n, np) -> pupil phases / k, in-band PSF spectrum v (n, 2 nk) (times the smear sm), PSF p (n, 64, 64): on-chip FFTs"""
        n = len(c); ph = c @ self.Zg if self.ph0 is None else torch.addmm(self.ph0[None], c, self.Zg); v = torch.empty(n, 2*self.nk, device=dev) if want_v else None; p = torch.empty(n, 64, 64, device=dev) if want_p else None
        if sm is None: sm = torch.ones(n, self.nk, device=dev)
        sm = sm.contiguous(); r = _lib.pk_fwd(_p(ph), *self._args(), _p(sm), n, _p(v) if want_v else None, _p(p) if want_p else None, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return ph, v, p
    def adj(self, ph, sm, g):
        n = len(ph); im = torch.empty(n, self.Zg.shape[1], device=dev); g, sm = g.contiguous(), sm.contiguous(); r = _lib.pk_adj(_p(ph), *self._args(), _p(sm), _p(g), n, _p(im), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return im @ self.Zg.T
    def psf(self, c): return self.fwd(c, None, False, True)[2]
    def psf_ref(self, c):
        E, F = self.field(c); return ((F.real**2 + F.imag**2)*self.nrm[None, :, None, None]).sum(1)*self.tap
    def tovec(self, O):              # rfft2 of the PSF -> real in-band vector
        v = O.reshape(O.shape[0], -1)[:, self.idx]*self.w; return torch.cat([v.real, v.imag], 1)
    def fromvec(self, v):            # real vector -> PSF-domain image (the adjoint = inverse on the band)
        n = v.shape[0]; O = torch.zeros(n, self.N*(self.N//2 + 1), dtype=c64, device=dev); q = torch.complex(v[:, :self.nk], v[:, self.nk:])/self.w
        O[:, self.idx] = q; O = O.view(n, self.N, -1); O[:, self.z0y, 0] = torch.conj(q[:, self.z0]); return torch.fft.irfft2(O, s=(self.N, self.N))
    def smear(self, L):              # motion within the exposure (n, 2 or 4): real transfer at the in-band samples
        return motion_tr(self.KY[None], self.KX[None], L)
    def vec(self, c, sm=None): return self.fwd(c, sm)[1]
    def jac(self, c, sm=None):
        """d vec / d c_j: (n, nv, J-1) (explicit, for the preconditioner)"""
        if FAST: n, L, nz = len(c), len(self.al), self.Zg.shape[0]; ph = c @ self.Zg if self.ph0 is None else torch.addmm(self.ph0[None], c, self.Zg); F = torch.empty(n, L, 4096, 2, device=dev); J_ = torch.empty(n, 2*self.nk, nz, device=dev); s = (torch.ones(n, self.nk, device=dev) if sm is None else sm).contiguous(); r = _lib.pk_jac(_p(ph), *self._args(), _p(s), _p(self.Zg), nz, n, _p(F), _p(J_), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return J_
        E, F = self.field(c); n, L = E.shape[:2]; out = []
        for j in range(self.Z.shape[1]):
            dF = torch.fft.fft2(1j*self.kl[None, :, None, None]*self.Z[None, :, j]*E, s=(self.N, self.N)); dp = (2*(F.real*dF.real + F.imag*dF.imag)*self.nrm[None, :, None, None]).sum(1)*self.tap; out.append(self.tovec(torch.fft.rfft2(dp)))
        J_ = torch.stack(out, 2); return J_ if sm is None else J_*torch.cat([sm, sm], 1)[:, :, None]
    def fg(self, c, lf, z, R, sm):
        """value, gradient wrt c, gradient wrt log f of Phi = 1/2 f^2 v^T R v - f v^T z for n frames (z: (n, nv), R: (nv, nv)); ~6 us per frame"""
        ph, v, _ = self.fwd(c, sm); f = torch.exp(lf)[:, None]; Rv = v @ R; q = (v*Rv).sum(1, dtype=torch.float64); l = (v*z).sum(1, dtype=torch.float64); f_ = f[:, 0].double()
        return 0.5*f_**2*q - f_*l, self.adj(ph, sm, f*f*Rv - f*z), (f_**2*q - f_*l).float()
    def fgL(self, c, lf, L, z, R):
        """as fg, with the motion within the exposure L (n, 4: straight line y, x px; variance of the vibration around it y, x px^2) as a parameter: also returns the gradient with respect to L"""
        ph, v0, _ = self.fwd(c, None); nk = self.nk; a = self.KY[None]*L[:, :1] + self.KX[None]*L[:, 1:2]; sm = torch.sinc(a); ds = torch.where(a.abs() > 0.02, (torch.cos(math.pi*a) - sm)/torch.where(a.abs() > 0.02, a, torch.ones_like(a)), -(math.pi**2/3)*a); vib = L.shape[1] == 4
        if vib: ge = torch.exp(L[:, 2:] @ self.K2); sm = sm*ge; ds = ds*ge
        v = v0*torch.cat([sm, sm], 1); f = torch.exp(lf)[:, None]; Rv = v @ R; q = (v*Rv).sum(1, dtype=torch.float64); l = (v*z).sum(1, dtype=torch.float64); f_ = f[:, 0].double(); g = f*f*Rv - f*z
        w0 = g[:, :nk]*v0[:, :nk] + g[:, nk:]*v0[:, nk:]; w = w0*ds; gL = torch.stack([w @ self.KY, w @ self.KX], 1); return 0.5*f_**2*q - f_*l, self.adj(ph, sm, g), (f_**2*q - f_*l).float(), torch.cat([gL, (w0*sm) @ self.K2.T], 1) if vib else gL
    @property
    def K2(self):                    # d ln(transfer) / d variance of the vibration
        if getattr(self, 'K2_', None) is None: self.K2_ = -2*math.pi**2*torch.stack([self.KY**2, self.KX**2])
        return self.K2_
    def fg_ref(self, c, lf, z, R, sm):
        """value and gradient of Phi(c, log f) = 1/2 f^2 v^T R v - f v^T z for n frames (z: (n, nv), R: (nv, nv))"""
        E, F = self.field(c); p = ((F.real**2 + F.imag**2)*self.nrm[None, :, None, None]).sum(1)*self.tap; s2 = torch.cat([sm, sm], 1); v = self.tovec(torch.fft.rfft2(p))*s2
        f = torch.exp(lf)[:, None]; Rv = v @ R; q = (v*Rv).sum(1); l = (v*z).sum(1); f_ = f[:, 0]; val = 0.5*f_**2*q - f_*l
        G = self.fromvec((f*f*Rv - f*z)*s2)*self.tap; Q = F*(G[:, None]*self.nrm[None, :, None, None]); qt = torch.fft.ifft2(Q)[:, :, :self.n0, :self.n0]*(self.N*self.N)
        im = (E.real*qt.imag - E.imag*qt.real)*self.kl[None, :, None, None]; n = c.shape[0]; gc = 2*torch.einsum('nlq,ljq->nj', im.reshape(n, len(self.al), -1), self.Z.view(len(self.al), self.Z.shape[1], -1))
        return val.double(), gc, (f_**2*q - f_*l)

def motion_tr(ky, kx, L):
    """transfer of the motion within the exposure at the frequencies ky, kx (broadcast against L[:, i] with the missing dimensions added): uniform motion along a straight line L[:, 0:2]
    (y, x px) times a Gaussian of variance L[:, 2:4] (y, x px^2): vibration around that line, different in every frame"""
    q = [L[:, i].view([-1] + [1]*(ky.dim() - 1)) for i in range(L.shape[1])]; t = torch.sinc(ky*q[0] + kx*q[1]); return t if len(q) == 2 else t*torch.exp(-2*math.pi**2*(ky**2*q[2] + kx**2*q[3]))
BAYER = 'GRBG'      # colour of the sites (0,0) (0,1) (1,0) (1,1) of the sensor; set by solve.py from the capture
PATTERN = {}          # pattern of single captures by path (different cameras in one solution)
def lattices(ch, path=None): return [(i//2, i % 2) for i, c in enumerate(PATTERN.get(path, BAYER)) if c == 'RGB'[ch] or c == 'M']          # MMMM: a camera without colour filters, every pixel sees the same light
UNIT = 1.0          # lambda/D of this solution in units of 5.24 px (the project's own telescope, where all lengths given in px were found).  Lengths in derotate, satellites, edgering, aberr, fade, render count in this unit
def unit(D, pix, lam=535e-9):          # sets UNIT; pix: arcsec per px of the working grid
    global UNIT; q = lam/D/math.radians(pix/3600)/5.24; UNIT = 1. if abs(q - 1) < .02 else q; return UNIT
ZOOM = 1.0          # px of the working grid per sensor px.  Set by solve.py so that the telescope's limit (lambda/D) is always about 5 px of the grid: every length and frequency in this program is then right for any telescope, camera and filter
class Sites:
    """where the pixels of one colour lie on the working grid when a sensor px is not a grid px (sites.cu): P: px between neighbours of a lattice, sub: place (y, x) of the first pixel of every lattice"""
    def __init__(self, P, sub, Hs, Ws): self.P, self.sub, self.Hs, self.Ws = float(P), sub, Hs, Ws; self.o = (ctypes.c_float*8)(*[float(v) for q in sub for v in q])
    def args(self): return ctypes.c_float(self.P), len(self.sub), self.Hs, self.Ws, self.o
def scale(D, pix, bands, best=.19, lo=.12, hi=.2252):
    """grid px per sensor px.  bands: (centre, sd in nm) of the colours that are solved, the first one leads.  Cutoff of the leading band, D/lambda in cycles per sensor px; the engine's grid holds .225 at the bluest wavelength that
    counts.  Pixels that are not far from the ideal are used as they are (1.0), others get a grid of their own, in steps of 1/8 (windows of a multiple of 16 px stay whole)"""
    r = math.radians(pix/3600); c, s = bands[0][:2]; kb = D*r/((c - min(1.7*s, 75))*1e-9); kc = D*r/(c*1e-9)
    if kb <= hi and kc >= lo: return 1.0
    z = kb/min(hi, best*c/(c - min(1.7*s, 75))); return max(math.ceil(8*z - .02), 1)/8
def raster(n, P): return torch.fft.fftfreq(n, device=dev)/P
def rrast(n, P): return torch.fft.rfftfreq(n, device=dev)/P
class Frames:
    """raw sites of one capture on the GPU: uint8 (n, nsub, H/2, W/2) of one Bayer channel, registered by even integer shifts; r = residual offsets.
    crop, reg, ref: sensor px.  r, H, W, sub (places of the lattices), P (distance of neighbours): px of the working grid.  dens: pixels per 2 x 2 px of the grid; Hs, Ws: pixels of one lattice"""
    def __init__(self, path, reg, idx, crop, ch=1, ref=None, threads=8, chunk=2000):          # chunk: at most memory.BLOCK
        A = rawio.open_raw(path); N, FH, FW = A.shape; off = A.offset; y0, x0, H, W = crop; chunk = max(32, min(chunk, int(min(5e8, .1*memory.room())/(H*FW)))); sh = reg; ref = sh.mean(0) if ref is None else ref; s = sh[idx] - ref
        ey = 2*np.round(s[:, 1]/2).astype(int); ex = 2*np.round(s[:, 0]/2).astype(int); ok = (y0 + ey >= 0) & (x0 + ex >= 0) & (y0 + ey + H <= FH) & (x0 + ex + W <= FW); idx, ey, ex, s = np.asarray(idx)[ok], ey[ok], ex[ok], s[ok]
        assert len(idx), f'{path}: the window {tuple(crop)} leaves the sensor ({FH} x {FW}) in every frame'; z = ZOOM; self.P, self.Hs, self.Ws = 2*z if z != 1 else 2, H//2, W//2; self.idx, self.n, self.H, self.W, self.ref, self.ch = idx, len(idx), int(round(H*z)), int(round(W*z)), ref, ch; self.r = torch.as_tensor(np.stack([s[:, 1] - ey, s[:, 0] - ex], 1)*z, device=dev, dtype=f32)
        lat = lattices(ch, path); self.sub = [((a - y0) % 2, (b - x0) % 2) for a, b in lat]; self.nsub = len(lat); self.dens = self.nsub if z == 1 else self.nsub/z**2
        self.D = memory.frames(self.n, self.nsub, H//2, W//2); fd = os.open(path, os.O_RDONLY); buf = [torch.empty(chunk, H, FW, dtype=torch.uint8, pin_memory=True) for _ in range(2)]; nb = [b.numpy() for b in buf]
        def rd(b, a, j0, j1):
            for j in range(j0, j1): rawio.fill(fd, nb[b][j], off + ((int(idx[a + j])*FH) + y0 + int(ey[a + j]))*FW)
        with ThreadPoolExecutor(threads) as ex_:
            def fill(b, a): m = min(chunk, self.n - a); return [ex_.submit(rd, b, a, k*m//threads, (k + 1)*m//threads) for k in range(threads)]
            fut = fill(0, 0); st = torch.cuda.Stream()
            for i, a in enumerate(range(0, self.n, chunk)):
                for q in fut: q.result()
                if a + chunk < self.n: fut = fill((i + 1) % 2, a + chunk)
                m = min(chunk, self.n - a); G = buf[i % 2][:m].to(dev, non_blocking=True); ext = torch.as_tensor(ex[a:a + m], device=dev); store = isinstance(self.D, memory.Store); D = torch.empty(m, self.nsub, H//2, W//2, dtype=torch.uint8, device=dev) if store else self.D[a:a + m]
                for k, (sy, sx) in enumerate(self.sub):
                    cols = (x0 + sx + 2*torch.arange(W//2, device=dev))[None] + ext[:, None]; D[:, k] = torch.gather(G[:, sy::2], 2, cols[:, None].expand(-1, H//2, -1))
                if store: self.D.put(a, D)
                torch.cuda.synchronize()
        os.close(fd); self.sbits = sum(((sy << 1) | sx) << (2*k) for k, (sy, sx) in enumerate(self.sub))
        if z != 1: self.sub = [(sy*z, sx*z) for sy, sx in self.sub]; self.sbits = Sites(self.P, self.sub, self.Hs, self.Ws)
    def at(self, v):                 # a picture (H, W) of the working grid at the pixels: (nsub, Hs, Ws)
        if self.P == 2: return torch.stack([v[sy::2, sx::2] for sy, sx in self.sub])
        o = []
        for sy, sx in self.sub: y, x = [(a + self.P*torch.arange(n, device=dev))/(m - 1)*2 - 1 for a, n, m in ((sy, self.Hs, self.H), (sx, self.Ws, self.W))]; o.append(torch.nn.functional.grid_sample(v[None, None].float(), torch.stack(torch.meshgrid(y, x, indexing='ij')[::-1], -1)[None], align_corners=True, padding_mode='border')[0, 0])
        return torch.stack(o)

class Grid:
    """working grid: full resolution Hf x Wf (window at py, px) and its 2-px companion Hh x Wh holding everything below 0.25 cycles/px"""
    def __init__(self, H, W, Hf=None, Wf=None, margin=8, open=None):
        """margin: px on every side of the window.  8 is enough for a target in a dark sky; an object that continues outside the window (Moon) needs room for the light it sends in.  open: the target fills the window"""
        def good(n):
            while True:
                m = n
                for p in (2, 3, 5): 
                    while m % p == 0: m //= p
                if m == 1 and n % 16 == 0: return n
                n += 1
        self.H, self.W = H, W; self.Hf, self.Wf = Hf or max(good(H + 2*margin), 128), Wf or max(good(W + 2*margin), 128); self.open = margin > 8 if open is None else bool(open); self.py, self.px = 2*((self.Hf - H)//4), 2*((self.Wf - W)//4); self.Hh, self.Wh = self.Hf//2, self.Wf//2; self.qc = self.Wh//2 + 1
        self.ky = torch.fft.fftfreq(self.Hh, device=dev)[:, None]/2; self.kx = torch.fft.rfftfreq(self.Wh, device=dev)[None]/2; self.kr = torch.sqrt(self.ky**2 + self.kx**2); self.band = (self.kr < KMAX).float()
        self.rows = torch.cat([torch.arange(0, self.Hh//2), torch.arange(self.Hf - self.Hh//2, self.Hf)]).to(dev); self.box = torch.sinc(self.ky*ZOOM)*torch.sinc(self.kx*ZOOM); self.dap = self.band/(kb_ft(self.ky.abs())*kb_ft(self.kx)); self.dap2 = self.band/(kb_ft2(self.ky.abs())*kb_ft2(self.kx))
        self.inside = torch.zeros(self.Hh, self.Wh, device=dev); self.inside[self.py//2:(self.py + H)//2, self.px//2:(self.px + W)//2] = 1
    def extend(self, a):             # image known in the window only -> continued outside: nearest edge value, fading into a periodic image
        q = torch.nn.functional.pad(a[self.py:self.py + self.H, self.px:self.px + self.W][None, None], (self.px, self.Wf - self.W - self.px, self.py, self.Hf - self.H - self.py), mode='replicate')[0, 0]; y = torch.arange(self.Hf, device=dev).float(); x = torch.arange(self.Wf, device=dev).float()
        def side(u, lo, n, N): d = torch.where(u < lo, lo - u, torch.where(u >= lo + n, u - (lo + n - 1), torch.zeros_like(u))); m = torch.where(u < lo, torch.full_like(u, lo), torch.full_like(u, N - lo - n)); return 0.5 + 0.5*torch.cos(math.pi*(d/m.clamp(min=1)).clamp(max=1))
        wy, wx = side(y, self.py, self.H, self.Hf)[:, None], side(x, self.px, self.W, self.Wf)[None]; q = q*wy + (1 - wy)*0.5*(q[self.py] + q[self.py + self.H - 1])[None]; return q*wx + (1 - wx)*0.5*(q[:, self.px] + q[:, self.px + self.W - 1])[:, None]
    def toq(self, X): return X[..., self.rows, :][..., :self.qc]
    def fromq(self, Xq): O = torch.zeros(*Xq.shape[:-2], self.Hf, self.Wf//2 + 1, dtype=Xq.dtype, device=dev); O[..., self.rows, :self.qc] = Xq; return O
    def mean_otf(self, o, c):        # mean spectrum of the blurs of the wavefronts c, in portions that fit
        n = memory.portion(len(c), 60*self.kr.numel(), .25, 4); return sum(self.otf(o.psf(c[i:i + n])).sum(0) for i in range(0, len(c), n))/len(c)
    def otf(self, p):               # PSF on the even pixels -> transfer on the working grid (2-px companion)
        n, N, _ = p.shape; h = N//2; b = torch.zeros(n, self.Hh, self.Wh, device=dev); b[:, :h, :h] = p[:, :h, :h]; b[:, :h, -h:] = p[:, :h, h:]; b[:, -h:, :h] = p[:, h:, :h]; b[:, -h:, -h:] = p[:, h:, h:]; return torch.fft.rfft2(b)
    def crop(self, a, N): h = N//2; return torch.cat([torch.cat([a[:, :h, :h], a[:, :h, -h:]], 2), torch.cat([a[:, -h:, :h], a[:, -h:, -h:]], 2)], 1)

def warp(m, U, D, isd, g, nsub, sbits, det, adj=True):
    """raw-site likelihood of the warped model: returns (S (n, W, 6): per-column shift normal equations + nll, e (n, Hf, Wf): innovation in the undistorted frame)"""
    if isinstance(sbits, Sites): raise NotImplementedError('one displacement per column: only for sensor px = grid px')
    m, U, D, isd = m.contiguous(), U.contiguous(), D.contiguous(), isd.contiguous()      # the kernel reads raw pointers: strides must be the natural ones
    assert m.dtype == U.dtype == isd.dtype == f32 and D.dtype == torch.uint8 and U.shape == (m.shape[0], g.W, 2) and m.shape[1:] == (g.Hf, g.Wf) and D.shape == (m.shape[0], nsub, g.H//2, g.W//2)
    n = m.shape[0]; S = torch.empty(n, g.W, 6, device=dev); q = torch.empty(n, g.Hf, g.W, device=dev) if adj else None; e = torch.empty(n, g.Hf, g.Wf, device=dev) if adj else None
    r = _lib.fk_warp(_p(m), _p(U), _p(D), _p(isd), n, g.Hf, g.Wf, g.H, g.W, g.py, g.px, nsub, sbits, *det.cargs(), ctypes.c_float(BETA), _p(q) if adj else None, _p(S), _p(e) if adj else None, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    assert r == 0, f'CUDA kernel error {r}'; return S, e

def chol(A):          # Cholesky factor; where 32 bits are not enough (very bright, large targets) in 64 bits, with the smallest addition to the diagonal that makes the matrix positive
    L, e = torch.linalg.cholesky_ex(A)
    if not bool((e > 0).any()): return L
    N = (.5*(A + A.transpose(-1, -2))).double(); assert bool(torch.isfinite(N).all()), 'numbers that are not finite in the wavefront step'; d = N.diagonal(dim1=-2, dim2=-1).clamp(min=1e-30).sqrt(); N = N/d[..., None]/d[..., None, :]; one = torch.eye(N.shape[-1], device=dev, dtype=torch.float64)
    for j in (0., 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        L, e = torch.linalg.cholesky_ex(N + j*one)
        if not bool((e > 0).any()): break
    assert not bool((e > 0).any()), 'the wavefront step has no stable solution'; return (d[..., None]*L).to(A.dtype)
TILT2 = 1.5e-3      # prior variance (um^2) of the pupil tilts inside one draw: 1.5 px
NT2 = 4; BETA2 = math.pi*math.sqrt((NT2/_s)**2*(_s - 0.5)**2 - 0.8); CELL = 16
def kb_ft2(k): a = BETA2**2 - (math.pi*NT2*k)**2; r = torch.sqrt(torch.clamp(a, min=1e-12)); return NT2*torch.sinh(r)/r/_lib.fk_i0(BETA2)
class Warp:
    """smooth 2-D displacement field of every frame (differential seeing tilt): Gaussian process, u_y and u_x with their own sd and correlation lengths
    (ll along the displacement, lt across it, px), represented by its leading eigenfunctions on a lattice of CELL px"""
    def __init__(self, g, sd=(1.1, 1.6), ll=60.0, lt=150.0, tol=2e-3, const=0.0):
        self.g = g; self.Cy, self.Cx = g.H//CELL + 1 + (g.H % CELL > 0), g.W//CELL + 1 + (g.W % CELL > 0); self.par = (sd, ll, lt); B = []; ny, nx = (np.arange(self.Cy)*CELL).astype(float), (np.arange(self.Cx)*CELL).astype(float)
        def eig(x, l): K = np.exp(-0.5*((x[:, None] - x[None])/l)**2); w, v = np.linalg.eigh(K); return w[::-1], v[:, ::-1]
        for comp in (0, 1):
            wy, vy = eig(ny, ll if comp == 0 else lt); wx, vx = eig(nx, lt if comp == 0 else ll); w2 = wy[:, None]*wx[None]; keep = np.argwhere(w2 > tol*w2.max()); keep = keep[np.argsort(-w2[keep[:, 0], keep[:, 1]])]
            b = np.stack([np.sqrt(w2[a, c])*sd[comp]*np.outer(vy[:, a], vx[:, c]) for a, c in keep]); b = np.concatenate([b, const*np.ones((1, self.Cy, self.Cx))]) if const else b; B.append(torch.as_tensor(b, device=dev, dtype=f32))
        self.By, self.Bx = B; self.ky, self.kx = len(B[0]), len(B[1]); self.K = self.ky + self.kx; mid = lambda b: (b[:, 1:, 1:] + b[:, :-1, 1:] + b[:, 1:, :-1] + b[:, :-1, :-1]).reshape(len(b), -1)/4
        self.Fy, self.Fx = mid(self.By), mid(self.Bx); pair = lambda a, b: (a[:, None]*b[None]).reshape(-1, a.shape[1]).T.contiguous(); self.Pyy, self.Pyx, self.Pxx = pair(self.Fy, self.Fy), pair(self.Fy, self.Fx), pair(self.Fx, self.Fx)
    def field(self, a, r): return torch.stack([(a[:, :self.ky] @ self.By.view(self.ky, -1)).view(-1, self.Cy, self.Cx) + r[:, 0, None, None], (a[:, self.ky:] @ self.Bx.view(self.kx, -1)).view(-1, self.Cy, self.Cx) + r[:, 1, None, None]], -1).contiguous()
    def step(self, S, a, iv=1.0):    # Gauss-Newton step of the field coefficients (prior N(0, 1/iv), iv per mode); returns the new coefficients and the Cholesky factor
        n = len(S); S = S.view(n, -1, 6); ky, kx = self.ky, self.kx; H = torch.empty(n, self.K, self.K, device=dev); H[:, :ky, :ky] = (S[..., 0] @ self.Pyy).view(n, ky, ky); hyx = (S[..., 1] @ self.Pyx).view(n, ky, kx); H[:, :ky, ky:] = hyx; H[:, ky:, :ky] = hyx.transpose(1, 2); H[:, ky:, ky:] = (S[..., 2] @ self.Pxx).view(n, kx, kx)
        H.diagonal(dim1=1, dim2=2).add_(iv); gr = torch.cat([S[..., 3] @ self.Fy.T, S[..., 4] @ self.Fx.T], 1) + a*iv; L, _ = torch.linalg.cholesky_ex(H); st = torch.cholesky_solve(gr[..., None], L)[..., 0]; return a - st*(3.0/torch.clamp(st.norm(dim=1, keepdim=True)/math.sqrt(self.K)*3.0, min=3.0)), L
    def learn(self, a, av): return (a**2).mean(0).clamp(min=1e-5)
    def rms(self, av): F = torch.cat([(self.By**2).mean((1, 2)), (self.Bx**2).mean((1, 2))]); return float(((F*av).sum()/2).sqrt())
def affine(U):
    """affine part (shift + 2 x 2 matrix) of a displacement lattice U (Cy, Cx, 2), least squares over the central part of the field"""
    Cy, Cx = U.shape[:2]; y, x = torch.meshgrid(torch.arange(Cy, device=dev, dtype=f32) - (Cy - 1)/2, torch.arange(Cx, device=dev, dtype=f32) - (Cx - 1)/2, indexing='ij'); A = torch.stack([torch.ones_like(y), y, x], -1).reshape(-1, 3); w = torch.exp(-0.5*((y/(0.2*Cy))**2 + (x/(0.33*Cx))**2)).reshape(-1, 1); c = torch.linalg.solve((A*w).T @ A, (A*w).T @ U.reshape(-1, 2)); return (A @ c).view_as(U)
def warp2(m, Uc, D, isd, g, nsub, sbits, det, adj=True):
    """as warp(), for a 2-D displacement lattice Uc (n, Cy, Cx, 2): S (n, Cy-1, Cx-1, 6) per cell, innovation e on the full grid"""
    m, Uc, D, isd = m.contiguous(), Uc.contiguous(), D.contiguous(), isd.contiguous(); n, Cy, Cx, _ = Uc.shape; assert m.dtype == Uc.dtype == isd.dtype == f32 and D.dtype == torch.uint8 and m.shape == (n, g.Hf, g.Wf) and D.shape == ((n, nsub, sbits.Hs, sbits.Ws) if isinstance(sbits, Sites) else (n, nsub, g.H//2, g.W//2))
    S = torch.zeros(n, Cy - 1, Cx - 1, 6, device=dev); e = torch.zeros(n, g.Hf, g.Wf, device=dev) if adj else None
    if isinstance(sbits, Sites): r = _lib.fk_sites(_p(m), _p(Uc), _p(D), _p(isd), n, g.Hf, g.Wf, g.H, g.W, g.py, g.px, Cy, Cx, *sbits.args(), *det.cargs(), ctypes.c_float(BETA2), _p(S), _p(e) if adj else None, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return S, e
    r = _lib.fk_warp2(_p(m), _p(Uc), _p(D), _p(isd), n, g.Hf, g.Wf, g.H, g.W, g.py, g.px, Cy, Cx, nsub, sbits, *det.cargs(), ctypes.c_float(BETA2), _p(S), _p(e) if adj else None, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return S, e

def model2(m, Uc, g, nsub, sbits):
    """light expected at the raw sites (n, nsub, H/2, W/2): the model image seen through the displacement field, before noise"""
    m, Uc = m.contiguous(), Uc.contiguous(); n, Cy, Cx, _ = Uc.shape
    if isinstance(sbits, Sites): out = torch.empty(n, nsub, sbits.Hs, sbits.Ws, device=dev); r = _lib.fk_light(_p(m), _p(Uc), n, g.Hf, g.Wf, g.H, g.W, g.py, g.px, Cy, Cx, *sbits.args(), ctypes.c_float(BETA2), _p(out), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return out
    out = torch.empty(n, nsub, g.H//2, g.W//2, device=dev)
    r = _lib.fk_model2(_p(m), _p(Uc), n, g.Hf, g.Wf, g.H, g.W, g.py, g.px, Cy, Cx, nsub, sbits, ctypes.c_float(BETA2), _p(out), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return out

def pixels(D, mu, det):
    """score d log P/d mu, curvature and -log P of raw values D (n, Hs, Ws; one Bayer lattice) for given light mu"""
    D, mu = D.contiguous(), mu.contiguous(); n, Hs, Ws = D.shape; out = torch.empty(n, Hs, Ws, 3, device=dev); r = _lib.fk_pixels(_p(D), _p(mu), n, Hs, Ws, *det.cargs(), _p(out), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert r == 0, f'CUDA kernel error {r}'; return out

def lbfgs(fun, x0, iters, hist=8, c1=1e-4):
    """one L-BFGS per row (frame), all on the GPU without host syncs: Armijo test with per-row backtracking, one evaluation per iteration"""
    x = x0.clone(); n, d = x.shape; f, g = fun(x); S = torch.zeros(hist, n, d, device=dev)
    if FAST and hist <= 16 and d <= 11000:
        x, g, f = x.contiguous(), g.clone(memory_format=torch.contiguous_format), f.double().clone(); Y = torch.zeros_like(S); rho = torch.zeros(hist, n, device=dev); gam, al = torch.ones(n, device=dev), torch.ones(n, device=dev); gtp = torch.zeros(n, device=dev); xt, p = torch.empty_like(x), torch.empty_like(x); st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        def step(ft, gt, start): r = _lib.lb_step(*[_p(v) for v in (S, Y, rho, gam, al, gtp, f, ft, x, g, xt, gt, p)], hist, n, d, ctypes.c_float(c1), start, st); assert r == 0, f'CUDA kernel error {r}'
        step(f, g, 1)
        for it in range(iters): ft, gt = fun(xt); step(ft.double().contiguous(), gt.contiguous(), 0)
        return x, f
    Y = torch.zeros_like(S); rho = torch.zeros(hist, n, device=dev); alpha = torch.ones(n, device=dev); gam = torch.ones(n, device=dev)
    def direction():
        q = g.clone(); al = []
        for i in range(hist - 1, -1, -1): a = rho[i]*(S[i]*q).sum(1); al.append(a); q = q - a[:, None]*Y[i]
        q = q*gam[:, None]
        for i in range(hist): b = rho[i]*(Y[i]*q).sum(1); q = q + (al[hist - 1 - i] - b)[:, None]*S[i]
        return -q
    p = direction(); fresh = torch.ones(n, dtype=torch.bool, device=dev)
    for it in range(iters):
        gtp = (g*p).sum(1); bad = gtp >= 0; p = torch.where(bad[:, None], -g*gam[:, None], p); gtp = torch.where(bad, -(g*g).sum(1)*gam, gtp); xt = x + alpha[:, None]*p; ft, gt = fun(xt); ok = (ft <= f + c1*(alpha*gtp).double()) & torch.isfinite(ft)
        s = xt - x; y = gt - g; sy = (s*y).sum(1); up = ok & (sy > 1e-10*(y*y).sum(1)); S = torch.where(up[None, :, None], torch.cat([S[1:], s[None]]), S); Y = torch.where(up[None, :, None], torch.cat([Y[1:], y[None]]), Y)
        rho = torch.where(up[None], torch.cat([rho[1:], (1/torch.clamp(sy, min=1e-30))[None]]), rho); gam = torch.where(up, sy/torch.clamp((y*y).sum(1), min=1e-30), gam)
        x = torch.where(ok[:, None], xt, x); f = torch.where(ok, ft, f); g = torch.where(ok[:, None], gt, g); pn = direction(); p = torch.where(ok[:, None], pn, p); alpha = torch.where(ok, torch.ones_like(alpha), alpha*0.3)
    return x, f

def tilt_free(sd, tilt=0.05): s = sd.clone(); s[:2] = tilt; return s
def kolmogorov_sd(r0, D, J, L0=10.0, table=None):
    """prior sd (um OPD) of the Zernike coefficients j = 2..J for Fried parameter r0 (m, at 500 nm): Noll's variances (tip/tilt handled separately)"""
    from scipy.special import gammaln
    v = []
    for j in range(2, J + 1):
        n, m = noll_nm(j)
        if n == 1: v.append(0.449/2*2); continue
        # Noll 1976: <a_j^2> = 0.046/pi (D/r0)^(5/3) (n+1) Q, Gamma closed form
        lg = gammaln(14/3) + gammaln((2*n - 5/3)/2) - 2*gammaln(17/6) - gammaln((2*n + 23/3)/2); v.append((n + 1)*0.0072*math.pi**(8/3)*(math.gamma(14/3)*math.gamma((2*n - 5/3)/2)/(math.gamma(17/6)**2*math.gamma((2*n + 23/3)/2)))/ (math.pi**0)*1.0)
    return torch.as_tensor(np.sqrt(np.array(v))*(D/r0)**(5/6)*0.5/(2*math.pi), device=dev, dtype=f32)

class Smear:
    """within-exposure smear transfer of the frames asked for, from the session's current L"""
    def __init__(self, s): self.s = s
    def __getitem__(self, b): L = self.s.L[b]; return self.s.o.smear(L) if L.dim() == 2 else self.s.o.smear(L.reshape(-1, L.shape[-1])).view(*L.shape[:-1], -1)
class Session:
    """one capture: frames of one channel + per-frame parameters (wavefront c, log flux lf, node shifts d, smear L)"""
    sure = 1.0                       # weight of the displacement fit: share of its information that the change of the air within an exposure leaves (solve.changing)
    def __init__(self, tag, idx, crop, noise, optics, grid, reg, path, nodes, wsd=1.5, wbasis='spline', ref=None, smear=True, stats=None):
        from detector import Detector
        self.det = noise if isinstance(noise, Detector) else Detector(noise[0], noise[1]/noise[0], noise[2])      # (gain, read noise in DN, offset): a plain camera without hot-pixel rule
        self.tag, self.o, self.g = tag, optics, grid; self.fr = fr = Frames(path, reg, idx, crop, optics.ch if hasattr(optics, 'ch') else 1, ref); n = fr.n; self.n = n; J1 = optics.np_
        vel = np.zeros_like(reg); vel[1:-1] = (reg[2:] - reg[:-2])/2; self.L = torch.as_tensor(np.stack([vel[fr.idx, 1], vel[fr.idx, 0]], 1)*(1.0 if smear else 0.0), device=dev, dtype=f32)
        self.c = torch.zeros(n, J1, device=dev); self.lf = torch.zeros(n, device=dev); self.set_nodes(nodes, wsd, wbasis); self.w = 1.0; self.half = torch.as_tensor(fr.idx % 2, device=dev)
        self.cols = []; self.fit = True; self.ratio = self.phase = 1.0; self.L0 = None; self.stack() if stats is None else self.set_maps(stats); self.sm = Smear(self); self.gp = None; self.U0 = 0.0; self.umean = 0.0; self.ownmap = False
    def set_smear(self, L0, var, vib=None):      # motion of every frame: prediction of the straight line (y, x) and its prior sd; vib: median and spread of ln(variance) of the vibration (y, x)
        t = lambda v: torch.as_tensor(v, device=dev, dtype=f32); self.L0 = t(L0[self.fr.idx]); self.Lsd = t(np.sqrt(var)); self.L = self.L0.clone(); self.vib = None if vib is None else (t(vib[0]), t(vib[1]))
        if vib is not None: self.L = torch.cat([self.L, torch.exp(self.vib[0])[None].expand(self.n, 2)], 1)
    def maps(self): return dict(isd=self.isd, W=self.W, Wa=self.Wa, vw=self.vw, sig2=self.sig2, peak=self.peak, mean_full=self.mean_full, stack_q=self.stack_q)
    def set_maps(self, m): [setattr(self, k, v) for k, v in m.items()]
    wander = None                    # (slots, 2) px: slow motion of this colour against green within the capture (see Solver.follow)
    def field(self, a, b): U = self.gp.field(a, self.fr.r[b]) + self.U0; return U if self.wander is None else U + self.wander[self.slot[b]][:, None, None, :]
    def set_gp(self, gp, av=None): self.gp = gp; self.a = torch.zeros(self.n, gp.K, device=dev); self.wld = torch.zeros(self.n, device=dev); self.av = torch.ones(gp.K, device=dev) if av is None else av.clone()      # a: field coefficients, av: their variances (learned)
    def set_nodes(self, nodes, wsd=1.5, basis='spline'):
        x = np.arange(self.g.W, dtype=float); nodes = np.asarray(nodes, float); self.nodes = nodes; self.wsd = wsd; nn = len(nodes)
        if nn <= 1: B = np.ones((1, len(x)))
        elif basis == 'spline':
            from scipy.interpolate import CubicSpline
            B = np.zeros((nn, len(x)))
            for j in range(nn): cs = CubicSpline(nodes, np.eye(nn)[j], bc_type='natural'); v = cs(np.clip(x, nodes[0], nodes[-1])); v = np.where(x < nodes[0], cs(nodes[0]) + cs(nodes[0], 1)*(x - nodes[0]), v); B[j] = np.where(x > nodes[-1], cs(nodes[-1]) + cs(nodes[-1], 1)*(x - nodes[-1]), v)
        else: B = np.stack([np.interp(x, nodes, np.eye(nn)[j]) for j in range(nn)])
        self.beta = torch.as_tensor(B, device=dev, dtype=f32); self.d = torch.zeros(self.n, nn, 2, device=dev)
    def disp(self, b, d=None): d = self.d[b] if d is None else d; return self.fr.r[b][:, None] + torch.einsum('nkc,kx->nxc', d, self.beta)
    @memory.again
    def stack(self, bs=128, its=2):
        """registered mean image on the full grid (own shifts only) and the noise maps: 1/sd at the raw sites, weights W on the even pixels.  First pass: plain mean with the
        camera's darkening undone level by level; then EM passes with the mean image as the model (censored pixels are filled in)."""
        from detector import Plain
        g, fr, det = self.g, self.fr, self.det; n = min(self.n, 4096); ix = torch.linspace(0, self.n - 1, n).long().to(dev); one = torch.ones(fr.nsub, fr.Hs, fr.Ws, device=dev); same = fr.P == 2; dap = g.dap if same else g.dap2; Cy, Cx = g.H//CELL + 1 + (g.H % CELL > 0), g.W//CELL + 1 + (g.W % CELL > 0)          # grid px that are not sensor px: the kernel for 2-D fields, with the same shift everywhere
        r = torch.arange(-5, 6, device=dev).float(); k1 = torch.exp(-0.5*(r/1.5)**2); k1 /= k1.sum(); sm = lambda a: torch.nn.functional.conv2d(torch.nn.functional.conv2d(a[None, None], k1.view(1, 1, 1, -1), padding=(0, 5)), k1.view(1, 1, -1, 1), padding=(5, 0))[0, 0]
        def maps(a): v = det.var(a); self.vw = v[g.py:g.py + g.H, g.px:g.px + g.W]; self.isd = 1/torch.sqrt(fr.at(self.vw)); self.W = fr.dens/v[::2, ::2]; self.Wa = fr.dens*det.info(a)[::2, ::2]; (setattr(self, 'W', self.W*g.inside), setattr(self, 'Wa', self.Wa*g.inside)) if g.open else None
        M = None; bs = memory.portion(bs, 12.*g.Hf*g.Wf, .4, 4)
        for it in range(its + 1):
            acc = torch.zeros(g.Hf, g.Wf, device=dev, dtype=torch.float64); m = torch.zeros(g.Hf, g.Wf, device=dev) if M is None else torch.fft.irfft2(g.fromq(4*M*dap), s=(g.Hf, g.Wf))
            for k in range(0, n, bs): b = ix[k:k + bs]; _, e = (warp if same else warp2)(m[None].expand(len(b), -1, -1), self.disp(b) if same else fr.r[b][:, None, None].expand(-1, Cy, Cx, -1), fr.D[b], one if M is None else self.isd, g, fr.nsub, fr.sbits, Plain(det) if M is None else det); acc += e.sum(0).double()
            dM = (g.toq(torch.fft.rfft2(acc/n*(4/fr.dens)))/4*dap).to(c64); M = dM if M is None else M + dM; img = torch.fft.irfft2(g.fromq(4*M).to(torch.complex128), s=(g.Hf, g.Wf)).float()
            if it == 0: w = torch.zeros_like(img); w[g.py:g.py + g.H, g.px:g.px + g.W] = 1; img = torch.where(w > 0, det.light((img - 0.5).clamp(min=0)), img); M = g.toq(torch.fft.rfft2(img))/4*g.band
            if g.open: img = g.extend(img); M = g.toq(torch.fft.rfft2(img))/4*g.band
            self.mean_full = img.clamp(min=0); a = sm(self.mean_full); maps(a)
        self.stack_q = M; m = a[g.py:g.py + g.H, g.px:g.px + g.W]; q = m > 8 + det.b; self.sig2 = float(self.vw[q].median()) if bool(q.any()) else float(self.vw.median()); self.peak = float(torch.quantile(self.mean_full, 0.999))

class Solver:
    """alternating solution for one object (one half of the frames) seen in several captures"""
    def __init__(self, sessions, sdc, ostat=None, scales=None, lam=0.1, static=None):
        self.S = sessions; self.g = g = sessions[0].g; self.lam = lam; self.sd = sdc; self.J1 = sessions[0].o.np_; self.stat = torch.zeros(self.J1, device=dev) if static is None else static.clone(); self.sig2 = sessions[0].sig2
        self.T = g.box*(ostat if ostat is not None else 1.0)*g.band; self.scales = scales or [1.0]*len(sessions); self.geo = None
        for s in sessions:
            s.w = self.sig2/s.sig2; s.stat = getattr(s, 'stat', self.stat.clone()); s.tr = getattr(s, 'tr', self.T)
        self.tm = {}
    timing = True
    def tick(self, k, t0):
        if not self.timing: return t0
        torch.cuda.synchronize(); t = time.time(); self.tm[k] = self.tm.get(k, 0) + t - t0; return t
    # ---- a target that moves (derotate.py): self.move turns the picture into what was seen in every slot of time, s.slot: slot of every frame (counted within the capture), s.slots: the capture's slots.
    #      The spectrum Xq then has one plane per slot, and so have the statistics, until move.gather brings them to the picture's moment
    move = None
    def planes(self, s, x): g = self.g; return g.toq(torch.fft.rfft2(x))/4*s.tr if self.move is None or getattr(s, 'slot', None) is None else (self.move.spectra(x, s.slots)/4*s.tr).to(torch.complex64)
    def empty(self, Xq): g = self.g; n = Xq.shape[:-2]; return torch.zeros(*n, g.Hh, g.qc, dtype=torch.complex128, device=dev), torch.zeros(*n, g.Hh, g.qc, dtype=torch.float64, device=dev)
    @staticmethod
    def put(s, b, A, B, a, q): (A.index_add_(0, s.slot[b], (4*a).to(A.dtype)), B.index_add_(0, s.slot[b], q.double())) if A.dim() == 3 else (A.add_(a.sum(0)*4), B.add_(q.sum(0)))
    @staticmethod
    def at(s, Xq, b): return Xq if Xq.dim() == 2 else Xq[s.slot[b]]
    @memory.again
    def prepare(self, s, x):         # object in the session's frame -> spectrum incl. pixel box and static halo; compressed normal matrix R and preconditioner
        g, o = self.g, s.o; Xq = g.toq(torch.fft.rfft2(x))/4*s.tr; nv = o.nv; N = o.N; sW = torch.sqrt(s.Wa); I = torch.eye(nv, device=dev); Xe = Xq if getattr(s, 'ge', None) is None else Xq*s.ge; m = memory.portion(nv, 4*g.Hh*g.Wh, .3, 64); st = [(a, min(a + m, nv)) for a in range(0, nv, m)]; bs = memory.portion(256, 24*g.Hh*g.Wh, .2, 16)
        def seen(a, b):          # what every element of the PSF does to the picture; all of them at once need too much memory for a large window
            K = torch.empty(b - a, g.Hh*g.Wh, device=dev)
            for k in range(a, b, bs): K[k - a:k - a + bs] = (torch.fft.irfft2(Xe*g.otf(o.fromvec(I[k:min(k + bs, b)])), s=(g.Hh, g.Wh))*sW).view(-1, g.Hh*g.Wh)
            return K
        R = torch.empty(nv, nv, device=dev)
        for i, (a, b) in enumerate(st):
            K = seen(a, b); R[a:b, a:b] = K @ K.T
            for c, d in st[i + 1:]: R[a:b, c:d] = q = torch.cat([K @ seen(e, min(e + bs, d)).T for e in range(c, d, bs)], 1); R[c:d, a:b] = q.T
            del K
        return self.planes(s, x) if self.move is not None else Xq, 0.5*(R + R.T)
    def keep(self, s, x, sub):        # prepare() and the mean Hessian, reused while object and static transfer stay the same tensors
        k = getattr(s, 'kept', None); ge = getattr(s, 'ge', None); self.colkeep(s, x)
        if k is None or k[0] is not x or k[1] is not s.tr or getattr(s, 'kept_ge', None) is not ge: Xq, R = self.prepare(s, x); Hd = getattr(s, 'Hd_', None); Hd = self.data_hess(s, R, sub) + sum(self.data_hess(q, q.keptc[4], sub) for q in s.cols if q.fit) if Hd is None else Hd; s.kept = k = (x, s.tr, Xq, R, Hd); s.kept_ge = ge          # Hd_: Hessian kept by the caller (it only shapes the steps of the sampler)
        return k[2:]
    # ---- other colours of the same exposures (s.cols: sessions of the red and blue sites).  The wavefront (OPD), flux, displacement and motion of an exposure are the same for all colours; a colour has its own wavelength,
    #      camera noise, brightness (in its transfer q.tr) and constant shift (refraction, q.U0).  They take part in the wavefront fit and, for a target whose fine detail has no colour, in the picture
    def together(self, s): [setattr(q, n, getattr(s, n)) for q in s.cols for n in ('c', 'lf', 'L', 'a', 'av')]          # the same tensors, not copies
    def colkeep(self, s, x):         # prepare() for every colour, reused like keep()
        self.together(s)
        for q in s.cols:
            k = getattr(q, 'keptc', None); ge = getattr(q, 'ge', None)
            if k is None or k[0] is not x or k[1] is not q.tr or k[2] is not ge: q.keptc = (x, q.tr, ge, *self.prepare(q, x))
    def displaced(self, q, Xq, ix, its=3):            # constant shift between the frames of a session and the picture that is still left, with the wavefronts as they are (px; y, x)
        g = self.g; keep = q.U0; U = torch.zeros(2, device=dev)
        for _ in range(its):
            N = 0; q.U0 = keep + U
            for b in ix.split(self.lot(64)): H = self.model_H(q, b); M = self.at(q, Xq, b)*H; S_ = warp2(torch.fft.irfft2(g.fromq(4*M*g.dap2), s=(g.Hf, g.Wf)), q.field(q.a[b], b), q.fr.D[b], q.isd, g, q.fr.nsub, q.fr.sbits, q.det, adj=False)[0]; N = N + S_.double().sum((0, 1, 2))
            U = U - torch.linalg.solve(torch.stack([torch.stack([N[0], N[1]]), torch.stack([N[1], N[2]])]), N[3:5]).clamp(-2, 2).float()
        q.U0 = keep; return U
    def calibrate(self, s, x, n=192, its=3):          # brightness and shift of the other colours, with the wavefronts as they are
        g = self.g; self.together(s); Xo = g.toq(torch.fft.rfft2(x))/4; ix = torch.linspace(0, s.n - 1, min(n, s.n)).long().to(dev)
        cut = (slice(g.py, g.py + g.H), slice(g.px, g.px + g.W)); m = lambda v: float(v.mean_full[cut].double().mean()); s.off = self.displaced(s, Xo*s.tr, ix, its)          # the frames of the first colour may not lie on the picture yet: what counts is the shift against them
        for q in s.cols:
            f = m(q)/m(s)/q.ratio; (setattr(q, 'tr', q.tr*f), setattr(q, 'ratio', q.ratio*f)) if abs(f - 1) > 1e-6 else None          # brightness: mean frames of both colours in this window
            q.U0 = q.U0 + self.displaced(q, Xo*q.tr, ix, its) - s.off
    def colstats(self, s, b, T):     # statistics of the object step of the other colours, weighted with their noise relative to the first colour's; T: list that they are added to
        for i, q in enumerate(s.cols): Y = self.estep(q, q.keptc[3], b, 0)[0]; H = self.model_H(q, b)*q.tr; w = s.sig2/s.fr.nsub/(q.sig2/q.fr.nsub); T[i][0].add_((torch.conj(H)*Y).sum(0)*4*w); T[i][1].add_((H.real**2 + H.imag**2).sum(0)*w)
    LOCAL = bool(int(os.environ.get('LOCAL', 1)))          # 0: as before 2026-12-27
    def surprise(self, s, b, mu):    # light in the raw values of the frames b that the expected light mu does not explain, judged by the camera's own statistics (zero level, clipping, hot-pixel rule).  Raw value minus light would
        d = s.det; q = torch.stack([pixels(s.fr.D[b][:, i], mu[:, i], d) for i in range(s.fr.nsub)], 1)[..., 0]; v = d.var(mu); return q*v/(d.info(mu)*v).clamp(min=0.5)          # take the zero level (2.6 electrons below black) for a misfit of the whole disk
    def model_error(self, s, x, n=192, relax=0.5, among=None):
        """what one wavefront per frame cannot describe (the air moves during the exposure, orders above the last mode, differences across the window) is the same kind of disturbance as noise, but strong at
        coarse scales, where the camera noise is negligible.  Left out, the wavefronts are bent to fit it, and the target loses fine contrast.  Its power is measured: residuals of the two green lattices of the
        same frame (independent camera noise) multiplied with each other.  -> s.ge, root of the weight of every spatial frequency (1: camera noise only).  among: frames whose wavefronts are solved already"""
        g = self.g; fr = s.fr
        if fr.nsub < 2 or s.gp is None: return
        Xq = self.planes(s, x); ix = torch.arange(s.n, device=dev) if among is None else among; ix = ix[torch.linspace(0, len(ix) - 1, min(n, len(ix))).long().to(dev)]; h, w = fr.Hs, fr.Ws; win = torch.hann_window(h, device=dev)[:, None]*torch.hann_window(w, device=dev)[None]; ky = raster(h, fr.P)[:, None]; kx = rrast(w, fr.P)[None]; C = 0; (y0, x0), (y1, x1) = fr.sub[:2]; ph = torch.exp(-2j*math.pi*(ky*(y1 - y0) + kx*(x1 - x0)))
        for b in ix.split(self.lot(64)): r = self.surprise(s, b, self.predict(s, Xq, b))*s.isd if self.LOCAL else s.det.lin(fr.D[b]) - self.predict(s, Xq, b); r = (r - (r*win).sum((-1, -2), keepdim=True)/win.sum())*win; f = torch.fft.rfft2(r); C = C + (f[:, 0]*(f[:, 1]*ph).conj()).real.sum(0, dtype=torch.float64)
        C = C/len(ix)/float((win**2).sum()); k = torch.hypot(ky, kx); lo, hi, nb = math.log(1/80), math.log(.2), 24; u = ((torch.log(k.clamp(min=1e-4)) - lo)/(hi - lo)*(nb - 1)).clamp(0, nb - 1); wt = torch.exp(-0.5*((u[None] - torch.arange(nb, device=dev)[:, None, None])/.7)**2)*(k > 1/160)[None]*(k < .22)[None]; P = ((wt*C[None]).sum((1, 2))/wt.sum((1, 2))).clamp(min=0)      # smooth function of the scale
        s2 = float(self.S[0].sig2 if s.vw is None else s.vw.median())/fr.nsub; q = P*fr.nsub if self.LOCAL else P/s2; old = getattr(s, 'errp', None); q = q if old is None else torch.exp(torch.log1p(old)*(1 - relax) + torch.log1p(q)*relax) - 1; s.errp = q; v = ((torch.log(g.kr.clamp(min=1e-4)) - lo)/(hi - lo)*(nb - 1)).clamp(0, nb - 1.001); i = v.floor().long(); f = v - i; s.ge = (1/torch.sqrt(1 + q[i]*(1 - f) + q[i + 1]*f)).to(f32)
        s.errk = torch.exp(lo + (hi - lo)*torch.arange(nb, device=dev)/(nb - 1))
        for c in s.cols: q = s.errp*s2*(c.ratio*c.phase)**2/(float(c.sig2 if c.vw is None else c.vw.median())/c.fr.nsub); c.ge = (1/torch.sqrt(1 + q[i]*(1 - f) + q[i + 1]*f)).to(f32)          # phase: a wavefront error counts more at a shorter wavelength
    @memory.again
    def agreement(self, s, x, n=384, periods=(40, 28, 19.2, 15, 12.9, 11, 9.9, 8.8, 7.9, 7.2, 6.6, 6.2)):
        """what the frames show against what the model says they show, by scale, free of noise (products of the two green lattices).  -> dict: share = power of the model / power of the frames;
        slope = <frame conj(model)>/<|model|^2>: above 1 the picture's contrast is too low although the wavefronts are right; rest = power of the residual / power of the frames: light the model cannot describe"""
        g = self.g; fr = s.fr; Xq = self.planes(s, x); ix = torch.linspace(0, s.n - 1, min(n, s.n)).long().to(dev); h, w = fr.Hs, fr.Ws; win = torch.hann_window(h, device=dev)[:, None]*torch.hann_window(w, device=dev)[None]; ky = raster(h, fr.P)[:, None]; kx = rrast(w, fr.P)[None]
        (y0, x0), (y1, x1) = fr.sub[:2]; ph = torch.exp(-2j*math.pi*(ky*(y1 - y0) + kx*(x1 - x0))); S = torch.zeros(3, h, w//2 + 1, device=dev, dtype=torch.float64); F = lambda v: torch.fft.rfft2((v - (v*win).sum((-1, -2), keepdim=True)/win.sum())*win)
        for b in ix.split(self.lot(64)): m = self.predict(s, Xq, b); d = F(s.det.lin(fr.D[b])); m = F(m); S[0] += (d[:, 0]*(d[:, 1]*ph).conj()).real.sum(0, dtype=torch.float64); S[1] += (m[:, 0]*(m[:, 1]*ph).conj()).real.sum(0, dtype=torch.float64); S[2] += ((d[:, 0]*(m[:, 1]*ph).conj()).real + (m[:, 0]*(d[:, 1]*ph).conj()).real).sum(0, dtype=torch.float64)/2
        k = torch.hypot(ky, kx); q = np.array([[float(v[(k > .94/p) & (k < 1.06/p)].sum()) for p in periods] for v in S]); nrm = len(ix)*float((win**2).sum()); q = np.where(q == 0, np.nan, q); return dict(period=np.array(periods), share=q[1]/q[0], slope=q[2]/q[1], rest=(q[0] + q[1] - 2*q[2])/q[0], frames=q[0]/nrm, model=q[1]/nrm)
    def centre(self, q):             # q: [(session, frames)].  Geometry of the picture: the displacement fields are known only relative to it.  A picture bent by m(r) together with fields that all contain
        """-m explains the frames equally well, and nothing in the rounds undoes it (Saturn: bent by 1 to 3 px, outer ring edge 2 px too far out).  But over captures much longer than the
        correlation time of the air (a second) the displacements average to zero.  So the mean field of all frames is taken out before the frames are added up: the picture gets its shape from them"""
        q = [(s, f) for s, f in q if s.gp is not None]
        if not q: return
        w = [len(f)*s.dt for s, f in q]; self.bent = sum(v*s.a[f].mean(0) for v, (s, f) in zip(w, q))/sum(w)
        for s, f in q: s.a[f] -= self.bent
    def precond(self, s, R, b):
        o = s.o; c = s.c[b]; f = torch.exp(s.lf[b])[:, None, None]; J_ = torch.cat([o.jac(c, s.sm[b]), o.vec(c, s.sm[b])[:, :, None]], 2)*f; H = torch.einsum('nvj,nvk->jk', J_, torch.einsum('vw,nwk->nvk', R, J_)).double()/len(c)
        H = H + torch.diag(torch.cat([1/self.sd.double()**2, torch.tensor([1e-6], device=dev, dtype=torch.float64)])); return chol(torch.linalg.inv(H)).float()
    def model_H(self, s, b, c=None):
        g, o = self.g, s.o; return g.otf(o.psf(s.c[b] if c is None else c))*motion_tr(g.ky[None], g.kx[None], s.L[b])*torch.exp(s.lf[b])[:, None, None]
    def shifts(self, s, b, m, its):  # Gauss-Newton for the node shifts (differential seeing tilt), Gaussian prior wsd
        d = s.d[b].clone(); nn = d.shape[1]; n = d.shape[0]; fr = s.fr; D = fr.D[b]
        for _ in range(its):
            S, _e = warp(m, s.disp(b, d), D, s.isd, self.g, fr.nsub, fr.sbits, s.det, adj=False); B = s.beta; BB = B[:, None]*B[None]
            hyy, hyx, hxx = [torch.einsum('nx,jkx->njk', S[..., i], BB) for i in range(3)]; H = torch.cat([torch.cat([hyy, hyx], 2), torch.cat([hyx, hxx], 2)], 1) + torch.eye(2*nn, device=dev)/s.wsd**2
            gr = torch.cat([S[..., 3] @ B.T, S[..., 4] @ B.T], 1) + torch.cat([d[..., 0], d[..., 1]], 1)/s.wsd**2; st = torch.linalg.solve(H, gr[:, :, None])[:, :, 0].clamp(-2, 2); d = d - torch.stack([st[:, :nn], st[:, nn:]], -1)
        return d
    def estep(self, s, Xq, b, wits=1, gen=None):
        """frames b: shift update, censored innovation, compression.  Returns Y (completed spectra), z, nll per frame (at the current parameters)"""
        g = self.g; fr = s.fr; Xq = self.at(s, Xq, b); M = Xq*self.model_H(s, b)
        if s.gp is None:
            m = torch.fft.irfft2(g.fromq(4*M*g.dap), s=(g.Hf, g.Wf))
            if wits: s.d[b] = self.shifts(s, b, m, wits)
            Sn, e = warp(m, s.disp(b), fr.D[b], s.isd, g, fr.nsub, fr.sbits, s.det); Y = (M + g.toq(torch.fft.rfft2(e))*g.dap/fr.dens)*g.band; nl = Sn[..., 5].double().sum(1)
        else:                        # 2-D displacement field (Gaussian process)
            m = torch.fft.irfft2(g.fromq(4*M*g.dap2), s=(g.Hf, g.Wf)); a = s.a[b]; D = fr.D[b]
            for _ in range(wits): S_, _e = warp2(m, s.field(a, b), D, s.isd, g, fr.nsub, fr.sbits, s.det, adj=False); a, L = s.gp.step(S_*s.sure, a, 1/s.av); s.wld[b] = torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
            if gen is not None and wits: a = a + torch.linalg.solve_triangular(L.transpose(1, 2), torch.randn(a.shape, device=dev, generator=gen)[..., None], upper=True)[..., 0]      # a draw instead of the best value
            s.a[b] = a; Sn, e = warp2(m, s.field(a, b), D, s.isd, g, fr.nsub, fr.sbits, s.det); Y = (M + g.toq(torch.fft.rfft2(e))*g.dap2/fr.dens)*g.band; nl = Sn[..., 5].double().sum((1, 2))
        if getattr(s, 'ge', None) is not None:          # noise with a spectrum: model and residual are whitened alike
            m_ = torch.fft.irfft2(M*g.band*s.ge, s=(g.Hh, g.Wh)); r_ = torch.fft.irfft2((Y - M*g.band)*s.ge, s=(g.Hh, g.Wh)); C = torch.fft.irfft2(torch.conj(Xq*s.ge)*torch.fft.rfft2(m_*s.Wa + r_*s.W), s=(g.Hh, g.Wh)); return Y, s.o.tovec(torch.fft.rfft2(g.crop(C, s.o.N))), nl
        m_ = torch.fft.irfft2(M*g.band, s=(g.Hh, g.Wh)); C = torch.fft.irfft2(torch.conj(Xq)*torch.fft.rfft2(m_*s.Wa + (torch.fft.irfft2(Y, s=(g.Hh, g.Wh)) - m_)*s.W), s=(g.Hh, g.Wh)); return Y, s.o.tovec(torch.fft.rfft2(g.crop(C, s.o.N))), nl
    def predict(self, s, Xq, b):     # light expected at the raw sites of the frames b
        return model2(torch.fft.irfft2(self.g.fromq(4*self.at(s, Xq, b)*self.model_H(s, b)*self.g.dap2), s=(self.g.Hf, self.g.Wf)), s.field(s.a[b], b), self.g, s.fr.nsub, s.fr.sbits)
    def quad(self, s, bb, z, R):     # compressed objective (data part) at the current parameters, per frame
        v = s.o.vec(s.c[bb], s.sm[bb]); f = torch.exp(s.lf[bb]).double(); return 0.5*f*f*(v*(v @ R)).sum(1, dtype=torch.float64) - f*(v*z).sum(1, dtype=torch.float64)
    def data_hess(self, s, R, b):    # mean data Hessian in (c, log f) over the frames b (Gauss-Newton)
        o = s.o; c = s.c[b]; f = torch.exp(s.lf[b])[:, None, None]; J_ = torch.cat([o.jac(c, s.sm[b]), o.vec(c, s.sm[b])[:, :, None]], 2)*f; return torch.einsum('nvj,nvk->jk', J_, torch.einsum('vw,nwk->nvk', R, J_)).double()/len(c)
    def fit_seg(self, s, bb, z, R, Hd, lamt, its, mask=None, sdf=0.1, tex=1.0, th=None):
        """joint fit of consecutive frames: bb (nseg, T) frame indices, z (nseg*T, nv).  Prior: wavefront modes are stationary random processes in time, diagonal in the
        DCT basis with variances lamt (T, np) -> smooth evolution is favoured, the frames share information.  One L-BFGS per segment."""
        o = s.o; G_, T = bb.shape; J1 = o.J1; nt = o.nt if o.nev == 'nodal' else 1; fl = bb.reshape(-1); sm = s.sm[fl]; k = torch.arange(T, device=dev, dtype=torch.float64)
        def dct(t): U = torch.cos(math.pi*(t[:, None] + 0.5)*k[None]/T)*math.sqrt(2/T); U[:, 0] *= math.sqrt(0.5); return U.float()
        U = dct(k); dl = torch.as_tensor(o.tn*tex/2 if nt > 1 else np.zeros(1), device=dev); Us = dct((k[:, None] + dl[None]).reshape(-1)) if nt > 1 else U          # (T, T), (T nt, T)
        D = torch.sqrt(torch.cat([lamt, torch.full((T, 1), sdf**2, device=dev)], 1)); I = torch.eye(J1 + 1, device=dev, dtype=torch.float64); Hk = I[None] + D[:, :, None].double()*Hd[None].double()*D[:, None, :].double(); P = chol(torch.linalg.inv(Hk)).float()      # (T, J1+1, J1+1)
        lf0 = s.lf[fl].clone(); mlf = lf0.view(G_, T).mean(1, keepdim=True).expand(-1, T).reshape(-1); st = s.stat[:J1]
        if th is None: c0 = s.c[fl].view(-1, nt, J1); c0 = c0[:, nt//2] if nt % 2 else c0.mean(1); th = torch.einsum('tk,gtj->gkj', U, (c0 - st).view(G_, T, J1))
        xi0 = torch.cat([th, torch.einsum('tk,gt->gk', U, (lf0 - mlf).view(G_, T))[:, :, None]], 2)/D[None]; u0 = torch.linalg.solve_triangular(P[None], xi0[..., None], upper=False)[..., 0].reshape(G_, -1); mk = None if mask is None else mask.reshape(-1).float()
        def pars(xi): a = xi*D[None]; return st + torch.einsum('tk,gkj->gtj', Us, a[:, :, :J1]).reshape(G_*T, nt, J1), mlf + torch.einsum('tk,gk->gt', U, a[:, :, J1]).reshape(-1)
        def fun(u):
            xi = torch.einsum('kij,gkj->gki', P, u.view(G_, T, -1)); c, lf = pars(xi); v, gc, gl = o.fg(c.reshape(G_*T, -1), lf, z, R, sm)
            if mk is not None: v, gc, gl = v*mk, gc*mk[:, None], gl*mk
            gx = torch.cat([torch.einsum('tk,gtj->gkj', Us, gc.view(G_, T*nt, J1)), torch.einsum('tk,gt->gk', U, gl.view(G_, T))[:, :, None]], 2)*D[None] + xi; return v.view(G_, T).sum(1) + 0.5*(xi**2).sum((1, 2), dtype=torch.float64), torch.einsum('kij,gki->gkj', P, gx).reshape(G_, -1)
        u, f = lbfgs(fun, u0, its); xi = torch.einsum('kij,gkj->gki', P, u.view(G_, T, -1)); c, lf = pars(xi); s.c[fl] = c.reshape(G_*T, -1); s.lf[fl] = lf; self.last = f; self.xi = xi; self.th = (xi*D[None])[:, :, :J1]; self.logdet = torch.linalg.slogdet(Hk)[1].sum(); return U
    def fit_prior(self, s, sm, c0, lf0, z, R, mu, iv, P, its, lfm=None, sdf=0.1):
        """independent fits of n rows with a Gaussian prior N(mu, 1/iv) on the wavefront (mu: (n, np), iv: (np,)) and N(lfm, sdf^2) on the log flux; P: inverse-Hessian factor"""
        lfm = lf0 if lfm is None else lfm; u0 = torch.linalg.solve_triangular(P, torch.cat([c0 - mu, (lf0 - lfm)[:, None]], 1).T, upper=False).T; o = s.o
        def fun(u):
            th = u @ P.T; q, l = th[:, :-1], th[:, -1]; v, gc, gl = o.fg(mu + q, lfm + l, z, R, sm); return v + 0.5*((q*q) @ iv + l*l/sdf**2).double(), torch.cat([gc + q*iv, (gl + l/sdf**2)[:, None]], 1) @ P
        u, f = lbfgs(fun, u0, its); th = u @ P.T; return mu + th[:, :-1], lfm + th[:, -1], f
    def cond_P(self, Hd, iv, sdf=0.1): return chol(torch.linalg.inv(Hd.double() + torch.diag(torch.cat([iv.double(), torch.tensor([1/sdf**2], device=dev, dtype=torch.float64)])))).float()
    def track(self, s, seg, z, R, Hd, sd, rho, B=4, K0=16, its0=30, its=12, reverse=False, lfm=None, gen=None):
        """multiple-hypothesis tracking of the wavefront through consecutive frames: every hypothesis is predicted from the previous frame (AR(1), rho per mode),
        refined on the next frame's data, and accumulates its cost.  Returns candidates c (B, G, T, np), log flux, for `viterbi`."""
        o = s.o; G_, T = seg.shape; np_ = o.np_; z_ = z.view(G_, T, -1); sm = s.sm[seg]; lfm = s.lf[seg] if lfm is None else lfm; ts = list(range(T))[::-1] if reverse else list(range(T)); iv0 = 1/sd**2; ivt = 1/(sd**2*(1 - rho**2)); P0, Pt = self.cond_P(Hd, iv0), self.cond_P(Hd, ivt); st = s.stat
        rep = lambda a, k: a[:, None].expand(-1, k, *a.shape[1:]).reshape(G_*k, *a.shape[1:]); t = ts[0]; c0 = st + torch.randn(G_*K0, np_, device=dev, generator=gen)*sd*0.8; c0[:, :2] = st[:2]
        c, lf, f = self.fit_prior(s, rep(sm[:, t], K0), c0, rep(lfm[:, t], K0), rep(z_[:, t], K0), R, st[None].expand(G_*K0, -1), iv0, P0, its0); f = f.view(G_, K0); srt, i = f.sort(1); dup = torch.cat([torch.zeros(G_, 1, dtype=torch.bool, device=dev), (srt[:, 1:] - srt[:, :-1]) < 0.02], 1); i = torch.gather(i, 1, (srt + dup*1e6).argsort(1)[:, :B]); pick = (i + torch.arange(G_, device=dev)[:, None]*K0).reshape(-1)
        c, lf, cost = c[pick], lf[pick], f.view(-1)[pick]; C_ = torch.empty(B, G_, T, np_, device=dev); L_ = torch.empty(B, G_, T, device=dev); C_[:, :, t] = c.view(G_, B, -1).permute(1, 0, 2); L_[:, :, t] = lf.view(G_, B).T
        for t in ts[1:]:
            mu = st + (c - st)*rho; c, lf, f = self.fit_prior(s, rep(sm[:, t], B), mu, rep(lfm[:, t], B), rep(z_[:, t], B), R, mu, ivt, Pt, its); cost = cost + f; C_[:, :, t] = c.view(G_, B, -1).permute(1, 0, 2); L_[:, :, t] = lf.view(G_, B).T
        return C_, L_, cost.view(G_, B)
    def viterbi(self, s, seg, z, R, C_, L_, sd, rho, even, signs=True):
        """best path through the candidates C_ (K, G, T, np) (optionally with the even modes' sign flipped) under data + AR(1) prior; -> c (G T, np), lf"""
        o = s.o; K, G_, T, np_ = C_.shape; fl = seg.reshape(-1); sm = s.sm[fl]; st = s.stat; ff = []
        for k in range(K): v = o.vec(C_[k].reshape(-1, np_), sm); f = torch.exp(L_[k].reshape(-1)).double(); ff.append((0.5*f*f*(v*(v @ R)).sum(1, dtype=torch.float64) - f*(v*z).sum(1, dtype=torch.float64)).view(G_, T))
        ff = torch.stack(ff, 2); ff = (ff - ff.min(2, keepdim=True).values).float(); D_ = (C_ - st).permute(1, 2, 0, 3)                       # (G, T, K, np)
        if signs: D_ = torch.cat([D_, torch.where(even, -C_, C_).permute(1, 2, 0, 3) - st], 2); ff = ff.repeat(1, 1, 2)
        q = 1/(1 - rho[2:]**2); w = torch.sqrt(q)/sd[2:]; A_ = D_[..., 2:]*w; Ar = D_[..., 2:]*w*rho[2:]; cost = ff[:, 0] + 0.5*((D_[:, 0, :, 2:]/sd[2:])**2).sum(2); bk = []
        for t in range(1, T): m, i = (cost[:, None] + 0.5*torch.cdist(A_[:, t], Ar[:, t - 1])**2).min(2); bk.append(i); cost = m + ff[:, t]
        j = cost.argmin(1); out = [j]
        for t in range(T - 2, -1, -1): j = torch.gather(bk[t], 1, j[:, None])[:, 0]; out.append(j)
        pk = torch.stack(out[::-1], 1); kk = pk % K; gi = torch.arange(G_, device=dev)[:, None]; ti = torch.arange(T, device=dev)[None]; c = C_[kk, gi, ti]; c = torch.where(even & (pk >= K)[..., None], -c, c); return c.reshape(-1, np_), L_[kk, gi, ti].reshape(-1)
    def eliminated(self, A, B, eps=0.02):   # data misfit after the best object has been put in (up to a constant): -1/2 sum |A|^2/B in units of the noise
        w = torch.full((self.g.qc,), 2.0, device=dev, dtype=torch.float64); w[0] = 1; m = self.g.kr < 0.18; return -0.5*((A.abs()**2/(B + eps*B.max()))*w*m).sum((-1, -2))/(4*self.g.Hf*self.g.Wf*self.sig2)
    def init_turb(self, s, T, dt, tau=25.0, sd=None):
        """temporal prior of one capture: variances lamt (T, np) of the DCT coefficients of every mode (start: exponential correlation, time constant tau in ms)"""
        sd = self.sd if sd is None else sd; k = torch.arange(T, device=dev, dtype=torch.float64); U = torch.cos(math.pi*(k[:, None] + 0.5)*k[None]/T)*math.sqrt(2/T); U[:, 0] *= math.sqrt(0.5); K_ = torch.exp(-(k[:, None] - k[None]).abs()*dt/tau); s.T, s.dt, s.U = T, dt, U
        s.lamt = (torch.diagonal(U.T @ K_ @ U)[:, None]*sd[None].double()**2).float(); s.lamt[:, :2] = sd[:2]**2; self.upd_rho(s)
    def upd_rho(self, s):            # marginal sd and lag-1 correlation of every mode implied by lamt
        if hasattr(s.gp, 'sg'): s.lamt[:, :2] = TILT2*(s.o.band[0]/535)**2
        U, l = s.U, s.lamt.double(); K0_ = torch.einsum('tk,kj,tk->j', U, l, U)/s.T; K1 = torch.einsum('tk,kj,tk->j', U[1:], l, U[:-1])/max(s.T - 1, 1); s.sdm = K0_.sqrt().float(); s.rho = (K1/K0_).clamp(0.0, 0.98).float(); s.rho[:2] = 0
    def learn_motion(self, s, fr, npr=50.0):   # statistics of the motion within the exposure from the drawn values: median and spread of the vibration, error of the predicted line.  What the
        if s.L0 is None or s.vib is None or getattr(s, 'known', False): return      # fast capture (perhaps of another target, in another wind) said at the start counts like npr frames
        if not hasattr(s, 'mot0'): s.mot0 = (s.vib[0].clone(), s.vib[1].clone(), s.Lsd.clone())
        n = len(fr); y = torch.log(s.L[fr, 2:]); m0, s0, l0 = s.mot0; m = (n*y.mean(0) + npr*m0)/(n + npr); v = (((y - m)**2).sum(0) + npr*(s0**2 + (m0 - m)**2))/(n + npr); e = (((s.L[fr, :2] - s.L0[fr])**2).sum(0) + npr*l0**2)/(n + npr); s.vib = (m, v.sqrt().clamp(0.2, 2.0)); s.Lsd = e.sqrt()
    def learn_turb(self, s, m2, npr=20.0):  # empirical Bayes: mean square + posterior variance of the DCT coefficients, pooled over the modes of one radial order, weak prior from the current values
        for n in range(2, max(self.ord) + 1):
            js = [j for j, o_ in enumerate(self.ord) if o_ == n]
            if not js: continue
            rel = s.o.rel[js].double(); v0 = (m2[:, js]/rel).mean(1); v = torch.exp(torch.nn.functional.avg_pool1d(torch.nn.functional.pad(torch.log(v0)[None, None], (1, 1), mode='replicate'), 3, 1)[0, 0]); v[0] = v0[0]; v[1:] *= v0[1:].sum()/v[1:].sum()
            if getattr(s, 'sd0', None) is not None:       # start value (frame-to-frame fluctuations), known to about +-25 %: decides only where the frames hardly do
                a = float((s.sd0[js].double()**2/rel).mean()); m = float(v.mean())/a; N = 0.5*s.n*len(js); x = math.log(m)
                for _ in range(20): e_ = N*m*math.exp(-x); x -= (e_ - N - x/0.25)/(-e_ - 1/0.25)
                v = v*(math.exp(x)/m)
            s.lamt[:, js] = (v[:, None]*rel).float()
        s.lamt[:, :2] = TILT2*(s.o.band[0]/535)**2 if hasattr(s.gp, 'sg') else 1e-4; self.upd_rho(s)          # tilts: 10 nm = 0.4 px; image motion belongs to the warp field
    @property
    def ord(self): return [noll_nm(j)[0] for j in range(2, self.S[0].o.J + 1)]
    @memory.again
    def round_seg(self, x, segs, search=0, its=30, gsb=64, wits=1, accum=True, learn=True, B=4, K0=16, gen=None, probe=None, stats=True):
        """one round with temporally coupled wavefronts.  segs: per session (G, T) frame indices (consecutive frames per row).  search: 0 warm start only, 1 forward tracking,
        2 forward + backward tracking (global search).  Returns the statistics (A, B) of the object step at the updated parameters."""
        g = self.g; Atot = Btot = 0; self.nll = self.prior = self.logd = 0.0; nfr = 0
        if probe is not None: self.pA = torch.zeros(len(probe), 2, g.Hh, g.qc, dtype=torch.complex128, device=dev); self.pB = torch.zeros(len(probe), 2, g.Hh, g.qc, dtype=torch.float64, device=dev)
        even = torch.tensor([o_ % 2 == 0 for o_ in self.ord], device=dev)
        for ks, (s, segall) in enumerate(zip(self.S, segs)):
            if len(segall) == 0: continue
            xs = self.to_session(x, ks); t0 = time.time(); fr_ = segall.reshape(-1); sub = fr_[torch.linspace(0, len(fr_) - 1, min(96, len(fr_))).long().to(dev)]; Xq, R, Hd = self.keep(s, xs, sub); t0 = self.tick('R+hess', t0); T = s.T; J1 = s.o.J1
            A = torch.zeros(g.Hh, g.qc, dtype=torch.complex128, device=dev); B_ = torch.zeros(g.Hh, g.qc, dtype=torch.float64, device=dev); m2 = 0; ns = 0
            gs = memory.fit(gsb)
            for a in range(0, len(segall), gs):
                report.progress(a, len(segall), s.tag)
                seg = segall[a:a + gs]; fl = seg.reshape(-1); eb = self.lot(); z = torch.cat([self.estep(s, Xq, fl[j:j + eb], wits)[1] for j in range(0, len(fl), eb)]); t0 = self.tick('E-step', t0)
                if search:
                    C_, L_ = [s.c[fl].view(1, len(seg), T, -1)], [s.lf[fl].view(1, len(seg), T)]
                    for rev in ((False, True) if search > 1 else (False,)): c_, l_, _ = self.track(s, seg, z, R, Hd, s.sdm, s.rho, B=B, K0=K0, reverse=rev, gen=gen); C_.append(c_); L_.append(l_)
                    t0 = self.tick('track', t0); ct = s.c[fl][:, :2].clone(); s.c[fl], s.lf[fl] = self.viterbi(s, seg, z, R, torch.cat(C_), torch.cat(L_), s.sdm, s.rho, even); t0 = self.tick('viterbi', t0)
                self.fit_seg(s, seg, z, R, Hd, s.lamt, its); self.prior += float(0.5*(self.xi**2).sum(dtype=torch.float64)); self.logd += float(0.5*self.logdet)*len(seg); D2 = torch.cat([s.lamt, torch.full((T, 1), 0.01, device=dev)], 1).double()
                Hk = torch.eye(J1 + 1, device=dev, dtype=torch.float64)[None] + D2.sqrt()[:, :, None]*Hd[None]*D2.sqrt()[:, None, :]; pv = torch.diagonal(torch.linalg.inv(Hk), dim1=1, dim2=2)*D2; m2 = m2 + (self.th.double()**2).sum(0) + len(seg)*pv[:, :J1]; ns += len(seg); t0 = self.tick('fit', t0)
            if s.gp is not None: self.centre([(s, fr_)])
            elif s.d.shape[1] > 1: s.d[fr_] -= s.d[fr_].mean(0, keepdim=True)
            nl0 = self.nll; mv = Xq.dim() == 3; A, B_ = self.empty(Xq)
            bl = self.lot()
            for j in range(0, len(fr_) if stats else 0, bl):          # statistics of the object step at the updated parameters
                b = fr_[j:j + bl]; Y, _, q = self.estep(s, Xq, b, 0); self.nll += float(q.sum())
                if accum: H = self.model_H(s, b)*s.tr; self.put(s, b, A, B_, torch.conj(H)*Y, H.real**2 + H.imag**2)
                if probe is not None:           # statistics with all wavefronts displaced by +-h along shared directions (for the Newton step of the static aberration)
                    for ip, dv in enumerate(probe):
                        for sg in (0, 1): H = self.model_H(s, b, s.c[b] + (dv if sg == 0 else -dv))*s.tr; self.pA[ip, sg] += s.w*(torch.conj(H)*Y).sum(0)*4; self.pB[ip, sg] += s.w*(H.real**2 + H.imag**2).sum(0)
            nfr += len(fr_); s.nl_ = (self.nll - nl0)/len(fr_); t0 = self.tick('stats', t0)
            if learn: self.learn_turb(s, m2/ns)
            if s.gp is not None: self.prior += float(0.5*(s.a[fr_]**2).sum(dtype=torch.float64)); self.logd += float(s.wld[fr_].sum(dtype=torch.float64))
            elif s.d.shape[1] > 1: self.prior += float(0.5*(s.d[fr_]**2).sum(dtype=torch.float64))/s.wsd**2
            if mv: s.ABs = (A, B_); A, B_ = self.move.gather(self.to_session(x, ks), A, B_, s.slots) if accum and stats else (A.sum(0), B_.sum(0))
            Ar, Br = self.to_ref(g.fromq(A), g.fromq(B_), ks); Atot = Atot + s.w*Ar; Btot = Btot + s.w*Br
        self.nll /= max(nfr, 1); self.prior /= max(nfr, 1); self.logd /= max(nfr, 1); return Atot, Btot
    # ---- posterior rounds: stochastic EM.  Instead of one best wavefront per frame (whose object is biased: soft), every round draws the wavefronts, fluxes and warps
    #      from their joint probability given the frames (Hamiltonian Monte Carlo on the compressed data), and the object step uses these draws.  The fixed point
    #      maximises the likelihood of the object with all per-frame unknowns averaged out, which has no such bias.
    def hmc(self, s, bb, z, R, Hd, lamt, nprop=2, L=6, eps=0.3, sdf=0.1, gen=None, more=()):
        """HMC update of the wavefronts, log fluxes and motion smears of consecutive frames bb (G, T), one chain per segment.  Returns the acceptance rate"""
        o = s.o; G_, T = bb.shape; J1 = o.J1; fl = bb.reshape(-1); sm = s.sm[fl]; U = s.U.float(); mot = s.L0 is not None; vib = mot and s.vib is not None; nx = 4 if vib else 2; D = torch.sqrt(torch.cat([lamt, torch.full((T, 1), sdf**2, device=dev)], 1)); st = s.stat[:J1] if getattr(s, 'mu', None) is None else s.stat[:J1] + s.mu[fl]          # mu: expected wavefront of every frame (known from a larger window around this one)
        Hk = torch.eye(J1 + 1, device=dev, dtype=torch.float64)[None] + D[:, :, None].double()*Hd[None].double()*D[:, None, :].double(); P = chol(torch.linalg.inv(Hk)).float()
        q0 = torch.cat([s.c[fl] - st, (s.lf[fl] - s.lfm)[:, None]], 1).view(G_, T, -1); u = torch.linalg.solve_triangular(P[None], (torch.einsum('tk,gtj->gkj', U, q0)/D[None])[..., None], upper=False)[..., 0]
        if mot: L0 = s.L0[fl]; y = (s.L[fl, :2] - L0)/s.Lsd; y = torch.cat([y, (torch.log(s.L[fl, 2:]) - s.vib[0])/s.vib[1]], 1) if vib else y; u = torch.cat([u, y.view(G_, T, nx)], 2)
        def mo(u): y = u[:, :, J1 + 1:].reshape(-1, nx); M = L0 + y[:, :2]*s.Lsd; return torch.cat([M, torch.exp((s.vib[0] + y[:, 2:]*s.vib[1]).clamp(max=6.0))], 1) if vib else M
        def pars(u): xi = torch.einsum('kij,gkj->gki', P, u[:, :, :J1 + 1]); a = torch.einsum('tk,gkj->gtj', U, xi*D[None]).reshape(G_*T, -1); return xi, st + a[:, :J1], s.lfm + a[:, J1]
        def fun(u):
            xi, c, lf = pars(u)
            if mot:
                M = mo(u); v, gc, gl, gL = o.fgL(c, lf, M, z, R)
                for o_, z_, R_ in more: q_ = o_.fgL(c, lf, M, z_, R_); v, gc, gl, gL = v + q_[0], gc + q_[1], gl + q_[2], gL + q_[3]
                gL = torch.cat([gL[:, :2]*s.Lsd, gL[:, 2:]*M[:, 2:]*s.vib[1]], 1) if vib else gL*s.Lsd
            else:
                v, gc, gl = o.fg(c, lf, z, R, sm)
                for o_, z_, R_ in more: q_ = o_.fg(c, lf, z_, R_, o_.smear(s.L[fl])); v, gc, gl = v + q_[0], gc + q_[1], gl + q_[2]
            gx = torch.einsum('tk,gtj->gkj', U, torch.cat([gc, gl[:, None]], 1).view(G_, T, -1))*D[None] + xi; E = v.view(G_, T).sum(1) + 0.5*(xi**2).sum((1, 2), dtype=torch.float64); gu = torch.einsum('kij,gki->gkj', P, gx)
            if mot: y = u[:, :, J1 + 1:]; E = E + 0.5*(y**2).sum((1, 2), dtype=torch.float64); gu = torch.cat([gu, gL.view(G_, T, nx) + y], 2)
            return E, gu
        E, g = fun(u); acc = 0
        for _ in range(nprop):
            e = eps*(0.8 + 0.4*torch.rand(G_, 1, 1, device=dev, generator=gen)); p = torch.randn(u.shape, device=dev, generator=gen); K0_ = 0.5*(p**2).sum((1, 2), dtype=torch.float64); un, gn = u, g
            for _l in range(L): p = p - 0.5*e*gn; un = un + e*p; En, gn = fun(un); p = p - 0.5*e*gn
            dH = En - E + 0.5*(p**2).sum((1, 2), dtype=torch.float64) - K0_; ok = torch.log(torch.rand(G_, device=dev, dtype=torch.float64, generator=gen)) < -torch.nan_to_num(dH, nan=1e9); acc += float(ok.float().mean()); w = ok[:, None, None]; u = torch.where(w, un, u); g = torch.where(w, gn, g); E = torch.where(ok, En, E)
        xi, c, lf = pars(u); self.craw = c.clone(); s.c[fl] = c; s.lf[fl] = lf; self.th = (xi*D[None])[:, :, :J1]; self.last = E
        if mot: s.L[fl] = mo(u)
        if hasattr(s.gp, 'sg'): s.a[fl, 0] += c[:, 1]*o.tiltpx/s.gp.sg; s.a[fl, 1] += c[:, 0]*o.tiltpx/s.gp.sg; s.c[fl, :2] = 0      # Z2 -> x, Z3 -> y
        return acc/max(nprop, 1)
    @memory.again
    def round_post(self, x, segs, nprop=2, L=6, gsb=64, gen=None, learn=True, warps=True, accum=True, lwarp=True, ex=None, stats=True, wits=1, beta=1.0, acc=None):
        """one stochastic EM round (E-step: draws of wavefront, flux, warp).  Returns the statistics (A, B) of the object step.  acc: exchange.Exchange, collects what it needs to know.
        beta < 1: annealing of new frames, the likelihood is let in gradually so that they find the right mode"""
        g = self.g; Atot = Btot = 0; self.nll = self.prior = 0.0; nfr = 0; self.acc = {}; done = []
        if acc is not None: acc.new = [0.0, 0.0]          # (also after a repetition, memory.again)
        for ks, (s, segall) in enumerate(zip(self.S, segs)):
            xs = self.to_session(x, ks); t0 = time.time(); fr_ = segall.reshape(-1); sub = fr_[torch.linspace(0, len(fr_) - 1, min(96, len(fr_))).long().to(dev)]; Xq, R, Hd = self.keep(s, xs, sub); t0 = self.tick('R+hess', t0); s.eps = getattr(s, "eps", 0.3); s.lfm = getattr(s, 'lfm', float(s.lf[fr_].mean()))
            A = torch.zeros(g.Hh, g.qc, dtype=torch.complex128, device=dev); B_ = torch.zeros(g.Hh, g.qc, dtype=torch.float64, device=dev); m2 = 0; ns = 0; ac = 0; nl1 = 0.0
            gs = memory.fit(gsb)
            for a in range(0, len(segall), gs):
                report.progress(a, len(segall), s.tag)
                seg = segall[a:a + gs]; fl = seg.reshape(-1); eb = self.lot(); _, z, q = zip(*[(None, *self.estep(s, Xq, fl[j:j + eb], wits if warps else 0, gen=gen if warps else None)[1:]) for j in range(0, len(fl), eb)]); z = torch.cat(z); nl1 += float(torch.cat(q).sum()); more = [(q.o, beta*torch.cat([self.estep(q, q.keptc[3], fl[j:j + eb], 0)[1] for j in range(0, len(fl), eb)]), beta*q.keptc[4]) for q in s.cols if q.fit]; t0 = self.tick('E-step', t0)
                q = self.hmc(s, seg, z if beta == 1.0 else beta*z, R if beta == 1.0 else beta*R, beta*Hd, s.lamt, nprop, L, s.eps, gen=gen, more=more); ac += q*len(seg); m2 = m2 + (self.th.double()**2).sum(0); ns += len(seg); self.prior += float(0.5*(self.th.double()**2/s.lamt.double()).sum()); t0 = self.tick('sample', t0)
            ac /= ns; self.acc[s.tag] = ac; s.eps = float(np.clip(s.eps*math.exp(0.7*(ac - 0.7)), 0.02, 0.8))
            if learn: self.learn_turb(s, m2/ns); self.learn_motion(s, fr_)
            if s.gp is not None: self.prior += float(0.5*(s.a[fr_]**2/s.av).sum(dtype=torch.float64))
            am = s.a[fr_].mean(0); s.aq = [float(((q**2)/s.av)[..., 2:].mean()) for q in (s.a[fr_] - am, am)] if s.gp is not None else None
            if s.gp is not None and warps and lwarp and hasattr(s.gp, 'strength'):
                b = fr_[torch.linspace(0, len(fr_) - 1, min(256, len(fr_))).long().to(dev)]; Hn = []; q_ = []
                lt = self.lot(128)
                for j in range(0, len(b), lt): bb = b[j:j + lt]; Hn.append(warp2(torch.fft.irfft2(g.fromq(4*self.at(s, Xq, bb)*self.model_H(s, bb)*g.dap2), s=(g.Hf, g.Wf)), s.field(s.a[bb], bb), s.fr.D[bb], s.isd, g, s.fr.nsub, s.fr.sbits, s.det, adj=False)[0])
                s.av = s.av if getattr(s, 'holdl', False) else s.gp.strength(torch.cat(Hn)*s.sure, s.a[b], am, s.av, start=getattr(s, 'r0l', None), nf=s.n)
            elif s.gp is not None and warps and lwarp: s.av = s.gp.learn(s.a[fr_] - am, s.av)          # EM step of the warp statistics; the mean field belongs to the geometry of the object (nothing in the data tells the two apart)
            if acc is not None: acc.information(s, segall, R, s.lamt); t0 = self.tick('information', t0)
            done.append((s, fr_, Xq, R)); s.nl1 = nl1/len(fr_)
        if acc is not None: acc.ready()
        if warps and accum: self.centre([q[:2] for q in done])
        for ks, (s, fr_, Xq, R) in enumerate(done):
            t0 = time.time(); mv = Xq.dim() == 3; A, B_ = self.empty(Xq); nl0 = self.nll
            s.ABc = [(torch.zeros_like(A), torch.zeros_like(B_)) for _ in s.cols]
            bl = self.lot()
            for j in range(0, len(fr_) if accum or stats else 0, bl):
                b = fr_[j:j + bl]; Y, zz, q = self.estep(s, Xq, b, 0); self.nll += float(q.sum()); self.colstats(s, b, s.ABc) if accum and s.cols else None
                if accum: H = self.model_H(s, b)*s.tr; self.put(s, b, A, B_, torch.conj(H)*Y, H.real**2 + H.imag**2)
                if ex is not None: [ex.add(s, b[i:i + 64], zz[i:i + 64], R) for i in range(0, len(b), 64)]
            nfr += len(fr_); s.nl_ = (self.nll - nl0)/len(fr_); t0 = self.tick('stats', t0)
            if warps and accum: self.nll += (s.nl1 - s.nl_)*len(fr_); s.nl_ = s.nl1          # misfit before the mean field was taken out: the one to compare with other models
            if ex is not None: ex.finish(s, s.lamt); t0 = self.tick('exchange', t0)
            if mv: s.ABs = (A, B_); A, B_ = self.move.gather(self.to_session(x, ks), A, B_, s.slots) if accum else (A.sum(0), B_.sum(0))
            s.AB = (A, B_); Ar, Br = self.to_ref(g.fromq(A), g.fromq(B_), ks); s.ABr = (s.w*Ar, s.w*Br); Atot = Atot + s.w*Ar; Btot = Btot + s.w*Br
        self.nll /= max(nfr, 1); self.prior /= max(nfr, 1); return Atot, Btot
    def mean_H(self, s, b):
        """transfer of every frame averaged over several independent draws of its wavefront (s.draws: list of dict c, lf, a, L), and the mean product of two different draws.
        A draw is as far from the truth as from another draw: sum conj(H) Y / sum |H|^2 with single draws would lose contrast, with this pair of numbers it does not.  The common image shift
        of a draw belongs together with its wavefront (coma moves the image) and is applied here; s.a is the mean displacement field"""
        g, o = self.g, s.o; Hs = 0; P2 = 0; n = len(s.draws); sg = s.gp.sg/o.tiltpx
        for d in s.draws:
            c = d['c'][b].clone(); t = (d['a'][b, :2] - s.a[b, :2])*sg; c[:, 0] += t[:, 1]; c[:, 1] += t[:, 0]; H = g.otf(o.psf(c))*motion_tr(g.ky[None], g.kx[None], d['L'][b])*torch.exp(d['lf'][b] + s.dlf)[:, None, None]; Hs = Hs + H; P2 = P2 + (H.real**2 + H.imag**2)
        return Hs/n, ((Hs.real**2 + Hs.imag**2) - P2)/(n*(n - 1))
    FIELDS = 14                      # single-precision pictures of the working grid that a frame needs while its statistics are made: a first, careful guess; stats_only measures it
    def lot(self, most=256): return memory.portion(most, 4*self.FIELDS*self.g.Hf*self.g.Wf, .55, 2)          # frames at once: what fits into the memory that is left (256 of a large planet did not fit any more; the result does not depend on it)
    @memory.again
    def stats_only(self, s, x, first=False, shift=True, bs=None, idx=None):
        """statistics of the object step with everything per frame given (another colour of the same exposures).  shift: register the whole capture to the object (one shift);
        first: also its mean flux; idx: only these frames.  Returns A, B, nll per frame, the applied shift (y, x) and log-flux change"""
        many = len(getattr(s, 'draws', None) or []) > 1
        g = self.g; fr = s.fr; Xq = self.planes(s, x); mv = Xq.dim() == 3; NS = torch.zeros(len(s.slots), 6, dtype=torch.float64, device=dev) if mv else None; A, B = self.empty(Xq); N = 0; nl = 0; fr_ = torch.arange(s.n, device=dev) if idx is None else idx; j = 0; test = bs is None and not getattr(self, 'known', 0); bs = bs or (min(self.lot(), 16) if test else self.lot())
        while j < len(fr_):
            if test: memory.peak(); torch.cuda.reset_peak_memory_stats(); a_ = torch.cuda.memory_allocated()
            b = fr_[j:j + bs]; H = P = M = m = S_ = e = Y = None          # nothing of the last batch stays while the next one is made
            try:
                H, P = self.mean_H(s, b) if many else (self.model_H(s, b), None); M = self.at(s, Xq, b)*H; m = torch.fft.irfft2(g.fromq(4*M*g.dap2), s=(g.Hf, g.Wf)); S_, e = warp2(m, s.field(s.a[b], b), fr.D[b], s.isd, g, fr.nsub, fr.sbits, s.det)
                m = None; Y = (M + g.toq(torch.fft.rfft2(e))*g.dap2/fr.dens)*g.band; M = e = None
            except torch.OutOfMemoryError:          # another program took some of the card, or it is in pieces: half as many frames
                if len(b) <= 8: raise
                bs = len(b)//2; H = P = M = m = S_ = e = Y = None; torch.cuda.empty_cache(); continue
            j += len(b); self.put(s, b, A, B, torch.conj(H*s.tr)*Y, P*(s.tr.real**2 + s.tr.imag**2) if many and s.tr.is_complex() else P*s.tr**2 if many else (H*s.tr).abs()**2); Nf = S_.double().sum((1, 2)); N = N + Nf.sum(0); NS.index_add_(0, s.slot[b], Nf) if mv else None; nl += float(S_[..., 5].double().sum())
            if test: self.FIELDS = self.known = max(1.15*(torch.cuda.max_memory_allocated() - a_)/(4*g.Hf*g.Wf*len(b)), 1.); test = False; H = P = S_ = Y = None; bs = self.lot()          # the first, small batch tells what a frame needs
        B = B*s.bq if many and getattr(s, 'bq', None) is not None else B; d = torch.zeros(2, dtype=torch.float64, device=dev); df = 0.0          # bq: the draws are not quite independent (solve.memory)
        if mv: s.ABs = (A, B); A, B = self.move.gather(x, A, B, s.slots)
        if shift: d = -torch.linalg.solve(torch.stack([torch.stack([N[0], N[1]]), torch.stack([N[1], N[2]])]), N[3:5]).clamp(-2, 2); s.U0 = s.U0 + d.float(); self.follow(s, NS, d) if mv else None
        if first: w = torch.full((g.qc,), 2.0, device=dev, dtype=torch.float64); w[0] = 1; Xo = g.toq(torch.fft.rfft2(x)); f = float((torch.conj(Xo)*A*w).sum().real/((Xo.abs()**2)*B*w).sum()); df = math.log(f); s.lf += df; s.dlf = getattr(s, 'dlf', 0.0) + df
        return A, B, nl/len(fr_), d.tolist(), df
    def follow(self, s, NS, d):
        """red and blue do not only lie beside green (refraction), they wander against it: .04-.07 px rms within minutes, along the refraction, the same in both halves of the frames (Saturn, 2026-11-21), while green stays put.
        Too little to blur, but far more than the rotation of a planet needs to be mistaken: one offset per slot of time.  NS: the slots' normal equations at the present place, d: the step that the whole capture has just made.
        How far a slot is believed follows from the scatter of the slots beyond their errors (no number chosen)"""
        J = torch.stack([torch.stack([NS[:, 0], NS[:, 1]], -1), torch.stack([NS[:, 1], NS[:, 2]], -1)], -2); ok = (NS[:, 0] > 1e-3*NS[:, 0].max()) & (NS[:, 2] > 1e-3*NS[:, 2].max())
        if int(ok.sum()) < 4: return
        C = torch.zeros_like(J); C[ok] = torch.linalg.inv(J[ok]); v = C.diagonal(dim1=1, dim2=2); w = (s.wander.double() if s.wander is not None else 0) - d - (C @ NS[:, 3:5, None])[..., 0].clamp(-2, 2); W = torch.where(ok[:, None], 1/v.clamp(min=1e-12), 0*v); m = (W*w).sum(0)/W.sum(0); w = torch.where(ok[:, None], w - m, 0*w)
        t = ((w**2 - v)[ok].mean(0)*len(w)/max(len(w) - 1, 1)).clamp(min=0); s.wander = (w*t/(t + v).clamp(min=1e-30)).float(); s.U0 = s.U0 + m.float(); s.wandered = (t.sqrt().tolist(), v[ok].mean(0).sqrt().tolist())
    def round(self, x, frames, bs=256, fit_its=25, wits=1, fit=True, bsf=1024, accum=True):
        """one EM round over frames = [index tensor per session]; x: object (full grid).  Returns statistics (A, B) in mfbd.py's normalisation and the objective"""
        g = self.g; Atot = 0; Btot = 0; self.nll = 0.0; self.prior = 0.0; nfr = 0
        for k, (s, ix) in enumerate(zip(self.S, frames)):
            if len(ix) == 0: continue
            xs = self.to_session(x, k); t = time.time(); Xq, R = self.prepare(s, xs); t = self.tick('R', t); P = self.precond(s, R, ix[torch.linspace(0, len(ix) - 1, min(96, len(ix))).long().to(ix.device)]) if fit else None; t = self.tick('precond', t)
            A = torch.zeros(g.Hh, g.qc, dtype=torch.complex128, device=dev); B = torch.zeros(g.Hh, g.qc, dtype=torch.float64, device=dev); fr = s.fr; N = s.o.N
            for kb_ in range(0, len(ix), bsf):
                bb = ix[kb_:kb_ + bsf]; Ys = []; zs = []
                for j in range(0, len(bb), bs):          # E-step + compression
                    b = bb[j:j + bs]; M = Xq*self.model_H(s, b); m = torch.fft.irfft2(g.fromq(4*M*g.dap), s=(g.Hf, g.Wf))
                    if wits: s.d[b] = self.shifts(s, b, m, wits)
                    Sn, e = warp(m, s.disp(b), fr.D[b], s.isd, g, fr.nsub, fr.sbits, s.det); self.nll += float(Sn[..., 5].double().sum()); Y = (M + g.toq(torch.fft.rfft2(e))*g.dap/fr.dens)*g.band
                    Ys.append(Y); C = torch.fft.irfft2(torch.conj(Xq)*torch.fft.rfft2(torch.fft.irfft2(Y, s=(g.Hh, g.Wh))*s.W), s=(g.Hh, g.Wh)); zs.append(s.o.tovec(torch.fft.rfft2(g.crop(C, N))))
                t = self.tick('E-step', t); z = torch.cat(zs)
                self.prior += float((0.5*((s.c[bb] - s.stat)/self.sd)**2).sum() + 0.5*(s.d[bb]**2).sum()/s.wsd**2); nfr += len(bb)
                if fit: self.fit(s, bb, z, R, P, fit_its); t = self.tick('fit', t)
                if accum:
                    for j, Y in zip(range(0, len(bb), bs), Ys): H = self.model_H(s, bb[j:j + bs])*s.tr; A += (torch.conj(H)*Y).sum(0)*4; B += (H.real**2 + H.imag**2).sum(0)
                t = self.tick('stats', t)
            if s.d.shape[1] > 1: s.d[ix] -= s.d[ix].mean(0, keepdim=True)            # static distortion belongs to the object
            Ar, Br = self.to_ref(g.fromq(A), g.fromq(B), k); Atot = Atot + s.w*Ar; Btot = Btot + s.w*Br
        self.nll /= max(nfr, 1); self.prior /= max(nfr, 1); return Atot, Btot
    def fit(self, s, bb, z, R, P, its):
        c0 = s.c[bb]; lf0 = s.lf[bb]; o = s.o; sm = s.sm[bb]; th0 = torch.cat([c0 - s.stat, torch.zeros_like(lf0)[:, None]], 1); u0 = torch.linalg.solve_triangular(P, th0.T, upper=False).T
        def fun(u):
            th = u @ P.T; q = th[:, :-1]; v, gc, gl = o.fg(s.stat + q, lf0 + th[:, -1], z, R, sm); return v + (0.5*(q/self.sd)**2).sum(1).double(), torch.cat([gc + q/self.sd**2, gl[:, None]], 1) @ P
        u, f = lbfgs(fun, u0, its); th = u @ P.T; s.c[bb] = s.stat + th[:, :-1]; s.lf[bb] = lf0 + th[:, -1]; self.last = f
    def to_session(self, x, k): return x if self.scales[k] == 1.0 else self.geo.to_session(x, k)
    def to_ref(self, A, B, k): return (A, B) if self.scales[k] == 1.0 else self.geo.stats_to_ref(A, B, k)
