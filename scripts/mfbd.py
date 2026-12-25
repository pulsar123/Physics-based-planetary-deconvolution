"""mfbd: multi-frame (blind) deconvolution of the raw Bayer frames, G channel, on the GPU.
Every frame keeps its own PSF; nothing is averaged before the fit.
Model, frame i, window = the stack crop (raw G sites only, no demosaicing, no resampling of the data):
   mu_i(w) = f_i * [ x (*) h_i (*) pixel box ](w + r_i)          latent signal in DN (r_i: residual sub-pixel offset of the frame)
   raw_i   = clip(floor(g Poisson(mu/g) + N(0, read^2) - b), 0, 255)    -> censored Gaussian likelihood
             (raw >= 1: weighted LSQ about raw + 0.5 with var = g mu + read^2 + 1/12;  raw = 0: -log Phi((1 - mu + b)/sd))
   h_i     = sum_l a_l |FFT[ A(u) exp(2 pi i W_i(u)/lambda_l) ]|^2 ,  W_i = sum_j c_ij Z_j (Zernike, OPD in um), lambdas over the band
           (pupil-phase PSF: diffraction, polychromatic, never narrower than the telescope allows)
   x = softplus(z) >= 0 on a padded grid; prior lam * Charbonnier(grad x); Kolmogorov Gaussian prior on c_ij.
Modes:  blind  - c_ij fitted (alternating with x)
        oracle - true per-frame PSFs from a synphys burst (ceiling of the method)
        stack  - ONE PSF for every frame (the true mean PSF of the registered burst for synphys): equivalent to MAP on the stack
API used by mfbd_run.py."""
import os, math, time, numpy as np, torch
import psfmodel as pm
dev = 'cuda'; f32 = torch.float32
try:                     # the fused kernels (torch.compile) are specialised per batch shape: allow many shapes before falling back to eager
    import torch._dynamo; torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
except Exception: pass
sp = torch.nn.functional.softplus
PRAD = math.radians(pm.PIX/3600)

def noll_nm(j):
    """Noll index -> (n, m); m > 0: cos(m th), m < 0: sin(|m| th)"""
    n = 0
    while (n + 1)*(n + 2)//2 < j: n += 1
    k = j - n*(n + 1)//2 - 1
    am = 2*((k + 1)//2) if n % 2 == 0 else 2*(k//2) + 1
    return n, (0 if am == 0 else (am if j % 2 == 0 else -am))

def zernike(j, rho, th):
    n, m = noll_nm(j); a = abs(m); R = torch.zeros_like(rho)
    for s in range((n - a)//2 + 1):
        R = R + (-1)**s*math.factorial(n - s)/(math.factorial(s)*math.factorial((n + a)//2 - s)*math.factorial((n - a)//2 - s))*rho**(n - 2*s)
    if m == 0: return math.sqrt(n + 1)*R
    return math.sqrt(2*(n + 1))*R*(torch.cos(a*th) if m > 0 else torch.sin(a*th))

class Pupil:
    """per-wavelength pupil grids for an M x M PSF at the sensor scale; Zernike basis j = 2..J (OPD in um, unit rms on the disk)"""
    def __init__(self, ch=1, M=128, J=36, lams=None, eps=None):
        eps = float(os.environ.get('EPS', pm.EPS)) if eps is None else eps
        self.M, self.J = M, J
        lam = np.linspace(400, 690, 30); c0, s0 = pm.BANDS[ch]; wl = np.exp(-0.5*((lam - c0)/s0)**2); wl /= wl.sum()
        LS = np.array(lams if lams is not None else [c0 - 55, c0 - 25, c0, c0 + 25, c0 + 55], float)
        edges = np.r_[400, (LS[1:] + LS[:-1])/2, 690]; AL = np.array([wl[(lam >= a) & (lam < b)].sum() for a, b in zip(edges[:-1], edges[1:])]); AL /= AL.sum()
        self.lam_um = torch.as_tensor(LS/1000, device=dev, dtype=f32); self.al = torch.as_tensor(AL, device=dev, dtype=f32)
        A, Z = [], []
        for l in LS:
            du = l*1e-9/(M*PRAD*float(os.environ.get('PSCALE', 1.0))); u = (torch.arange(M, device=dev, dtype=f32) - M/2)*du
            UY, UX = torch.meshgrid(u, u, indexing='ij'); rho = torch.sqrt(UX**2 + UY**2)/(pm.D_M/2); th = torch.atan2(UY, UX)
            a = ((rho <= 1) & (rho >= eps)).to(f32); A.append(a)
            Z.append(torch.stack([zernike(j, rho, th)*a for j in range(2, J + 1)]))
        # pupil arrays with the origin at index 0 (ifftshift) so that the PSF comes out with its origin at [0, 0]
        self.A = torch.fft.ifftshift(torch.stack(A), dim=(-2, -1)); self.Z = torch.fft.ifftshift(torch.stack(Z), dim=(-2, -1))   # (L, M, M), (L, J-1, M, M)
        # pruned version: the pupil fills only ~28 x 28 of the M x M grid.  A translation of the pupil field leaves |FFT|^2 unchanged, so the
        # pupil is cut to a compact block (rows/cols where any wavelength's aperture is non-zero, wrapped to be contiguous) and the FFT is done
        # as two 1-D passes with zero padding to M (the first pass on the block's rows only)
        self.prune = int(os.environ.get('PRUNE', 1)) == 1
        if self.prune:
            Ac = torch.fft.fftshift(self.A, dim=(-2, -1)); nz = torch.nonzero(Ac.sum(0) > 0); lo, hi = int(nz.min()), int(nz.max()) + 1
            self.Ab = Ac[:, lo:hi, lo:hi].contiguous(); self.Zb = torch.fft.fftshift(self.Z, dim=(-2, -1))[:, :, lo:hi, lo:hi].contiguous()
        self.norm = [float((a**2).sum())**2 for a in self.A]
        # smooth taper of the PSF box edge (|dx| or |dy| from PTAPER to M/2 px): the 128-px box otherwise ends in a step (wrapped far wings,
        # ~1% of the light beyond 56 px), whose spectral leakage is the only thing that separates the quarter-band and full-grid models
        r = torch.minimum(torch.arange(M, device=dev), M - torch.arange(M, device=dev)).float(); t0 = float(os.environ.get('PTAPER', 56))
        t1 = torch.where(r < t0, torch.ones_like(r), 0.5 + 0.5*torch.cos(math.pi*(r - t0)/(M/2 - t0)))
        self.taper = t1[:, None]*t1[None, :]
    def psf(self, c):
        """c: (n, J-1) OPD Zernike coefficients (um) -> (n, M, M) PSF, origin at [0, 0], unit sum"""
        out = 0
        for l in range(len(self.al)):
            if self.prune:
                W = torch.einsum('nj,jyx->nyx', c, self.Zb[l]); E = self.Ab[l]*torch.exp(1j*(2*math.pi/self.lam_um[l])*W)
                F_ = torch.fft.fft(torch.fft.fft(E, n=self.M, dim=-1), n=self.M, dim=-2)
            else:
                W = torch.einsum('nj,jyx->nyx', c, self.Z[l]); E = self.A[l]*torch.exp(1j*(2*math.pi/self.lam_um[l])*W); F_ = torch.fft.fft2(E)
            I = F_.abs()**2*self.taper; out = out + self.al[l]*I/I.sum(dim=(-2, -1), keepdim=True)
        return out

class SessionGeometry:
    """Captures at different image scales (refocusing changes the focal length): session k sees the object magnified by s_k about
    a centre c on the padded grid.  Exact periodic band-limited resampling x_k = Ky x Kx^T (Dirichlet-kernel matrices, Nyquist term
    dropped); session-frame sufficient statistics map back by the exact adjoint, A_ref = F[Ky^T irfft(A_k) Kx], and B_ref(q) =
    s_k^2 B_k(q / s_k) (B is smooth; s^2 is the Jacobian, T^H T = s^2).  Round trip verified to 2e-4 (k < 0.1)."""
    def __init__(self, Hg, Wg, scales, center):
        self.Hg, self.Wg, self.scales, self.center = Hg, Wg, list(scales), tuple(center); self.M = {}
        for k, s_ in enumerate(self.scales):
            if s_ != 1.0: self.M[k] = (self._dmat(Hg, center[0], s_), self._dmat(Wg, center[1], s_))
    @staticmethod
    def _dmat(N, c, s_):
        t = (c + (np.arange(N) - c)/s_)[:, None] - np.arange(N)[None, :]; den = N*np.sin(np.pi*t/N)
        K = np.where(np.abs(den) < 1e-9, (N - 1)/N, np.sin(np.pi*t*(N - 1)/N)/np.where(np.abs(den) < 1e-9, 1.0, den))
        return torch.as_tensor(K, device=dev, dtype=f32)
    @staticmethod
    def centroid(x):
        xn = x.detach().float().cpu().numpy(); msk = xn > 0.15*np.percentile(xn, 99.9); yy, xx = np.indices(xn.shape); return float(yy[msk].mean()), float(xx[msk].mean())
    def to_session(self, x, k):
        if k not in self.M: return x
        Ky, Kx = self.M[k]; return Ky @ x @ Kx.T
    def stats_to_ref(self, A, B, k):
        if k not in self.M: return A, B
        Hg, Wg = self.Hg, self.Wg; Ky, Kx = self.M[k]; a = torch.fft.irfft2(A, s=(Hg, Wg)); Ar = torch.fft.rfft2(Ky.T.double() @ a.double() @ Kx.double())
        s_ = self.scales[k]; Bs = torch.fft.fftshift(B.real.float(), dim=0)[None, None]
        qy = torch.fft.fftshift(torch.fft.fftfreq(Hg, device=dev))[:, None]/s_; qx = torch.fft.rfftfreq(Wg, device=dev)[None, :]/s_
        gy = 2*(qy*Hg + Hg//2)/(Hg - 1) - 1; gx = 2*(qx*Wg)/(Wg//2) - 1
        grid = torch.stack([gx.expand(Hg, -1), gy.expand(-1, Wg//2 + 1)], -1)[None]
        Br = s_**2*torch.fft.ifftshift(torch.nn.functional.grid_sample(Bs, grid, mode='bilinear', align_corners=True)[0, 0], dim=0)
        return Ar.to(A.dtype), Br.to(B.dtype)

def apply_motion(m, Z, gi, k):
    """set the within-exposure path model of a run (npz with 'dp' (n, M, 2) and 'psig' (K, 2, 2), saved by mfbd_ms.py SUBPATH) on model m
    for the run's global frame indices gi of session k; runs without paths keep the linear smear"""
    if 'dp' in Z.files and Z['dp'].size:
        m.dpath = torch.as_tensor(Z['dp'][gi], device=dev, dtype=torch.float32); m.psig = [[float(v) for v in row] for row in Z['psig'][k]]
        m.fit_smear = False

def embed(psf, Hg, Wg):
    """(n, M, M) origin-at-0 PSF -> (n, Hg, Wg) circular embedding"""
    n, M, _ = psf.shape; h = M//2; big = torch.zeros(n, Hg, Wg, device=dev, dtype=psf.dtype)
    big[:, :h, :h] = psf[:, :h, :h]; big[:, :h, -h:] = psf[:, :h, h:]; big[:, -h:, :h] = psf[:, h:, :h]; big[:, -h:, -h:] = psf[:, h:, h:]
    return big

def load_windows(tag, idx, crop, ref_shift=None, ch=1):
    """read the raw windows of frames idx from the memmap (CPU only, so it can run in a background thread while the GPU works)"""
    A = np.load(f'data/{tag}.npy', mmap_mode='r'); N, FH, FW = A.shape
    sh = np.load(f'data/reg_{tag}.npz')['shift'].astype(np.float64).mean(1); ref0 = sh.mean(0) if ref_shift is None else ref_shift
    y0, x0, H, W = crop
    s = sh[idx] - ref0; ey = 2*np.round(s[:, 1]/2).astype(int); ex = 2*np.round(s[:, 0]/2).astype(int)
    ok = (y0 + ey >= 0) & (x0 + ex >= 0) & (y0 + ey + H <= FH) & (x0 + ex + W <= FW)
    idx = np.asarray(idx)[ok]; ey, ex, s = ey[ok], ex[ok], s[ok]
    D = np.empty((len(idx), H, W), np.uint8); buf = np.empty((H, FW), np.uint8); fd = os.open(f'data/{tag}.npy', os.O_RDONLY)
    try:                 # one contiguous read of the window's full-width row block per frame, in file order (12x faster than memmap slicing)
        for k in np.argsort(idx, kind='stable'):
            n = os.preadv(fd, [memoryview(buf)], A.offset + (int(idx[k])*FH + y0 + int(ey[k]))*FW); assert n == H*FW
            D[k] = buf[:, x0 + ex[k]:x0 + ex[k] + W]
    finally: os.close(fd)
    return dict(idx=idx, e=np.stack([ey, ex], 1), r=np.stack([s[:, 1] - ey, s[:, 0] - ex], 1), D=D, crop=tuple(crop))

class Frames:
    """raw G-site windows of selected frames on the GPU (uint8), plus the residual offsets r_i (window content at +r)"""
    def __init__(self, tag, idx, crop, ref_shift=None, ctag='sat7', pre=None, ch=1):
        if pre is None: pre = load_windows(tag, idx, crop, ref_shift)
        y0, x0, H, W = crop; self.H, self.W, self.y0, self.x0 = H, W, y0, x0
        self.idx, self.e, self.r = pre['idx'], pre['e'], pre['r']                                  # r: (n, [y, x])
        self.D = torch.as_tensor(pre['D'], device=dev)
        yy, xx = np.indices((H, W)); Y, X_ = yy + y0, xx + x0; self.ch = ch        # GRBG: G where (y + x) even, R at (even, odd), B at (odd, even)
        msk = ((Y + X_) % 2 == 0) if ch == 1 else ((Y % 2 == 0) & (X_ % 2 == 1)) if ch == 0 else ((Y % 2 == 1) & (X_ % 2 == 0))
        self.G = torch.as_tensor(msk, device=dev)                                   # sites of this channel (named G for history)
        self.n = len(self.idx); self.SD = None
    def make_sd(self, gain, read, black, sig=1.5, bs=64):
        """fixed per-pixel noise sd from the (G-site, Gaussian-smoothed) data: var = g max(d_s + b, 0) + read^2 + 1/12.
        Fixed weights keep the gradient consistent with the loss (IRLS); float16 on the GPU"""
        r = int(3*sig); t = torch.arange(-r, r + 1, device=dev, dtype=f32); k = torch.exp(-0.5*(t/sig)**2); k = k/k.sum()
        def blur(a): a = torch.nn.functional.conv2d(a[:, None], k.view(1, 1, 1, -1), padding=(0, r)); return torch.nn.functional.conv2d(a, k.view(1, 1, -1, 1), padding=(r, 0))[:, 0]
        G = self.G.float(); den = blur(G[None])[0]; out = torch.empty(self.n, self.H, self.W, dtype=torch.float16, device=dev)
        for k0 in range(0, self.n, bs):
            b = slice(k0, min(k0 + bs, self.n)); d = blur(self.D[b].float()*G)/torch.clamp(den, min=1e-3)
            out[b] = torch.sqrt(gain*torch.clamp(d + black*(d > 0.5), min=0) + read**2 + 1/12).half()
        self.SD = out

class Model:
    def __init__(self, fr, P=64, gain=2.0, read=1.5, black=4.5, ch=None, J=36, M=128, mode='blind'):
        ch = fr.ch if ch is None else ch
        self.fr, self.P, self.g, self.read, self.b, self.mode = fr, P, gain, read, black, mode
        self.Hg, self.Wg = fr.H + 2*P, fr.W + 2*P
        ky = torch.fft.fftfreq(self.Hg, device=dev)[:, None]; kx = torch.fft.rfftfreq(self.Wg, device=dev)[None, :]
        self.ky, self.kx = ky, kx; self.box = (torch.sinc(kx)*torch.sinc(ky)).to(torch.complex64)
        self.pup = Pupil(ch, M, J) if mode == 'blind' else None
        self.c = torch.zeros(fr.n, J - 1, device=dev) if mode == 'blind' else None    # OPD Zernike coefficients (um)
        self.f = torch.ones(fr.n, device=dev)                                         # per-frame flux factor
        self.L = torch.zeros(fr.n, 2, device=dev)                                     # per-frame linear smear vector [Ly, Lx] (px)
        self.fit_smear = False
        self.dpath = None            # optional (n, M, 2) [dy, dx] px: within-exposure path offsets (subframe.py); replaces the linear smear
        self.psig = None             # optional (2, 2) [dy, dx] px^2: posterior-error covariance of those offsets -> exp(-2 pi^2 k^T S k)
        self.cs = torch.zeros(J - 1, device=dev)                                      # static aberration (prior centre of c)
        self.nsub = 1                # 2: PSF = (PSF(c + d) + PSF(c - d))/2, the wavefront changing during the exposure
        self.d = torch.zeros(fr.n, J - 1, device=dev) if mode == 'blind' else None    # differential (half-exposure) wavefront (um)
        self.dprior = None           # (J-1,) prior sd of d (um)
        self.r = torch.as_tensor(fr.r, device=dev, dtype=f32)                         # residual offsets
        self.extra_otf = None        # oracle/stack: callable(batch indices) -> (n, Hg, Wg//2+1) complex OTF (without box/shift)
        self.cprior = None           # (J-1,) prior sd of c (um)
        self.cache = None            # (n, Hg, Wg//2+1) complex64: OTF x box x ramp of every frame (rebuilt after frame updates)
        self.ostat = None            # optional static OTF multiplier (e.g. mean transfer of the unmodelled high-order phase)
        # quarter-band engine: every OTF vanishes beyond ~0.215 cycles/px, so spectra are kept only for |ky|, kx < 0.25 (a quarter of the
        # rfft grid) and the model is evaluated on the two G-site sub-lattices (even, even) and (odd, odd) by half-size FFTs: exact, ~3x fewer FFT points
        Gm = fr.G.cpu().numpy(); self.subs = [(sy, sx) for sy in (0, 1) for sx in (0, 1) if Gm[sy, sx]]       # this channel's 2-px sub-lattices
        self.qb = (int(os.environ.get('QB', 1)) == 1 or fr.ch != 1) and self.Hg % 4 == 0 and self.Wg % 4 == 0 and P % 2 == 0 and fr.H % 2 == 0 and fr.W % 2 == 0
        self.Hh, self.Wh = self.Hg//2, self.Wg//2; self.qcols = self.Wh//2 + 1
        self.qrows = torch.cat([torch.arange(0, self.Hh//2), torch.arange(self.Hg - self.Hh//2, self.Hg)]).to(dev)
        self.kyq = torch.fft.fftfreq(self.Hh, device=dev)[:, None]/2; self.kxq = torch.fft.rfftfreq(self.Wh, device=dev)[None, :]/2
        self.boxq = (torch.sinc(self.kxq)*torch.sinc(self.kyq)).to(torch.complex64)
        self.ph1 = torch.exp(2j*math.pi*(self.kyq + self.kxq)).to(torch.complex64)    # spectrum factor that evaluates at the (odd, odd) sites
        self.phs = [torch.exp(2j*math.pi*(self.kyq*sy + self.kxq*sx)).to(torch.complex64) for sy, sx in self.subs]   # evaluate at sub-lattice (sy, sx)
        self._ostq = (None, None)
        self.nw = 0; self.dw = None; self.wsd = 1.5        # anisoplanatic warp: per-frame shifts (n, nw, 2) [dy, dx] px at nw nodes along x
    def set_warp(self, nodes, sd=1.5, dw=None):
        """Per-frame image warp (differential seeing tilt): the frame is the blurred object shifted by d_j near node j (window x
        coordinate), blended with hat weights W_j(x) (a partition of unity, constant beyond the end nodes):  mu = sum_j W_j shift(+d_j)[h (*) x].
        QB engine only.  Weights are tabulated on the whole half-size sub-lattice grid (padding included) for every sub-lattice."""
        assert self.qb, 'the warp model needs the quarter-band engine'
        self.nw = len(nodes); self.wnodes = np.asarray(nodes, float); self.wsd = sd
        self.dw = torch.zeros(self.fr.n, self.nw, 2, device=dev) if dw is None else dw
        self.WG = []
        # WARPBASIS=spline (true warp only): natural cubic-spline cardinal functions instead of hats -- a C2 displacement field with no kink
        # at the nodes (the hats' kink leaves a line in the object at each interior node, twin and real alike, Session 13), linear beyond
        # the end nodes.  Still a partition of unity that reproduces linear fields; weights can be negative, so not for the blend.
        self.wbasis = os.environ.get('WARPBASIS', 'hat')
        assert self.wbasis in ('hat', 'spline') and (self.wbasis == 'hat' or os.environ.get('WARPMODE', 'blend') == 'true'), 'WARPBASIS=spline needs WARPMODE=true'
        for sy, sx in self.subs:
            xs = 2*np.arange(self.Wh) + sx - self.P; Wt = np.zeros((self.nw, self.Wh)); nd = self.wnodes
            if self.wbasis == 'spline' and self.nw > 1:
                from scipy.interpolate import CubicSpline
                for j in range(self.nw):
                    cs = CubicSpline(nd, np.eye(self.nw)[j], bc_type='natural'); v = cs(np.clip(xs, nd[0], nd[-1]))
                    v = np.where(xs < nd[0], cs(nd[0]) + cs(nd[0], 1)*(xs - nd[0]), v); Wt[j] = np.where(xs > nd[-1], cs(nd[-1]) + cs(nd[-1], 1)*(xs - nd[-1]), v)
            else:
                for j in range(self.nw):
                    if j > 0: Wt[j] = np.where((xs >= nd[j - 1]) & (xs <= nd[j]), (xs - nd[j - 1])/(nd[j] - nd[j - 1]), Wt[j])
                    if j < self.nw - 1: Wt[j] = np.where((xs >= nd[j]) & (xs <= nd[j + 1]), (nd[j + 1] - xs)/(nd[j + 1] - nd[j]), Wt[j])
                Wt[0][xs < nd[0]] = 1; Wt[-1][xs > nd[-1]] = 1
            self.WG.append(torch.as_tensor(Wt, device=dev, dtype=f32))       # (nw, Wh) over the half-size grid columns
        # WARPMODE=true: a true warp instead of the blend of shifted copies.  The node shifts are interpolated into a smooth displacement
        # field u(x) = sum_j W_j(x) d_j and the blurred object is resampled there: mu(r) = [h (*) x](r - u(r)) (bicubic on the full grid, which
        # the quarter-band signal oversamples 2x; periodic).  The blend sum_j W_j shift(d_j)[.] is a cross-fade of two copies d_j, d_j+1 apart
        # between nodes: with differential tilts of ~2 px it doubles edges there (a horizontal blur the statistics B = sum |O|^2 do not know)
        # and lets alternating node shifts fake a per-frame blur.  The true warp keeps edges single, and its adjoint (exact, by autograd of the
        # resampling) undoes it in the statistics, so A ~ B X holds as for an isoplanatic frame.
        self.wtrue = os.environ.get('WARPMODE', 'blend') == 'true'
        self.tw_base = [(2*torch.arange(self.Hh, device=dev, dtype=f32) + sy, 2*torch.arange(self.Wh, device=dev, dtype=f32) + sx) for sy, sx in self.subs]
        lg = float(os.environ.get('WGP') or 0); nd_ = torch.as_tensor(self.wnodes, device=dev, dtype=torch.float64)
        self.wchol = (torch.linalg.cholesky(torch.exp(-0.5*((nd_[:, None] - nd_[None])/lg)**2) + 1e-6*torch.eye(self.nw, device=dev, dtype=torch.float64)).float()
                      if lg > 0 else torch.eye(self.nw, device=dev))
    def v2w(self, v):
        """whitened warp coefficients (n, nw, 2) -> node shifts (px): d = WSD * Lchol v (WGP prior; Lchol = I without it)"""
        return self.wsd*torch.einsum('ij,njc->nic', self.wchol, v)
    def w2v(self, w):
        n_ = w.shape[0]; r = torch.linalg.solve_triangular(self.wchol, (w/self.wsd).permute(1, 0, 2).reshape(self.nw, -1), upper=False)
        return r.reshape(self.nw, n_, 2).permute(1, 0, 2).contiguous()
    def tw_fourier(self):
        """WARPINTERP=fourier (with WARPMODE=true): the warp as exact band-limited resampling by dense DFT products instead of bicubic"""
        return bool(self.nw) and self.wtrue and os.environ.get('WARPINTERP', 'bicubic') == 'fourier'
    def tw_Ey(self, si, rows):
        """(rows, Hh) real and imaginary parts of exp(2 pi i ky Y) at the sub-lattice rows (full-grid y), for mu = s Re(Ey T)"""
        key = (si, rows.start, rows.stop)
        if not hasattr(self, '_twEy'): self._twEy = {}
        if key not in self._twEy:
            Y = (2*torch.arange(self.Hh, device=dev)[rows] + self.subs[si][0]).double()
            E = torch.exp(2j*math.pi*self.kyq[:, 0].double()[None, :]*Y[:, None]); self._twEy[key] = (E.real.float(), E.imag.float())
        return self._twEy[key]
    def tw_mats(self, w, si, cols, weights=True):
        """per-frame x-DFT with the displacement (Ex: (n, qcols, ncols), c2r weights if weights) and the y phase Py (n, Hh, ncols) of
        sub-lattice si at its columns `cols`: frame(y, x) = img(y - u_y(x), x - u_x(x)), u = hat interpolation of the node shifts w.
        Ex = E0 exp(-2 pi i kx u_x): the large-argument factor E0 = exp(2 pi i kx X) is a constant made in float64; the displacement
        phases (|arg| < 2 pi |k| |u|, a few rad) are exact in float32."""
        key = (si, cols.start, cols.stop, weights)
        if not hasattr(self, '_twE0'): self._twE0 = {}
        if key not in self._twE0:
            X = (2*torch.arange(self.Wh, device=dev)[cols] + self.subs[si][1]).double(); kx = self.kxq[0].double()
            E0 = torch.exp(2j*math.pi*kx[:, None]*X[None, :])
            if weights:
                ck = torch.full((self.qcols,), 2.0, device=dev, dtype=torch.float64); ck[0] = 1; ck[-1] = 1; E0 = ck[:, None]*E0
            self._twE0[key] = E0.to(torch.complex64)
        u = torch.einsum('njc,jw->ncw', w, self.WG[si][:, cols])                                             # (n, 2, ncols) [dy, dx]
        tx = (-2*math.pi)*self.kxq[0].float()[None, :, None]*u[:, 1, None, :]; ty = (-2*math.pi)*self.kyq[:, 0].float()[None, :, None]*u[:, 0, None, :]
        return self._twE0[key][None]*torch.complex(torch.cos(tx), torch.sin(tx)), torch.complex(torch.cos(ty), torch.sin(ty))
    def tw_forward(self, M_, mats, rows):
        """model on sub-lattice rows x the mats' columns (one entry per sub-lattice), G-site values (no 0.25 factor)"""
        out = []
        for si, (Ex, Py) in enumerate(mats):
            EyR, EyI = self.tw_Ey(si, rows); T = torch.bmm(M_, Ex)*Py; out.append((torch.matmul(EyR, T.real) - torch.matmul(EyI, T.imag))/(self.Hg*self.Wg))   # full-grid scale = G-site values
        return out
    def tw_adjoint_f(self, ys, w):
        """displaced DFT of whole-sub-lattice data ys (n, Hh, Wh) per sub-lattice: sum_r y(r) exp(-2 pi i k.(r - d(r))) on the quarter band"""
        A = 0; rows = slice(0, self.Hh)
        for si, y in enumerate(ys):
            Ex, Py = self.tw_mats(w, si, slice(0, self.Wh), weights=False); EyR, EyI = self.tw_Ey(si, rows)
            U = torch.complex(torch.matmul(EyR.T, y), -torch.matmul(EyI.T, y))*torch.conj(Py)          # (n, Hh, Wh): sum_i e^{-2pi i ky Y_i} y e^{+2pi i ky dy}
            A = A + torch.bmm(U, torch.conj(Ex).transpose(1, 2))                                       # (n, Hh, qcols)
        return A
    def full_from_q(self, Mq):
        """batched quarter-band spectra (n, Hh, qcols) -> full-grid images (n, Hg, Wg) (equal to the sub-lattice irfft2 x 0.25 at the G sites)"""
        out = torch.zeros(Mq.shape[0], self.Hg, self.Wg//2 + 1, dtype=Mq.dtype, device=dev); out[:, self.qrows, :self.qcols] = Mq
        return torch.fft.irfft2(out, s=(self.Hg, self.Wg))
    def tw_sample(self, img, w, si, rows=None, cols=None):
        """true warp: the full-grid image img (n, Hg, Wg) at the sites of sub-lattice si displaced to r - u(r), u(x) = sum_j W_j(x) d_j
        (w: (n, nw, 2) [dy, dx] px); rows/cols: slices of the half-size sub-lattice grid (default all) -> (n, rows, cols)"""
        yy, xx = self.tw_base[si]; rows = rows or slice(None); cols = cols or slice(None); yy = yy[rows]; xx = xx[cols]
        u = torch.einsum('njc,jw->ncw', w, self.WG[si][:, cols])                     # (n, 2, cols)
        py = torch.remainder(yy[None, :, None] - u[:, 0, None, :], self.Hg); px = torch.remainder(xx[None, None, :] - u[:, 1, None, :], self.Wg).expand(-1, len(yy), -1)
        pad = 3; imgp = torch.nn.functional.pad(img[:, None], (pad, pad, pad, pad), mode='circular')
        g = torch.stack([2*(px + pad)/(self.Wg + 2*pad - 1) - 1, 2*(py + pad)/(self.Hg + 2*pad - 1) - 1], -1)
        return torch.nn.functional.grid_sample(imgp, g, mode='bicubic', padding_mode='border', align_corners=True)[:, 0]
    def tw_adjoint(self, ys, w):
        """adjoint of tw_sample over the whole sub-lattices: ys = [(n, Hh, Wh) per sub-lattice] -> full-grid image (n, Hg, Wg)"""
        with torch.enable_grad():
            base = torch.zeros(ys[0].shape[0], self.Hg, self.Wg, device=dev, requires_grad=True)
            out = sum((self.tw_sample(base, w, si)*y).sum() for si, y in enumerate(ys))
            g, = torch.autograd.grad(out, base)
        return g
    def wramp(self, w):
        """(n, nw, 2) displacements -> (n, nw, Hh, qcols) quarter-band ramps that shift by +d"""
        return torch.exp(-2j*math.pi*(self.kyq[None]*w[:, :, 0, None, None] + self.kxq[None]*w[:, :, 1, None, None]))
    def build_cache(self, bs=64):
        self.cache = None; out = torch.empty(self.fr.n, *((self.Hh, self.qcols) if self.qb else (self.Hg, self.Wg//2 + 1)), dtype=torch.complex64, device=dev)
        with torch.no_grad():
            for k in range(0, self.fr.n, bs):
                b = np.arange(k, min(k + bs, self.fr.n)); out[b] = self.otf(b)
        self.cache = out
    def to_q(self, X):
        """full rfft2 spectrum (Hg, Wg//2+1) -> quarter band (Hh, Wh//2+1)"""
        return X[..., self.qrows, :][..., :self.qcols]
    def from_q(self, Xq, dtype=None):
        out = torch.zeros(self.Hg, self.Wg//2 + 1, dtype=dtype or Xq.dtype, device=dev); out[self.qrows, :self.qcols] = Xq; return out
    def ostat_q(self):
        if self._ostq[0] is not self.ostat: self._ostq = (self.ostat, self.to_q(self.ostat))
        return self._ostq[1]
    def path_otf(self, b, ky, kx):
        """within-exposure motion transfer of frames b: mean over the M sub-exposure offsets of exp(-2 pi i k.dp), times the Gaussian
        factor of the offsets' posterior error (the conditional expectation of the true smear OTF given the registration record)"""
        dp = self.dpath[b]; acc = 0
        for mm in range(dp.shape[1]):
            acc = acc + torch.exp(-2j*math.pi*(ky*dp[:, mm, 0, None, None] + kx*dp[:, mm, 1, None, None]))
        K = acc/dp.shape[1]
        if getattr(self, 'path_abs', False): K = K.abs().to(acc.dtype)        # magnitude only (zero-phase smear; MOTIONMODE=pathabs)
        if self.psig is not None:
            s = self.psig; K = K*torch.exp(-2*math.pi**2*(s[0][0]*ky**2 + 2*s[0][1]*ky*kx + s[1][1]*kx**2))
        return K
    def otf_q(self, b, c=None, L=None, d=None):
        if self.mode == 'blind':
            cc = self.c[b] if c is None else c
            if self.nsub == 2:
                dd = self.d[b] if d is None else d; psf = 0.5*(self.pup.psf(cc + dd) + self.pup.psf(cc - dd))
            else: psf = self.pup.psf(cc)
            O = 4*torch.fft.rfft2(embed(psf[:, ::2, ::2], self.Hh, self.Wh))          # band-limited PSF: even samples carry it all
        else: O = self.to_q(self.extra_otf(b))
        if self.ostat is not None: O = O*self.ostat_q()
        if self.dpath is not None: O = O*self.path_otf(b, self.kyq, self.kxq)
        elif self.fit_smear:
            Lb = self.L[b] if L is None else L
            O = O*torch.sinc(self.kyq*Lb[:, 0, None, None] + self.kxq*Lb[:, 1, None, None])
        ramp = torch.exp(-2j*math.pi*(self.kyq*self.r[b, 0, None, None] + self.kxq*self.r[b, 1, None, None]))
        return O*self.boxq*ramp
    def predict_q(self, Xq, b, c=None, f=None, L=None, d=None, w=None):
        """model at the window's G sites: (n, 2, H/2, W/2) = [(even, even), (odd, odd)] sub-lattices"""
        M_ = Xq[None]*self.otf(b, c, L, d); p, h, w_ = self.P//2, self.fr.H//2, self.fr.W//2
        if self.tw_fourier():
            ww = self.dw[b] if w is None else w; cols = slice(p, p + w_)
            ms = [4*y for y in self.tw_forward(M_, [self.tw_mats(ww, si, cols) for si in range(len(self.subs))], slice(p, p + h))]   # x4: as below
        elif self.nw and self.wtrue:
            img = self.full_from_q(M_); ww = self.dw[b] if w is None else w
            ms = [4*self.tw_sample(img, ww, si, slice(p, p + h), slice(p, p + w_)) for si in range(len(self.subs))]   # x4: undoes the 0.25 below (img is already the G-site value)
        elif self.nw:
            R = self.wramp(self.dw[b] if w is None else w); ms = []
            for ph, Wt in zip(self.phs, self.WG):
                acc = 0
                for j in range(self.nw): acc = acc + torch.fft.irfft2(M_*R[:, j]*ph, s=(self.Hh, self.Wh))[:, p:p + h, p:p + w_]*Wt[j, p:p + w_]
                ms.append(acc)
        else: ms = [torch.fft.irfft2(M_*ph, s=(self.Hh, self.Wh))[:, p:p + h, p:p + w_] for ph in self.phs]
        return torch.stack(ms, 1)*(0.25*(self.f[b] if f is None else f))[:, None, None, None]
    def gsub(self, T, b):
        """window array (n, H, W) of batch b -> its G sites (n, 2, H/2, W/2)"""
        a = T[b]; return torch.stack([a[:, sy::2, sx::2] for sy, sx in self.subs], 1)
    def nll_q(self, mu, b):
        if self.fr.SD is None: self.fr.make_sd(self.g, self.read, self.b)
        D = self.gsub(self.fr.D, b).float(); sd = self.gsub(self.fr.SD, b).float(); m = mu - self.b
        r = (D + 0.5 - m)/sd
        return torch.where(D >= 1, 0.5*r*r, -torch.special.log_ndtr((1 - m)/sd)).double().sum()
    def otf(self, b, c=None, L=None, d=None):
        if c is None and L is None and d is None and self.cache is not None: return self.cache[b]
        if self.qb: return self.otf_q(b, c, L, d)
        if self.mode == 'blind':
            cc = self.c[b] if c is None else c
            if self.nsub == 2:
                dd = self.d[b] if d is None else d; psf = 0.5*(self.pup.psf(cc + dd) + self.pup.psf(cc - dd))
            else: psf = self.pup.psf(cc)
            O = torch.fft.rfft2(embed(psf, self.Hg, self.Wg))
        else: O = self.extra_otf(b)
        if self.ostat is not None: O = O*self.ostat
        if self.dpath is not None: O = O*self.path_otf(b, self.ky, self.kx)
        elif self.fit_smear:
            Lb = self.L[b] if L is None else L
            O = O*torch.sinc(self.ky*Lb[:, 0, None, None] + self.kx*Lb[:, 1, None, None])
        ramp = torch.exp(-2j*math.pi*(self.ky*self.r[b, 0, None, None] + self.kx*self.r[b, 1, None, None]))
        return O*self.box*ramp
    def predict(self, X, b, c=None, f=None, L=None, d=None, w=None):
        if self.qb: return self.predict_q(X, b, c, f, L, d, w)
        assert not self.nw, 'warp needs the QB engine'
        mu = torch.fft.irfft2(X[None]*self.otf(b, c, L, d), s=(self.Hg, self.Wg))[:, self.P:self.P + self.fr.H, self.P:self.P + self.fr.W]
        return mu*(self.f[b] if f is None else f)[:, None, None]
    def nll(self, mu, b):
        if self.qb: return self.nll_q(mu, b)
        D = self.fr.D[b].float(); G = self.fr.G[None]
        if self.fr.SD is None: self.fr.make_sd(self.g, self.read, self.b)
        m = mu - self.b; sd = self.fr.SD[b].float()
        pos = D >= 1
        r = (D + 0.5 - m)/sd
        l_pos = 0.5*r*r
        l_zero = -torch.special.log_ndtr((1 - m)/sd)
        L = torch.where(pos, l_pos, l_zero)*G
        return L.double().sum()

def charb(x, eps):
    gx = x[:, 1:] - x[:, :-1]; gy = x[1:, :] - x[:-1, :]
    return (torch.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2 + eps*eps) - eps).double().sum()

def update_object(m, z, lam, eps=0.3, iters=60, bs=48, frames=None, support=None, verbose=False):
    """L-BFGS on z (x = softplus(z)) with all (or the given) frames; X = rfft2(x) is formed once per evaluation and the
    per-batch gradients w.r.t. X are accumulated before one backward pass through the FFT; returns z"""
    frames = np.arange(m.fr.n) if frames is None else frames
    if m.cache is None: m.build_cache()
    z = z.clone().requires_grad_(True); opt = torch.optim.LBFGS([z], lr=1, max_iter=iters, history_size=10, line_search_fn='strong_wolfe',
                                                                tolerance_grad=1e-12, tolerance_change=1e-14)
    npx = float(m.fr.G.sum())*len(frames); sc = 1e3/npx
    def closure():
        opt.zero_grad(); x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x
        X = torch.fft.rfft2(x); Xd = X.detach().requires_grad_(True); tot = 0.0
        for k in range(0, len(frames), bs):
            b = frames[k:k + bs]; L = m.nll(m.predict(Xd, b), b)*sc; L.backward(); tot += float(L)
        Lp = lam*charb(x, eps)*sc; torch.autograd.backward([X, Lp], [Xd.grad, None])
        return tot + float(Lp.detach())
    t0 = time.time(); L0 = closure(); L = opt.step(closure); st = opt.state[opt._params[0]]
    if verbose: print(f'   object: L {L0:.4f} -> {closure():.4f}  evals {st.get("func_evals", 0)}  {time.time() - t0:.0f}s', flush=True)
    return z.detach()

def frame_curv(m, X, b, c, f, L, h=3e-3):
    """per-frame Gauss-Newton diagonal of the data term: curv_j = sum_G ((mu(c + h e_j) - mu(c - h e_j))/(2h sd))^2  (n, J-1),
    and for log f: sum_G (mu/sd)^2  (n,).  Central differences, no autograd."""
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    with torch.no_grad():
        sd = m.fr.SD[b].float(); G = m.fr.G[None].float(); n = len(b); out = torch.zeros(n, c.shape[1], device=dev)
        mu0 = m.predict(X, b, c, f, L); cf = ((mu0/sd)**2*G).sum((1, 2))
        for j in range(c.shape[1]):
            e = torch.zeros_like(c); e[:, j] = h
            d = (m.predict(X, b, c + e, f, L) - m.predict(X, b, c - e, f, L))/(2*h)
            out[:, j] = ((d/sd)**2*G).sum((1, 2))
    return out, cf

def _lb_dir(g, S, Y, rho, V, gam):
    """L-BFGS two-loop recursion per row; history (hist, n, p) float64, newest first.  -> direction d, g.d (descent enforced)"""
    q = g.double(); a = []
    for i in range(S.shape[0]):
        ai = torch.where(V[i], rho[i]*(S[i]*q).sum(1), 0.0); a.append(ai); q = q - ai[:, None]*Y[i]
    r = gam[:, None]*q
    for i in reversed(range(S.shape[0])):
        bb = torch.where(V[i], rho[i]*(Y[i]*r).sum(1), 0.0); r = r + S[i]*(a[i] - bb)[:, None]
    gd = g.double(); d = -r; gtd = (gd*d).sum(1); bad = ~(gtd < 0)
    return torch.where(bad[:, None], -gd, d), torch.where(bad, -(gd*gd).sum(1), gtd)
def _lb_post(x, f, g, xt, ft, gt, alpha, gtd, S, Y, rho, V, gam, c1: float):
    """Armijo acceptance per row, history push (newest first), H0 scale, step length for the next iteration"""
    ok = torch.isfinite(ft) & (ft <= f + c1*alpha*gtd)
    s_ = (xt - x).double(); y_ = (gt - g).double(); sy = (s_*y_).sum(1); upd = ok & (sy > 1e-12)
    S = torch.cat([s_[None], S[:-1]]); Y = torch.cat([y_[None], Y[:-1]])
    rho = torch.cat([torch.where(upd, 1/sy.clamp(min=1e-30), 0.0)[None], rho[:-1]]); V = torch.cat([upd[None], V[:-1]])
    gam = torch.where(upd, sy/(y_*y_).sum(1).clamp(min=1e-30), gam)
    return (torch.where(ok[:, None], xt, x), torch.where(ok, ft, f), torch.where(ok[:, None], gt, g),
            torch.where(ok, torch.ones_like(alpha), alpha*0.3), S, Y, rho, V, gam)
_LBK = {}
def _lb_kernels():
    if 'k' in _LBK: return _LBK['k']
    k = (_lb_dir, _lb_post)
    if os.environ.get('LBCOMPILE', '1') == '1':
        try:
            cd_, cp_ = torch.compile(_lb_dir, dynamic=False), torch.compile(_lb_post, dynamic=False); st_ = {'ok': True}
            def safe(fc, fe):
                def f_(*a):
                    if st_['ok']:
                        try: return fc(*a)
                        except Exception as e: st_['ok'] = False; print(f'   (lbfgs: compiled step failed ({type(e).__name__}); eager)', flush=True)
                    return fe(*a)
                return f_
            k = (safe(cd_, _lb_dir), safe(cp_, _lb_post))
        except Exception as e: print(f'   (lbfgs: torch.compile unavailable: {e}; eager)', flush=True)
    _LBK['k'] = k; return k

LBFGS_TRACE = None
def lbfgs_rows(fun, x0, iters, hist=10, c1=1e-4, gam0=None, tol=0.0, chk=5):
    """L-BFGS for a separable objective sum_r f_r(x_r) (one row per frame), entirely on the GPU without host syncs: every row has its own
    curvature history, H0 scaling and step length.  One evaluation per iteration: a row whose trial step fails the Armijo test keeps its
    point and history and retries along the same direction with a 0.3x step; an accepted row continues with the natural step 1 (the first
    step is min(1, 1/|g|_1), as torch's L-BFGS, or, given gam0 (n,) (the rows' H0 scaling from a previous run, NaN = unknown), the
    step d = -gam0 g).  tol > 0: stop when no row decreased by more than tol over the last chk iterations (one host sync per chk).
    fun(x) -> (f (n,) float64, g (n, p)).  Returns x, f, gam (the final H0 scaling per row)."""
    x = x0.detach().clone(); f, g = fun(x); n, p = x.shape
    S = torch.zeros(hist, n, p, device=dev, dtype=torch.float64); Y = torch.zeros_like(S); rho = torch.zeros(hist, n, device=dev, dtype=torch.float64)
    V = torch.zeros(hist, n, dtype=torch.bool, device=dev); gam = torch.ones(n, device=dev, dtype=torch.float64)
    alpha = torch.clamp(1/g.double().abs().sum(1).clamp(min=1e-30), max=1.0)
    if gam0 is not None:
        known = torch.isfinite(gam0) & (gam0 > 0); gam = torch.where(known, gam0.double(), gam); alpha = torch.where(known, torch.ones_like(alpha), alpha)
    fchk = f; DIR, POST = _lb_kernels()
    for it in range(iters):
        d, gtd = DIR(g, S, Y, rho, V, gam)
        xt = x + (alpha[:, None]*d).to(x.dtype); ft, gt = fun(xt)
        x, f, g, alpha, S, Y, rho, V, gam = POST(x, f, g, xt, ft, gt, alpha, gtd, S, Y, rho, V, gam, c1)
        if LBFGS_TRACE is not None: LBFGS_TRACE.append(f.detach().clone())      # debug: per-iteration objective rows (no sync here)
        if tol > 0 and (it + 1) % chk == 0:
            if float((fchk - f).max()) < tol: break
            fchk = f
    return x, f, gam

def _nll_vg(mu, A1, A0, isd, pos):
    """censored-Gaussian NLL rows (float64 sums) and d/dmu in one pass: D >= 1: 1/2 ((D + 1/2 + b - mu)/sd)^2; D = 0: -log Phi((1 + b - mu)/sd)"""
    r = (A1 - mu)*isd; t = (A0 - mu)*isd; lnd = torch.special.log_ndtr(t)
    val = torch.where(pos, 0.5*r*r, -lnd).double().sum(dim=(1, 2, 3))
    g = torch.where(pos, -r*isd, torch.exp(-0.5*t*t - 0.9189385332046727 - lnd)*isd)        # phi(t)/Phi(t) / sd
    return val, g
_NLLK = {}
class NLLFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu, A1, A0, isd, pos):
        if 'k' not in _NLLK:
            _NLLK['k'] = _nll_vg
            if os.environ.get('NLLCOMPILE', '1') == '1':
                try:
                    kc = torch.compile(_nll_vg, dynamic=False); kc(mu, A1, A0, isd, pos); _NLLK['k'] = kc
                except Exception as e: print(f'   (nll: torch.compile failed ({type(e).__name__}); eager)', flush=True)
        val, g = _NLLK['k'](mu, A1, A0, isd, pos); ctx.save_for_backward(g); return val
    @staticmethod
    def backward(ctx, gv):
        g, = ctx.saved_tensors; return g*gv.to(g.dtype)[:, None, None, None], None, None, None, None

class TWApply(torch.autograd.Function):
    """fixed Fourier warp of one sub-lattice with a hand-written adjoint (precomputed conjugates; no autograd bookkeeping):
    y = sc Re(Ey [(M Ex) . Py]);  dM = sc ((Ey^H g) . conj(Py)) Ex^H"""
    @staticmethod
    def forward(ctx, M_, Ex, Py, EyR, EyI, ExH, PyC, sc):
        T = torch.bmm(M_, Ex); T.mul_(Py); ctx.save_for_backward(ExH, PyC, EyR, EyI); ctx.sc = sc
        return (torch.matmul(EyR, T.real) - torch.matmul(EyI, T.imag))*sc
    @staticmethod
    def backward(ctx, g):
        ExH, PyC, EyR, EyI = ctx.saved_tensors; g = g*ctx.sc
        G = torch.complex(torch.matmul(EyR.T, g), -torch.matmul(EyI.T, g)); G.mul_(PyC)
        return torch.bmm(G, ExH), None, None, None, None, None, None, None

class FrameEval:
    """Fast frame model + likelihood for one batch with the object fixed (the inner loop of update_frames_rows); same model as
    Model.predict_q / nll, less GPU work:
      - PSF at its even samples only (what the quarter-band engine uses): the 128-point FFT's even samples are the 64-point FFT of the
        pupil block (< 64 px wide), all wavelengths in one batched FFT; normalised over the even samples (x4 = the full sum: the PSF's
        spectrum vanishes at 0.5 cycles/px);
      - every factor that does not change inside the batch (object, static transfer, pixel box, residual-offset ramp, smear) in one array;
      - G-site data, inverse noise sd and the censoring mask gathered once;
      - true warp (WARPMODE=true) as dense DFT products with the displacement d(x) = u(x) in the phases: exact band-limited resampling,
        mu = s Re(Ey (M_ Ex_d) . Py_d), gradients by matrix products (no interpolation, no atomics)."""
    @staticmethod
    def ok(m):
        return (m.qb and m.mode == 'blind' and m.nsub == 1 and getattr(m, 'dpath', None) is None and getattr(m.pup, 'prune', False)
                and not (m.nw and m.wtrue and not m.tw_fourier()) and os.environ.get('FASTEVAL', '1') == '1')
    def __init__(self, m, Xq, bt, L=None, w=None):
        self.m, self.bt, self.n = m, bt, len(bt); pu = m.pup; assert m.qb and m.mode == 'blind' and m.nsub == 1 and m.dpath is None and pu.prune
        self.Ab, self.Zb = pu.Ab, pu.Zb; self.kl = (2*math.pi/pu.lam_um)[None, :, None, None]; self.al = pu.al[None, :, None, None]
        self.t64 = pu.taper[::2, ::2]; self.h2 = pu.M//4
        K = Xq[None]*torch.exp(-2j*math.pi*(m.kyq*m.r[bt, 0, None, None] + m.kxq*m.r[bt, 1, None, None]))*m.boxq
        if m.ostat is not None: K = K*m.ostat_q()
        if m.fit_smear and L is not None: K = K*torch.sinc(m.kyq*L[:, 0, None, None] + m.kxq*L[:, 1, None, None])
        self.K = K.to(torch.complex64)
        if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
        D = m.gsub(m.fr.D, bt).float(); self.pos = D >= 1; self.isd = 1/m.gsub(m.fr.SD, bt).float(); self.A1 = D + 0.5 + m.b; self.A0 = 1 + m.b
        p, h, w_ = m.P//2, m.fr.H//2, m.fr.W//2; self.p, self.h, self.w_ = p, h, w_
        self.tw = bool(m.nw) and m.wtrue; assert not self.tw or m.tw_fourier(), 'FrameEval: true warp needs WARPINTERP=fourier'
        if m.nw: self.set_warp(w)
    def set_warp(self, w):
        """fixed warp for the wavefront pass (precomputed phases / ramps); w None: per call"""
        m = self.m; self.wfix = w
        if w is None: self.WX = None; return
        with torch.no_grad(): self.WX = self._wmats(w) if self.tw else [m.wramp(w)[:, j]*ph for ph in m.phs for j in range(m.nw)]
        if self.tw:
            with torch.no_grad(): self.WXa = [(Ex.conj().transpose(1, 2).contiguous(), Py.conj().contiguous()) for Ex, Py in self.WX]
    def _wmats(self, w):
        return [self.m.tw_mats(w, si, slice(self.p, self.p + self.w_)) for si in range(len(self.m.subs))]
    def psf(self, c):
        W = torch.einsum('nj,ljyx->nlyx', c, self.Zb); E = self.Ab[None]*torch.exp(1j*self.kl*W)
        F_ = torch.fft.fft(torch.fft.fft(E, n=2*self.h2, dim=-1), n=2*self.h2, dim=-2); I = (F_.real**2 + F_.imag**2)*self.t64
        return (self.al*I/I.sum(dim=(-2, -1), keepdim=True)).sum(1)                                          # (n, 64, 64), unit sum
    def mu(self, c, f, w=None):
        m = self.m; P_ = self.psf(c); h2 = self.h2
        big = torch.zeros(self.n, m.Hh, m.Wh, device=dev); big[:, :h2, :h2] = P_[:, :h2, :h2]; big[:, :h2, -h2:] = P_[:, :h2, h2:]
        big[:, -h2:, :h2] = P_[:, h2:, :h2]; big[:, -h2:, -h2:] = P_[:, h2:, h2:]
        M_ = self.K*torch.fft.rfft2(big); p, h, w_ = self.p, self.h, self.w_
        if self.tw:
            if w is None and os.environ.get('TWFN', '1') == '1':       # fixed warp (wavefront pass): hand-written adjoint
                ms = [TWApply.apply(M_, Ex, Py, *m.tw_Ey(si, slice(p, p + h)), ExH, PyC, 1.0/(m.Hg*m.Wg))
                      for si, ((Ex, Py), (ExH, PyC)) in enumerate(zip(self.WX, self.WXa))]
            else: ms = m.tw_forward(M_, self.WX if w is None else self._wmats(w), slice(p, p + h))
            return torch.stack(ms, 1)*f[:, None, None, None]
        if m.nw:
            if w is None: RP = self.WX
            else: R = m.wramp(w); RP = [R[:, j]*ph for ph in m.phs for j in range(m.nw)]
            ms = []
            for si in range(len(m.phs)):
                acc = 0
                for j in range(m.nw): acc = acc + torch.fft.irfft2(M_*RP[si*m.nw + j], s=(m.Hh, m.Wh))[:, p:p + h, p:p + w_]*m.WG[si][j, p:p + w_]
                ms.append(acc)
        else: ms = [torch.fft.irfft2(M_*ph, s=(m.Hh, m.Wh))[:, p:p + h, p:p + w_] for ph in m.phs]
        return torch.stack(ms, 1)*(0.25*f)[:, None, None, None]
    def nll(self, mu):
        """per-frame NLL (n,) float64, as nll_rows (fused value + gradient; NLLFUSE=0 for the plain autograd form)"""
        if os.environ.get('NLLFUSE', '1') == '1': return NLLFused.apply(mu, self.A1, self.A0, self.isd, self.pos)
        return torch.where(self.pos, 0.5*((self.A1 - mu)*self.isd)**2, -torch.special.log_ndtr((self.A0 - mu)*self.isd)).double().sum(dim=(1, 2, 3))

def nll_rows(m, mu, b):
    """per-frame negative log-likelihood (n,) float64 (the summands of m.nll)"""
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    D = m.gsub(m.fr.D, b).float(); sd = m.gsub(m.fr.SD, b).float(); mm = mu - m.b
    r = (D + 0.5 - mm)/sd
    return torch.where(D >= 1, 0.5*r*r, -torch.special.log_ndtr((1 - mm)/sd)).double().sum(dim=tuple(range(1, mu.dim())))

def update_frames_rows(m, z, iters=30, bs=48, support=None, fit_f=True, frames=None, verbose=False, iters_L=10):
    """update_frames with the per-frame GPU L-BFGS (lbfgs_rows) instead of torch's batched L-BFGS: the same parameters, priors and passes
    (wavefront + flux, then warp, then smear), frame indices on the GPU, no host syncs inside a batch.  Independent per-frame priors only
    (no AR prior, pc 'none'); otherwise falls back to update_frames."""
    if getattr(m, 'rho', None) is not None or getattr(m, 'pc', 'none') != 'none' or m.mode != 'blind' or m.nsub != 1:
        return update_frames(m, z, iters, bs, support, fit_f, frames, verbose, iters_L)
    with torch.no_grad():
        x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x; X = torch.fft.rfft2(x)
        if m.qb: X = m.to_q(X)
    t0 = time.time(); frames = np.arange(m.fr.n) if frames is None else np.asarray(frames); sdv = m.cprior; Jm = m.c.shape[1]
    sw = sdv if (sdv is not None and os.environ.get('LBWHITE', '0') == '1') else torch.ones(Jm, device=dev)    # LBWHITE=1: wavefront in prior units
    for k in range(0, len(frames), bs):
        b = frames[k:k + bs]; bt = torch.as_tensor(b, device=dev); n = len(b)
        m_cache, m.cache = m.cache, None
        Lfix = m.L[bt].clone() if m.fit_smear else None; wfix = m.dw[bt].clone() if m.nw else None; cs = m.cs
        lf0 = torch.log(m.f[bt]); ev = FrameEval(m, X, bt, Lfix, wfix) if FrameEval.ok(m) else None
        def model(c, f, w, L=None):      # mu, per-frame NLL rows
            if ev is not None and L is None: mu = ev.mu(c, f, w); return ev.nll(mu)
            return nll_rows(m, m.predict(X, bt, c, f, Lfix if L is None else L, None, wfix if w is None else w), bt)
        def fun_c(th):
            th = th.detach().requires_grad_(True); u = th[:, :Jm]*sw; lf = th[:, Jm] if fit_f else lf0
            f_ = model(cs + u, torch.exp(lf), None)
            if sdv is not None: f_ = f_ + 0.5*((u/sdv)**2).sum(1).double()
            g_, = torch.autograd.grad(f_.sum(), th); return f_.detach(), g_
        th0 = torch.cat([(m.c[bt] - cs)/sw, lf0[:, None]], 1) if fit_f else (m.c[bt] - cs)/sw
        G0 = getattr(m, 'lb_gam', None); G0 = G0[bt] if G0 is not None else None
        th, fc, gc = lbfgs_rows(fun_c, th0, iters, gam0=G0[:, 0] if G0 is not None else None)
        if G0 is not None: m.lb_gam[bt, 0] = gc.float()
        with torch.no_grad():
            cfix = cs + th[:, :Jm]*sw; ffix = torch.exp(th[:, Jm]) if fit_f else torch.exp(lf0)
        if m.nw and getattr(m, 'fit_warp', True) and getattr(m, 'iters_w', 15) > 0:
            def fun_w(v):
                v = v.detach().requires_grad_(True); vv = v.view(n, m.nw, 2)
                f_ = model(cfix, ffix, m.v2w(vv)) + 0.5*(v**2).sum(1).double()
                g_, = torch.autograd.grad(f_.sum(), v); return f_.detach(), g_
            v, _, gw = lbfgs_rows(fun_w, m.w2v(wfix).reshape(n, -1), getattr(m, 'iters_w', 15), gam0=G0[:, 1] if G0 is not None else None,
                                  tol=float(os.environ.get('WTOL', 0.02)))
            if G0 is not None: m.lb_gam[bt, 1] = gw.float()
            with torch.no_grad(): wfix = m.v2w(v.view(n, m.nw, 2))
        if m.fit_smear and iters_L > 0:
            Lsd = getattr(m, 'Lprior_sd', None); Lc = m.Lc[bt] if getattr(m, 'Lc', None) is not None else torch.zeros_like(Lfix)
            def fun_L(Lv):
                Lv = Lv.detach().requires_grad_(True); f_ = model(cfix, ffix, wfix, Lv)
                if Lsd is not None: f_ = f_ + (0.5*torch.minimum(((Lv - Lc)**2).sum(1), ((Lv + Lc)**2).sum(1))/Lsd**2).double()
                g_, = torch.autograd.grad(f_.sum(), Lv); return f_.detach(), g_
            Lfix, _, _ = lbfgs_rows(fun_L, Lfix, iters_L)
        m.cache = m_cache
        with torch.no_grad():
            m.c[bt] = cfix; m.f[bt] = ffix
            if m.nw: m.dw[bt] = wfix
            if m.fit_smear and iters_L > 0: m.L[bt] = Lfix
    if getattr(m, 'gauge_tt', True):
        with torch.no_grad(): m.c[frames, :2] -= m.c[frames, :2].mean(0)
    if getattr(m, 'track_static', False):
        with torch.no_grad(): m.cs = m.c[frames].mean(0); m.cs[:2] = 0
    m.build_cache()
    if verbose: print(f'   frames (rows L-BFGS): {time.time() - t0:.0f}s', flush=True)

def update_frames(m, z, iters=30, bs=48, support=None, fit_f=True, frames=None, verbose=False, iters_L=10):
    """per-frame wavefronts (blind) and flux factors with the object fixed; batched L-BFGS.
    The wavefront is optimised in prior units, c = cs + cprior * u (well conditioned; the prior is 1/2 |u|^2).
    Prior on u: independent N(0, 1) per frame, or, if m.rho (per-mode lag-1 correlation) is set, an AR(1) process in time per mode:
    u_t | u_s ~ N(rho^(t-s) u_s, 1 - rho^(2(t-s))), t-s = frame-number gap (frames in time order).  Batches are contiguous in `frames`;
    a batch's neighbours outside it are held at their current values (Gauss-Seidel sweep).
    The smear vectors (if m.fit_smear) are then fitted in a separate L-BFGS pass (their gradients are ~1e3 x smaller than c's)."""
    with torch.no_grad():
        x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x; X = torch.fft.rfft2(x)
        if m.qb: X = m.to_q(X)
    t0 = time.time(); tot = 0; frames = np.arange(m.fr.n) if frames is None else np.asarray(frames)
    rho = getattr(m, 'rho', None); tnum = m.fr.idx; blind = m.mode == 'blind'
    sdv = m.cprior if (blind and m.cprior is not None) else None
    for k in range(0, len(frames), bs):
        b = frames[k:k + bs]
        m_cache, m.cache = m.cache, None
        prm = []
        Lfix = m.L[b].clone() if m.fit_smear else None
        pc = getattr(m, 'pc', 'none')
        if blind:
            if pc == 'jacobi':
                cv, cf = frame_curv(m, X, b, m.c[b], m.f[b], Lfix)
                sc_c = 1/torch.sqrt(cv + (1/sdv**2 if sdv is not None else 0)); sc_f = 1/torch.sqrt(cf + 1)
            elif pc == 'white': sc_c = sdv.expand(len(b), -1) if sdv is not None else torch.ones_like(m.c[b]); sc_f = torch.ones(len(b), device=dev)
            else: sc_c = torch.ones_like(m.c[b]); sc_f = torch.ones(len(b), device=dev)
            u = ((m.c[b] - m.cs)/sc_c).clone().requires_grad_(True); prm.append(u)
            if m.nsub == 2: ud = (m.d[b]/m.dprior).clone().requires_grad_(True); prm.append(ud)
        else: sc_f = torch.ones(len(b), device=dev)
        lf = (torch.log(m.f[b])/sc_f).clone().requires_grad_(True)
        if fit_f: prm.append(lf)
        wv = m.w2v(m.dw[b]).clone() if m.nw else None      # warp shifts in prior units (fitted in their own pass below)
        if blind and sdv is not None and rho is not None:
            prev = frames[k - 1] if k > 0 else None; nxt = frames[k + bs] if k + bs < len(frames) else None
            tb = torch.as_tensor(tnum[b], device=dev, dtype=torch.float32); gaps = tb[1:] - tb[:-1]
            uprev = ((m.c[prev] - m.cs)/sdv) if prev is not None else None; unext = ((m.c[nxt] - m.cs)/sdv) if nxt is not None else None
            gprev = torch.tensor([float(tnum[b[0]] - tnum[prev])], device=dev) if prev is not None else None
            gnext = torch.tensor([float(tnum[nxt] - tnum[b[-1]])], device=dev) if nxt is not None else None
        def cof(u): return m.cs + sc_c*u
        def prior(u):
            if sdv is None: return 0
            w = sc_c*u/sdv                                    # (c - cs) in prior units
            if rho is None: return 0.5*(w**2).sum()
            def ar(a, bb, g): rg = rho[None]**g[:, None]; return 0.5*(((bb - rg*a)**2)/(1 - rg**2).clamp(min=1e-4)).sum()
            P_ = ar(w[:-1], w[1:], gaps)
            P_ = P_ + (ar(uprev[None], w[:1], gprev) if uprev is not None else 0.5*(w[0]**2).sum())
            if unext is not None: P_ = P_ + ar(w[-1:], unext[None], gnext)
            return P_
        def closure():
            opt.zero_grad()
            dd = m.dprior*ud if (blind and m.nsub == 2) else None
            mu = m.predict(X, b, cof(u) if blind else None, torch.exp(lf*sc_f), Lfix, dd, m.v2w(wv) if m.nw else None); L = m.nll(mu, b)
            if blind: L = L + prior(u) + (0.5*(ud**2).sum() if m.nsub == 2 else 0)
            L.backward(); return L
        opt = torch.optim.LBFGS(prm, lr=1, max_iter=iters, history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-14)
        L = opt.step(closure)
        if m.nw and getattr(m, 'fit_warp', True) and getattr(m, 'iters_w', 15) > 0:
            # warp shifts in a separate pass (their gradients are orders of magnitude below the wavefronts'); wavefronts, flux, smear fixed
            wv = wv.requires_grad_(True); cfw = cof(u).detach() if blind else None; ffw = torch.exp(lf*sc_f).detach()
            dfw = (m.dprior*ud).detach() if (blind and m.nsub == 2) else None
            def closure_w():
                optW.zero_grad(); L_ = m.nll(m.predict(X, b, cfw, ffw, Lfix, dfw, m.v2w(wv)), b) + 0.5*(wv**2).sum(); L_.backward(); return L_
            optW = torch.optim.LBFGS([wv], lr=1, max_iter=getattr(m, 'iters_w', 15), history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-14)
            optW.step(closure_w); wv = wv.detach()
        if m.fit_smear and iters_L > 0:
            Lv = Lfix.clone().requires_grad_(True); cfix = cof(u).detach() if blind else None; ffix = torch.exp(lf*sc_f).detach()
            dfix = (m.dprior*ud).detach() if (blind and m.nsub == 2) else None; wfix = m.v2w(wv).detach() if m.nw else None
            Lsd = getattr(m, 'Lprior_sd', None); Lc = m.Lc[b] if getattr(m, 'Lc', None) is not None else torch.zeros_like(Lv)
            def closure_L():
                optL.zero_grad(); L_ = m.nll(m.predict(X, b, cfix, ffix, Lv, dfix, wfix), b)
                if Lsd is not None:      # Gaussian prior on the smear vector about Lc (sign-symmetric model: both +-Lc allowed)
                    L_ = L_ + 0.5*(torch.minimum(((Lv - Lc)**2).sum(1), ((Lv + Lc)**2).sum(1))/Lsd**2).sum()
                L_.backward(); return L_
            optL = torch.optim.LBFGS([Lv], lr=1, max_iter=iters_L, history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-14)
            L = optL.step(closure_L)
        tot += float(L); m.cache = m_cache
        with torch.no_grad():
            if blind: m.c[b] = cof(u).detach()
            if blind and m.nsub == 2: m.d[b] = (m.dprior*ud).detach()
            m.f[b] = torch.exp((lf*sc_f).detach())
            if m.nw: m.dw[b] = m.v2w(wv).detach()
            if m.fit_smear and iters_L > 0: m.L[b] = Lv.detach()
    if m.mode == 'blind' and getattr(m, 'gauge_tt', True):
        with torch.no_grad(): m.c[frames, :2] -= m.c[frames, :2].mean(0)
    if m.mode == 'blind' and getattr(m, 'track_static', False):
        with torch.no_grad(): m.cs = m.c[frames].mean(0); m.cs[:2] = 0
    m.build_cache()
    if verbose: print(f'   frames: L {tot:.1f}  {time.time() - t0:.0f}s', flush=True)

def radial_to_grid(prof_M, Hg, Wg):
    """isotropic interpolation of an (M, M) origin-at-0 frequency-grid array onto the rfft grid of (Hg, Wg)"""
    M = prof_M.shape[0]; kr = np.hypot(np.fft.fftfreq(M)[:, None], np.fft.fftfreq(M)[None, :]); bins = np.arange(0, 0.71, 1/M)
    idx = np.digitize(kr.ravel(), bins); prof = np.array([prof_M.ravel()[idx == i].mean() if (idx == i).any() else np.nan for i in range(1, len(bins))])
    bc = (bins[1:] + bins[:-1])/2; ok = ~np.isnan(prof); krg = np.hypot(np.fft.fftfreq(Hg)[:, None], np.fft.rfftfreq(Wg)[None, :])
    return torch.as_tensor(np.interp(krg, bc[ok], prof[ok]), device=dev, dtype=torch.complex64)

def otf_from_psf(K, Hg, Wg):
    """(M, M) origin-at-0 PSF -> rfft OTF on (Hg, Wg)"""
    k = torch.as_tensor(K, device=dev, dtype=f32); k = k/k.sum(); return torch.fft.rfft2(embed(k[None], Hg, Wg))[0]

# ---------------- fast object step: exact sufficient statistics + EM for censored / unobserved pixels ----------------
def gmask_grid(m):
    """G-site mask on the whole padded grid (same Bayer parity as the window)"""
    gy, gx = np.indices((m.Hg, m.Wg)); return torch.as_tensor(((gy - m.P + m.fr.y0 + gx - m.P + m.fr.x0) % 2 == 0), device=dev, dtype=f32)

def suff_stats(m, z, frames, bs=48, support=None):
    """E-step and accumulation for the complete-data quadratic: on the G sites of the whole grid,
         y = d + 0.5 + b                      observed (d >= 1, inside the window)
         y = E[y | y < 1 + b] = mu - sd phi(a)/Phi(a), a = (1 + b - mu)/sd     censored (d = 0)
         y = mu                               outside the window (unobserved; sky)
       Because the G sites form a quincunx and every OTF vanishes beyond |k| ~ 0.22 cycles/px,
       sum_i ||M (y_i - H_i x)||^2 = const - <x, sum H_i^T (2 M y_i)> + 1/2 <x, sum H_i^T H_i x>  exactly ->
       A(k) = sum_i conj(H_i) FFT(2 M y_i),  B(k) = sum_i |H_i|^2   (H_i includes flux, pixel box, sub-pixel offset)."""
    if m.qb: return suff_stats_q(m, z, frames, bs, support)
    MG = gmask_grid(m); P, H, W = m.P, m.fr.H, m.fr.W
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    if m.cache is None: m.build_cache()
    with torch.no_grad():
        x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x; X = torch.fft.rfft2(x)
        A = torch.zeros(m.Hg, m.Wg//2 + 1, dtype=torch.complex128, device=dev); B = torch.zeros(m.Hg, m.Wg//2 + 1, dtype=torch.float64, device=dev)
        for k in range(0, len(frames), bs):
            b = frames[k:k + bs]; O = m.cache[b]*m.f[b][:, None, None]
            mu = torch.fft.irfft2(X[None]*O, s=(m.Hg, m.Wg)); y = mu.clone()
            D = m.fr.D[b].float(); sd = m.fr.SD[b].float(); mw = mu[:, P:P + H, P:P + W]
            a = (1 + m.b - mw)/sd; ycen = mw - sd*torch.exp(-0.5*a*a - 0.5*math.log(2*math.pi) - torch.special.log_ndtr(a))
            y[:, P:P + H, P:P + W] = torch.where(D >= 1, D + 0.5 + m.b, ycen)
            Y = torch.fft.rfft2(2*MG*y)
            A += (torch.conj(O)*Y).sum(0).to(torch.complex128); B += (O.abs()**2).sum(0).double()
    return A, B

def suff_stats_q(m, z, frames, bs=96, support=None):
    """suff_stats on the quarter band: the model and the completed data live on the two G-site sub-lattices of the whole grid
    (half-size grids); FFT(2 M y) in the band = 2 [FFT(y_ee) + conj(ph1) FFT(y_oo)].  Returns full-grid A, B (zero outside the band).
    m.hsplit = s0^2 (optional): heteroscedastic EM by variance splitting.  Each pixel's noise (variance sd^2 >= s0^2) is split into a
    uniform part (s0^2) and the rest; the complete data are y_c = mu + (s0^2/sd^2)(y - mu) (censored: E[y | censored] in place of y),
    so the uniform-weight M-step with sig2 = s0^2 has the per-pixel-weighted likelihood's fixed point (sky pixels then weigh
    ~(gain signal + read^2)/read^2 times more than planet pixels, as they should)."""
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    if m.cache is None: m.build_cache()
    p, h, w = m.P//2, m.fr.H//2, m.fr.W//2
    with torch.no_grad():
        x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x; Xq = m.to_q(torch.fft.rfft2(x))
        A = torch.zeros(m.Hh, m.qcols, dtype=torch.complex128, device=dev); B = torch.zeros(m.Hh, m.qcols, dtype=torch.float64, device=dev)
        for k in range(0, len(frames), bs):
            b = frames[k:k + bs]; O = m.cache[b]*m.f[b][:, None, None]; M_ = Xq[None]*O
            Ys = 0; tw = m.nw and m.wtrue; twf = m.tw_fourier(); R = m.wramp(m.dw[b]) if (m.nw and not tw) else None; img = m.full_from_q(M_) if (tw and not twf) else None; yts = []
            yf = m.tw_forward(M_, [m.tw_mats(m.dw[b], si, slice(0, m.Wh)) for si in range(len(m.subs))], slice(0, m.Hh)) if twf else None
            for si, ((sy, sx), ph) in enumerate(zip(m.subs, m.phs)):
                if twf: y = yf[si]
                elif tw: y = m.tw_sample(img, m.dw[b], si)
                elif m.nw: y = sum(torch.fft.irfft2(M_*R[:, j]*ph, s=(m.Hh, m.Wh))*m.WG[si][j] for j in range(m.nw))*0.25
                else: y = torch.fft.irfft2(M_*ph, s=(m.Hh, m.Wh))*0.25           # model on the whole sub-lattice
                D = m.fr.D[b][:, sy::2, sx::2].float(); sd = m.fr.SD[b][:, sy::2, sx::2].float(); mw = y[:, p:p + h, p:p + w]
                a = (1 + m.b - mw)/sd; ycen = mw - sd*torch.exp(-0.5*a*a - 0.5*math.log(2*math.pi) - torch.special.log_ndtr(a))
                cr = float(os.environ.get('CENRELAX', 1))
                if cr != 1: ycen = mw + cr*(ycen - mw)          # CENRELAX: over-relaxed E-step for censored pixels (EM barely moves a clipped sky)
                yc = torch.where(D >= 1, D + 0.5 + m.b, ycen)
                hs = getattr(m, 'hsplit', None)
                if hs: yc = mw + torch.clamp(hs/(sd*sd), max=1.0)*(yc - mw)     # variance-splitting EM: complete data with uniform variance hs
                y[:, p:p + h, p:p + w] = yc
                if tw: yts.append(y)
                elif m.nw: Ys = Ys + sum(torch.fft.rfft2(y*m.WG[si][j])*torch.conj(R[:, j]) for j in range(m.nw))*torch.conj(ph)   # adjoint warp
                else: Ys = Ys + torch.fft.rfft2(y)*torch.conj(ph)
            if twf: Ys = m.tw_adjoint_f(yts, m.dw[b])                             # displaced DFT (adjoint of the Fourier warp + sampling)
            elif tw: Ys = m.to_q(torch.fft.rfft2(m.tw_adjoint(yts, m.dw[b])))      # exact adjoint of the true warp + sub-lattice sampling
            A += (torch.conj(O)*((4/len(m.subs))*Ys)).sum(0).to(torch.complex128); B += (O.abs()**2).sum(0).double()
    return m.from_q(A), m.from_q(B)

def solve_object_stats(m, A, B, z0, lam, eps=0.3, iters=1500, sig2=None, support=None, verbose=False):
    """M-step: x = softplus(z) minimising (1/(2 sig2 N)) sum_k w_k [B|X|^2/2 - Re(X* A)] + lam * Charbonnier(x)
    (same units as the per-frame likelihood: lam is comparable to update_object's)"""
    Nn = m.Hg*m.Wg; wk = torch.full((m.Wg//2 + 1,), 2.0, device=dev, dtype=torch.float64); wk[0] = 1
    if m.Wg % 2 == 0: wk[-1] = 1
    if sig2 is None:      # typical noise variance on the planet (G sites with signal), not the clipped sky
        if getattr(m, 'sig2', None) is None:
            sdv = m.fr.SD[:min(m.fr.n, 64)].float()**2; dv = m.fr.D[:min(m.fr.n, 64)].float(); msk = (dv >= 8) & m.fr.G[None]
            m.sig2 = float(sdv[msk].median())
        sig2 = m.sig2
    Bf = (B*wk/(2*sig2*Nn)); Af = (A*wk/(2*sig2*Nn))
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([z], lr=1, max_iter=iters, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=0, tolerance_change=0)
    sc = None
    def closure():
        nonlocal sc
        opt.zero_grad(); x = sp(torch.clamp(z, min=-12)); x = x*support if support is not None else x
        X = torch.fft.rfft2(x).to(torch.complex128)
        L = (0.5*Bf*(X.real**2 + X.imag**2) - (X.real*Af.real + X.imag*Af.imag)).sum() + lam*charb(x, eps)
        if sc is None: sc = 1e4/float(B.sum()/(2*sig2*Nn))      # fixed scale (does not depend on the start point)
        L = L*sc; L.backward(); return L
    t0 = time.time(); L0 = float(closure()); opt.step(closure)
    if verbose: print(f'   object(stats): L {L0:.6f} -> {float(closure()):.6f}  evals {opt.state[opt._params[0]].get("func_evals", 0)}  {time.time() - t0:.1f}s', flush=True)
    return z.detach()

def update_object_em(m, z, lam, frames=None, em=6, iters=800, eps=0.3, support=None, verbose=False):
    """EM: E-step (suff_stats with the current x) and M-step (solve_object_stats), em times"""
    frames = np.arange(m.fr.n) if frames is None else np.asarray(frames)
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    for it in range(em):
        A, B = suff_stats(m, z, frames, support=support); z = solve_object_stats(m, A, B, z, lam, eps=eps, iters=iters, support=support, verbose=verbose)
    return z

def solve_object_admm(m, A, B, x0, lam, eps=0.3, iters=300, sig2=None, rho=None, verbose=False, tol=1e-5, support=None):
    """ADMM for  min_x (1/(2 sig2)) [1/2 <x, C_B x> - <x, a>] + lam sum sqrt(|Dx|^2 + eps^2) - eps,  x >= 0
    (a = irfft2(A), C_B = circulant with eigenvalues B; D = periodic forward differences).  support (0/1 tensor, optional): also x = 0 outside it.
    Splits v = Dx (Charbonnier prox by Newton on |v|) and w = x (projection); the x-step is diagonal in Fourier space.
    Same objective as solve_object_stats (same lam units) but convex-convergent and independent of the start. Returns x (>= 0)."""
    if os.environ.get('ADMMFAST', '1') == '1':      # same algorithm restructured for the GPU (~4x faster; results equal to ~1e-5 of peak)
        return solve_object_admm_fast(m, A, B, x0, lam, eps, iters, sig2, rho, verbose, tol, support)
    Hg, Wg = m.Hg, m.Wg
    dt = torch.float64 if int(os.environ.get('ADMM64', 1)) else torch.float32; ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if sig2 is None:
        if getattr(m, 'sig2', None) is None:
            sdv = m.fr.SD[:min(m.fr.n, 64)].float()**2; dv = m.fr.D[:min(m.fr.n, 64)].float(); msk = (dv >= 8) & m.fr.G[None]
            m.sig2 = float(sdv[msk].median())
        sig2 = m.sig2
    ky = torch.fft.fftfreq(Hg, device=dev, dtype=torch.float64)[:, None]; kx = torch.fft.rfftfreq(Wg, device=dev, dtype=torch.float64)[None, :]
    Dy = (torch.exp(2j*math.pi*ky) - 1).to(ct); Dx = (torch.exp(2j*math.pi*kx) - 1).to(ct); DD = (Dy.abs()**2 + Dx.abs()**2)
    Bq = (B.double()/(2*sig2)).to(dt); Aq = (A.to(torch.complex128)/(2*sig2)).to(ct)
    rv = lam/eps if rho is None else rho; rw = rv
    x = x0.to(dt).clone(); X = torch.fft.rfft2(x)
    def grad(x): return torch.roll(x, -1, 0) - x, torch.roll(x, -1, 1) - x
    gy, gx = grad(x); vy, vx = gy.clone(), gx.clone(); uy = torch.zeros_like(x); ux = torch.zeros_like(x); w = x.clamp(min=0); uw = torch.zeros_like(x)
    st = getattr(m, '_admm', None)
    if st is not None and st['lam'] == lam and st['uy'].shape == x.shape:      # warm start: previous splitting variables and duals
        vy, vx, uy, ux, uw, rv, rw = [st[k].to(dt).clone() if torch.is_tensor(st[k]) else st[k] for k in ('vy', 'vx', 'uy', 'ux', 'uw', 'rv', 'rw')]
    def obj(x):
        X = torch.fft.rfft2(x); wk = torch.full((Wg//2 + 1,), 2.0, device=dev, dtype=dt); wk[0] = 1
        if Wg % 2 == 0: wk[-1] = 1
        Qd = ((0.5*Bq*(X.abs()**2) - (X.conj()*Aq).real)*wk).sum()/(Hg*Wg)
        gy, gx = grad(x); return float(Qd + lam*(torch.sqrt(gy**2 + gx**2 + eps*eps) - eps).sum())
    NOPOS = int(os.environ.get('NOPOS', 0))          # NOPOS=1: no positivity (the clipped sky's noise is not rectified into a glow)
    t0 = time.time(); f0 = obj(w); fprev = f0
    for it in range(iters):
        rhs = Aq + rv*(torch.conj(Dy)*torch.fft.rfft2(vy - uy) + torch.conj(Dx)*torch.fft.rfft2(vx - ux)) + rw*torch.fft.rfft2(w - uw)
        X = rhs/(Bq + rv*DD + rw); x = torch.fft.irfft2(X, s=(Hg, Wg))
        gy, gx = grad(x); ty, tx = gy + uy, gx + ux; tn = torch.sqrt(ty*ty + tx*tx); kap = lam/rv
        s = torch.clamp(tn - kap, min=0)
        for _ in range(8):
            q = torch.sqrt(s*s + eps*eps); g = s + kap*s/q - tn; s = torch.clamp(s - g/(1 + kap*eps*eps/q**3), min=0)
        s = torch.minimum(s, tn); sc_ = s/torch.clamp(tn, min=1e-30); vyo, vxo, wo = vy, vx, w
        vy, vx = ty*sc_, tx*sc_; w = (x + uw) if NOPOS else torch.clamp(x + uw, min=0)
        if support is not None: w = w*support          # optional support constraint: x = 0 outside (projection onto {x >= 0, supp x in S})
        uy += gy - vy; ux += gx - vx; uw += x - w
        if it % 10 == 9:          # residual balancing (Boyd et al. 2011, 3.4.1); scaled duals rescale with rho
            rp = torch.sqrt(((gy - vy)**2 + (gx - vx)**2).sum() + ((x - w)**2).sum())
            rd = torch.sqrt((rv*(grad(vy - vyo)[0])**2).sum()*0 + (rv**2)*(((vy - vyo)**2 + (vx - vxo)**2).sum()) + (rw**2)*((w - wo)**2).sum())
            fac = 2.0 if rp > 10*rd else (0.5 if rd > 10*rp else 1.0)
            if fac != 1.0: rv *= fac; rw *= fac; uy /= fac; ux /= fac; uw /= fac
        if it % 50 == 49:
            f = obj(w)
            if abs(fprev - f) < tol*abs(f): break
            fprev = f
    m._admm = dict(vy=vy, vx=vx, uy=uy, ux=ux, uw=uw, rv=rv, rw=rw, lam=lam)
    if verbose: print(f'   object(admm): F {f0:.10g} -> {obj(w):.10g}  its {it + 1}  rho {rv:.3g}  {time.time() - t0:.1f}s', flush=True)
    return w.float()

_ADMM_K = {}
def _admm_kernels():
    """fused element-wise steps of solve_object_admm_fast (torch.compile when it works, else eager)"""
    if 'k' in _ADMM_K: return _ADMM_K['k']
    def rhs_real(vy, vx, uy, ux, w, uw, rv, rw):
        # rv (D^T(v - u)) + rw (w - uw) in real space: conj(D) F(a) = F(D^T a), D^T a = roll(a, +1) - a  (one FFT instead of three)
        ay = vy - uy; ax = vx - ux
        return rv*((torch.roll(ay, 1, -2) - ay) + (torch.roll(ax, 1, -1) - ax)) + rw*(w - uw)
    def prox(x, uy, ux, uw, rv, kap, eps, nopos: bool):
        gy = torch.roll(x, -1, -2) - x; gx = torch.roll(x, -1, -1) - x; ty = gy + uy; tx = gx + ux; tn = torch.sqrt(ty*ty + tx*tx)
        # Charbonnier prox of |v| by Newton in float32 (FP64 transcendentals run at 1/64 rate on GeForce GPUs; |v| to ~1e-7 relative)
        tn32 = tn.float(); k32 = kap.float(); s = torch.clamp(tn32 - k32, min=0)
        for _ in range(8):
            q = torch.sqrt(s*s + eps*eps); g = s + k32*s/q - tn32; s = torch.clamp(s - g/(1 + k32*eps*eps/q**3), min=0)
        s = torch.minimum(s.to(tn.dtype), tn); sc_ = s/torch.clamp(tn, min=1e-30); vy = ty*sc_; vx = tx*sc_
        w = (x + uw) if nopos else torch.clamp(x + uw, min=0)
        return vy, vx, w, uy + gy - vy, ux + gx - vx, gy, gx
    k = (rhs_real, prox)
    if os.environ.get('ADMMCOMPILE', '1') == '1':
        try:
            cr, cp = torch.compile(rhs_real, dynamic=False), torch.compile(prox, dynamic=False); st_ = {'ok': True}
            def safe(fc, fe):            # compilation is lazy: fall back to eager for good if a compiled call fails
                def f(*a):
                    if st_['ok']:
                        try: return fc(*a)
                        except Exception as e: st_['ok'] = False; print(f'   (admm: compiled kernel failed ({type(e).__name__}); eager)', flush=True)
                    return fe(*a)
                return f
            k = (safe(cr, rhs_real), safe(cp, prox))
        except Exception as e: print(f'   (admm: torch.compile unavailable: {e}; eager)', flush=True)
    _ADMM_K['k'] = k; return k

def solve_object_admm_fast(m, A, B, x0, lam, eps=0.3, iters=300, sig2=None, rho=None, verbose=False, tol=1e-5, support=None):
    """solve_object_admm (same problem, splitting, residual balancing every 10 iterations and stopping test every 50), restructured for
    the GPU: the three forward FFTs of the x-step folded into one (D^T in real space), the element-wise prox/dual steps fused
    (torch.compile), the penalty parameters kept on the GPU (no host sync in the balancing).  float64 as the original (ADMM64)."""
    Hg, Wg = m.Hg, m.Wg
    dt = torch.float64 if int(os.environ.get('ADMM64', 1)) else torch.float32; ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if sig2 is None:
        if getattr(m, 'sig2', None) is None:
            sdv = m.fr.SD[:min(m.fr.n, 64)].float()**2; dv = m.fr.D[:min(m.fr.n, 64)].float(); msk = (dv >= 8) & m.fr.G[None]
            m.sig2 = float(sdv[msk].median())
        sig2 = m.sig2
    ky = torch.fft.fftfreq(Hg, device=dev, dtype=torch.float64)[:, None]; kx = torch.fft.rfftfreq(Wg, device=dev, dtype=torch.float64)[None, :]
    Dy = (torch.exp(2j*math.pi*ky) - 1).to(ct); Dx = (torch.exp(2j*math.pi*kx) - 1).to(ct); DD = (Dy.abs()**2 + Dx.abs()**2).to(dt)
    Bq = (B.double()/(2*sig2)).to(dt); Aq = (A.to(torch.complex128)/(2*sig2)).to(ct)
    rv0 = lam/eps if rho is None else rho
    rv = torch.tensor(rv0, device=dev, dtype=dt); rw = rv.clone()
    x = x0.to(dt).clone()
    def grad(x): return torch.roll(x, -1, 0) - x, torch.roll(x, -1, 1) - x
    gy, gx = grad(x); vy, vx = gy.clone(), gx.clone(); uy = torch.zeros_like(x); ux = torch.zeros_like(x); w = x.clamp(min=0); uw = torch.zeros_like(x)
    st = getattr(m, '_admm', None)
    if st is not None and st['lam'] == lam and st['uy'].shape == x.shape:      # warm start: previous splitting variables and duals
        vy, vx, uy, ux, uw = [st[k].to(dt).clone() for k in ('vy', 'vx', 'uy', 'ux', 'uw')]
        rv = torch.as_tensor(st['rv'], device=dev, dtype=dt).clone(); rw = torch.as_tensor(st['rw'], device=dev, dtype=dt).clone()
    wk = torch.full((Wg//2 + 1,), 2.0, device=dev, dtype=dt); wk[0] = 1
    if Wg % 2 == 0: wk[-1] = 1
    def obj(x):
        X = torch.fft.rfft2(x); Qd = ((0.5*Bq*(X.abs()**2) - (X.conj()*Aq).real)*wk).sum()/(Hg*Wg)
        gy, gx = grad(x); return float(Qd + lam*(torch.sqrt(gy**2 + gx**2 + eps*eps) - eps).sum())
    NOPOS = bool(int(os.environ.get('NOPOS', 0))); rhs_real, prox = _admm_kernels()
    t0 = time.time(); f0 = obj(w); fprev = f0; two = torch.tensor(2.0, device=dev, dtype=dt); half = torch.tensor(0.5, device=dev, dtype=dt); one = torch.ones((), device=dev, dtype=dt)
    for it in range(iters):
        X = (Aq + torch.fft.rfft2(rhs_real(vy, vx, uy, ux, w, uw, rv, rw)))/(Bq + rv*DD + rw); x = torch.fft.irfft2(X, s=(Hg, Wg))
        vyo, vxo, wo = vy, vx, w
        vy, vx, w, uy, ux, gy, gx = prox(x, uy, ux, uw, rv, lam/rv, eps, NOPOS)
        if support is not None: w = w*support
        uw = uw + x - w
        if it % 10 == 9:          # residual balancing (Boyd et al. 2011, 3.4.1) on the GPU
            rp = torch.sqrt(((gy - vy)**2 + (gx - vx)**2).sum() + ((x - w)**2).sum())
            rd = torch.sqrt((rv**2)*(((vy - vyo)**2 + (vx - vxo)**2).sum()) + (rw**2)*((w - wo)**2).sum())
            fac = torch.where(rp > 10*rd, two, torch.where(rd > 10*rp, half, one))
            rv = rv*fac; rw = rw*fac; uy = uy/fac; ux = ux/fac; uw = uw/fac
        if it % 50 == 49:
            f = obj(w)
            if abs(fprev - f) < tol*abs(f): break
            fprev = f
    m._admm = dict(vy=vy, vx=vx, uy=uy, ux=ux, uw=uw, rv=rv, rw=rw, lam=lam)
    if verbose: print(f'   object(admm-fast): F {f0:.10g} -> {obj(w):.10g}  its {it + 1}  rho {float(rv):.3g}  {time.time() - t0:.1f}s', flush=True)
    return w.float()

def solve_object_admm_batch(Hg, Wg, A, B, x0, lams, sig2, eps=0.3, iters=300, support=None):
    """solve_object_admm_fast for a batch of independent problems at once (e.g. all / even / odd at one lambda, or several lambdas):
    A (b, Hg, Wg//2+1), B (b, ...) real, x0 (b, Hg, Wg), lams (b,).  Cold start, fixed iteration count (tol = 0), per-problem residual
    balancing; float64 as the single solver.  support (Hg, Wg) 0/1, optional: also x = 0 outside it (as solve_object_admm_fast).
    Returns x (b, Hg, Wg) float32."""
    dt = torch.float64; ct = torch.complex128; nb = A.shape[0]
    ky = torch.fft.fftfreq(Hg, device=dev, dtype=dt)[:, None]; kx = torch.fft.rfftfreq(Wg, device=dev, dtype=dt)[None, :]
    Dy = torch.exp(2j*math.pi*ky) - 1; Dx = torch.exp(2j*math.pi*kx) - 1; DD = (Dy.abs()**2 + Dx.abs()**2).to(dt)
    Bq = (B.double()/(2*sig2)).to(dt); Aq = (A.to(ct)/(2*sig2))
    lam = torch.as_tensor(lams, device=dev, dtype=dt).reshape(nb, 1, 1); rv = lam/eps; rw = rv.clone()
    x = x0.to(dt).clone(); vy = torch.roll(x, -1, -2) - x; vx = torch.roll(x, -1, -1) - x
    uy = torch.zeros_like(x); ux = torch.zeros_like(x); w = x.clamp(min=0); uw = torch.zeros_like(x)
    if support is not None: support = support.to(dt); w = w*support
    NOPOS = bool(int(os.environ.get('NOPOS', 0))); rhs_real, prox = _admm_kernels()
    two = torch.tensor(2.0, device=dev, dtype=dt); half = torch.tensor(0.5, device=dev, dtype=dt); one = torch.ones((), device=dev, dtype=dt)
    for it in range(iters):
        X = (Aq + torch.fft.rfft2(rhs_real(vy, vx, uy, ux, w, uw, rv, rw)))/(Bq + rv*DD + rw); x = torch.fft.irfft2(X, s=(Hg, Wg))
        vyo, vxo, wo = vy, vx, w
        vy, vx, w, uy, ux, gy, gx = prox(x, uy, ux, uw, rv, lam/rv, eps, NOPOS)
        if support is not None: w = w*support
        uw = uw + x - w
        if it % 10 == 9:
            rp = torch.sqrt(((gy - vy)**2 + (gx - vx)**2).sum((-2, -1)) + ((x - w)**2).sum((-2, -1)))[:, None, None]
            rd = torch.sqrt((rv[:, 0, 0]**2)*(((vy - vyo)**2 + (vx - vxo)**2).sum((-2, -1))) + (rw[:, 0, 0]**2)*((w - wo)**2).sum((-2, -1)))[:, None, None]
            fac = torch.where(rp > 10*rd, two, torch.where(rd > 10*rp, half, one))
            rv = rv*fac; rw = rw*fac; uy = uy/fac; ux = ux/fac; uw = uw/fac
    return w.float()

def x2z(x): xc = torch.clamp(x, min=1e-5); return xc + torch.log(-torch.expm1(-xc))

def warp_env_from_run(Z):
    """a run's warp model, as mfbd_ms.py stores it (wmode, winterp, wbasis), into the environment Model.set_warp and the warp code read,
    so that statistics rebuilt from the run's node shifts use the same warp as the fit"""
    if 'wmode' in Z.files: os.environ['WARPMODE'] = str(Z['wmode'])
    os.environ['WARPINTERP'] = str(Z['winterp']) if 'winterp' in Z.files else 'bicubic'      # runs before 'winterp' was stored: bicubic
    os.environ['WARPBASIS'] = str(Z['wbasis']) if 'wbasis' in Z.files else 'hat'             # runs before 'wbasis' was stored: hat

def update_object_em_admm(m, z, lam, frames=None, em=3, iters=2000, eps=0.3, verbose=False):
    frames = np.arange(m.fr.n) if frames is None else np.asarray(frames)
    if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
    x = sp(torch.clamp(z, min=-12))
    for it in range(em):
        A, B = suff_stats(m, x2z(x), frames); x = solve_object_admm(m, A, B, x, lam, eps=eps, iters=iters, verbose=verbose, tol=0)
    return x2z(x)

def _sig2(m):
    if getattr(m, 'sig2', None) is None:
        if m.fr.SD is None: m.fr.make_sd(m.g, m.read, m.b)
        sdv = m.fr.SD[:min(m.fr.n, 64)].float()**2; dv = m.fr.D[:min(m.fr.n, 64)].float(); msk = (dv >= 8) & m.fr.G[None]
        m.sig2 = float(sdv[msk].median())
    return m.sig2

def object_objective(m, A, B, x, lam, eps=0.3, sig2=None, mu=None):
    """the M-step objective in double: data quadratic + lam*Charbonnier (+ exterior positivity penalty if mu)"""
    sig2 = _sig2(m) if sig2 is None else sig2; Hg, Wg = m.Hg, m.Wg; x = x.double()
    X = torch.fft.rfft2(x); wk = torch.full((Wg//2 + 1,), 2.0, device=dev, dtype=torch.float64); wk[0] = 1
    if Wg % 2 == 0: wk[-1] = 1
    Q = ((0.5*B.double()*(X.real**2 + X.imag**2) - (X.real*A.real.double() + X.imag*A.imag.double()))*wk).sum()/(2*sig2*Hg*Wg)
    gy = torch.roll(x, -1, 0) - x; gx = torch.roll(x, -1, 1) - x
    F = Q + lam*(torch.sqrt(gy**2 + gx**2 + eps*eps) - eps).sum()
    if mu is not None: F = F + 0.5*mu*(torch.clamp(x, max=0)**2).sum()
    return F

def solve_object_pl(m, A, B, x0, lam, eps=0.3, iters=400, sig2=None, mu=None, verbose=False):
    """preconditioned L-BFGS on u, x = x0 + C_P u with P(k) = (B/(2 sig2) + (lam/eps) |D(k)|^2 + delta)^(-1/2):
    the Hessian in u is ~identity in flat regions, so the weak high frequencies converge as fast as the low ones.
    Positivity by an exterior quadratic penalty mu/2 sum min(x,0)^2 (mu default = 10x the largest data curvature). Returns x."""
    sig2 = _sig2(m) if sig2 is None else sig2; Hg, Wg = m.Hg, m.Wg
    ky = torch.fft.fftfreq(Hg, device=dev, dtype=torch.float64)[:, None]; kx = torch.fft.rfftfreq(Wg, device=dev, dtype=torch.float64)[None, :]
    DD = (torch.exp(2j*math.pi*ky) - 1).abs()**2 + (torch.exp(2j*math.pi*kx) - 1).abs()**2
    Bq = B.double()/(2*sig2); mu = 10*float(Bq.max()) if mu is None else mu
    Pk = 1/torch.sqrt(Bq + (lam/eps)*DD + 1e-3*float(Bq.max()))
    x0d = x0.double(); u = torch.zeros_like(x0d, requires_grad=True)
    def xof(u): return x0d + torch.fft.irfft2(torch.fft.rfft2(u)*Pk, s=(Hg, Wg))
    opt = torch.optim.LBFGS([u], lr=1, max_iter=iters, history_size=30, line_search_fn='strong_wolfe', tolerance_grad=0, tolerance_change=0)
    def closure():
        opt.zero_grad(); F = object_objective(m, A, B, xof(u), lam, eps, sig2, mu); F.backward(); return F
    t0 = time.time(); F0 = float(closure()); opt.step(closure)
    with torch.no_grad(): x = xof(u)
    if verbose: print(f'   object(pl): F {F0:.10g} -> {float(object_objective(m, A, B, x, lam, eps, sig2, mu)):.10g}  evals {opt.state[opt._params[0]].get("func_evals", 0)}  neg {float(torch.clamp(x, max=0).abs().max()):.3g}  {time.time() - t0:.1f}s', flush=True)
    return torch.clamp(x, min=0).float()

def init_blind(m, frames, seed=0, frac=0.5, Lmag=1.0):
    """symmetry-breaking start for the per-frame parameters: the likelihood is even in every even Zernike mode (and in the smear
    vector) at c = 0, L = 0, so their gradients vanish there and a fit started at zero leaves them near zero (PSFs too sharp).
    Draw c_j ~ N(0, (frac*cprior_j)^2) for j >= 4 and a random smear direction with |L| = Lmag px."""
    g = torch.Generator(device=dev); g.manual_seed(seed); n = len(frames)
    with torch.no_grad():
        m.c[frames] = 0
        if m.cprior is not None:
            m.c[frames, 2:] = torch.randn(n, m.c.shape[1] - 2, device=dev, generator=g)*frac*m.cprior[2:]
        if m.fit_smear:
            a = torch.rand(n, device=dev, generator=g)*math.pi; m.L[frames] = Lmag*torch.stack([torch.sin(a), torch.cos(a)], 1)
