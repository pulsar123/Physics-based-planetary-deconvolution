"""turb: turbulence statistics for a given telescope, computed on the fly (no tables): D, obstruction, r0, L0, wavelengths, pixel scale, static aberration.
 cov   covariance of the Zernike coefficients j = 2..J (um OPD) of von Karman turbulence over the real (annular) pupil
 C(k)  static transfer correction: regression of the full PSF (all turbulence scales, far diffraction wings) on the J-mode PSF inside the solver's box:
       C = <conj(H_model) H_true>/<|H_model|^2>, 1 at k = 0.  It carries the unmodelled high-order halo and the light outside the box.
       Not only a radial, real factor: with a fixed coma the part of the turbulence that changes within the exposure blurs the image unevenly (odd, imaginary part of C, up to a quarter of the
       real one for long exposures); as a radial factor the difference turns up in the image as a wing or a shoulder on one side.  cstat gives the full two-dimensional factor."""
import math, numpy as np, torch
import fmfbd as fm
dev = 'cuda'
def covariance(D, eps, J, L0=10.0, n=56):
    """covariance (um^2 OPD, r0 = 1 m) of the Zernike coefficients j = 2..J of von Karman turbulence over the annular pupil, from its structure function (no random numbers)"""
    from scipy.special import kv, gamma
    x = (np.arange(n) + 0.5 - n/2)*D/n; Y, X = np.meshgrid(x, x, indexing='ij'); r = np.hypot(Y, X)/(D/2); m = (r <= 1) & (r >= eps); y, x = Y[m], X[m]; rho, th = torch.as_tensor(r[m]), torch.as_tensor(np.arctan2(y, x)); Z = np.stack([np.ones(m.sum())] + [fm.zernike(j, rho, th).numpy() for j in range(2, J + 1)]); P = np.linalg.solve(Z @ Z.T, Z)[1:]          # least-squares projection
    iy, ix = np.where(m); k = (iy[:, None] - iy[None])**2 + (ix[:, None] - ix[None])**2; d = np.sqrt(np.arange(k.max() + 1))*D/n; q = 2*math.pi*np.maximum(d, 1e-9)/L0          # the distances of a square grid are roots of whole numbers: few different ones
    S = L0**(5/3)*(2**(1/6)*gamma(11/6)/math.pi**(8/3))*(24/5*gamma(6/5))**(5/6)*(gamma(5/6)/2**(1/6) - q**(5/6)*kv(5/6, q)); S[0] = 0; S = S[k]; return -0.5*(P @ S @ P.T)*(0.5/(2*math.pi))**2
_cov = {}
def matched(X, T):
    """random draws X (n, m) with mean 0 and exactly the covariance T: removes most of the sampling error of an average over few draws (it comes from the strengths and accidental
    correlations of the low orders; with 768 wavefronts up to 1 % of the transfer, different along x and y)"""
    X = X - X.mean(0); m = X.shape[1]; e = torch.eye(m, device=dev, dtype=torch.float64); L = torch.linalg.cholesky(X.T @ X/len(X) + 1e-9*torch.diag(torch.diagonal(T)) + 1e-18*e); M = torch.linalg.cholesky(T + 1e-9*torch.diag(torch.diagonal(T)) + 1e-18*e); return torch.linalg.solve_triangular(L, X.T, upper=False).T @ M.T
def strength(o, L0):                 # exact covariance of the solver's modes at r0 = 1 m
    k = (o.D, o.eps, o.J, L0, o.B is None)
    if k not in _cov: _cov[k] = torch.as_tensor(covariance(o.D, o.eps, o.J, L0), device=dev, dtype=torch.float64)
    return _cov[k] if o.B is None else o.B.T.double() @ _cov[k] @ o.B.double()
def modes(D, eps, J, L0=10.0):
    """wavefront modes that are statistically independent in turbulence (Karhunen-Loeve): B (J-1, J-1), column k = coefficients of mode k in Zernikes j = 2..J, and their relative variances within the
    radial order.  Zernikes of the same symmetry are not independent: focus and spherical aberration -0.57, coma and secondary coma -0.58, higher pairs up to -0.86.  Taken as independent, the
    strength of every order would be right but the average blur would not (too strong at coarse, too weak at fine scales, 5-10 % and more).  Every mode is named after the Zernike it resembles
    most; the tilts stay as they are (image motion is treated on its own)"""
    C = covariance(D, eps, J, L0); nm = [fm.noll_nm(j) for j in range(2, J + 1)]; B = np.eye(J - 1); v = np.diag(C).copy()
    for f in sorted({m for n, m in nm}):
        i = [k for k, (n, m) in enumerate(nm) if m == f and n > 1]
        if not i: continue
        w, V = np.linalg.eigh(C[np.ix_(i, i)]); w, V = w[::-1], V[:, ::-1]; V = V*np.where(np.diag(V) < 0, -1.0, 1.0)[None]; B[np.ix_(i, i)] = V; v[i] = w
    od = np.array([n for n, m in nm]); rel = np.array([v[k]/v[od == od[k]].mean() for k in range(J - 1)]); return B, rel
_flow = {}; WAYS = (0, .01, .02, .035, .05, .075, .1, .14, .2, .27, .35, .45, .6, .8, 1.05, 1.4, 1.9, 2.6, 3.6, 5, 8, 14, 30)
def flow(o, L0=10.0, n=40, nd=12):
    """covariance of the solver's modes at two moments between which the air has moved by a way s over the telescope (frozen flow, direction of the wind averaged): table (ways in m, C (ways, modes, modes)), r0 = 1 m.
    The modes are independent at one moment, but their CHANGES are not (focus changes against spherical aberration, -0.4): taken as independent, the air's change within an exposure blurs too much
    (15 % of the transfer at 60 ms, 7 % at 20 ms, details of .8")"""
    k = (o.D, o.eps, o.J, L0, o.B is None)
    if k in _flow: return _flow[k]
    from scipy.special import kv, gamma
    f64 = torch.float64; x = (np.arange(n) + .5 - n/2)*o.D/n; Y, X = np.meshgrid(x, x, indexing='ij'); r = np.hypot(Y, X)/(o.D/2); m = (r <= 1) & (r >= o.eps); y, x = [torch.as_tensor(v[m], device=dev, dtype=f64) for v in (Y, X)]; rho, th = torch.as_tensor(r[m], device=dev), torch.atan2(y, x); Z = torch.stack([torch.ones_like(rho)] + [fm.zernike(j, rho, th) for j in range(2, o.J + 1)]); P = torch.linalg.solve(Z @ Z.T, Z)[1:]; P = P if o.B is None else torch.linalg.inv(o.B.double()) @ P
    d = np.linspace(0, (WAYS[-1] + 1.5)*o.D, 60001); q = 2*math.pi*np.maximum(d, 1e-9)/L0; S = L0**(5/3)*(2**(1/6)*gamma(11/6)/math.pi**(8/3))*(24/5*gamma(6/5))**(5/6)*(gamma(5/6)/2**(1/6) - q**(5/6)*kv(5/6, q)); S[0] = 0; S = torch.as_tensor(S*(.5/(2*math.pi))**2, device=dev); dy, dx = y[:, None] - y[None], x[:, None] - x[None]; C = []
    for w in WAYS:
        c = 0
        for a in (np.arange(nd) + .5)*2*math.pi/nd if w else (0,): u = torch.hypot(dy + w*o.D*math.sin(a), dx + w*o.D*math.cos(a))/float(d[1]); i = u.long().clamp(max=len(S) - 2); f = u - i; c = c - .5*(P @ (S[i]*(1 - f) + S[i + 1]*f) @ P.T)/(nd if w else 1)
        C.append((c + c.T)/2)
    _flow[k] = np.array(WAYS)*o.D, torch.stack(C); return _flow[k]
def between(tab, s): w, C = tab; s = np.asarray(s, float); i = np.clip(np.searchsorted(w, s) - 1, 0, len(w) - 2); f = torch.as_tensor(np.clip((s - w[i])/(w[i + 1] - w[i]), 0, 1), device=dev)[:, None, None]; return C[i]*(1 - f) + C[i + 1]*f          # covariance for the ways s
def way(o, share, orders, L0=10.0, n=16):
    """way of the air during an exposure for which the mean over the exposure keeps the given share of the variance (mean over the radial orders named; from the measured coherence times)"""
    w, C = flow(o, L0); od = np.array([fm.noll_nm(j)[0] for j in range(2, o.J + 1)]); js = [np.where(od == q)[0] for q in orders]; dg = torch.diagonal(C, dim1=1, dim2=2).cpu().numpy(); g = np.array([dg[:, j].sum(1)/dg[0, j].sum() for j in js]).mean(0); lag = abs(np.arange(n)[:, None] - np.arange(n)[None])/n; f = lambda s: np.interp(lag*s, w, g).mean(); lo, hi = 0.0, float(w[-1])
    for _ in range(40): mid = (lo + hi)/2; lo, hi = (mid, hi) if f(mid) > share else (lo, mid)
    return (lo + hi)/2
_wave = {}
def waves(NS, DS, levels=3):         # the 8 plane waves of every level of subharmonics, as real rows (cos; -sin), and their frequencies: the same for every screen
    if (NS, DS) not in _wave:
        df = 1/(NS*DS); xs = (torch.arange(NS, device=dev) - NS/2)*DS; f = [(j*df/3**p, i*df/3**p, df/3**p) for p in range(1, levels + 1) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]; a = torch.stack([2*math.pi*(fx*xs[None] + fy*xs[:, None]) for fy, fx, _ in f]).view(len(f), -1); _wave[NS, DS] = torch.stack([torch.cos(a), -torch.sin(a)], 1).view(2*len(f), -1), f
    return _wave[NS, DS]
def screens(n, r0, L0, NS=256, DS=0.0025, gen=None):
    """n von Karman OPD screens (um), FFT + 3 levels of subharmonics; r0 (m) at 500 nm"""
    fx = torch.fft.fftfreq(NS, d=DS, device=dev); f2 = fx[:, None]**2 + fx[None]**2; df = 1/(NS*DS); P = 0.023*r0**(-5/3)*(f2 + 1/L0**2)**(-11/6); P[0, 0] = 0; R = lambda *s: torch.randn(*s, device=dev, generator=gen)
    ph = torch.fft.ifft2(torch.complex(R(n, NS, NS), R(n, NS, NS))*torch.sqrt(P)*df).real*NS*NS; W, f = waves(NS, DS); amp = [math.sqrt(0.023*r0**(-5/3)*(fx_**2 + fy**2 + 1/L0**2)**(-11/6))*d for fy, fx_, d in f]
    return (ph + (torch.stack([q*a for a in amp for q in (R(n), R(n))], 1) @ W).view(n, NS, NS))*0.5/(2*math.pi)
class Turbulence:
    def __init__(self, o, r0=0.045, L0=10.0, static=None, n=1536, M=512, seed=11, bs=128, r0h=None, fast=None, ratio=None, part=None):
        """o: fm.Optics of the solver (green reference); r0 in m at 500 nm.  r0h: Fried parameter of the distant turbulence whose aberrations differ from point to point of the image
        (its image displacement is modelled per frame, the rest enters C as a loss).  fast: sd (um OPD) of every mode's evolution within one exposure; (moments, modes, modes): roots of the covariance of the change at several moments of it (Solve.changes).
        part: share of the distant turbulence that differs over the target, by mode (small targets: little); its mean stands for the orders beyond the modes
        ratio: strength of every mode in the mean wavefront of an exposure relative to the instantaneous one (the frames' wavefronts, for which C is made)"""
        import memory; bs = 2*memory.portion(bs//2, 2*56*M*M, .85, 2)          # screens at once (measured: some 12 MB each); only a nearly full card changes the number
        g = torch.Generator(device=dev); g.manual_seed(seed); J1 = o.J1; D, eps = o.D, o.eps; prad = math.radians(o.pix/3600)/o.scale; NS, DS = 256, 0.0025; self.r0, self.L0 = r0, L0; assert D < 0.55*NS*DS or True
        if D > 0.4*NS*DS: DS = D/(0.4*NS)
        # Zernike projection on the screen grid
        xs = (torch.arange(NS, device=dev, dtype=torch.float64) + 0.5 - NS/2)*DS; Y, X = torch.meshgrid(xs, xs, indexing='ij')          # pixel centres as grid_sample sees them (half a pixel off would look like 0.02 rad^2 more turbulence)
        rho = torch.sqrt(X**2 + Y**2)/(D/2); m = (rho <= 1) & (rho >= eps); th = torch.atan2(Y, X); Zm = torch.stack([torch.ones_like(rho[m])] + [fm.zernike(j, rho[m], th[m]) for j in range(2, o.J + 1)]); Zm = Zm if o.B is None else torch.cat([Zm[:1], o.B.T.double() @ Zm[1:]]); G = torch.linalg.inv(Zm @ Zm.T); st = torch.zeros(J1, device=dev) if static is None else static[:J1]
        lam = o.LS0; al = np.asarray(o._AL[:len(lam)])*o.nt; al = al/al.sum(); grids = []
        for l in lam:
            du = l*1e-9/(M*prad); nn = int(math.ceil(D/du/2 + 1))*2; ss = 4; u = (torch.arange(nn, device=dev, dtype=torch.float64) - nn/2)*du; f = (torch.arange(ss, device=dev, dtype=torch.float64) + 0.5)/ss - 0.5; uf = (u[:, None] + f[None]*du).reshape(-1); rf = torch.sqrt(uf[:, None]**2 + uf[None]**2)/(D/2); A = ((rf <= 1) & (rf >= eps)).double().view(nn, ss, nn, ss).mean((1, 3)).float()
            UY, UX = torch.meshgrid(u, u, indexing='ij'); r_ = torch.sqrt(UX**2 + UY**2)/(D/2); t_ = torch.atan2(UY, UX); Zs = torch.stack([fm.zernike(j, r_.clamp(max=1.05), t_) for j in range(2, o.J + 1)]).float(); Zs = Zs if o.B is None else torch.einsum('jk,jyx->kyx', o.B, Zs); grids.append((torch.stack([UX/(NS*DS/2), UY/(NS*DS/2)], -1).float(), A, torch.einsum('j,jyx->yx', st, Zs), 2*math.pi/(l/1000), Zs))
        fk = torch.fft.fftfreq(M, device=dev)[:, None]; kk = torch.fft.rfftfreq(M, device=dev)[None]; kr = torch.sqrt(fk**2 + kk**2); sel = kr < fm.KMAX; r1 = kr[sel]; cs = []; num = 0; den = 0; H1 = 0; H2 = 0; self.M = M; oneD = torch.exp(-2j*math.pi*torch.arange(M, device=dev)[:, None]*torch.arange(M, device=dev)[None]/M)
        ps = 1.0 if part is None else max(part[1], 1e-6); state = g.get_state(); pj = lambda w: (w.double()[:, m] @ Zm.T @ G)[:, 1:]; draw = lambda k: (screens(k, r0, L0, NS, DS, g), screens(k, r0h, 2*L0, NS, DS, g)*math.sqrt(ps) if r0h else None, torch.randn(k, J1, device=dev, generator=g) if fast is not None else None)
        q = [[pj(w), *([pj(wh)] if r0h else []), *([z.double()] if fast is not None else [])] for w, wh, z in (draw(min(bs, n - a)) for a in range(0, n, bs))]; X = torch.cat([torch.cat(v, 1) for v in q]); C0 = strength(o, L0)*r0**(-5/3); T = torch.block_diag(C0, *([strength(o, 2*L0)*r0h**(-5/3)*ps] if r0h else []), *([torch.eye(J1, device=dev, dtype=torch.float64)] if fast is not None else [])); new = matched(X, T) if n > 2*X.shape[1] else X; g.set_state(state)
        for a in range(0, n, bs):
            w, wh, _ = draw(min(bs, n - a)); c0, c = [v[a:a + bs, :J1].float() for v in (X, new)]; cs.append(c); Ht = 0; ex = 0; df = c - c0
            if r0h: w = w + wh; am_ = torch.ones(J1, device=dev) if part is None else (part[0]/ps).sqrt(); am_ = am_.clone(); am_[:2] = 0; df = df + new[a:a + bs, J1:2*J1].float()*am_ - X[a:a + bs, J1:2*J1].float()
            if fast is not None: q = new[a:a + bs, -J1:].float(); q = q*fast if fast.dim() == 1 else torch.einsum('nk,njk->nj', q, fast[torch.arange(a, a + len(q), device=dev) % len(fast)]); q[:, :2] = q[:, :2] - q @ o.cg; df = df + q          # without the image shift, which is measured and applied on its own
            if ratio is not None: df = df + c*(ratio - 1); c = c*ratio
            for (gr, A, S_, kl, Zs), a_ in zip(grids, al): ph = torch.nn.functional.grid_sample(w[:, None], gr[None].expand(len(w), -1, -1, -1), mode='bicubic', align_corners=False)[:, 0] + S_ + (torch.einsum('nj,jyx->nyx', df, Zs) if torch.is_tensor(df) else 0.0); E = torch.polar(A.expand_as(ph), kl*ph); I = torch.fft.fft2(E, s=(M, M)).abs()**2; Ht = Ht + a_*torch.fft.rfft2(I)/(A**2).sum()/M**2
            p = o.psf(torch.cat([c + st]*max(1, o.np_//J1), 1)); big = torch.zeros(len(p), M//2, M//2, device=dev); h = o.N//2; big[:, :h, :h], big[:, :h, -h:], big[:, -h:, :h], big[:, -h:, -h:] = p[:, :h, :h], p[:, :h, h:], p[:, h:, :h], p[:, h:, h:]
            Hm = torch.fft.rfft2(big); rows = torch.cat([torch.arange(0, M//4), torch.arange(M - M//4, M)]).to(dev); Hq = self.aligned(Hm, Ht[:, rows][:, :, :M//4 + 1]); num = num + (torch.conj(Hm)*Hq).to(torch.complex128).sum(0); den = den + (Hm.abs()**2).sum(0); H1 = H1 + Hq.sum(0); H2 = H2 + (Hq.abs()**2).sum(0)
        c = torch.cat(cs); self.cov = (c.T.double() @ c.double()/len(c)); self.sd = torch.sqrt(torch.diagonal(self.cov)).float(); krq = torch.sqrt((torch.fft.fftfreq(M//2, device=dev)[:, None]/2)**2 + (torch.fft.rfftfreq(M//2, device=dev)[None]/2)**2)[:, :M//4 + 1]
        nb = int(fm.KMAX*M); ib = (krq*M).round().long().clamp(max=nb + 1); wt = torch.ones_like(krq); wt[:, 0] = 0.5; acc = lambda q: torch.zeros(nb + 2, device=dev, dtype=torch.float64).index_add_(0, ib.reshape(-1), (q*wt).double().reshape(-1)); self.k = np.arange(nb + 2)/M; self.C = (acc(num.real)/acc(den)).cpu().numpy(); self.C2 = num/den.double(); self.C[-1] = self.C[-2]; self.mean = H1/n; self.pow = H2/n; self.krq = krq; P_ = torch.zeros(M//2, M//4 + 1, dtype=torch.complex64, device=dev); P_[:] = self.mean; self.psf = torch.fft.irfft2(P_, s=(M//2, M//2))          # mean PSF on the even pixels
        kc = 0.195; ok = self.k < kc; self.C[~ok] = self.C[ok][-1]
        # uneven part: harmonics of the direction, odd ones imaginary, even ones real (the PSF is real), smooth along the spatial frequency
        fy, fx = (torch.fft.fftfreq(M//2, device=dev)[:, None]/2).expand_as(krq), (torch.fft.rfftfreq(M//2, device=dev)[None]/2)[:, :M//4 + 1].expand_as(krq); q = (krq > 0) & (krq < kc); a = torch.atan2(fy[q], fx[q]).double(); kq = krq[q].double(); w_ = (den*wt)[q].double(); d2 = num[q]/den[q].double() - torch.as_tensor(np.interp(kq.cpu().numpy(), self.k, self.C), device=dev)
        self.kh = np.arange(0, kc + 0.004, 0.004); G2 = torch.exp(-(torch.as_tensor(self.kh, device=dev)[:, None] - kq[None])**2/(2*0.004**2))*w_[None]; fun = lambda a: [torch.sin(a), torch.cos(a), torch.cos(2*a), torch.sin(2*a), torch.sin(3*a), torch.cos(3*a)]; self.fun = fun; F = torch.stack(fun(a)); Y_ = torch.stack([d2.imag, d2.imag, d2.real, d2.real, d2.imag, d2.imag]); same = torch.tensor([[(i in (2, 3)) == (j in (2, 3)) for j in range(6)] for i in range(6)], device=dev)
        N_ = torch.einsum('bq,iq,jq->bij', G2, F, F)*same; N_ = N_ + torch.eye(6, device=dev, dtype=torch.float64)*(1e-2*G2.sum(1))[:, None, None]; self.harm = (torch.linalg.solve(N_, torch.einsum('bq,iq,iq->bi', G2, F, Y_)[..., None])[..., 0]*(1 - torch.exp(-(torch.as_tensor(self.kh, device=dev)/0.008)**2))[:, None]).cpu().numpy()
    def aligned(self, Hm, H, its=4):  # the true PSF of every draw moved to where it agrees best with the model's PSF.  The orders beyond the modes, and the distant layer's coma over a part of the target, also move the image;
        """this motion is part of the displacements that are fitted frame by frame (solver.a): left in, it would be counted a second time as blur (1 px^2 for Saturn).  Weights: power
        spectrum k^-3 of a target with sharp edges times the contrast that both PSFs leave"""
        n = Hm.shape[1]; ky, kx = (torch.fft.fftfreq(n, device=dev)[:, None]/2).expand(Hm.shape[1:]), (torch.arange(Hm.shape[2], device=dev)[None]/(2*n)).expand(Hm.shape[1:]); kr = torch.sqrt(ky**2 + kx**2); q = (kr > 0) & (kr < 0.15); y, x = 2*math.pi*ky[q], 2*math.pi*kx[q]; w = kr[q]**-3*torch.where(kx[q] == 0, 0.5, 1.0); D = (torch.conj(Hm)*H)[:, q]*w; s = torch.zeros(len(H), 2, device=dev)
        for _ in range(its): E = D*torch.exp(1j*(s[:, :1]*y + s[:, 1:]*x)); r = E.real; g_ = torch.stack([E.imag @ y, E.imag @ x], 1); h = torch.stack([r @ (y*y), r @ (y*x), r @ (y*x), r @ (x*x)], 1).view(-1, 2, 2); d = torch.linalg.solve(h + 1e-3*torch.eye(2, device=dev)*h.diagonal(dim1=1, dim2=2).abs().mean(1)[:, None, None], g_[..., None])[..., 0]; s = s - d.clamp(-1, 1)
        self.moved = s.std(0); return H*torch.exp(2j*math.pi*(s[:, :1, None]*ky + s[:, 1:, None]*kx))
    def ostat(self, g): C = torch.as_tensor(np.interp(g.kr.cpu().numpy(), self.k, self.C), device=dev, dtype=torch.float32); C[0, 0] = self.kept(g); return C
    def kept(self, g):               # share of the light that stays inside the solver's window: what leaves it is lost, not spread over the window (as the value 1 at k = 0 would say)
        h, w, n = min(g.Hf//4, self.M//4), min(g.Wf//4, self.M//4), self.M//2; y = torch.arange(n, device=dev); y = torch.minimum(y, n - y); return float((self.psf*((y[:, None] <= h) & (y[None] <= w))).sum()/self.psf.sum())
    def cstat(self, g):              # the two-dimensional (complex) factor on the solver's frequencies
        kr = g.kr.cpu().numpy(); h = [torch.as_tensor(np.interp(kr, self.kh, self.harm[:, i]), device=dev, dtype=torch.float32) for i in range(6)]; f = self.fun(torch.atan2(g.ky.expand_as(g.kr), g.kx.expand_as(g.kr))); return torch.complex(self.ostat(g) + h[2]*f[2] + h[3]*f[3], h[0]*f[0] + h[1]*f[1] + h[4]*f[4] + h[5]*f[5])
