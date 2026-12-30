"""speckle: fixed telescope aberrations and seeing of a capture from the frame-to-frame fluctuations of its spectrum -- without knowing the object.
Spectrum of a registered frame:  Y_i(k) = X(k) H_i(k)   ->   h_i(k) = Y_i/<Y> = H_i/<H>:  the object X cancels exactly.  The covariance of h_i over the frames depends only on the telescope
(aberrations s, obstruction), on the strength of the turbulence per radial order, on the distant layer (image distortion) and on the photon noise.  Even aberrations show up as fluctuations of the
contrast, odd ones as correlations between contrast and phase, so signs of coma etc. are determined too (all even modes together keep an arbitrary sign: convention Z4 > 0).
  measure(...)   covariance of the observed fluctuations (tilt and flux removed per frame), its noise, and the basis of the significant combinations
  Model(...)     the same covariance predicted for given aberrations and seeing (Monte Carlo over wavefronts with fixed random numbers: a smooth, differentiable function)
  misfit         Kullback-Leibler distance between the two (nats per frame, 0 = perfect): a cheap objective for GLOBAL searches: multistart() (all starts together: Many, polish_many), cma(), anneal()"""
import report; import math, numpy as np, torch
import memory, fmfbd as fm
dev = 'cuda'; f32, f64, c64 = torch.float32, torch.float64, torch.complex64
def normalise(h, kc, w, its=3, shift=False):
    """h (n, m) complex: relative transfer of n frames.  Removes image shift and flux of every frame (weighted least squares) and the mean transfer; returns h/<h> - 1"""
    b = torch.stack([torch.ones(len(kc), dtype=c64, device=dev), -2j*math.pi*kc[:, 0], -2j*math.pi*kc[:, 1]]).to(c64); G = ((torch.conj(b)[:, None]*b[None])*w).real.sum(2); Gi = torch.linalg.inv(G); tot = 0.0
    for _ in range(its): r = h/h.mean(0) - 1; a = ((torch.conj(b)[None]*r[:, None]*w).real.sum(2)) @ Gi; h = h*torch.exp(2j*math.pi*(a[:, 1:] @ kc.T))/(1 + a[:, :1].clamp(-0.5, 0.5)); tot = tot + a[:, 1:]
    return (h/h.mean(0) - 1, tot) if shift else h/h.mean(0) - 1
def taper(n, part=0.25): u = torch.arange(n, device=dev).float() + 0.5; return 0.5 - 0.5*torch.cos(math.pi*(torch.minimum(u, n - u)/(part*n)).clamp(max=1))
def measure(cap, o, g, crop, gp=None, n=8192, ch=1, kmax=0.125, dk=1/64, p=70, bs=512, log=print, lin=True, gmax=3.0):
    y0, x0, H, W = crop; bs = memory.portion(bs, 48*(H//2)*(W//2), .7, 16); N = cap['N']; idx = np.unique(np.linspace(0, N - 1, min(n, N)).astype(int)); fr = fm.Frames(cap['path'], cap['reg'], idx, crop, ch, ref=cap['ref']); n = fr.n; ky = fm.raster(H//2, fr.P)[:, None]; kx = fm.rrast(W//2, fr.P)[None]; det = cap['det']; kr = torch.sqrt(ky**2 + kx**2)
    use = (kr < kmax) & (kr > 0.35*dk) & ((kx > 0) | (ky > 0)); q = torch.nonzero(use.reshape(-1)).ravel(); KY, KX = ky.expand_as(kr).reshape(-1)[q], kx.expand_as(kr).reshape(-1)[q]
    p_ = memory.portion(2048, 24*(H//2)*(W//2), .3, 8); mr = torch.stack([sum(det.lin(fr.D[j:j + p_, k]).sum(0, dtype=f64) for j in range(0, n, p_)).float()/n for k in range(len(fr.sub))]); e_ = 0.25 if det.edges is None else .25*float(det.val[1:9].diff().mean()); lt = det.light(mr.contiguous()); gn = ((det.light((mr + e_).contiguous()) - det.light((mr - e_).clamp(min=0).contiguous()))/((mr + e_) - (mr - e_).clamp(min=0))).clamp(0.5, gmax) if lin else torch.ones_like(mr); lt = lt if lin else mr
    tp = taper(H//2)[:, None]*taper(W//2)[None] if g.open else 1.0          # object continues outside the window: soft edges
    chess = 1 - 2.*((torch.arange(H//2, device=dev)[:, None] + torch.arange(W//2, device=dev)[None]) % 2) if len(fr.sub) == 1 else None          # one lattice (red, blue): its black and white fields serve as two, their difference shows the noise (what they fold back lies beyond .8 of the telescope's limit)
    def spec(b): q_ = raw(b); return q_ if len(q_) < 4 else torch.stack([q_[0] + q_[3], q_[1] + q_[2]])/2          # four lattices (no colour filters): two pairs, whose difference shows the noise
    def raw(b): return torch.stack([torch.fft.rfft2(((det.lin(fr.D[b, k]) - mr[k])*gn[k] + lt[k])*tp*mk).view(len(b), -1)[:, q]*torch.exp(2j*math.pi*(KY[None]*(fr.r[b, :1] - sy) + KX[None]*(fr.r[b, 1:] - sx))) for k, (sy, sx) in enumerate(fr.sub) for mk in ((1.,) if chess is None else (1 + chess, 1 - chess))])
    B = [torch.arange(j, min(j + bs, n), device=dev) for j in range(0, n, bs)]; P1 = sum(spec(b).sum(1) for b in B)/n; P = P1.mean(0); a, c = torch.round(KX/dk).long(), torch.round(KY/dk).long(); cell = a*1000 + c + 500; u, inv = torch.unique(cell, return_inverse=True); m0 = len(u); pw = P.abs()**2; S = torch.zeros(m0, device=dev).index_add_(0, inv, pw); S0_ = S; ad = lambda v: torch.zeros(*v.shape[:-1], m0, dtype=v.dtype, device=dev).index_add_(v.dim() - 1, inv, v)
    kc = torch.stack([ad(KY*pw)/S, ad(KX*pw)/S], 1); h = torch.cat([ad(spec(b)*torch.conj(P))/S for b in B], 1)                       # (lattices, n, m)
    d = h - h.mean(1, keepdim=True); L = len(h); nv = ((d[0] - d[1]).abs()**2).mean(0)/4 if L > 1 else torch.full((m,), 1e-3, device=dev); tot = (d.mean(0).abs()**2).mean(0); ok = nv < 6*(tot - nv); h, kc, S, nv, tot = h[:, :, ok], kc[ok], S[ok], nv[ok], tot[ok]; m = len(kc); wt = 1/tot
    if m < 8: del fr; return None          # too faint: the fluctuations of the frames drown in the noise
    U = normalise(torch.cat([h.mean(0)] + ([h[0], h[1]] if L > 1 else [])), kc, wt) if L == 1 else None
    if L > 1: q_, sft = normalise(h.mean(0), kc, wt, shift=True); b_ = [q_]; ref = h.mean(0); al = ref/(b_[0] + 1); D_ = (h[0] - h[1])/2/al; dn = D_ - D_.mean(0)          # noise of the mean of the two lattices: half their difference
    ri = lambda z: torch.cat([z.real, z.imag], 1).double(); u0 = ri(b_[0]); Cn = torch.zeros(2*m, 2*m, device=dev, dtype=f64); un = ri(dn); Cn = un.T @ un/n; C = u0.T @ u0/n; sg = 1/torch.sqrt(torch.diagonal(Cn)); Cw, Cnw = sg[:, None]*C*sg[None], sg[:, None]*Cn*sg[None]; ev, V = torch.linalg.eigh(Cw - Cnw); V = V.flip(1); ev = ev.flip(0); p = min(p, int((ev > 0.1).sum()), max(3, n//10)); V = V[:, :p]; Q = sg[:, None]*V
    out = dict(tag=cap['tag'], n=n, kc=kc, wt=wt, Q=Q, So=Q.T @ C @ Q, Nn=Q.T @ Cn @ Q, m=m, p=p, ev=ev, texp=cap.get('texp'), L=torch.as_tensor(cap['motion']['L'][idx], device=dev, dtype=f32) if cap.get('motion') is not None and cap['motion'].get('L') is not None else None, Lq=[torch.as_tensor(v, device=dev, dtype=f32) for v in (np.sqrt(cap['motion']['var']), *cap['motion']['vib'])] if cap.get('motion') is not None and cap['motion'].get('vib') is not None else None, y=(u0 @ Q), idx=fr.idx, shift=sft if L > 1 else None, src=None)
    if gp is not None:                # fluctuations caused by the distortion of the image: first order, from the mean frame itself
        full = torch.zeros(H//2*(W//4 + 1), dtype=c64, device=dev); full[q] = P; full = full.view(H//2, -1); full[0, 0] = 0; iy = torch.arange(H//2, device=dev); neg = (-iy) % (H//2); mir = torch.conj(full[neg, 0]); full[:, 0] = torch.where(full[:, 0].abs() > 0, full[:, 0], mir); gr = [torch.fft.irfft2(2j*math.pi*k*full, s=(H//2, W//2)) for k in (ky, kx)]
        nb = gp.K - gp.nc; f = gp.B[gp.nc:].view(nb, 2, gp.Cy, gp.Cx); up = torch.nn.functional.interpolate(f, size=((gp.Cy - 1)*8 + 1, (gp.Cx - 1)*8 + 1), mode='bilinear', align_corners=True)[:, :, :H//2, :W//2] if fr.P == 2 else nodes(f, H//2, W//2, fr.P); e = torch.fft.rfft2(up[:, 0]*gr[0] + up[:, 1]*gr[1]).view(nb, -1)[:, q]; hw = ad(e*torch.conj(P)); Sf = torch.zeros(m0, device=dev).index_add_(0, inv, pw); hw = (hw/Sf)[:, ok]
        b = torch.stack([torch.ones(m, dtype=c64, device=dev), -2j*math.pi*kc[:, 0], -2j*math.pi*kc[:, 1]]).to(c64); Gi = torch.linalg.inv(((torch.conj(b)[:, None]*b[None])*wt).real.sum(2)); a = ((torch.conj(b)[None]*hw[:, None]*wt).real.sum(2)) @ Gi; hw = hw - a.to(c64) @ b; yw = ri(hw) @ Q; out['Cw'] = yw.T @ yw; out['wsh'] = a[:, 1:]; out['dist'] = Distortion(gp, full, q, P, inv, m0, ok, S0_, ad, H, W, fr.P)
    log(f'{cap["tag"]}: {n} frames, {m} cells of the spectrum below {kmax} cycles/px, {p} significant combinations, strongest signal/noise {float(ev[0]):.0f}, total signal {float(ev.clamp(min=0).sum()):.0f}'); del fr; return out
def nodes(f, h, w, P):          # displacement field (n, 2, Cy, Cx) on the nodes (fm.CELL px apart) -> at the pixels of a lattice of pitch P px
    y, x = [torch.arange(n, device=dev)*P/fm.CELL/(c - 1)*2 - 1 for n, c in ((h, f.shape[2]), (w, f.shape[3]))]; g = torch.stack(torch.meshgrid(y, x, indexing='ij')[::-1], -1)[None].expand(len(f), -1, -1, -1); return torch.nn.functional.grid_sample(f, g, mode='bilinear', align_corners=True, padding_mode='border')
class Distortion:
    """effect of the image distortion on the relative transfer of a frame: random displacement fields of the distant layer applied to the mean frame itself (exact, not to first order), for a
    ladder of strengths w = r0^(-5/6); interpolated in log w"""
    W = np.geomspace(0.3**(-5/6), 0.06**(-5/6), 12)
    def __init__(self, gp, full, q, P, inv, m0, ok, S, ad, H, W, pitch=2): self.a = (gp, full, q, P, inv, m0, ok, S, ad, H, W); self.t = None; self.pitch = pitch
    def table(self, M, seed=17, bs=256):
        if self.t is not None and self.t.shape[1] == M: return self.t
        gp, full, q, P, inv, m0, ok, S, ad, H, W = self.a; g = torch.Generator(device=dev); g.manual_seed(seed); nb = gp.K - gp.nc; x = torch.randn(M//2, nb, device=dev, generator=g); x = torch.cat([x, -x]); x = x/x.pow(2).mean(0).sqrt(); h, w = H//2, W//2; img = torch.fft.irfft2(full, s=(h, w))[None, None]; yy, xx = torch.meshgrid(torch.arange(h, device=dev).float(), torch.arange(w, device=dev).float(), indexing='ij'); out = []
        for s in self.W:
            o = []
            for i in range(0, M, bs):
                f = (x[i:i + bs]*float(s)) @ gp.B[gp.nc:]; f = f.view(len(f), 2, gp.Cy, gp.Cx); u = torch.nn.functional.interpolate(f, size=((gp.Cy - 1)*8 + 1, (gp.Cx - 1)*8 + 1), mode='bilinear', align_corners=True)[:, :, :h, :w]/2 if self.pitch == 2 else nodes(f, h, w, self.pitch)/self.pitch; gr = torch.stack([(xx[None] + u[:, 1])/(w - 1)*2 - 1, (yy[None] + u[:, 0])/(h - 1)*2 - 1], -1); v = torch.nn.functional.grid_sample(img.expand(len(f), -1, -1, -1), gr, mode='bicubic', padding_mode='border', align_corners=True)[:, 0]; o.append((ad(torch.fft.rfft2(v).view(len(f), -1)[:, q]*torch.conj(P))/S)[:, ok])
            out.append(torch.cat(o))
        self.t = torch.stack(out); return self.t
    def __call__(self, w, M, sub=None): t = self.table(M); l = (torch.log(w) - math.log(self.W[0]))/math.log(self.W[1]/self.W[0]); l = l.clamp(0, len(self.W) - 1.001); i = int(l.detach()); f = l - i; r = t[i]*(1 - f) + t[i + 1]*f; return r if sub is None else r[:sub]
class Model:
    """parameters th = [fixed aberrations (nm/20) of the modes js, log strength/0.3 of the radial orders, log amplitude of the distortion]"""
    def __init__(self, o, D, sd0, M=2048, seed=3, jmax=15, smear=True, tau=None, nt=3):
        self.o, self.D = o, D; g = torch.Generator(device=dev); g.manual_seed(seed); od = [fm.noll_nm(j)[0] for j in range(2, o.J + 1)]; self.od = torch.tensor(od, device=dev); self.js = torch.tensor([j - 2 for j in range(4, jmax + 1)], device=dev); self.ns = sorted({q for q in od if q > 1}); self.sel = torch.tensor([[float(q == n) for q in od] for n in self.ns], device=dev)
        xi = torch.randn(M//2, o.J1, device=dev, generator=g); xi = torch.cat([xi, -xi]); xi = xi/xi.pow(2).mean(0).sqrt(); xi[:, :2] = 0; self.t0 = xi*sd0[None]; self.M = M; x = torch.cat([torch.arange(0, 32), torch.arange(-32, 0)]).to(dev).float()*2; self.X = x; self.wm = 1.0; self.hasm = any(d.get('src') is not None for d in D); self.nth = len(self.js) + len(self.ns) + 1 + self.hasm      # with a source: one more parameter, the unresolved blur common to all frames
        self.nt = nt if tau is not None else 1; self.tn, self.tw = np.polynomial.legendre.leggauss(self.nt); self.ev = []
        for d in D:                    # instants of the exposure: jointly Gaussian with the structure function of the wavefront (coherence time tau[n] of radial order n, ms)
            if self.nt == 1: self.ev.append(None); continue
            tt = (self.tn + 1)/2*d['texp']*1000*(1 if d['texp'] < 1 else 1e-3); K = torch.stack([torch.linalg.cholesky(torch.as_tensor(np.exp(-(np.abs(tt[:, None] - tt[None])/tau[q])**(5/3)) + 1e-6*np.eye(self.nt), device=dev)).float() if q > 1 else torch.zeros(self.nt, self.nt, device=dev) for q in od]); z = torch.randn(self.nt, M//2, o.J1, device=dev, generator=g); z = torch.cat([z, -z], 1); z = z/z.pow(2).mean((0, 1)).sqrt(); self.ev.append(torch.einsum('jab,bnj->anj', K, z)*sd0[None, None])
        self.mt = [None if d.get('src') is None else d['src'][1] for d in D]
        def motions(d):              # draws of the motion within the exposure: straight line (predicted + its uncertainty) and vibration
            L = d['L'][torch.randint(0, len(d['L']), (M,), device=dev, generator=g)]; q = d.get('Lq')
            if q is None: return L
            e = torch.randn(M, 4, device=dev, generator=g); return torch.cat([L + e[:, :2]*q[0], torch.exp(q[1] + e[:, 2:]*q[2])], 1)
        self.smL = [None if (not smear or d['L'] is None) else motions(d) for d in D]; self.prior = torch.cat([torch.full((len(self.js),), 1/5.0**2, device=dev), torch.full((len(self.ns),), 1/2.5**2, device=dev), torch.full((1,), 1/3.0**2, device=dev)] + [torch.full((1,), 1/1.0**2, device=dev)]*self.hasm)
    def split(self, th): a, b = len(self.js), len(self.ns); s = torch.zeros(self.o.J1, device=dev).index_add_(0, self.js, th[:a]*0.02); return s, torch.exp(0.3*th[a:a + b]), torch.exp(th[a + b])
    def extra(self, th): return 0.5*torch.nn.functional.softplus(2*(th[-1] - 1)) if self.hasm else torch.zeros((), device=dev)          # px^2-like: transfer exp(-100 q k^2)
    def cov(self, th, k=0, sub=None):
        d = self.D[k]; s, e, w = self.split(th); s = self.o.enc(s); t = self.t0 if sub is None else self.t0[:sub]; kc = d['kc']; p = self.o.psf_ref(s[None] + t*(e @ self.sel)[None]) if self.nt == 1 else sum(float(w_)/2*self.o.psf_ref(s[None] + t_[:len(t)]*(e @ self.sel)[None]) for w_, t_ in zip(self.tw, self.ev[k])); ey, ex = torch.exp(-2j*math.pi*kc[:, 0][:, None]*self.X[None]), torch.exp(-2j*math.pi*kc[:, 1][:, None]*self.X[None]); H = torch.einsum('nyx,my,mx->nm', p.to(c64), ey, ex)
        if self.smL[k] is not None: H = H*fm.motion_tr(kc[None, :, 0], kc[None, :, 1], self.smL[k][:len(H)])
        self.mo = None
        if d.get('src') is not None:            # the same draws seen as a point source: mean image, registered on the target like the frames
            u, a = normalise(H, kc, d['wt'], shift=True); u = normalise(H*d['dist'](w, self.M, sub), kc, d['wt']) if 'dist' in d else u; P = torch.fft.rfft2(p); ky, kx = torch.fft.fftfreq(64, device=dev)[:, None]/2, torch.fft.rfftfreq(64, device=dev)[None]/2; P = P*torch.exp(2j*math.pi*(ky[None]*a[:, 1, None, None] + kx[None]*a[:, 0, None, None]*0 + kx[None]*0)) if False else P*torch.exp(2j*math.pi*(ky[None]*a[:, 0, None, None] + kx[None]*a[:, 1, None, None])); L_ = self.smL[k]; P = P*fm.motion_tr(ky[None], kx[None], L_[:len(P)]) if L_ is not None else P; pr = torch.fft.irfft2(P*(torch.sinc(ky)*torch.sinc(kx)), s=(64, 64)).detach(); S_, loss, cw = d['src']; q = self.extra(th); self.mo = S_.misfit(P.mean(0), pr.var(0), w**2*cw, loss*torch.exp(-q*(ky**2 + kx**2)*100))
        else: u = normalise(H*d['dist'](w, self.M, sub) if 'dist' in d else H, kc, d['wt'])
        y = torch.cat([u.real, u.imag], 1) @ d['Q'].float(); return (y.T @ y).double()/len(y) + d['Nn'] + (w**2*d['Cw'] if 'Cw' in d and 'dist' not in d else 0.0)
    def misfit(self, th, k=0, sub=None):         # Kullback-Leibler distance (nats per frame)
        d = self.D[k]; C = self.cov(th, k, sub); L = torch.linalg.cholesky(0.5*(C + C.T)); A = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, d['So'], upper=False).T, upper=False); f = 0.5*(torch.trace(A) - torch.linalg.slogdet(A)[1] - len(A)); self.part = (float(f.detach()), float(self.mo.detach()) if self.mo is not None else 0.0); return f if self.mo is None else f + self.wm*self.mo
    def obj(self, th, sub=None): return sum(self.misfit(th, k, sub) for k in range(len(self.D))) + 0.5*(self.prior*th**2).sum()*0.02
    def start(self, r0w=0.2): th = torch.zeros(self.nth, device=dev); th[len(self.js) + len(self.ns)] = -(5/6)*math.log(r0w); return th
    def grad(self, th, sub=None): x = th.detach().clone().requires_grad_(True); f = self.obj(x, sub); f.backward(); v = float(f.detach()); return (v, torch.nan_to_num(x.grad.detach())) if math.isfinite(v) else (math.inf, torch.zeros_like(x))
    def show(self, th): s, e, w = self.split(th); sg = 1 if float(s[2]) >= 0 else -1; ev = torch.tensor([1.0 if int(q) % 2 else sg for q in self.od], device=dev); return ' '.join(f'Z{int(j) + 2} {float((s*ev)[j])*1e3:+.0f}' for j in self.js) + ' | strength by order ' + ' '.join(f'{n}:{float(v):.2f}' for n, v in zip(self.ns, e)) + f' | layer r0 {100*float(w)**(-6/5):.1f} cm' + (f' | common blur {float(self.extra(th))*100/(2*math.pi**2):.2f} px^2' if self.hasm else '')
def polish(m, th, its=60, sub=None):           # quasi-Newton descent (BFGS with Armijo test)
    f, g = m.grad(th, sub); H = torch.eye(len(th), device=dev)*0.05; ne = 1
    for _ in range(its):
        d = -(H @ g); mx = float(d.abs().max())
        if not (mx > 0 and math.isfinite(f)): break          # no information, or a start without a defined misfit
        d = d*min(1.0, 1.5/mx); sl = float(d @ g)
        if sl > -1e-7: break
        a = 1.0
        for _l in range(8):
            fn, gn = m.grad(th + a*d, sub); ne += 1
            if fn < f + 1e-4*a*sl: break
            a *= 0.35
        else: break
        s, y = a*d, gn - g; th = th + s; ys = float(y @ s)
        if ys > 1e-9: r = 1/ys; I = torch.eye(len(th), device=dev); H = (I - r*torch.outer(s, y)) @ H @ (I - r*torch.outer(y, s)) + r*torch.outer(s, s)
        dn = f - fn; f, g = fn, gn
        if dn < 1e-5: break
    return th, f, ne
class PsfVec(torch.autograd.Function):         # wavefronts (n, modes) -> spectrum of the PSF inside the telescope's band, and its exact gradient, both with the CUDA kernels of fmfbd.py
    @staticmethod
    def forward(ctx, c, o): ph, v, _ = o.fwd(c, None); ctx.o, ctx.ph = o, ph; return v
    @staticmethod
    def backward(ctx, g): o = ctx.o; return o.adj(ctx.ph, torch.ones(len(g), o.nk, device=dev), g), None
class Many:
    """Model for many parameter sets at once (rows of TH): the same numbers as Model.obj, one GPU call instead of one per set.  Without a source and with one instant per exposure"""
    def __init__(self, m):
        self.m, self.o = m, m.o; self.W = []; I = torch.eye(m.o.nv, device=dev)
        for d in m.D:                  # transfer at the cells of the measurement as a linear function of the band vector
            ey, ex = [torch.exp(-2j*math.pi*d['kc'][:, i][:, None]*m.X[None]) for i in (0, 1)]; w = torch.cat([torch.einsum('nyx,my,mx->nm', m.o.fromvec(I[a:a + 256]).to(c64), ey, ex) for a in range(0, m.o.nv, 256)]); self.W.append(torch.cat([w.real, w.imag], 1))
    @staticmethod
    def fits(m): return not m.hasm and m.nt == 1 and m.o.np_ == m.o.J1
    def obj(self, TH):
        m = self.m; a, b = len(m.js), len(m.ns); n = len(TH); s = torch.zeros(n, m.o.J1, device=dev).index_add(1, m.js, TH[:, :a]*0.02); e, w = torch.exp(0.3*TH[:, a:a + b]), torch.exp(TH[:, a + b]); c = m.o.enc(s)[:, None] + m.t0[None]*(e @ m.sel)[:, None]; v = PsfVec.apply(c.view(n*m.M, -1), m.o); f = 0.01*(m.prior*TH**2).sum(1).double()
        for d, W, sm in zip(m.D, self.W, m.smL):
            kc = d['kc']; k = len(kc); H = (v @ W).view(n, m.M, 2, k); H = torch.complex(H[:, :, 0], H[:, :, 1])
            if sm is not None: H = H*fm.motion_tr(kc[None, :, 0], kc[None, :, 1], sm)[None]
            if 'dist' in d: t = d['dist'].table(m.M); lw = d['dist'].W; l = ((torch.log(w) - math.log(lw[0]))/math.log(lw[1]/lw[0])).clamp(0, len(lw) - 1.001); i = l.detach().long(); q = (l - i)[:, None, None]; H = H*(t[i]*(1 - q) + t[i + 1]*q)
            bi = -2*math.pi*kc.T; wt = d['wt']; G = torch.zeros(3, 3, device=dev); G[0, 0] = wt.sum(); G[1:, 1:] = (bi*wt) @ bi.T; Gi = torch.linalg.inv(G)
            for _ in range(3): r = H/H.mean(1, keepdim=True) - 1; x = torch.cat([(r.real @ wt)[..., None], r.imag @ (bi*wt).T], 2) @ Gi; ph = -(x[..., 1:] @ bi); H = H*torch.polar(1/(1 + x[..., :1].clamp(-0.5, 0.5)).expand_as(ph), ph)
            u = H/H.mean(1, keepdim=True) - 1; y = torch.cat([u.real, u.imag], 2) @ d['Q'].float(); C = (y.transpose(1, 2) @ y).double()/m.M + d['Nn'] + (w.double()[:, None, None]**2*d['Cw'] if 'Cw' in d and 'dist' not in d else 0.0)
            L, bad = torch.linalg.cholesky_ex(0.5*(C + C.transpose(1, 2))); A = torch.linalg.solve_triangular(L, d['So'][None].expand_as(C), upper=False); A = torch.linalg.solve_triangular(L, A.transpose(1, 2), upper=False); g = 0.5*(A.diagonal(0, 1, 2).sum(1) + 2*L.diagonal(0, 1, 2).log().sum(1) - torch.linalg.slogdet(d['So'])[1] - C.shape[1]); f = f + torch.where(bad == 0, g, torch.full_like(g, math.inf))
        return f
    def grad(self, TH, most=32768):         # misfit and its gradient for every row; most: wavefronts per GPU call
        F, G = [], []
        for t in TH.split(max(1, most//self.m.M)): x = t.detach().clone().requires_grad_(True); f = self.obj(x); f.sum().backward(); ok = torch.isfinite(f.detach()); F.append(torch.where(ok, f.detach(), math.inf)); G.append(torch.where(ok[:, None], torch.nan_to_num(x.grad), 0.0))
        return torch.cat(F), torch.cat(G)
def polish_many(m, TH, its=60):          # polish() for every row of TH; the descents do not depend on each other, but every GPU call serves all that are still running
    q = Many(m); th = TH.detach().clone(); n, p = th.shape; f, g = q.grad(th); I = torch.eye(p, device=dev); H = (I*0.05)[None].repeat(n, 1, 1); d = torch.zeros_like(th); sl = torch.zeros(n, device=dev); a = torch.ones(n, device=dev); ls = torch.zeros(n, device=dev, dtype=torch.long); it = ls.clone(); run = torch.isfinite(f); ne = n
    def aim(i):                      # new direction of the descents i
        v = -(H[i] @ g[i][:, :, None])[:, :, 0]; mx = v.abs().amax(1); v = v*(1.5/mx.clamp(min=1e-30)).clamp(max=1)[:, None]; d[i] = v; sl[i] = (v*g[i]).sum(1); a[i] = 1.0; ls[i] = 0; run[i] = run[i] & (mx > 0) & (sl[i] <= -1e-7) & (it[i] < its)
    aim(torch.arange(n, device=dev)); report.descent(m, f, th, n)
    while bool(run.any()):
        i = torch.nonzero(run).ravel(); st = a[i][:, None]*d[i]; fn, gn = q.grad(th[i] + st); ne += len(i); ok = fn < f[i] + 1e-4*a[i]*sl[i]; j = i[~ok]; a[j] *= 0.35; ls[j] += 1; run[j] = ls[j] < 8; i, s, fn, gn = i[ok], st[ok], fn[ok], gn[ok]
        if not len(i): continue
        y = gn - g[i]; ys = (y*s).sum(1); r = torch.where(ys > 1e-9, 1/ys.clamp(min=1e-9), torch.zeros_like(ys))[:, None, None]; V = I - r*(s[:, :, None]*y[:, None]); H[i] = V @ H[i] @ V.transpose(1, 2) + r*(s[:, :, None]*s[:, None]); dn = f[i] - fn; th[i] += s; f[i] = fn; g[i] = gn; it[i] += 1; run[i] = dn >= 1e-5; aim(i[dn >= 1e-5]); report.descent(m, f, th, run.sum()) if report.DIR else None
    report.descent(m, f, th, 0, last=True); return th, f, ne
def polish_all(m, S, its=60, sub=None):          # list of starts -> [(misfit, end point)], in the same order
    if sub is None and Many.fits(m): th, f, ne = polish_many(m, torch.stack(S), its); m.ne = ne; return [(float(v), t) for v, t in zip(f, th)]
    b = []
    for i, th in enumerate(S): b.append(polish(m, th, its, sub)); report.descent(m, [q[1] for q in b], torch.stack([q[0] for q in b]), len(S) - 1 - i, last=i == len(S) - 1) if report.DIR else None
    m.ne = sum(q[2] for q in b); return [(q[1], q[0]) for q in b]
def distinct(b, stat, near=0.030, within=1.0):          # sorted [(misfit, start)] -> the different solutions [(misfit, start, how many starts found it)]; closer than 30 nm rms = the same
    K = []
    for f, th in b:
        if f > b[0][0] + within: break
        s = stat(th); i = next((i for i, k in enumerate(K) if float((s - k[3]).norm()) < near), None)
        if i is None: K.append([f, th, 1, s])
        else: K[i][2] += 1
    return [tuple(k[:3]) for k in K]
@memory.again
def multistart(m, n=12, seed=0, amp=2.5, its=40, sub=None):
    gen = torch.Generator(device=dev); gen.manual_seed(seed); S = [m.start() for _ in range(n)]; [th[:len(m.js)].add_(amp*torch.randn(len(m.js), device=dev, generator=gen)*(1.0 if i else 0.2)) for i, th in enumerate(S)]
    a = len(m.js); [th[a:a + len(m.ns)].add_(math.log(.3*4**((i*.618) % 1))/.3) for i, th in enumerate(S) if i]          # and the air .3 to 1.2 times as strong as the usual values (amplitude): a large telescope in good air never gets out of the wrong valley from there (0 of 48 starts; 25 of 48 with this)
    for f in (.04, .08, .12): th = m.start(); th[0] = f/.02; th[a:a + len(m.ns)] += math.log(.6)/.3; S.append(th)          # nothing but a focus error (um): the most common fault of all, and random mixtures of twelve aberrations can miss it
    b = polish_all(m, S, its, sub); b.sort(key=lambda q: q[0]); return b, m.ne
def cma(m, sigma=1.5, gens=150, lam=24, seed=0, sub=None):
    """covariance matrix adaptation evolution strategy (Hansen): global, no gradients"""
    gen = torch.Generator(device=dev); gen.manual_seed(seed); n = m.nth; mu = lam//2; w = torch.log(torch.tensor(mu + 0.5)) - torch.log(torch.arange(1, mu + 1).float()); w = (w/w.sum()).to(dev); me = 1/float((w**2).sum()); cs = (me + 2)/(n + me + 5); cc = (4 + me/n)/(n + 4 + 2*me/n); c1 = 2/((n + 1.3)**2 + me); cm = min(1 - c1, 2*(me - 2 + 1/me)/((n + 2)**2 + me)); ds = 1 + 2*max(0, math.sqrt((me - 1)/(n + 1)) - 1) + cs; en = math.sqrt(n)*(1 - 1/(4*n) + 1/(21*n*n))
    x = m.start(); C = torch.eye(n, device=dev); ps, pc = torch.zeros(n, device=dev), torch.zeros(n, device=dev); best = (1e9, x)
    for it in range(gens):
        ev, B = torch.linalg.eigh(C); D = ev.clamp(min=1e-12).sqrt(); z = torch.randn(lam, n, device=dev, generator=gen); y = (z*D) @ B.T; X = x + sigma*y
        with torch.no_grad(): f = torch.stack([torch.nan_to_num(m.obj(v, sub), nan=1e6) for v in X])
        i = f.argsort(); best = (float(f[i[0]]), X[i[0]].clone()) if float(f[i[0]]) < best[0] else best; yw = w @ y[i[:mu]]; x = x + sigma*yw; ps = (1 - cs)*ps + math.sqrt(cs*(2 - cs)*me)*((yw @ B)/D) @ B.T; hs = float(ps.norm())/math.sqrt(1 - (1 - cs)**(2*(it + 1)))/en < 1.4 + 2/(n + 1); pc = (1 - cc)*pc + hs*math.sqrt(cc*(2 - cc)*me)*yw
        C = (1 - c1 - cm)*C + c1*torch.outer(pc, pc) + cm*(y[i[:mu]].T*w) @ y[i[:mu]]; sigma *= math.exp((cs/ds)*(float(ps.norm())/en - 1))
        if sigma*float(D.max()) < 0.01: break
    return best, (it + 1)*lam
def anneal(m, steps=3000, T0=2.0, T1=0.002, seed=0, sub=None):
    """simulated annealing: Langevin moves (gradient + noise) with Metropolis test, temperature lowered geometrically"""
    gen = torch.Generator(device=dev); gen.manual_seed(seed); th = m.start(); th[:len(m.js)] += 1.5*torch.randn(len(m.js), device=dev, generator=gen); f, g = m.grad(th, sub); e = 0.3; best = (f, th.clone())
    for i in range(steps):
        T = T0*(T1/T0)**(i/(steps - 1)); st = e*math.sqrt(T); a = 0.5*st*st/T; q = -a*g; q = q*min(1.0, 1.0/float(q.abs().max() + 1e-9)); n = th + q + st*torch.randn(len(th), device=dev, generator=gen); fn, gn = m.grad(n, sub); qb = -a*gn; qb = qb*min(1.0, 1.0/float(qb.abs().max() + 1e-9)); lr = -(fn - f)/T - float(((th - n - qb)**2).sum() - ((n - th - q)**2).sum())/(2*st*st); ok = math.log(float(torch.rand(1, device=dev, generator=gen))) < lr; e *= math.exp(0.05*((1.0 if ok else 0.0) - 0.57))
        if ok: th, f, g = n, fn, gn; best = (f, th.clone()) if f < best[0] else best
    return best, steps + 1
def with_source(D, c, src, o, g, gp, ostat):
    """adds a point source found near the target to the measurement: its mean image in the same frames, the loss by the unresolved orders, and its displacement relative to the target per unit layer strength"""
    import moons
    S = moons.Source(c, src, D['idx'], D['shift']); ky, kx = torch.fft.fftfreq(64, device=dev)[:, None]/2, torch.fft.rfftfreq(64, device=dev)[None]/2; iy = (torch.round(ky*g.Hf).long() % g.Hh).expand(64, 33); ix = torch.round(kx*g.Wf).long().clamp(max=g.qc - 1).expand(64, 33); loss = ostat[iy, ix]*(torch.sqrt(ky**2 + kx**2) < fm.KMAX); cw = torch.zeros(3, device=dev)
    if 'wsh' in D:
        nb = gp.K - gp.nc; f = gp.B[gp.nc:].view(nb, 2, gp.Cy, gp.Cx); y0, x0 = g_crop(c); qy = min(max((src['y'] - y0)/16, 0), gp.Cy - 1.001); qx = min(max((src['x'] - x0)/16, 0), gp.Cx - 1.001); i, j = int(qy), int(qx); a, b = qy - i, qx - j; v = f[:, :, i, j]*(1 - a)*(1 - b) + f[:, :, i + 1, j]*a*(1 - b) + f[:, :, i, j + 1]*(1 - a)*b + f[:, :, i + 1, j + 1]*a*b; d = v - D['wsh']*(-1 if False else 1); cw = torch.stack([(d[:, 0]**2).sum(), (d[:, 1]**2).sum(), (d[:, 0]*d[:, 1]).sum()])
    D['src'] = (S, loss, cw); return D
def g_crop(c): return c['crop'][0], c['crop'][1]
