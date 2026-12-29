"""exchange: fast convergence of the directions in which image and PSFs trade blur.
The ordinary round (draw the wavefronts given the image, solve the image given the wavefronts) moves the image only a few per cent of the way in directions that the wavefronts of the frames can
absorb: every frame's wavefront adapts to a slightly wrong image and hides the error.  The speed is known in advance: in the space of K smooth transfer functions
X -> X (1 + sum t_j phi_j(k)) one round covers the fraction (Ic + P)^-1 (Ic + P - Im) of the remaining way, with
  Ic  information about the image if the wavefronts were known,   Im  part that wavefronts and fluxes of the frames absorb (Louis 1982),   P  curvature of the image prior.
So the step that a round has made is multiplied by  M = (Ic + P - gamma Im)^-1 (Ic + P):  same fixed point (no step, no change), up to 1/(1 - gamma) times faster, never past it for
gamma < 1.  The wavefronts of all frames are moved along with the image, so the sampler stays in equilibrium."""
import memory
import math, torch
import fmfbd as fm
dev = 'cuda'; f32 = torch.float32; f64 = torch.float64; c64 = torch.complex64
KNOTS = (0, .008, .016, .025, .035, .047, .060, .075, .092, .110, .130, .150, .170, .190)
def basis(ky, kx, knots=KNOTS, even=(0, 2, 4), odd=(1, 3)):
    """(K, ...) complex64: radial hats x angular harmonics; even orders real (blur), odd orders imaginary (one-sided blur); all vanish at k = 0"""
    kr = torch.sqrt(ky**2 + kx**2); th = torch.atan2(ky, kx); B = []; z = torch.zeros_like(kr)
    for i in range(1, len(knots)):
        l, k = knots[i - 1], knots[i]; h = torch.where((kr >= l) & (kr <= k), (kr - l)/(k - l), z); h = torch.where((kr > k) & (kr < knots[i + 1]), (knots[i + 1] - kr)/(knots[i + 1] - k), h) if i + 1 < len(knots) else torch.where(kr > k, torch.ones_like(h), h)
        for m in even: B.append(torch.complex(h*torch.cos(m*th), z)); (B.append(torch.complex(h*torch.sin(m*th), z)) if m else None)
        for m in odd: B.append(torch.complex(z, h*torch.cos(m*th))); B.append(torch.complex(z, h*torch.sin(m*th)))
    return torch.stack(B).to(c64)
class Exchange:
    def __init__(self, g, o, gamma=0.9, nfr=192, cap=0.25, sdt=0.3, keep=0.6):
        self.g, self.o, self.gamma, self.nfr, self.cap, self.sdt, self.keep_ = g, o, gamma, nfr, cap, sdt, keep; self.Pg, self.Pv = basis(g.ky.expand_as(g.kr).contiguous(), g.kx.expand_as(g.kr).contiguous()), basis(o.KY, o.KX); self.K = len(self.Pg); self.wt = torch.where(g.kx > 0, 2.0, 1.0)*g.band; self.I = None; self.new = [0.0, 0.0]; self.rate = None
    @memory.again
    def information(self, s, segs, R, lamt, sdf=0.1):          # Ic, Im of one capture from a few of its segments (G, T frame indices), scaled to all of them
        G0, T = segs.shape; n = max(1, min(G0, self.nfr//T)); q = segs[torch.linspace(0, G0 - 1, n).long().to(segs.device)]; b = q.reshape(-1); o = s.o; nk = o.nk; Us, Hs, Ic = [], [], 0.0
        for i in range(0, len(b), 64):
            j = b[i:i + 64]; c, sm = s.c[j], s.sm[j]; f = torch.exp(s.lf[j])[:, None]; v = o.vec(c, sm)*f; vc = torch.complex(v[:, :nk], v[:, nk:]); d = vc[:, :, None]*self.Pv.T[None]; dV = torch.cat([d.real, d.imag], 1); J = torch.cat([o.jac(c, sm)*f[:, :, None], v[:, :, None]], 2); m, nv, p = J.shape
            JR = (J.transpose(1, 2).reshape(-1, nv) @ R).view(m, p, nv); Us.append(JR @ dV); Hs.append(JR @ J); RV = (dV.transpose(1, 2).reshape(-1, nv) @ R).view(m, self.K, nv); Ic = Ic + (RV @ dV).double().sum(0)
        u, H = torch.cat(Us), torch.cat(Hs); p = u.shape[1]; U = s.U.double(); D = torch.cat([lamt, torch.full((T, 1), sdf**2, device=dev)], 1).double(); Pt = torch.einsum('tk,sk,ka->tsa', U, U, 1/D).float(); u = u.view(n, T*p, self.K); ia = torch.arange(p, device=dev); it = torch.arange(T, device=dev); Im = 0.0
        for i in range(0, n, 8):         # exact joint precision of all wavefronts of a segment: (T p) x (T p)
            h = H.view(n, T, p, p)[i:i + 8]; m = len(h); K = torch.zeros(m, T, p, T, p, device=dev); K[:, :, ia, :, ia] = Pt.permute(2, 0, 1)[:, None].expand(-1, m, -1, -1); K[:, it, :, it, :] += h.transpose(0, 1); L = fm.chol(K.view(m, T*p, T*p)); y = torch.linalg.solve_triangular(L, u[i:i + 8], upper=False); Im = Im + torch.einsum('gqj,gql->jl', y, y).double()
        f = G0/n; self.new[0] = self.new[0] + f*Ic; self.new[1] = self.new[1] + f*Im
    def ready(self):                 # information of all captures added: running mean over the rounds
        new = [0.5*(q + q.T) for q in self.new]; self.I = new if self.I is None else [self.keep_*a + (1 - self.keep_)*b for a, b in zip(self.I, new)]; self.new = [0.0, 0.0]
    def prior(self, x, lam, eps=0.3):         # curvature of the smoothness prior in the directions phi_j X
        g = self.g; Xq = g.toq(torch.fft.rfft2(x.double())).to(c64); d = lambda a, k: torch.roll(a, -1, k) - a; x = x.float(); gy, gx = d(x, 0), d(x, 1); r = torch.sqrt(gy**2 + gx**2 + eps*eps); bs = memory.portion(32, 60*g.Hf*g.Wf, .2, 4); m = -(-memory.portion(self.K, 12*g.Hf*g.Wf, .2, 4)//bs)*bs; st = range(0, self.K, m); M = torch.empty(self.K, self.K, device=dev)
        def bend(a):                 # directions a, a + 1, ... (at most m: all at once need several GB for a large picture)
            D = []
            for i in range(a, min(a + m, self.K), bs): v = torch.fft.irfft2(g.fromq(self.Pg[i:min(i + bs, a + m)]*Xq), s=(g.Hf, g.Wf)); vy, vx = d(v, 1), d(v, 2); al = (gy*vy + gx*vx)/r**2; D.append(torch.stack([(vy - al*gy)/r.sqrt(), (vx - al*gx)/r.sqrt(), al*eps/r.sqrt()], 1).flatten(1))
            return torch.cat(D) if len(D) > 1 else D[0]
        for a in st:
            D = bend(a); M[a:a + m, a:a + m] = D @ D.T
            for c in st:
                if c > a: q = D @ bend(c).T; M[a:a + m, c:c + m] = q; M[c:c + m, a:a + m] = q.T
            del D
        return lam*M.double()
    def project(self, X, Xn, B):     # smooth transfer t that turns X into Xn best (weighted by the information of the image)
        w = (self.wt*B.float()*X.abs()**2).reshape(-1); P = self.Pg.reshape(self.K, -1); r = ((Xn - X)/torch.where(X.abs() > 0, X, torch.ones_like(X))).reshape(-1).to(c64); fr = lambda a, b_: ((a.real*w) @ b_.real.T + (a.imag*w) @ b_.imag.T).double(); M = fr(P, P); return torch.linalg.solve(M + 1e-4*torch.diag(torch.diagonal(M).clamp(min=1e-12)), fr(P, r[None])[:, 0])
    @memory.again
    def advance(self, x, xn, B, lam, S, Rs):       # x -> xn: the ordinary round.  Returns the image moved further along the smooth directions; the wavefronts of the sessions S follow
        g = self.g; Ic, Im = self.I; P = self.prior(xn, lam); C = Ic + P; C = C + torch.diag(1e-3*torch.diagonal(C) + 1/self.sdt**2); d = 1/torch.sqrt(torch.diagonal(C)); W = lambda A: d[:, None]*A*d[None]; X, Xn = [g.toq(torch.fft.rfft2(q.double())).to(c64) for q in (x, xn)]; t0 = self.project(X, Xn, g.toq(B)); M = torch.linalg.solve(W(C - self.gamma*Im), W(C)); t = d*(M @ (t0/d)); tr = lambda t: (t.float()[:, None, None]*self.Pg).sum(0)
        self.rate = torch.linalg.eigvalsh(W(C - Im)).clamp(min=0)
        T0, T1 = tr(t0), tr(t); m = float(((T1 - T0).abs()*(g.kr < 0.155)).max()); sc = min(1.0, self.cap/max(m, 1e-9)); t = t0 + sc*(t - t0); T1 = tr(t); self.T0, self.T1, self.sc = T0, T1, sc; E = (1 + T1)/(1 + T0); F = torch.fft.rfft2(xn.double()); out = torch.fft.irfft2(F + g.fromq((E - 1)*g.band*Xn), s=(g.Hf, g.Wf)).to(xn.dtype)
        keep = [(s.c.clone(), s.lf.clone()) for s in S]; [self.follow(s, R, t.float()) for s, R in zip(S, Rs)]
        if max(self.fol[s.tag][1] for s in S) > self.LEFT: [(s.c.copy_(c), s.lf.copy_(l)) for s, (c, l) in zip(S, keep)]; self.T1, self.sc = T0, 0.; return xn          # the wavefronts cannot follow: the round did not end at its best picture, or the change is no smooth one.  Going farther that way is a guess (a turning Jupiter once lost 180 nats per frame): the ordinary round stays
        return out
    LEFT = 2.                        # nats per frame
    def follow(self, s, R, t, its=4, sdf=0.1):      # wavefronts and fluxes that keep every frame's model image as it was when the image is multiplied by 1 + sum t phi (prior included)
        """minimises 1/2 |K (v(c + dc) q - v(c))|^2 + prior(dc) per segment of consecutive frames: preconditioned conjugate gradients with exact line search"""
        o = s.o; nk = o.nk; G = torch.view_as_real((t[:, None]*self.Pv).sum(0)); q = 1 + torch.complex(G[:, 0], G[:, 1]); T = s.T; U = s.U.float(); D = torch.sqrt(torch.cat([s.lamt, torch.full((T, 1), sdf**2, device=dev)], 1)); J1 = o.J1; Hd = s.kept[4]; H = torch.eye(J1 + 1, device=dev, dtype=f64)[None] + D[:, :, None].double()*Hd[None].double()*D[:, None, :].double(); H = torch.linalg.inv(H).float(); idx = torch.arange(s.n, device=dev).view(-1, T); e0 = e1 = 0.0
        for i in range(0, len(idx), max(1, 1024//T)):
            b = idx[i:i + max(1, 1024//T)]; g_ = len(b); fl = b.reshape(-1); c0, l0, sm = s.c[fl], s.lf[fl], s.sm[fl]; v0 = o.vec(c0, sm)*torch.exp(l0)[:, None]; dot = lambda x, y: (x*y).reshape(g_, -1).sum(1, dtype=f64)
            def model(xi): a = torch.einsum('tk,gkj->gtj', U, xi*D[None]).reshape(-1, J1 + 1); ph, v, _ = o.fwd(c0 + a[:, :J1], sm); v = v*torch.exp(l0 + a[:, J1])[:, None]; z = torch.complex(v[:, :nk], v[:, nk:])*q[None]; return ph, v, torch.cat([z.real, z.imag], 1) - v0, torch.exp(l0 + a[:, J1])[:, None]
            xi = torch.zeros(g_, T, J1 + 1, device=dev); ph, v, m, f = model(xi); mR = m @ R; E = 0.5*dot(m, mR); e0 += float(E.sum()); d = rz = None
            for _ in range(its):
                w = torch.complex(mR[:, :nk], mR[:, nk:])*torch.conj(q)[None]; r = torch.cat([w.real, w.imag], 1); gr = torch.einsum('tk,gtj->gkj', U, torch.cat([o.adj(ph, sm, f*r), (v*r).sum(1)[:, None]], 1).view(-1, T, J1 + 1))*D[None] + xi; z = torch.einsum('kij,gkj->gki', H, gr); rn = dot(gr, z); d = -z if d is None else -z + (rn/rz).clamp(0, 2).float()[:, None, None]*d; rz = rn.clamp(min=1e-20)
                _, _, m1, _ = model(xi + d); dm = m1 - m; dR = dm @ R; al = (-(dot(m, dR) + dot(xi, d))/(dot(dm, dR) + dot(d, d)).clamp(min=1e-20)).clamp(0, 2).float()[:, None, None]; xn = xi + al*d; p2, v2, m2, f2 = model(xn); R2 = m2 @ R; En = 0.5*dot(m2, R2) + 0.5*dot(xn, xn); ok = En < E; w3 = ok[:, None, None]; wf = ok.repeat_interleave(T)[:, None]; xi = torch.where(w3, xn, xi); E = torch.where(ok, En, E); m, mR, v, f, ph = [torch.where(wf, a_, b_) for a_, b_ in ((m2, m), (R2, mR), (v2, v), (f2, f), (p2, ph))]
            e1 += float(E.sum()); a = torch.einsum('tk,gkj->gtj', U, xi*D[None]).reshape(-1, J1 + 1); s.c[fl] = c0 + a[:, :J1]; s.lf[fl] = l0 + a[:, J1]
        self.fol = getattr(self, 'fol', {}); self.fol[s.tag] = (e0/s.n, e1/s.n)
    def show(self, axis=8.16, ks=(.012, .03, .05, .075, .1, .13)):
        g = self.g; th = (torch.rad2deg(torch.atan2(g.ky.expand_as(g.kr), g.kx.expand_as(g.kr))) - axis + 90) % 180 - 90; f = lambda T: ' | '.join(' '.join(f'{100*float(T.real[m & ((g.kr - k).abs() < .005)].mean()):+.1f}' for k in ks) for m in (th.abs() < 25, th.abs() > 65)); return f'image change % along | across: round {f(self.T0)}  -> accelerated {f(self.T1)} (scale {self.sc:.2f}); slowest directions of a plain round ' + ' '.join(f'{100*float(v):.1f}' for v in self.rate[:4]) + ' %/round; frames follow: ' + ' '.join(f'{a:.1f}->{b:.1f}' for a, b in getattr(self, 'fol', {}).values()) + ' nats'
