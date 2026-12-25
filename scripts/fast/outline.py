"""outline: a small planet in slow exposures shows what telescope and air did to it.
When an exposure is much longer than the coherence time of the air, its frames cannot tell a fixed aberration of the telescope (focus, coma, astigmatism), the amount of seeing or a
vibration of the mount from a feature of the target: the misfit of the frames is the same to a fraction of a nat.  Their mean can, as soon as ONE thing is known about the target: it is a
ball of known apparent size.  Model of the mean frame: a limb-darkened disk (radius from the ephemeris; centre, brightness and darkening free), seen through the physical transfer of the
mean frame (Solve.mean_transfer).  Free: focus, astigmatism, coma, trefoil, spherical aberration, seeing, vibration (y, x), each with a wide prior around "perfect telescope, average air" (nothing is taken from another target).
What leaves this step are eleven numbers about telescope and air and the mean transfer they give.  The total transfer is what the disk really fixes (simulated planet: right to 1-4 % at the
scales where a disk has contrast, k < 0.04 cycles/px); its split into causes is not unique (seeing against vibration).  So it goes in two steps.  1. The
physical numbers, with the known error of the computed transfer in the weights: a RELATIVE error, the same at every spatial scale (whiten).  With the same absolute error for all pixels only the coarse
scales count, and the fit buys the last tenth of a percent there with a transfer that is wrong by a factor of 1.5-3 at the fine ones (real Uranus, 2.3 and 1.4 arcsec).  2. With these numbers fixed, a smooth
bounded factor (Outline.F: a few percent per term, constant beyond 0.1 cycles/px) takes up what the computed transfer has wrong in shape.  Fitted together the two cancel each other (simulated planet:
vibration 46 times too strong against a factor of 5).  The disk is thrown away: the image is made from the frames alone, and no rule in the solver knows that the target is round.
Used only for captures that Solve.held() calls slow, and only if the settings give "disk": {"radius_px": r} or
{"radius_px": [polar, equatorial], "axis_deg": direction of the planet's axis in the picture, from the vertical towards +x} (newtarget.py --planet).  The size must be right to a few tenths of a
percent: 1.2 % too much in one direction gives a transfer that is 15 % wrong at 0.045 cycles/px."""
import json, math, time, numpy as np, torch, fmfbd as fm
from fmfbd import dev
f64 = torch.float64; Z = [4, 5, 6, 7, 8, 9, 10, 11]
SD = np.array([.10, .05, .05, .05, .05, .04, .04, .05, .30, 1.5, 1.5])          # how well they are known before the frames are looked at (nothing is taken over from other targets: a dispersion corrector may be set differently): Z4 (um; focus changes with every new target), Z5 .. Z11, ln r0, ln variance of the vibration y, x
STEP = np.array([.004]*8 + [.03, .08, .08]); PHYS, MODEL, FLOOR = 0.10, 0.05, 2e-4; KS, SP, SB = 0.05, 0.15, 0.08; U0, SU = 0.4, 0.15; MARGIN = 6                          # steps of the derivatives; relative error of the computed transfer (per independent spatial frequency), and of what is left after the factor, noise of the mean frame (of the total light); factor: scale (cycles/px) and size of every term; darkening of a ball before; px left out at the edge of the window
class Outline:
    def __init__(self, P, k, s, radius, axis=0.0):
        self.P, self.k, self.s, self.c, self.R = P, k, s, P.caps[k], ([float(v) for v in radius] if hasattr(radius, '__len__') else [float(radius)]*2); self.ax = math.radians(axis); g = self.g = P.g; self.Y = 4*s.stack_q.to(torch.complex128); kr = g.kr.double(); self.lp0 = self.lp = torch.exp(-(kr/0.13)**8); w = torch.zeros(g.Hh, g.Wh, device=dev, dtype=f64); e = MARGIN; w[(g.py + e + 1)//2:(g.py + g.H - e)//2, (g.px + e + 1)//2:(g.px + g.W - e)//2] = 1; self.w = w; self.y = self.y0 = self.im(self.Y); self.s2 = 1e-6*float((self.y**2).sum())
        x, y = (g.kx/KS).double().expand_as(kr), (g.ky/KS).double().expand_as(kr); r2 = x*x + y*y; q = r2/(1 + r2/4); t = torch.atan2(y, x); one = torch.ones_like(t); ev = [one, torch.cos(2*t), torch.sin(2*t), torch.cos(4*t), torch.sin(4*t)]; od = [torch.cos(t), torch.sin(t), torch.cos(3*t), torch.sin(3*t)]; self.F = torch.stack([(p*f).to(torch.complex128) for p in (q, q**2/2) for f in ev] + [1j*p*f for p in (q**1.5, q**2.5/2) for f in od])
        self.yy = torch.arange(g.Hf, device=dev, dtype=f64)[:, None]; self.xx = torch.arange(g.Wf, device=dev, dtype=f64)[None]; c = self.c; self.st0 = P.o.dec(P.stat).clone(); self.r0 = c.get('r0x') or c['r0']; self.sd0 = c['sd'].clone(); self.vib0 = None if s.vib is None else (s.vib[0].clone(), s.vib[1].clone())
        self.free = list(range(11 if self.vib0 is not None else 9)); m = s.mean_full.double(); m = torch.where(m > 0.4*m.max(), m, 0*m); self.geo = [float((m*self.yy).sum()/m.sum()), float((m*self.xx).sum()/m.sum()), 0.4]
    def whiten(self, M, err):        # weights of the spatial frequencies for a model M of the mean frame: 1/(relative error of the transfer + noise), smooth over the zeros of the disk's spectrum
        kr = self.g.kr.double(); p = M.abs()**2; kb = torch.linspace(0, .25, 120, device=dev, dtype=f64); W = torch.exp(-0.5*((kr[None] - kb[:, None, None])/.012)**2); l = torch.log((p[None]*W).sum((1, 2))/W.sum((1, 2))); i = (kr/.25*119).clamp(0, 118.999); j = i.long(); f = i - j
        self.lp = self.lp0/torch.sqrt(err**2*torch.exp(l[j]*(1 - f) + l[j + 1]*f) + (FLOOR*float(M.abs().max()))**2); self.s2 = 1/(self.g.Hh*self.g.Wh); self.y = self.im(self.Y)
    def disk(self, cy, cx, u):
        d = 0; co, si = math.cos(self.ax), math.sin(self.ax)
        for a in range(4):
            for b in range(4): y, x = self.yy + (a - 1.5)/4 - cy, self.xx + (b - 1.5)/4 - cx; r2 = ((y*co - x*si)/self.R[0])**2 + ((x*co + y*si)/self.R[1])**2; d = d + torch.where(r2 < 1, 1 - u*(1 - torch.sqrt((1 - r2).clamp(min=0))), torch.zeros_like(r2))
        return d/16
    def put(self, q):                # telescope and air of the solver <- numbers q (offsets from the night's values)
        P, c, s = self.P, self.c, self.s; st = self.st0.clone()
        for j, v in zip(Z, q[:8]): st[j - 2] += v
        P.stat = P.o.enc(st.float()); c['stat'] = P.stat; c['r0x'] = self.r0*math.exp(q[8]); c['sd'] = self.sd0*math.exp(-5/6*q[8]); c['sd'][:2] = self.sd0[:2]; c['r0'], c['fast'] = P.budget(c, c['sd']); c['slow'] = c['sd'].clone()
        if self.vib0 is not None: s.vib = (self.vib0[0] + torch.tensor([q[9], q[10]], device=dev, dtype=torch.float32), self.vib0[1])
        c['oe'] = s.o = c['o'].exposed(P.vary(c))
    def K(self, q, n, tr=None):      # physical transfer of the mean frame; tr: static part already known (it hardly depends on the fixed aberrations and not on the vibration)
        self.put(q); self.c['tr'] = self.s.tr = self.P.transfer(self.P.o, self.k, n=512) if tr is None else tr; return self.P.mean_transfer(self.k, self.s, n).to(torch.complex128)
    def features(self, cy, cx, u):   # smooth brightness features the planet may have inside its known outline: gradient and second order, so that they are not taken for blur
        o = []; R_ = sum(self.R)/2; D = self.disk(cy, cx, u); y, x = (self.yy - cy)/R_, (self.xx - cx)/R_
        for f in (x*D, y*D, x*y*D, (x*x - y*y)*D): o.append(self.g.toq(torch.fft.rfft2(f)))
        return torch.stack(o)
    def frame(self, geo, K): return self.g.toq(torch.fft.rfft2(self.disk(*geo)))*K
    def geometry(self, geo, K, its=8):          # centre, darkening and brightness for a given transfer
        for _ in range(its):
            M = self.frame(geo, K); a, r = self.rest(M); J = []
            for i, h in enumerate((.05, .05, .02)): g2 = list(geo); g2[i] += h; J.append((self.frame(g2, K) - M)*a/h)
            A, b = self.normal(J + [M], r); d = torch.linalg.solve(A, b).cpu().numpy(); geo = [geo[0] + d[0], geo[1] + d[1], float(np.clip(geo[2] + d[2], 0, .95))]
            if abs(d[:3]).max() < 1e-3: break
        M = self.frame(geo, K); return geo, *self.rest(M), M
    def im(self, V, lp=None): return self.w*torch.fft.irfft2(V*(self.lp if lp is None else lp), s=(self.g.Hh, self.g.Wh))          # picture inside the recorded window: the light beyond its edge is not in the data
    def rest(self, M): m = self.im(M); a = float((m*self.y).sum()/(m*m).sum()); return a, self.y - a*m
    def normal(self, J, r): J = torch.stack([self.im(v).reshape(-1) for v in J]); return J @ J.T/self.s2, J @ r.reshape(-1)/self.s2
    def cost(self, r, q): return 0.5*float((r**2).sum())/self.s2 + 0.5*float(((q/SD)**2).sum())
    def fit(self, q, geo, free, n=512, its=15, tol=0.5):          # Levenberg-Marquardt
        lm = 1e-2; geo, a, r, M = self.geometry(geo, self.K(q, n)); f = self.cost(r, q)
        for _ in range(its):
            K0 = self.K(q, n); tr = self.s.tr; M0 = self.frame(geo, K0); a, r = self.rest(M0); J = []; nf = len(free)
            for i in free: q2 = q.copy(); q2[i] += STEP[i]; J.append((self.frame(geo, self.K(q2, n, None if i == 8 else tr)) - M0)*a/STEP[i])
            for i, h in enumerate((.05, .05, .02)): g2 = list(geo); g2[i] += h; J.append((self.frame(g2, K0) - M0)*a/h)
            A, b = self.normal(J + [M0], r); iv = torch.zeros(len(A), device=dev, dtype=f64); iv[:nf] = torch.tensor([1/SD[i]**2 for i in free], device=dev, dtype=f64); b[:nf] -= iv[:nf]*torch.tensor([q[i] for i in free], device=dev, dtype=f64); A = A + torch.diag(iv); ok = False
            for _ in range(6):
                d = torch.linalg.solve(A + lm*torch.diag(torch.diagonal(A)), b).cpu().numpy(); q2 = q.copy()
                for i, v in zip(free, d[:nf]): q2[i] += v
                w = self.geometry([geo[0] + d[nf], geo[1] + d[nf + 1], float(np.clip(geo[2] + d[nf + 2], 0, .95))], self.K(q2, n)); f2 = self.cost(w[2], q2)
                if f2 < f: ok = True; break
                lm *= 5
            if not ok: break
            df = f - f2; q, geo, a, r, f = q2, *w[:3], f2; lm = max(lm/4, 1e-5)
            if df < tol: break
        return q, geo, a, r, f
    def corr(self, p): return torch.exp((torch.as_tensor(p, device=dev, dtype=f64)[:, None, None]*self.F).sum(0))
    def shape(self, K, geo, its=12):          # step 2: the smooth factor, with centre, darkening and brightness
        m = len(self.F); p = np.zeros(m); nb = 4; self.b = np.zeros(nb)
        for _ in range(its):
            C = K*self.corr(p); Fe = self.features(*geo)*C; M = self.frame(geo, C) + (Fe*torch.as_tensor(self.b, device=dev)[:, None, None]).sum(0); a, r = self.rest(M); J = [a*M*f for f in self.F]
            for i, h in enumerate((.05, .05, .02)): g2 = list(geo); g2[i] += h; J.append((self.frame(g2, C) - self.frame(geo, C))*a/h)
            A, b = self.normal(J + [M] + [a*v for v in Fe], r); iv = torch.zeros(len(A), device=dev, dtype=f64); iv[m + 4:] = 1/SB**2; b[m + 4:] -= iv[m + 4:]*torch.as_tensor(self.b, device=dev); iv[:m] = 1/SP**2; iv[m + 2] = 1/SU**2; b[:m] -= iv[:m]*torch.as_tensor(p, device=dev); b[m + 2] -= iv[m + 2]*(geo[2] - U0); d = torch.linalg.solve(A + torch.diag(iv), b).cpu().numpy(); p = p + d[:m]; self.b = self.b + d[m + 4:]; geo = [geo[0] + d[m], geo[1] + d[m + 1], float(np.clip(geo[2] + d[m + 2], 0, .95))]
            if abs(d[:m]).max() < 1e-4: break
        return p, geo
    def residual(self, M, a): return (self.y0 - a*self.im(M, self.lp0))/self.y0.max()          # in units of the planet's brightness in the mean frame
    def left(self, M, a, noise):     # error of the blur that the calibration leaves: contrast left K = exp(-D), relative error of D (rms over the spatial frequencies where the mean frame is precise enough)
        g = self.g; kr = g.kr.double(); fw = lambda V: torch.fft.rfft2(self.w*torch.fft.irfft2(V, s=(g.Hh, g.Wh))); y, m = fw(self.Y), fw(a*M); D = -torch.log((self.Kmean.abs()/self.Kmean.abs().max()).clamp(1e-6, 1)); kb = torch.linspace(0, .25, 120, device=dev, dtype=f64); i = (kr/.25*119).clamp(0, 118.999); j = i.long(); f = i - j
        def env(p, d): W = torch.exp(-0.5*((kr[None] - kb[:, None, None])/d)**2); l = torch.log(((p[None]*W).sum((1, 2))/W.sum((1, 2))).clamp(min=1e-30)); return torch.exp(l[j]*(1 - f) + l[j + 1]*f)
        P, N = env(m.abs()**2, .012), env(noise.double(), .006); u = (kr > .008) & (kr < .13) & ((0.05*D)**2*P > N); return float((((y - m).abs()**2 - N)[u]/(D**2*P)[u]).mean().clamp(min=1e-6).sqrt())
    def run(self, starts=(0.0, 0.06, 0.12), n=(256, 512, 8192), start=None, log=print, noise=None):          # start: numbers of an earlier calibration (settings), then only checked and refined
        t0 = time.time(); q0 = np.zeros(11); K = self.K(q0, n[1]); geo, a, r, M = self.geometry(self.geo, K); e = self.residual(M, a); self.whiten(a*M, PHYS); geo, a, r, M = self.geometry(geo, K); log(f'   {self.c["tag"]}: the mean frame against a plain disk of radius {self.R[0]:.2f} px (polar) {self.R[1]:.2f} px (equatorial): with telescope and air of the faster capture {100*float(e.std()):.2f} % rms, {100*float(e.abs().max()):.1f} % at most'); best = []
        for z in starts if start is None else (): q = q0.copy(); q[0] = z; v = self.fit(q, geo, self.free, n[0], 6, 3.0); best.append(v); log(f'      start with focus {1e3*(z + float(self.st0[2])):+.0f} nm: misfit {2*v[4]:.0f}, focus {1e3*(v[0][0] + float(self.st0[2])):+.0f} nm  [{time.time() - t0:.0f}s]')
        v = min(best, key=lambda v: v[4]) if start is None else (np.array(start, float), geo); q, geo, *_ = self.fit(v[0], v[1], self.free, n[1], 10 if start is None else 1, 0.5)
        K = self.K(q, n[2]); geo, a, r, M = self.geometry(geo, K); e1 = self.residual(M, a); self.whiten(a*M, MODEL); p, geo = self.shape(K, geo); C = self.corr(p); self.Kmean = K*C; M = self.frame(geo, self.Kmean) + (self.features(*geo)*self.Kmean*torch.as_tensor(self.b, device=dev)[:, None, None]).sum(0); a, r = self.rest(M); e = self.residual(M, a); self.C = C; self.q, self.p, self.geo, self.e = q, p, geo, e; self.err = self.left(M, a, noise) if noise is not None else 0.0; st = self.P.o.dec(self.P.stat); kr = self.g.kr; big = lambda k: 100*float((C.abs() - 1)[(kr - k).abs() < .004].abs().max())
        log(f'   {self.c["tag"]}: telescope and air that explain it: ' + ' '.join(f'Z{j} {1e3*float(st[j - 2]):+.0f}' for j in Z) + f'; r0 {100*self.c["r0"]:.2f} cm; vibration x {math.exp(q[9]):.2f} (y) {math.exp(q[10]):.2f} (x) of the faster capture; left {100*float(e1.std()):.2f} % rms, {100*float(e1.abs().max()):.1f} % at most')
        log(f'      with a smooth factor on the transfer (at most {big(.02):.0f} {big(.04):.0f} {big(.06):.0f} {big(.08):.0f} % at 0.02 0.04 0.06 0.08 cycles/px): left {100*float(e.std()):.2f} % rms, {100*float(e.abs().max()):.1f} % at most; darkening {geo[2]:.2f}, brightness features of the planet ' + ' '.join(f'{v:+.2f}' for v in self.b) + f'; error of the blur exponent that is left: {100*self.err:.1f} %   [{time.time() - t0:.0f}s]\n      as a start for later runs: ' + json.dumps([round(float(v), 4) for v in q])); return self
