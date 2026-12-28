"""bigfinish: finished picture of a target that fills the frame, from the joined statistics (joint.py).  Same rules as fade.py for planets, for one large picture:
  finished = beam x [ Y + w (E - Y) ]      Y: picture of the smoothing rule;  E = A/B: what the frames say;  w: share put back at every scale
  w     what the rule took away, real detail and noise alike, is put back from the frames, no scale with more noise than a common level (noise that looks like grain, not like patches)
  beam  the finest one for which at most BEYOND % of the fine detail is finer than the telescope's limit: such detail is drawn by the rule alone, at strong edges only, and looks painted
  noise budget: half the difference of the two independent halves of the frames in the quiet parts of the picture (moonfinal.grain)
    finish(G, solve, noise, budget, limit) -> (all, half 1, half 2), dict"""
import math, torch
dev = 'cuda'; f64 = torch.float64; inf = float('inf')
def finish(G, solve, noise, budget, limit, beyond=.5, quiet=.6, lam=.05, log=print, tol=.03, bmin=None, bmax=9.):
    """solve(lam) -> [Y all, Y half 1, Y half 2] on the full grid;  noise(half 1, half 2) -> % ;  limit: finest scale that the telescope passes (px per cycle);  quiet: share of the budget that the noise of the rule's own picture may fill"""
    GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1); ky = torch.fft.fftfreq(GH, device=dev, dtype=f64)[:, None]; kx = torch.fft.rfftfreq(GW, device=dev, dtype=f64)[None]; k2 = (ky**2 + kx**2).float(); beam = lambda b: torch.exp(-2*math.pi**2*(b/2.3548)**2*k2)
    B = G['B'].float(); ok = B > 1e-6*float(B.max()); v = torch.where(ok, B.max()/B.clamp(min=1e-30), torch.full_like(B, inf)); bmin = bmin or .5*limit; back = lambda f: torch.fft.irfft2(f, s=(GH, GW))
    for _ in range(8):           # the rule as weak as its share of the budget allows
        Y = solve(lam); n = noise(back(torch.fft.rfft2(Y[1])*beam(bmin)), back(torch.fft.rfft2(Y[2])*beam(bmin))); log(f'   rule {lam:.3g}: noise of its picture {n:.3f} %')
        if abs(math.log(n/(quiet*budget))) < .08: break
        lam *= float(min(max((n/(quiet*budget))**2.0, .15), 6.))
    X = [torch.fft.rfft2(y.float()) for y in Y]; E = [torch.where(ok, a/B.clamp(min=1e-30), 0*a) for a in G['A']]; w_ = torch.full((k2.shape[1],), 2., device=dev); w_[0] = w_[-1] = 1; far = k2 > limit**-2; fine = k2 > .02**2
    share = lambda mu, T: torch.where(ok, (1/((mu*v).sqrt()*T).clamp(min=1e-30)).clamp(max=1), torch.zeros_like(v)) if mu < inf else torch.zeros_like(v)
    def level(b):
        T = beam(b); f = lambda mu: noise(*[back((X[i] + share(mu, T)*(E[i] - X[i]))*T) for i in (1, 2)])
        if f(inf) >= budget: return inf, f(inf)
        lo, hi = -14., 14.
        while hi - lo > .1: m = (lo + hi)/2; lo, hi = (m, hi) if f(math.exp(m)) > budget else (lo, m)
        return math.exp(hi), f(math.exp(hi))
    def rule(mu, b): T = beam(b); w = share(mu, T); P = lambda a: float((w_*(a*T).abs()**2)[far if a is q else fine].sum(dtype=f64)); q = (1 - w)*X[0]; return 100*P(q)/P(X[0] + w*(E[0] - X[0]))
    lo, hi = bmin, bmax; mu, n = level(lo); r = rule(mu, lo)
    if r > beyond:
        while hi - lo > .05: m = (lo + hi)/2; mu, n = level(m); r = rule(mu, m); lo, hi = (m, hi) if r > beyond or n > budget*(1 + tol) else (lo, m)
        mu, n = level(hi); r = rule(mu, hi)
    else: hi = lo
    T = beam(hi); w = share(mu, T); kr = k2.sqrt(); at = {p: float(w[(kr - 1/p).abs() < .02/p].median()) for p in (12, 10, 8.8, 7.9, 7.2, 6.6, 6.2, 5.8, 5.4)}
    log(f'   beam {hi:.2f} px, detail from the rule alone {r:.2f} %, noise {n:.3f} %; share put back from the frames at ' + ' '.join(f'{p:g} px {100*q:.0f}%' for p, q in at.items())); return [back((x + w*(e - x))*T) for x, e in zip(X, E)], dict(beam=hi, lam=lam, noise=n, rule=r, share=at)
