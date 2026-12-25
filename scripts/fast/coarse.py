"""coarse: contrast of the coarse scales of a target that fills the window.  Without a dark sky nothing in the solution shows a blur that was assumed a little too strong: the picture gets too much contrast at
coarse scales.  Measured afterwards: contrast of the plain mean frame / contrast of the picture, against the transfer that the measured seeing and the aberrations of the telescope give a mean of registered
frames.  Where the picture has too much contrast it is turned down (never up: no detail can arise), by a smooth curve that ends at 4.2 lambda/D: finer scales stay as they are.
  gain(picture, means, seeings, aberrations, ...) -> scales (px), gain, report;   apply as a filter with curve()"""
import math, numpy as np
RES = np.array([38., 27., 19., 15., 11.4, 9.5, 7.6])          # scales, in units of the telescope's resolution lambda/D
END = 4.2
def zernike(j, r, t):
    n = 0
    while (n + 1)*(n + 2)//2 < j: n += 1
    k = j - n*(n + 1)//2 - 1; a = (n % 2) + 2*((k + (n + 1) % 2)//2); f = math.factorial
    z = sum((-1)**s*f(n - s)/(f(s)*f((n + a)//2 - s)*f((n - a)//2 - s))*r**(n - 2*s) for s in range((n - a)//2 + 1)); return z*math.sqrt(n + 1)*(1 if a == 0 else math.sqrt(2)*(np.cos(a*t) if j % 2 == 0 else np.sin(a*t)))
def transfer(sc, r0, stat, D, eps, lam, pix, n=512):          # sc: scales in px; r0 (m, at 500 nm); stat: aberrations (um) of Z2, Z3, ...; mean of registered frames: tilt removed
    x = (np.arange(n) - n/2)/n*4*D; X, Y = np.meshgrid(x, x); r = np.hypot(X, Y)/(D/2); t = np.arctan2(Y, X); W = sum((c*zernike(j, np.minimum(r, 1), t) for j, c in enumerate(stat, 2) if j > 3 and abs(c) > 1e-6), np.zeros_like(r))
    P = ((r < 1) & (r > eps))*np.exp(2j*np.pi*W*1e-6/lam); O = np.fft.fftshift(np.fft.ifft2(abs(np.fft.fft2(P))**2)); O = abs(O/O[n//2, n//2]); d = np.hypot(X, Y); rho = lam/(sc*math.radians(pix/3600)); q = r0*(lam/500e-9)**1.2
    return np.array([O[abs(d - v) < 1.2*(x[1] - x[0])].mean() for v in rho])*np.exp(-3.44*(rho/q)**(5/3)*np.clip(1 - (rho/D)**(1/3), 0, 1))
def ratio(pic, mean, sc):        # contrast of the mean frame relative to the picture, both relative to their mean brightness
    H, W = pic.shape; w = np.outer(np.hanning(H), np.hanning(W)); F, M = [np.fft.rfft2((z - (z*w).sum()/w.sum())*w) for z in (pic, mean)]; k = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None])
    return np.array([abs((M*F.conj())[b].sum())/(abs(F[b])**2).sum() for s in sc for b in [abs(k - 1/s) < max(.6/min(H, W), .12/s)]])*pic.mean()/mean.mean()
def gain(pic, means, r0s, stats, ns, D, eps, lam, pix):
    sc = RES*lam/D/math.radians(pix/3600); fit = sc < .85*min(pic.shape); m = [ratio(pic, a, sc[fit]) for a in means]; t = [transfer(sc[fit], r, s, D, eps, lam, pix) for r, s in zip(r0s, stats)]; g = np.ones(len(sc)); g[fit] = np.minimum(np.average([a/b for a, b in zip(m, t)], axis=0, weights=ns), 1)
    f = lambda v: ' '.join(f'{100*q:.0f}' for q in v); return sc, g, 'scales (px) ' + ' '.join(f'{q:.0f}' for q in sc[fit]) + ' | ' + ' | '.join(f'mean frame/picture {f(a)} %, expected for r0 {100*r:.2f} cm {f(b)} %' for a, b, r in zip(m, t, r0s)) + f' | contrast kept {f(g[fit])} %'
def curve(k, sc, g): e = sc[-1]*END/RES[-1]; ks = np.concatenate([[1/(8*sc[0])], 1/sc, [1/e]]); return np.where(k <= 0, 1.0, np.interp(np.log(np.maximum(k, 1e-9)), np.log(ks), np.concatenate([[1], g, [1]])))
