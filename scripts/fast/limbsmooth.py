"""NOTE: use only the geometry (Globe, axis, outline, basis).  The class Fit is REJECTED: clutter alone misleads it by up to 18 % (FINDINGS 41, item 16); edgering.py replaces it.
limbsmooth: error of the common blur, by scale and direction, measured on the globe of a planet itself.  Two facts of physics, no picture of the planet: the brightness of a globe falls off smoothly towards its limb
(any smooth law, different on every side; belts along the latitudes are free), and the sky is empty.  A blur assumed a little too strong or too weak at some scale breaks both: rings that follow the limb inside and outside.
  picture x (1 + c(k)),  c = sum a_j b_j:  hats in log k (40 ... 8.4 px; finer scales are not touched, the globe's own fall-off says nothing about them) times 1, i cos, i sin (one-sided errors), cos 2, sin 2 (direction);  all a_j together by least squares with a weak prior (error of a few %)
  The zone of the edge itself (EDGE px on both sides) is not used: how sharp the limb is stays what the frames say.  Hidden parts (rings, shadow of the rings, shadow of the globe) are left out by geometry (ephem.py).
  Which corrections are used and how strongly is decided by prediction: sectors of the limb left out of the fit must become smoother.
usage: limbsmooth.py LABEL OUT planet@time [beam=4]      reads data/fast_LABEL.npz, writes data/fast_OUT.npz (statistics corrected: A -> A (1+c)/|1+c|^2, B -> B/|1+c|^2)"""
import sys, os, numpy as np; from scipy import ndimage as ndi
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
PER = np.array([40., 28, 20, 15, 12, 10, 8.5, 7.4, 6.6, 6.0]); EDGE = 3.5; RINGS = dict(saturn=(1.11, 2.35)); RE = {}
def sky2body(sh, p, tilt, pol): yy, xx = np.mgrid[:sh[0], :sh[1]]; t = np.radians(tilt); dx, dy = xx - p[1], yy - p[0]; return (dx*np.cos(t) + dy*np.sin(t))/p[2], (dx*np.sin(t) - dy*np.cos(t))/p[2]          # u along the equator, v towards the planet's north side of the picture (up), in equatorial radii
def axis(a): m = ndi.gaussian_filter(a, 1.5); m = m > .25*np.percentile(m, 99.5); l, n = ndi.label(m); m = l == 1 + np.argmax(ndi.sum(m, l, range(1, n + 1))); y, x = np.nonzero(m); C = np.cov(np.stack([x, y])); w, V = np.linalg.eigh(C); return np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
def outline(a, p, tilt, pol, clear, radius=None):          # centre and radius from the half-brightness points along rays that are clear of the rings
    t = np.radians(tilt); p = np.array(p, float); ang = np.radians(np.arange(0, 360, 3.)); ang = ang[clear(np.cos(ang), np.sin(ang)*pol) & clear(1.12*np.cos(ang), 1.12*np.sin(ang)*pol) & clear(.88*np.cos(ang), .88*np.sin(ang)*pol)]; s = np.linspace(.8, 1.2, 241)
    for _ in range(15):
        U, V = s[None]*np.cos(ang)[:, None], s[None]*np.sin(ang)[:, None]*pol; q = ndi.map_coordinates(a, [p[0] + p[2]*(U*np.sin(t) - V*np.cos(t)), p[1] + p[2]*(U*np.cos(t) + V*np.sin(t))], order=3); lv = .5*q[:, :50].mean(1); k = np.minimum([np.where(r > l)[0].max() for r, l in zip(q, lv)], 239); i = np.arange(len(k)); e = s[k] + (q[i, k] - lv)/np.maximum(q[i, k] - q[i, k + 1], 1e-9)*(s[1] - s[0]) - 1
        M = np.stack([np.cos(ang), np.sin(ang), np.ones(len(ang))], 1); w = abs(e - np.median(e)) < .04; c = np.linalg.lstsq(M[w], e[w], rcond=None)[0]; du, dv = c[0]*p[2], c[1]*pol*p[2]; p += [du*np.sin(t) - dv*np.cos(t), du*np.cos(t) + dv*np.sin(t), 0]; p[2] *= 1 + c[2]
    if radius: p[2] = radius          # known from the ephemeris: the half-brightness line lies inside the true limb
    return p, float((e - M @ c)[w].std()*p[2])
class Globe:                      # what is seen where: bare sunlit globe, sky, everything else.  B, Bs: latitude of the observer / Sun, dl: longitude of the Sun from the observer (degrees); north: +1 the northern side is up in the picture
    def __init__(s, B, Bs, dl, flat, rings=None, north=1):
        s.pol = np.sqrt(np.sin(np.radians(B))**2 + (1 - flat)**2*np.cos(np.radians(B))**2); s.B, s.Bs, s.dl, s.f, s.rings, s.n = np.radians(B), np.radians(Bs), np.radians(dl), flat, rings, north
    def ringzone(s, u, v, m=0.):  # inside the outline of the rings on the sky (m: margin in radii)
        if s.rings is None: return np.zeros(np.broadcast(u, v).shape, bool)
        b = max(abs(np.sin(s.B)), 1e-3); o = np.hypot(u/(s.rings[1] + m), v/(s.rings[1]*b + m)); return o < 1
    def body(s, u, v):            # point on the ellipsoid: x to the observer's side, z north; -> x, y, z, visible
        v = v*s.n; cb, sb = np.cos(s.B), np.sin(s.B); q = 1/(1 - s.f)**2; a = cb**2 + q*sb**2; bb = 2*(-v*sb*cb + q*v*cb*sb); c = u**2 + v**2*sb**2 + q*v**2*cb**2 - 1; d = bb**2 - 4*a*c; w = (-bb + np.sqrt(np.maximum(d, 0)))/2/a; return w*cb - v*sb, u, w*sb + v*cb, d > 0
    def bare(s, u, v, m):         # sunlit, not behind or in front of the rings, not in their shadow; m: margin (radii)
        x, y, z, ok = s.body(u, v); S = np.array([np.cos(s.Bs)*np.cos(s.dl), np.cos(s.Bs)*np.sin(s.dl), np.sin(s.Bs)]); w_ = x*np.cos(s.B) + z*np.sin(s.B); vn = v*s.n; sb = np.sin(s.B) if abs(s.B) > 1e-3 else 1e-3; wr = -vn*np.cos(s.B)/sb; rr = np.hypot(wr*np.cos(s.B) - vn*np.sin(s.B), u); n = max(int(np.ceil(m*90)), 1)
        if s.rings is not None: fr = (rr > s.rings[0]) & (rr < s.rings[1]) & (wr > w_); ok = ok & ~(ndi.binary_dilation(fr, iterations=n) if fr.ndim == 2 else fr) & ~s.ringzone(u, v, m)          # in front of the globe; the zone at the equator, seen inside the outline of the rings, is left out too: its limb touches the rings
        if s.rings is not None and abs(S[2]) > 1e-4: t = -z/S[2]; r = np.hypot(x + t*S[0], y + t*S[1]); sh = (t > 0) & (r > s.rings[0] - .02) & (r < s.rings[1] + .02); ok = ok & ~(ndi.binary_dilation(sh, iterations=n) if sh.ndim == 2 else sh)
        return ok
def basis(H, W, kinds):
    ky, kx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]; k = np.maximum(np.hypot(ky, kx), 1e-6); l = np.log(k); n = np.log(1/PER); h = []
    for i in range(len(n)): a = np.clip((l - n[i - 1])/(n[i] - n[i - 1]), 0, 1) if i else np.clip((l - n[0] + .45)/.45, 0, 1); b = np.clip((n[i + 1] - l)/(n[i + 1] - n[i]), 0, 1) if i < len(n) - 1 else np.clip((n[i] + .12 - l)/.12, 0, 1); h.append(np.where(l <= n[i], a, b))
    c, s = kx/k, ky/k; f = {'1': 1 + 0*k, 'c': 1j*c, 's': 1j*s, 'c2': c*c - s*s, 's2': 2*c*s}; return np.stack([q*f[t] for t in kinds for q in h])
class Fit:                       # E: undone spectra A/B of the two independent halves (2, Hf, Wf/2+1).  Every product is taken between the halves: noise, which any reduction of fine scales would seem to improve, drops out
    def __init__(s, E, globe, tilt, p, beam=4., pad=(0, 0), size=None):
        H, K = E.shape[1:]; W = 2*(K - 1); k = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]); s.T = np.exp(-2*np.pi**2*(beam/2.3548)**2*k*k); s.E = E; s.HW = (H, W); s.p, s.tilt, s.gl = p, tilt, globe; s.P0 = np.fft.irfft2(E*s.T, s=(H, W)); m = s.P0.mean(0); u, v = sky2body((H, W), p, tilt, globe.pol); r = np.hypot(u, v/globe.pol); d = (1 - r)*p[2]
        x, y, z, _ = globe.body(u, v); s.on = globe.bare(u, v, 5.5/p[2]) & (d > EDGE) & (d < .55*p[2]); s.off = (d < -EDGE - 2.5) & (d > -45) & ~globe.ringzone(u, v, 7/p[2]); e = np.zeros((H, W), bool); q = size or (H, W); e[pad[0] + 3:pad[0] + q[0] - 3, pad[1] + 3:pad[1] + q[1] - 3] = True; s.on &= e; s.off &= e; s.az = np.degrees(np.arctan2(v/globe.pol, u)) % 360; s.d = d
        lm = np.log(np.sqrt(np.clip(1 - r*r, 1e-4, 1)))[s.on]; ph = np.radians(s.az[s.on]); la = np.arctan2(z, np.hypot(x, y))[s.on]; nl = s.nl = 60; j = np.clip((la + np.pi/2)/np.pi*(nl - 1), 0, nl - 1.001); i = j.astype(int); F = np.zeros((len(la), nl)); n = np.arange(len(la)); F[n, i] = 1 - j + i; F[n, i + 1] = j - i
        s.free = np.concatenate([np.stack([lm**a*f for a in (1, 2, 3) for f in (1, np.cos(ph), np.sin(ph))], 1), F], 1); s.level = float(np.median(m[s.on])); w = np.linalg.solve(s.free.T @ s.free + s.rough(), s.free.T @ np.log(np.maximum(m[s.on], 1e-3*s.level))); s.law = np.exp(s.free @ w)
    def rough(s): n = s.free.shape[1]; D = np.zeros((s.nl - 2, n)); [D.__setitem__((i, slice(n - s.nl + i, n - s.nl + i + 3)), [1, -2, 1]) for i in range(s.nl - 2)]; return D.T @ D*4. + np.eye(n)*1e-4
    def pictures(s, kinds):
        if getattr(s, 'kq', None) != kinds: b = basis(*s.HW, kinds); s.kq, s.Q = kinds, np.stack([[np.fft.irfft2(e*s.T*q, s=s.HW) for q in b] for e in s.E])
        return s.Q
    def solve(s, kinds, sd, use=None, sky=1., noise=.012, cor=5.):          # unknown: fall-off, belts, dark level, a_j.  noise: grain per pixel, cor: its length (px); use: azimuths of the fit
        Q = s.pictures(kinds); uo = np.ones(s.on.sum()) if use is None else use[s.on].astype(float); uf = np.ones(s.off.sum()) if use is None else use[s.off].astype(float); nf = s.free.shape[1]; no, nq = len(uo), Q.shape[1]
        G = [np.concatenate([np.concatenate([s.free, np.zeros((no, 1)), -(q[:, s.on]/s.law).T], 1)*uo[:, None], np.concatenate([np.zeros((len(uf), nf)), np.ones((len(uf), 1)), -(q[:, s.off]/s.level).T], 1)*(sky*uf)[:, None]])/noise/cor for q in Q]
        g = [np.r_[(p[s.on]/s.law - 1)*uo, p[s.off]/s.level*sky*uf]/noise/cor for p in s.P0]; N = (G[0].T @ G[1] + G[1].T @ G[0])/2; b = (G[0].T @ g[1] + G[1].T @ g[0])/2; N[:nf, :nf] += s.rough()/noise**2/cor**2; N[range(nf, nf + 1 + nq), range(nf, nf + 1 + nq)] += np.r_[1e2, 1/np.broadcast_to(np.asarray(sd, float), nq)**2]
        w, U = np.linalg.eigh(N); x = U @ ((U.T @ b)/np.maximum(w, 1.)); C = (U/np.maximum(w, 1.)) @ U.T; return x[nf + 1:], np.sqrt(np.diag(C))[nf + 1:]
    def left(s, kinds, a, use=None, step=30):          # what still follows the limb (rms %, noise-free: product of the halves), means over 30 degrees of azimuth and 1 px; and the same for the sky
        use = np.ones(s.HW, bool) if use is None else use; P = s.P0 + (np.einsum('j,hjyx->hyx', a, s.pictures(kinds)) if len(a) else 0); on = s.on & use; F = s.free[use[s.on]]; M = np.linalg.solve(F.T @ F + s.rough(), F.T); e = [(lambda q: q - F @ (M @ q))(p[on]/s.law[use[s.on]] - 1) for p in P]
        def mean(m, v, dd): i = (s.az[m]//step).astype(int)*60 + np.clip(dd[m], 0, 59.9).astype(int); n = np.bincount(i, minlength=60*400); return n, [np.bincount(i, q, minlength=60*400)/np.maximum(n, 1) for q in v]
        n, m = mean(on, e, s.d); w = n*(n > 8); o = s.off & use; n2, m2 = mean(o, [p[o]/s.level for p in P], -s.d); w2 = n2*(n2 > 8); f = lambda w, m: 100*np.sign(t := (w*m[0]*m[1]).sum()/w.sum())*np.sqrt(abs(t)); return f(w, m), f(w2, m2)
    def profile(s, kinds=(), a=(), sides=((-60, 60), (120, 240))):          # deviation from the smooth fall-off (%) by distance from the limb: right and left side of the picture
        P = (s.P0 + (np.einsum('j,hjyx->hyx', a, s.pictures(kinds)) if len(a) else 0)).mean(0); F = s.free; q = P[s.on]/s.law - 1; e = 100*(q - F @ np.linalg.solve(F.T @ F + s.rough(), F.T @ q)); az = (s.az[s.on] + 180) % 360 - 180; o = []
        for lo, hi in ((-90, 90), (90, 270)): m = ((az - lo) % 360) < hi - lo; i = np.clip(s.d[s.on][m], 0, 59).astype(int); n = np.bincount(i, minlength=60); o.append(np.bincount(i, e[m], minlength=60)/np.maximum(n, 1))
        return np.array(o)
