"""aberr: leftover error of the telescope's fixed aberrations (a few nm), of the seeing and of the motion, measured from the ringing beside the known sharp edges (edgering.Edge), all colours together.
A wavefront error of a few nm repeats every sharp edge as faint lines beside it.  Physics gives the pattern of every aberration (table()):  delta_j(k) = <conj(H) dH/dZ_j> / <|H|^2> over simulated turbulence, for every colour at its own wavelengths.
So a dozen numbers in nm describe what free curves needed 70 for, and they are the same for red, green and blue: a colour that was not used must improve with the numbers of the others (printed as a test).
Used: only the empty sky beside the limb of the globe (sky()).  On simulated frames it is the only place without bias (contrast +-.01-.03 at all scales).  Beside the rings the edge drawing (evenly bright rings) is too simple and pretends 15-20 % too much
contrast at 7-12 px; on the globe the exact fall-off near the limb is not known.  A free curve of contrast against scale predicts unseen limb no better than physics alone (.31 against .32 %) and changes sign with the width of the edge zone; free contrast of the finest detail ('fine') finds -.5 on a simulation where nothing is missing: both left out (they stay in the table for tests).
   coma, trefoil (Z7-Z10): one-sided: too dark beside one limb, inside and outside, too bright beside the opposite one;  astigmatism, focus, spherical (Z4-Z6, Z11-Z15), seeing, motion (yy, xx, yx): two-sided
   aberr.py LABEL OUT PLANET UTC [passes=1; a second pass changed nothing on Saturn]      data/fast_LABEL.npz -> data/fast_OUT.npz (statistics corrected: A conj(T), B |T|^2, T = 1/(1 + delta))"""
import sys, json, math, numpy as np, torch; sys.path[:0] = [p for p in ('scripts/fast', 'scripts') if p not in sys.path]
import fmfbd as fm, edgering as er; from fmfbd import dev
FINE = np.array([8.2, 7.2, 6.5, 6.0, 5.6, 5.3]); SDF = np.array([.15, .25, .4, .6, .8, 1.])          # contrast of the finest detail: periods, px (scaled with the telescope's limit), expected size
BANDS = {0: (620., 45.), 1: (535., 45.), 2: (465., 40.)}; P = {0: '0', 1: '', 2: '2'}; NAME = {0: 'red', 1: 'green', 2: 'blue'}; JS = tuple(range(4, 16)); PAR = [f'Z{j}' for j in JS] + ['seeing', 'yy', 'xx', 'yx'] + [f'fine {p:g}' for p in FINE]; NP = len(PAR); WORSE = 1.1;          # (hand-chosen) the correction counts only if the ringing on the globe, never used in the fit, does not grow by more than this factor: Saturn 1.04 (good), Jupiter with the C11 1.5 (made a dark line inside the limb: the drawn edge does not fit its limb)
MORE = 1.5           # (hand-chosen) nor may the detail finer than the telescope's limit, which the picture needs, grow by more than this factor (beyond()): Mars with wrong numbers (seeing -22 %) 6.3 and 5.2, Saturn 1.05
ON = np.arange(len(JS) + 4)
SDP = np.r_[np.where(np.array(JS) < 11, 1., .5), .5, .3, .3, .3, SDF]          # expected size: 10 nm (Z4-Z10), 5 nm (Z11-Z15), 5 % seeing strength, motion .3 px^2, size as in edgering
def bands(Z, ch): b = json.loads(str(Z['bands'])) if 'bands' in Z else {}; return tuple(b.get(str(ch), BANDS[ch]))
def table(Z, g, ch, tel, n=1024, J=21, seed=3):          # (NP, Hf, Wf/2+1): delta per unit of every parameter (10 nm; 10 % of the turbulence's amplitude; px^2; 1)
    band = bands(Z, ch); r_ = float(np.mean([float(Z[f'r0_{k}']) for k in range(len(Z['tags']))])); J = min(len(Z['stat_0']) + 1, max(J, int(math.ceil((.2944*(tel['D']/r_)**(5/3)/.3)**(1/.866)))))          # air beyond the modes used: below .3 rad^2
    o = fm.Optics(D=tel['D'], eps=tel['eps'], pix=tel['pix'], band=band, lams=3, J=J); w_ = np.asarray(Z['n'], float).sum(0); w_ /= w_.sum(); st = torch.as_tensor(sum(w*Z[f'stat_{k}'][:J - 1] for k, w in enumerate(w_)), device=dev, dtype=torch.float32); r0 = float(sum(w*float(Z[f'r0_{k}']) for k, w in enumerate(w_)))
    order = lambda j: int(math.ceil((math.sqrt(8*j + 1) - 3)/2)); G_ = math.gamma; noll = lambda j: 0. if j < 4 else (lambda n: .0232*(n + 1)/3*G_(n - 5/6)/G_(n + 23/6)*G_(2 + 23/6)/G_(2 - 5/6))(order(j)); sd = torch.tensor([math.sqrt(noll(j)*(tel['D']/r0)**(5/3))*.5/2/math.pi for j in range(2, J + 1)], device=dev); G = torch.Generator(device=dev); G.manual_seed(seed); num = [0.]*(len(JS) + 1); den = 0.; H_ = lambda c: g.otf(o.psf(c))
    for i in range(0, n, 128):
        w = torch.randn(128, J - 1, device=dev, generator=G)*sd; H = H_(st + w); den = den + (H.abs()**2).double().sum(0); d = lambda a, b: (H.conj()*(H_(a) - H_(b))/2).to(torch.complex128).sum(0)
        for q, j in enumerate(JS): e = torch.zeros(J - 1, device=dev); e[j - 2] = .01; num[q] = num[q] + d(st + w + e, st + w - e)
        num[-1] = num[-1] + d(st + 1.1*w, st + .9*w)
    m = den.max(); T = torch.stack([g.fromq(torch.where(den > 1e-7*m, v/den.clamp(min=1e-12*float(m)), 0)) for v in num]).cpu().numpy(); H, W = g.Hf, g.Wf; ky, kx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]; mo = -2*np.pi**2*np.stack([ky**2 + 0*kx, kx**2 + 0*ky, 2*ky*kx]); in_ = (den > 1e-7*m); in_ = g.fromq(in_.to(torch.complex128)).real.cpu().numpy()
    k = np.maximum(np.hypot(ky, kx), 1e-6)*(1/5.24)/(tel['D']*np.radians(tel['pix']/3600)/bands(Z, 1)[0]/1e-9); l, n_ = np.log(k), np.log(1/FINE); c0 = n_[0] - (n_[1] - n_[0]); q = np.r_[c0, n_, n_[-1] + 1]; hat = np.stack([np.interp(l, q, np.eye(len(q))[i + 1] + (np.eye(len(q))[-1] if i == len(n_) - 1 else 0)) for i in range(len(n_))])          # same spatial frequency in all colours
    return np.concatenate([T, mo*in_, hat*in_])
def spectra(Z, g, ch, a=None):    # undone spectra of the two halves
    A, B = [torch.stack([g.fromq(torch.as_tensor(sum(Z[f'{q}{P[ch]}_{h}_{k}'] for k in range(len(Z['tags']))), device=dev)) for h in (0, 1)]).cpu().numpy() for q in 'AB']; return A, B
def sky(F):                      # empty sky whose nearest edge is the globe's sunlit limb, not the rings
    if not hasattr(F, 'free_sky'):
        from scipy import ndimage as ndi; rr = np.hypot(F.u, F.v/max(np.sin(abs(F.gl.B)), 1e-3)); body = np.hypot(F.u, F.v/F.gl.pol) < 1; q = (rr > 1) & (rr < F.gl.rings[1]) & ~body if F.gl.rings else np.zeros(F.HW, bool); F.free_sky = F.off & (ndi.distance_transform_edt(~q) > 12*fm.UNIT if q.any() else True) & (ndi.distance_transform_edt(~q) > ndi.distance_transform_edt(~body) if q.any() else True)
        F.free_sky = F.free_sky & (F.gl.sun(.93*F.u/np.maximum(np.hypot(F.u, F.v/F.gl.pol), 1), .93*F.v/np.maximum(np.hypot(F.u, F.v/F.gl.pol), 1)) > .2) if F.gl.phased else F.free_sky
    return F.free_sky
class Fit:
    def __init__(s, Z, g, planet, utc, tab, chs, near=4., beam=3., say=print):
        er.NEAR, er.BEAM = near*fm.UNIT, beam*fm.UNIT; s.F, s.tab = {}, tab; s.G, s.Z, s.w = {}, {}, {}
        for c in chs:
            A, B = spectra(Z, g, c); a, F = er.measure(dict(A=A, B=B, pix=Z['pix'], crop=Z['crop'], pad=Z['pad'], **({'motion': Z['motion']} if 'motion' in Z else {})), planet, utc, kinds=('1',), say=lambda *q: None); s.F[c] = F; f = lambda e: np.stack([F.rows(np.fft.irfft2(e*F.T*q, s=F.HW)) for q in tab[c]]); s.G[c] = np.stack([f(e) for e in F.E]); s.Z[c] = f(F.Z); u = np.ones(F.HW, bool); d = F.clean(F.rows(F.P0, True), u); s.w[c] = 1/float(np.std((d[0] - d[1])/2)*4)**2
    def solve(s, use=None, half=None, chs=None, on=slice(None), sd=1.):          # use: function(Edge) -> azimuths of the fit; on: parameters that are free
        p = np.arange(NP)[on]; N, r = np.diag(1/(sd*SDP[p])**2), np.zeros(len(p)); h = slice(None) if half is None else slice(half, half + 1)
        for c in (chs or s.F): F = s.F[c]; u = np.ones(F.HW, bool) if use is None else use(F); G = F.clean(s.G[c][h][:, p].mean(0), u); Z = F.clean(s.Z[c][p], u); y = -F.clean(F.rows(F.P0[h].mean(0), True), u); C = Z @ Z.T; Gh = (G @ Z.T) @ np.linalg.inv(C + 1e-3*np.trace(C)/len(C)*np.eye(len(C))) @ Z; N = N + Gh @ Gh.T*s.w[c]; r = r + Gh @ y*s.w[c]
        V = np.linalg.inv(N); a, e = np.zeros(NP), np.zeros(NP); a[p] = V @ r; e[p] = np.sqrt(np.diag(V)); return a, e
    def left(s, c, a, use=None):          # ringing left, % of the globe's level (globe, sky), noise-free (product of the halves)
        F = s.F[c]; u = np.ones(F.HW, bool) if use is None else use(F); P0 = F.P0; F.P0 = P0 + np.fft.irfft2(F.E*F.T*np.tensordot(a, s.tab[c], 1), s=F.HW); o = F.left((), (), u); F.P0 = P0; return o
SEC = [lambda F, o=o, q=q: (np.floor((F.az + o)/30).astype(int) % 2) == q for o in (0, 15) for q in (0, 1)]; QUAD = [lambda F, q=q: ((F.az + 45)//90).astype(int) % 4 == q for q in range(4)]; inv = lambda u: (lambda F: ~u(F))
def tests(X, on=ON, sd=1., colours=True, say=print, use=sky):
    r2 = lambda v: '%.2f' % np.sqrt(np.mean(np.square(v))); g = 1 if 1 in X.F else list(X.F)[0]; z = np.zeros(NP); a, e = X.solve(on=on, sd=sd, use=use); L = lambda c, b, u=use: X.left(c, b, u)[1]
    X.globe = [X.left(g, v, lambda F: F.on | use(F))[0] for v in (z, a)]
    say(f'   ringing in the sky beside the limb, %, green: before {r2([L(g, z)])}, after {r2([L(g, a)])};  directions never used: {r2([L(g, z, lambda F: use(F) & ~q(F)) for q in SEC])} -> {r2([L(g, X.solve(use=lambda F: use(F) & q(F), on=on, sd=sd)[0], lambda F: use(F) & ~q(F)) for q in SEC])};  on the globe (never used) {X.globe[0]:.2f} -> {X.globe[1]:.2f}')
    if colours and len(X.F) > 1: [say(f'   {NAME[c]:5s} with the numbers of the other colours: {r2([L(c, z)])} -> {r2([L(c, X.solve(chs=[d for d in X.F if d != c], on=on, sd=sd, use=use)[0])])}   (its own: {r2([L(c, X.solve(chs=[c], on=on, sd=sd, use=use)[0])])})') for c in X.F]
    return a, e
def report(a, e, h, say=print): u = np.r_[np.full(len(JS), 10.), 10., np.ones(NP - len(JS) - 1)]; say('   nm (Z), % (seeing), px^2 (motion): all +- error (half 1, half 2)\n' +'   ' + '  '.join(f'{p} {v*k:+.3g}+-{q*k:.2g} ({x*k:+.3g} {y*k:+.3g})' for p, v, q, x, y, k in zip(PAR, a, e, *h, u) if q))
def write(Z, g, tab, a, out, chs):
    for c in chs:
        T = 1 + np.tensordot(a, tab[c], 1); T = 1/(T*np.maximum(1, .3/np.maximum(abs(T), 1e-9))); t = g.toq(torch.as_tensor(T, device=dev)).cpu().numpy(); p = P[c]
        for h in (0, 1):
            for i in range(len(Z['tags'])): Z[f'A{p}_{h}_{i}'] = Z[f'A{p}_{h}_{i}']*np.conj(t); Z[f'B{p}_{h}_{i}'] = Z[f'B{p}_{h}_{i}']*abs(t)**2
        if not p: Z['A'] = Z['A']*np.conj(T); Z['B'] = Z['B']*abs(T)**2
        if 'x' + p in Z: Z['x' + p] = np.stack([np.fft.irfft2(np.fft.rfft2(v.astype(float))/T, s=v.shape) for v in Z['x' + p]]).astype(np.float32)
    return Z
def beyond(Z, g, chs, tel):       # -> per colour: detail finer than the telescope's limit which a picture from these statistics needs on the target, % of its brightness.  A right blur needs hardly any; with a wrong one the frames cannot be explained without it
    import image; from scipy import ndimage as ndi; o = []
    for c in chs:
        A, B = [sum(g.fromq(torch.as_tensor(sum(Z[f'{q}{P[c]}_{h}_{k}'] for k in range(len(Z['tags']))), device=dev)) for h in (0, 1))[None, None] for q in 'AB']; s2 = float(Z['sig2' + ('_' + P[c] if P[c] else '')]); f = torch.hypot(torch.fft.fftfreq(g.Hf, device=dev, dtype=torch.float64)[:, None], torch.fft.rfftfreq(g.Wf, device=dev, dtype=torch.float64)[None]); l = f*bands(Z, c)[0]*1e-9/tel['D']/math.radians(tel['pix']/3600)
        x0 = torch.fft.irfft2(torch.where(B[0, 0] > 1e-3*B.max(), A[0, 0]/B[0, 0].clamp(min=1e-300), 0)*torch.exp(-2*l**2), s=(g.Hf, g.Wf)).clamp(min=0); pk = float(torch.quantile(x0.reshape(-1)[::3], .99)); lod = 1/float((f/l.clamp(min=1e-9)).max()); x = image.solve2(A, B, [s2], [.3], 1.6*lod, x0[None, None].float(), eps=.003*pk, iters=1500)[0, 0].double(); X = torch.fft.rfft2(x)
        m = ndi.binary_erosion((torch.fft.irfft2(X*torch.exp(-4*l**2), s=x.shape) > .3*pk).cpu().numpy(), iterations=max(1, int(round(lod)))); y = torch.fft.irfft2(X*torch.sigmoid((l - 1.02)/.01)*torch.exp(-1.5*l**2), s=x.shape); o.append(100*float(y[torch.as_tensor(m, device=dev)].std())/pk if m.any() else 0.)
    return o
def grid(Z): c = Z['crop']; g = fm.Grid(int(c[2]), int(c[3])); return g if (g.Hf, g.Wf) == Z['A'].shape[1:2] + (2*(Z['A'].shape[2] - 1),) else fm.Grid(int(c[2]), int(c[3]), Z['A'].shape[1], 2*(Z['A'].shape[2] - 1))
def main(lab, out, planet, utc, passes=1, say=lambda *a: print(*a, flush=True)):
    Z = dict(np.load(f'data/fast_{lab}.npz', allow_pickle=True)); er.lengths(Z); g = grid(Z); chs = [c for c in (1, 0, 2) if f'A{P[c]}_0_0' in Z]; tel = dict(D=float(Z['D']) if 'D' in Z else .2, eps=float(Z['eps']) if 'eps' in Z else .465, pix=float(Z['pix'])); tab = {c: table(Z, g, c, tel) for c in chs}; tot = np.zeros(NP)
    for i in range(passes):
        X = Fit(Z, g, planet, utc, tab, chs); say(f'pass {i + 1}'); a, e = tests(X, say=say); report(a, e, [X.solve(half=h, on=ON, use=sky)[0] for h in (0, 1)], say); why = 'the globe, which took no part in the fit, would ring more than before' if X.globe[1] > WORSE*X.globe[0] else ''
        if not why:
            new = write(dict(Z), g, tab, a, out, chs); b0, b1 = beyond(Z, g, chs, tel), beyond(new, g, chs, tel); t = '  '.join(f'{NAME[c]} {u:.2f} -> {v:.2f}' for c, u, v in zip(chs, b0, b1)); say(f"   detail finer than the telescope's limit that the picture needs, %: {t}")
            if np.mean(np.square(b1)) > MORE**2*np.mean(np.square(b0)): why = f"the picture would need more detail finer than the telescope's limit ({t}): the numbers are no real errors of the telescope, and stripes would follow"
        if why: say(f'   -> NOT applied: {why}; the solution goes on unchanged')
        else: Z, tot = new, tot + a
    Z['aberr'] = tot; np.savez(f'data/fast_{out}.npz', **Z); say(f'wrote data/fast_{out}.npz'); return tab, tot
if __name__ == '__main__': len(sys.argv) < 5 and sys.exit(__doc__); torch.set_grad_enabled(False); main(*sys.argv[1:5], *[int(v) for v in sys.argv[5:6]])
