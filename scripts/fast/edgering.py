"""Leftover error of the blur, measured from the ringing it draws next to the known sharp edges (limb, outer edge of the rings) and taken out for the whole picture.

A wrong blur strength at some scale and direction repeats every sharp edge as faint lines beside it.  Where nothing can be there (empty sky) or only a smooth fall-off and belts (globe), these lines are seen directly.
Only what FOLLOWS THE EDGES counts: the ringing is compared with an edge drawing Z (geometry from the ephemeris, one brightness per region taken from our own picture; no synthetic picture), so noise and clutter, which do
not know the edges, cannot mislead the fit (method of instruments).  A plain "make it as smooth as possible" fit is misled: it weakens all fine detail by up to 18 %.  The ring shadow on the globe is not used: it is the test.
The correction is 1 + sum a_j b_j(k), one for the whole picture, small, smooth in scale and direction (KINDS: by size; two-sided by direction, c2 s2; one-sided, c s c3 s3, as a leftover of coma makes: the picture is too dark beside one limb,
inside and outside, and too bright beside the opposite one.  A symmetric term cannot do that).  Judged on azimuths that the fit has not seen, the one-sided terms lower the ringing left in the sky by a third (FINDINGS 41, item 18).
Works for a planet with or without rings; a picture without limb and sky (part of the Moon) has nothing to measure it from.
NOTE (2026-12-26): for corrections use aberr.py, which takes the class Edge and measure() from here.  The free contrast curve ('1') lowered real contrast (solution s16q: the user saw it as blur): the telescope's limit alone draws faint lines on the globe
(now subtracted, s.head), and the sky beside the rings pretends 15-20 % too much contrast because real rings are not evenly bright.
   edgering.py LABEL OUT PLANET UTC [KIND,KIND...]      data/fast_LABEL.npz -> data/fast_OUT.npz"""
import numpy as np
from scipy import ndimage as ndi
import limbsmooth as ls
from limbsmooth import Globe, RINGS, axis, outline, sky2body
PER = np.array([40., 28, 20, 15, 12, 10, 8.5, 7.4, 6.6, 6.0]); SD = np.array([.03, .03, .04, .05, .06, .07, .09, .13, .2, .3]); NEAR = 4.; BEAM = 3.
ls.PER = PER
def basis(H, W, kinds):
    b = ls.basis(H, W, ('1',)); ky, kx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]; ph = np.arctan2(ky, kx)
    f = {'1': 1 + 0*ph, 'c': 1j*np.cos(ph), 's': 1j*np.sin(ph), 'c2': np.cos(2*ph), 's2': np.sin(2*ph), 'c3': 1j*np.cos(3*ph), 's3': 1j*np.sin(3*ph), 'c4': np.cos(4*ph), 's4': np.sin(4*ph)}; return np.stack([q*f[t] for t in kinds for q in b])
def sds(kinds, d=.6): return np.concatenate([SD*(1 if t == '1' else d) for t in kinds])
class Edge:
    def __init__(s, E, globe, tilt, p, beam=3., pad=(0, 0), size=None):          # E: undone spectra of the two independent halves
        H, K = E.shape[1:]; W = 2*(K - 1); k2 = np.fft.fftfreq(H)[:, None]**2 + np.fft.rfftfreq(W)[None]**2; s.T = np.exp(-2*np.pi**2*(beam/2.3548)**2*k2); s.E, s.HW, s.p, s.gl = E, (H, W), p, globe; s.P0 = np.fft.irfft2(E*s.T, s=(H, W)); m = s.P0.mean(0)
        u, v = sky2body((H, W), p, tilt, globe.pol); r = np.hypot(u, v/globe.pol); d = (1 - r)*p[2]; sb = np.sin(abs(globe.B)); rings = globe.rings or (0., 0.); rr = np.hypot(u, v/max(sb, 1e-3)); e = np.zeros((H, W), bool); q = size or (H, W); e[pad[0] + 3:pad[0] + q[0] - 3, pad[1] + 3:pad[1] + q[1] - 3] = True
        body = r < 1; front = (rr > rings[0]) & (rr < rings[1]) & (v*np.sign(-globe.B)*globe.n < 0); bare = globe.bare(u, v, 5.5/p[2]); s.on = bare & (d > NEAR) & (d < .55*p[2]) & e          # globe well clear of rings and shadow
        ring = (rr > 1.0) & (rr < rings[1]); solid = body | ring; dist = ndi.distance_transform_edt(~solid); s.off = ~solid & (dist > NEAR) & (dist < 40) & e; s.dist = np.where(body, d, dist); s.az = np.degrees(np.arctan2(v/globe.pol, u)) % 360; s.u, s.v = u, v
        lm = np.log(np.sqrt(np.clip(1 - r*r, 2e-3, 1))); lev = float(np.median(m[s.on])); s.level = lev; c = np.polyfit(lm[s.on], np.log(np.maximum(m[s.on], .02*lev)), 1); s.lawall = np.exp(np.polyval(c, lm)); Z = np.where(body, s.lawall, 0.)
        for lo, hi in ((1.24, 1.53), (1.53, 1.95), (1.95, 2.03), (2.03, 2.27)) if globe.rings else ():          # one brightness per ring region, from our own picture beside the globe
            a = (rr > lo) & (rr < hi); w = a & (abs(u) > 1.15) & e; Z = np.where(a & (~body | front), np.median(m[w]) if w.any() else 0., Z)
        s.Z = np.fft.rfft2(Z)
        ph = np.radians(s.az[s.on]); x, y, z, _ = globe.body(u, v); la = np.arctan2(z, np.hypot(x, y))[s.on]; nl = s.nl = 45; j = np.clip((la + np.pi/2)/np.pi*(nl - 1), 0, nl - 1.001); i = j.astype(int); F = np.zeros((len(la), nl)); n = np.arange(len(la)); F[n, i] = 1 - j + i; F[n, i + 1] = j - i; L = lm[s.on]
        lh = np.stack([np.clip(1 - abs(np.degrees(la) - c_)/30, 0, 1) for c_ in (-75, -45, -15, 15, 45, 75)], 1)          # the fall-off may differ from belt to belt (haze), smoothly
        s.free = np.concatenate([np.stack([L**a*f for a in (1, 2) for f in (np.cos(ph), np.sin(ph))], 1), L[:, None]*lh, L[:, None]**2*lh, F], 1); s.law = s.lawall[s.on]; nf = s.free.shape[1]; D = np.zeros((nl - 2, nf)); [D.__setitem__((i, slice(nf - nl + i, nf - nl + i + 3)), [1, -2, 1]) for i in range(nl - 2)]; s.R = D.T @ D*2. + np.eye(nf)*1e-3
        s.inb = (abs(s.E) > 0).all(0); z_ = np.fft.irfft2(s.Z*s.T*s.inb, s=(H, W)); s.tail, s.head = z_[s.off]/lev, z_[s.on]/s.law          # what a perfect blur would show beside the edges: the frames end at the telescope's limit, which alone draws faint lines (before 2026-12-26 this was left out on the globe: the fit then lowered real contrast at 6-12 px)
    def rows(s, pic, tail=False):          # one column per picture: globe relative to its law, sky relative to the globe's level
        a = np.concatenate([pic[..., s.on]/s.law, (pic[..., s.off] )/s.level], -1); a[..., s.on.sum():] -= s.tail if tail else 0.; a[..., :s.on.sum()] -= s.head if tail else 0.; return a
    def clean(s, a, use):          # take out belts, fall-off and the dark level (of the used azimuths)
        n = s.on.sum(); g, k = use[s.on], use[s.off]; F = s.free[g]; b = a[..., :n][..., g]; b = b - (b @ F) @ np.linalg.inv(F.T @ F + s.R) @ F.T; c = a[..., n:][..., k]; return np.concatenate([b, c - c.mean(-1, keepdims=True)], -1)
    def prepare(s, kinds):
        if getattr(s, 'kq', None) != kinds: b = basis(*s.HW, kinds); s.kq = kinds; f = lambda e: np.stack([s.rows(np.fft.irfft2(e*s.T*q, s=s.HW)) for q in b]); s.G = np.stack([f(e) for e in s.E]); s.GZ = f(s.Z)
    def solve(s, kinds, use=None, sd=None, noise=.012, grain=4., half=None):
        s.prepare(kinds); use = np.ones(s.HW, bool) if use is None else use; sd = sds(kinds) if sd is None else sd; h = slice(None) if half is None else slice(half, half + 1); G = s.clean(s.G[h].mean(0), use); Z = s.clean(s.GZ, use); y = -s.clean(s.rows(s.P0[h].mean(0), True), use)
        C = Z @ Z.T; Gh = (G @ Z.T) @ np.linalg.inv(C + 1e-3*np.trace(C)/len(C)*np.eye(len(C))) @ Z; q = 1/(noise*grain)**2; N = Gh @ Gh.T*q + np.diag(1/sd**2); V = np.linalg.inv(N); return V @ (Gh @ y)*q, np.sqrt(np.diag(V))
    def apply(s, kinds, a): return s.P0 if not len(a) else s.P0 + np.fft.irfft2(s.E*s.T*np.tensordot(a, basis(*s.HW, kinds), 1), s=s.HW)
    def left(s, kinds, a, use=None, far=20.):          # ringing left (rms, % of the level): means along the edges over 30 degrees x 1 px, product of the two halves (free of noise), up to `far` px from the edge
        use = np.ones(s.HW, bool) if use is None else use; e = s.clean(s.rows(s.apply(kinds, a), True), use); n = (s.on & use).sum(); o = []
        for m, q in ((s.on & use, e[:, :n]), (s.off & use, e[:, n:])): d = s.dist[m]; k = d < far; i = ((s.az[m]//30).astype(int)*64 + np.clip(d, 0, 63).astype(int))[k]; c = np.bincount(i, minlength=800); f = [np.bincount(i, x[k], minlength=800)/np.maximum(c, 1) for x in q]; w = c*(c > 8); t = (w*f[0]*f[1]).sum()/w.sum(); o.append(100*np.sign(t)*np.sqrt(abs(t)))
        return np.array(o)
KINDS = ('1', 'c2', 's2', 'c', 's', 'c3', 's3')
def globe_of(planet, utc, north=1):          # everything from the ephemeris; right in the picture = pole x observer
    import ephem; g = ephem.geometry(planet, utc); z = g['pole']; x = g['to_e'] - (g['to_e'] @ z)*z; x /= np.linalg.norm(x); y = np.cross(z, x); dl = np.degrees(np.arctan2(g['to_s'] @ y, g['to_s'] @ x)); return Globe(g['B_earth'], g['B_sun'], dl*north, g['flat'], RINGS.get(planet), north), g
def measure(Z, planet, utc, kinds=KINDS, say=print):
    gl, g = globe_of(planet, utc); A, B = Z['A'], Z['B']; H, K = A.shape[1:]; W = 2*(K - 1); E = A/np.maximum(B, 1e-7*B.max((1, 2), keepdims=True)); k2 = np.fft.fftfreq(H)[:, None]**2 + np.fft.rfftfreq(W)[None]**2; P = np.fft.irfft2(E.mean(0)*np.exp(-2*np.pi**2*(4/2.3548)**2*k2), s=(H, W)); R = float(g['ang_radius_arcsec']/Z['pix'])
    clear = lambda u, v: gl.bare(u, v, .06) | (~gl.ringzone(u, v, .08) & (np.hypot(u, v/gl.pol) >= 1)); t = axis(P); t = t if t < 90 else t - 180; b = ndi.gaussian_filter(P, 3) > .5*np.percentile(P, 99.5); p, sc = outline(P, (*ndi.center_of_mass(b), R), t, gl.pol, clear, R); c = Z['crop']; pad = [int(q) for q in Z['pad']]; F = Edge(E, gl, t, p, BEAM, pad, (int(c[2]), int(c[3])))
    a, e = F.solve(kinds); h = [F.solve(kinds, half=i)[0] for i in (0, 1)]; n = len(PER); say(f'{planet}: radius {R:.2f} px, equator {t:+.2f} deg, centre {p[0]:.1f} {p[1]:.1f}, Sun {np.degrees(gl.dl):+.1f} deg to the right; {F.on.sum()} px of globe, {F.off.sum()} px of sky\nperiod, px   ' + ' '.join('%6.1f' % q for q in PER))
    for i, q in enumerate(kinds): j = slice(i*n, (i + 1)*n); say(f'  {q:3s} all     ' + ' '.join('%+6.3f' % v for v in a[j]) + '\n      half 1  ' + ' '.join('%+6.3f' % v for v in h[0][j]) + '\n      half 2  ' + ' '.join('%+6.3f' % v for v in h[1][j]))
    return a, F
if __name__ == '__main__':
    import sys, torch; sys.path[:0] = ['scripts/fast', 'scripts']; import fmfbd as fm, framepower as fp; torch.set_grad_enabled(False); lab, out, planet, utc = sys.argv[1:5]; kinds = tuple(sys.argv[5].split(',')) if len(sys.argv) > 5 else KINDS; Z = dict(np.load(f'data/fast_{lab}.npz', allow_pickle=True)); a, F = measure(Z, planet, utc, kinds); H, W = F.HW
    T = 1 + np.tensordot(a, basis(H, W, kinds), 1); T = 1/(T*np.maximum(1, .3/np.maximum(abs(T), 1e-9))); c = Z['crop']; g = fm.Grid(int(c[2]), int(c[3])); g = g if (g.Hf, g.Wf) == (H, W) else fm.Grid(int(c[2]), int(c[3]), H, W); t = g.toq(torch.as_tensor(T, device=fm.dev)).cpu().numpy(); q = Z.get('framepower', np.zeros((2, 20))); fp.write(Z, T, t, out, ('', '0', '2'), np.r_[q[0], np.zeros(20)][:20], np.r_[q[1], np.zeros(20)][:20])
