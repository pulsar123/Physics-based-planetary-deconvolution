"""fullframe: one deconvolution of the whole stack, without tiles.  The blur is T(k) = telescope (aberrations of one solved tile) x turbulence x measured correction at fine scales; the strength of the
turbulence may change gradually over the frame (measured by the spectral ratio, stack.py).  Outside the stack nothing is assumed: the picture itself fills it in (EM), no edge effects.
  Blur(H, W, spec)   the blur on a grid, applied to pictures;  solve() -> pictures of the whole stack and of its two halves"""
import math, numpy as np, torch, coarse, image
from scipy import ndimage as ndi
dev = 'cuda'; f32, f64 = torch.float32, torch.float64
def pupil(stat, D, eps, lam, n=512, flip=(1, 1), span=4):
    x = (np.arange(n) - n/2)/n*span*D; X, Y = np.meshgrid(x*flip[0], x*flip[1]); r = np.hypot(X, Y)/(D/2); t = np.arctan2(Y, X); W = sum((c*coarse.zernike(j, np.minimum(r, 1), t) for j, c in enumerate(stat, 2) if j > 3 and abs(c) > 1e-6), np.zeros_like(r)); return ((r < 1) & (r > eps))*np.exp(2j*np.pi*W*1e-6/lam), x[1] - x[0]
def otf(stat, D, eps, lam, pix, ky, kx, flip): P, dx = pupil(stat, D, eps, lam, flip=flip); n = len(P); O = np.fft.fftshift(np.fft.ifft2(abs(np.fft.fft2(P))**2)); O = O/O[n//2, n//2].real; s = lam/math.radians(pix/3600)/dx; c = [ky*s + n/2, kx*s + n/2]; return ndi.map_coordinates(O.real, c, order=1) + 1j*ndi.map_coordinates(O.imag, c, order=1)
class Blur:
    def __init__(s, H, W, sp, q=None, field=None):      # sp: dict(stat, D, eps, lam, pix, flip, p=(r0 cm, tilt share, extra variance), ks, corr);  q (H, W): relative change of the turbulence exponent over the frame;  field(y, x) -> change of the aberrations there [um rms, like stat]
        ky, kx = np.meshgrid(np.fft.fftfreq(H), np.fft.rfftfreq(W), indexing='ij'); k = np.hypot(ky, kx); lam, D = sp['lam'], sp['D']; O = otf(sp['stat'], D, sp['eps'], lam, sp['pix'], ky, kx, sp['flip']); rho = k*lam/math.radians(sp['pix']/3600); q0 = sp['p'][0]/100*(lam/500e-9)**1.2
        E = 3.44*(rho/q0)**(5/3)*np.clip(1 - sp['p'][1]*np.minimum(rho/D, 1)**(1/3), 0, None); C = np.interp(np.log(np.maximum(k, 1e-6)), np.log(sp['ks']), sp['corr']); T = O*np.exp(-E - 2*np.pi**2*k**2*sp['p'][2])*C*np.sinc(kx)**2*np.sinc(ky)**2
        if 'Etab' in sp: l, Et, Eq = sp['Etab']; lk_ = np.log(np.maximum(k, 1e-6)); f = lambda v: np.where(lk_ < l[0], v[0]*np.exp((lk_ - l[0])*(np.log(v[1]/v[0])/(l[1] - l[0]))), np.interp(lk_, l, v)); T = O*np.exp(-f(Et))*np.sinc(kx)**2*np.sinc(ky)**2; E = f(Eq)          # total exponent as a table (continued)
        s.H, s.W = H, W
        if 'R2' in sp:          # smooth two-dimensional correction (scale, direction 0..180 deg; the other half plane is the complex conjugate)
            nt = sp['R2'].shape[1]; R = np.concatenate([sp['R2'], sp['R2'][:, :1].conj()], 1); t = np.arctan2(ky, kx); neg = t < 0; t = np.where(neg, t + np.pi, t)/np.pi*nt; i = np.interp(np.log(np.maximum(k, 1e-6)), sp['lk'], np.arange(len(sp['lk']))); g = lambda a: ndi.map_coordinates(a, [i, t], order=1, mode='nearest'); q_ = g(R.real) + 1j*g(R.imag); q_ = np.where(neg, q_.conj(), q_); f = np.clip((np.log(np.maximum(k, 1e-6)) - sp['lk'][0] + .3)/.3, 0, 1); T = T*(1 + f*(q_ - 1))
        T = T*np.exp(-2j*np.pi*(ky*sp.get('shift', (0, 0))[0] + kx*sp.get('shift', (0, 0))[1])); s.T = torch.as_tensor(T, device=dev).to(torch.complex64); s.E = torch.as_tensor(E, device=dev).to(f32); s.q = None
        if field is not None:   # aberrations change too: exact blur at the nodes of a coarse grid, blended linearly in between (gradual, no tiles)
            ny, nx = max(2, round(H/800) + 1), max(2, round(W/800) + 1); yn, xn = np.linspace(0, H - 1, ny), np.linspace(0, W - 1, nx); hat = lambda n, m: torch.stack([(1 - abs(torch.arange(n, device=dev)/(n - 1)*(m - 1) - i)).clamp(min=0) for i in range(m)]); s.wy, s.wx = hat(H, ny), hat(W, nx); O_ = np.where(abs(O) > 1e-4, O, 1e-4); s.rest = torch.as_tensor(np.where(abs(O) > 1e-4, T, 0)/O_, device=dev).to(torch.complex64)
            s.node = []; sc = lam/math.radians(sp['pix']/3600); s.g = None
            for i, y in enumerate(yn):
                for j, x in enumerate(xn):
                    Pu, dx = pupil(np.asarray(sp['stat'], float) + field(y, x), D, sp['eps'], lam, flip=sp['flip']); o = np.fft.fftshift(np.fft.ifft2(abs(np.fft.fft2(Pu))**2)); o = o/o[256, 256].real; yi, xi = int(y), int(x); v = float(q[max(yi - 200, 0):yi + 200, max(xi - 200, 0):xi + 200].mean()) if q is not None else 0.; s.node.append((i, j, torch.as_tensor(np.stack([o.real, o.imag])[None], device=dev).to(f32), v))
            s.g = torch.stack([(torch.as_tensor(kx, device=dev)*sc/dx + 256)/511*2 - 1, (torch.as_tensor(ky, device=dev)*sc/dx + 256)/511*2 - 1], -1)[None].to(f32); s.q = 'nodes'
        elif q is not None:       # exp(-E (1 + q)) = sum_m w_m(place) exp(-E (1 + q_m)), q_m on a fixed ladder, w: linear interpolation; changes as gradually as q itself
            lo, hi = float(q.min()), float(q.max()); n = max(2, int(math.ceil((hi - lo)/.06)) + 1); s.lad = torch.linspace(lo, hi, n).tolist(); st = (hi - lo)/(n - 1); s.w = [(1 - (q - v).abs()/st).clamp(min=0) for v in s.lad]; s.q = q
    def __call__(s, x):         # x (n, H, W)
        X = torch.fft.rfft2(x)
        if s.q is None: return torch.fft.irfft2(X*s.T, s=(s.H, s.W))
        if s.q == 'nodes':
            y = torch.zeros_like(x)
            for i, j, o, v in s.node: t = torch.nn.functional.grid_sample(o, s.g, mode='bilinear', align_corners=True)[0]; y += s.wy[i][:, None]*s.wx[j][None]*torch.fft.irfft2(X*(s.rest*torch.exp(-s.E*v)*torch.complex(t[0], t[1])), s=(s.H, s.W))
            return y
        return sum(w*torch.fft.irfft2(X*(s.T*torch.exp(-s.E*v)), s=(s.H, s.W)) for v, w in zip(s.lad, s.w))
def continued(fits, gain, ref, k0=1/14, k1=1/40, say=None, slope=5/3):          # fits: capture -> tilefit specs.  The exponent measured on the tile (turbulence, correction, motion) is trusted down to 1/k0 px; finer: E = c k^(5/3), Kolmogorov turbulence (the shadow ruler finds 1.5 or more, FINDINGS 39; slope=None: the slope measured at 14-40 px).
    # (The short-exposure formula falls back to E = 0 at the telescope's limit; a sum of thousands of frames cannot do that.)   gain: shadow ruler, share of the exponent of the reference blur taken away from all
    l = np.linspace(math.log(1/130), math.log(.6), 400); kg = np.exp(l); raw = {}
    def expo(sp): rho = kg*sp['lam']/math.radians(sp['pix']/3600); q0 = sp['p'][0]/100*(sp['lam']/500e-9)**1.2; return 3.44*(rho/q0)**(5/3)*np.clip(1 - sp['p'][1]*np.minimum(rho/sp['D'], 1)**(1/3), 0, None)
    Er = expo(ref); m = (kg > k1) & (kg < k0); i0 = int(np.searchsorted(kg, k0)) - 1
    for c, f in fits.items():
        for key, sp in f.items(): E = expo(sp); Et = E - np.log(np.interp(l, np.log(sp['ks']), sp['corr'])) + 2*np.pi**2*kg**2*sp['p'][2] - gain*Er; raw[c, key] = (E, np.maximum(Et, 1e-4), np.polyfit(l[m], np.log(np.maximum(Et[m], 1e-4)), 1)[0])
    a = slope or float(np.mean([v[2] for (c, key), v in raw.items() if key[0] == "sharp"])); out = {c: {} for c in fits}
    for (c, key), (E, Et, _) in raw.items():
        sp = dict(fits[c][key]); go = np.where(kg > k0, (kg/kg[i0])**a, 1); w = np.convolve(np.pad(np.where(kg > k0, Et[i0]*go, Et), 6, mode='edge'), np.ones(13)/13, 'valid'); q = np.where(kg > k0, E[i0]*go, E); R = np.array(sp['R2']); R[sp['lk'] > math.log(k0)] /= abs(R[sp['lk'] > math.log(k0)]).mean(1, keepdims=True); sp.update(Etab=(l, w, q), R2=R); out[c][key] = sp
    if say: say('turbulence exponent finer than %.0f px continued with slope %.2f (single sets %s)' % (1/k0, a, ' '.join('%.2f' % v[2] for (c, key), v in raw.items() if key[0] == 'sharp')))
    return out
def noisevar(d, lo=1/9, hi=1/5.5):         # d: (half1 - half2)/2 of a stack, interior: variance per pixel of white noise with the density of the ring lo..hi
    h, w = d.shape; W = torch.hann_window(h, device=dev)[:, None]*torch.hann_window(w, device=dev)[None]; F = torch.fft.rfft2((d - d.mean())*W).abs()**2; k = torch.hypot(torch.fft.fftfreq(h, device=dev)[:, None], torch.fft.rfftfreq(w, device=dev)[None]); m = (k > lo) & (k < hi); return float(F[m].mean()/(W**2).sum())
def solve(sets, lam, beta, eps, scale, outer=3, its=200, x0=None, log=None, pos=False, lmap=None):
    """sets: list of (y (nc, H, W), M (H, W), [Blur per colour], [noise variance per colour]): every capture with its own blur, area and noise -> picture (nc, H, W).
    Per round the residual M (y - H x) of every capture is sent back through its mean blur; the smoothing rule then sees the whole picture at once"""
    sets = [(y.to(dev), M, b, v) for y, M, b, v in sets]; nc, H, W = sets[0][0].shape; v0 = [min(s[3][c] for s in sets) for c in range(nc)]; B = torch.stack([sum(b[c].T.abs()**2*(v0[c]/v[c]) for y, M, b, v in sets) for c in range(nc)])[None]; warm = None
    x = x0.clone() if x0 is not None else torch.stack([sum(y[c]*M for y, M, b, v in sets)/sum(M for y, M, b, v in sets).clamp(min=1e-3) for c in range(nc)])
    if x0 is None: m = sum(M for y, M, b, v in sets).clamp(max=1); x = x*m + (1 - m)*x.flatten(1)[:, ::7].median(1).values[:, None, None]
    for o in range(outer):
        A = []
        for c in range(nc):
            X = torch.fft.rfft2(x[c]); a = 0
            for y, M, b, v in sets: a = a + (b[c].T.abs()**2*X + torch.conj(b[c].T)*torch.fft.rfft2(M*(y[c] - b[c](x[c][None])[0])))*(v0[c]/v[c])
            A.append(a.to(torch.complex64)); del X, a
        image.solve2.state = None; torch.cuda.empty_cache(); xn = image.solve2(torch.stack(A)[None], B, [v/2 for v in v0], [lam], beta, x[None], eps=eps, iters=its, pos=pos, scale=scale, warm=warm, keep=True, own=True, lmap=lmap)[0]; warm = image.solve2.state; ch = float((xn - x)[0].std()/xn[0].std()); x = xn
        if log: log(f'   round {o + 1}: change {100*ch:.2f} %')
    return x
