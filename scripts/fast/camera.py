"""camera: what the numbers of a raw file mean, for any camera, measured on the capture itself.  Nothing has to be known about the camera.
  pattern(A, named)      colour pattern of the 2 x 2 cell: the named one is checked against the frames; a camera without colour filters is recognised ('MMMM')
  measure(A, bayer)      per colour: gain (DN per electron), read noise, zero level, and whether the camera removes hot pixels itself -- from the noise of the frames.
      The noise is what a mixed fourth difference of neighbouring pixels of one colour leaves (it takes out everything smooth; what detail of the target is left is the same in the next frame and is subtracted); it is compared
      with the local brightness, and the same quantity is made with the camera model (detector.py: Poisson light, read noise, zero level, clipping, rounding, hot-pixel removal), whose gain and read noise are changed until
      both agree.  The darkest corner of the frames gives the zero level (sky light included: it carries no information) and the noise there.
  codes                  cameras with more than 8 bits: the frames are kept as 256 codes whose steps are finer than the noise at every brightness; the solver uses the exact probability of every code (detector.py: edges)
  prepare(path, tag, bayer) -> path of the 8-bit file, dict for the settings (solve.py: "cam")
All levels in the settings are in working units: the target peaks at PEAK, whatever the exposure, gain and bit depth.  So every number of the solver that is a brightness has the same meaning for every capture.
usage: camera.py capture [pattern]          prints what is measured"""
import sys, os, math, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rawio; from detector import Detector
dev = 'cuda'; f32, f64 = torch.float32, torch.float64; PEAK = 180.0
K1, K2 = torch.tensor([1., -4., 6., -4., 1.])/math.sqrt(70), torch.ones(5)/5          # fourth differences in both directions: only what changes from pixel to pixel
def lat(b): return {ch: [(i//2, i % 2) for i, c in enumerate(b) if c == 'RGB'[ch] or c == 'M'] for ch in (0, 1, 2)}
def sample(A, budget=3.5e8, pairs=True):          # pairs of consecutive frames spread over the capture
    N, H, W = A.shape; n = int(np.clip(budget/(H*W*A.dtype.itemsize), 8, 192)); i = np.unique(np.linspace(0, max(N - 2, 0), min(n//2, max(N - 1, 1))).astype(int)); i = np.unique(np.r_[i, np.minimum(i + 1, N - 1)]) if pairs else i
    with ThreadPoolExecutor(8) as ex: return i, np.stack(list(ex.map(lambda k: np.array(A[k]), i)))
def pattern(A, named=None, log=print):
    """-> pattern of the 2 x 2 cell.  named: from the file header or the user (None: unknown)"""
    _, q = sample(A, 1.2e8, False); q = q[:, :A.shape[1]//2*2, :A.shape[2]//2*2].astype(np.float32); m = q.mean(0); L = np.stack([m[a::2, b::2] for a in (0, 1) for b in (0, 1)]); L = L[:, :L.shape[1]//4*4, :L.shape[2]//4*4].reshape(4, L.shape[1]//4, 4, L.shape[2]//4, 4).mean((2, 4)).reshape(4, -1); s = L.sum(0); sky = np.percentile(L, 5, 1); on = s - s.min() > .3*(np.partition(s, -9)[-9] - s.min()); v = (L[:, on] - sky[:, None]).sum(1); v = v/v.mean(); mono = v.max()/v.min() < 1.03; g = 'main' if abs(v[0] - v[3]) < abs(v[1] - v[2]) else 'other'
    if named and set(named) == {'M'}: return 'MMMM'
    if named:
        if not mono and (g == 'main') != (named[0] == 'G') and max(abs(v[0] - v[3]), abs(v[1] - v[2])) > .08: log(f'   WARNING: the capture says {named}, but the two pixels of equal brightness lie on the other diagonal (brightness of the four pixels of a cell {np.round(v, 2)}); wrong pattern?  --bayer')
        return named
    if mono: log(f'   no colour pattern in the frames (brightness of the four pixels of a cell {np.round(v, 2)}): camera without colour filters'); return 'MMMM'
    p = 'GRBG' if g == 'main' else 'RGGB'; log(f'   colour pattern not named in the file: {p} assumed (greens found in the frames; which of the others is red cannot be seen: --bayer {"GBRG" if g == "main" else "BGGR"} if red and blue come out exchanged)'); return p
def stats(D, ed, hi, near=None):
    """D (n, h, w): frames of one colour.  -> sums per brightness bin: number, brightness, noise power of one pixel, share of zeros, noise power x neighbouring frame (near: index of the frame's partner, -1: none)"""
    x = D[:, None].float(); k = K1.to(x); h = torch.nn.functional.conv2d(torch.nn.functional.conv2d(x, k.view(1, 1, 5, 1)), k.view(1, 1, 1, 5))[:, 0]; b = K2.to(x); f = lambda q: torch.nn.functional.conv2d(torch.nn.functional.conv2d(q, b.view(1, 1, 5, 1)), b.view(1, 1, 1, 5))[:, 0]; m = f(x); top = -torch.nn.functional.max_pool2d(-(x < hi).float(), 5, 1)[:, 0]; ok = top > 0
    g = torch.zeros_like(m); u = m[:, 2:, 1:-1] - m[:, :-2, 1:-1]; v = m[:, 1:-1, 2:] - m[:, 1:-1, :-2]; g[:, 1:-1, 1:-1] = torch.maximum(u.abs(), v.abs()); i = torch.bucketize(m.contiguous(), ed); nb = len(ed) + 1; one = lambda w, i_: torch.bincount(i_.reshape(-1), weights=w.reshape(-1).double(), minlength=nb)
    c = one(ok.float(), i); v0 = one(h*h*ok, i)/c.clamp(min=1); ok = ok & (h*h < 30*v0[i].float()) & (g < 1.0*torch.sqrt(v0[i].float()) + .02*(m - ed[0]).clamp(min=0) + 1e-6 + 1.0*(v0[i] < 1e-9)); n = one(ok.float(), i); o = [n, one(m*ok, i)/n.clamp(min=1), one(h*h*ok, i)/n.clamp(min=1), one((D[:, 2:-2, 2:-2] == 0)*ok, i)/n.clamp(min=1)]          # hot pixels and steep edges are left out
    if near is None: return torch.stack(o)
    j = near >= 0; a, e = torch.nonzero(j).ravel(), near[j]; w = (ok[a] & ok[e]).float(); q = one(w, i[a]); return torch.stack(o + [one(h[a]*h[e]*w, i[a])/q.clamp(min=1)])
def hot(D, sd, top):
    """histogram of (pixel - brightest of its four neighbours of the same colour), in raw steps: a camera that removes hot pixels has a cliff there, at its threshold"""
    x = D.float(); m = torch.maximum(torch.maximum(x[:, :-2, 1:-1], x[:, 2:, 1:-1]), torch.maximum(x[:, 1:-1, :-2], x[:, 1:-1, 2:])); d = (x[:, 1:-1, 1:-1] - m); return torch.bincount((d[d > 0]).long().clamp(max=top), minlength=top + 1).double()
def cliff(h, least=100, deep=.8):
    """threshold of the hot-pixel removal (in bins) from the histogram: a break in its slope over two bins, compared with the slopes before and after it.  -1: none"""
    l = np.log(np.maximum(h, .5)); best = (0, -1)
    for k in range(3, len(h) - 5):
        if h[k] < least: break
        e = l[k + 2] - l[k] - .5*(l[k] - l[k - 2] + l[k + 4] - l[k + 2]); best = min(best, (e, k))
    if best[0] > -deep: return -1.0
    k = best[1]; a, z = l[k] + .5*(l[k] - l[k - 2]), l[k + 2] - .5*(l[k + 4] - l[k + 2]); c = float(np.clip((h[k + 1] - math.exp(z))/max(math.exp(a) - math.exp(z), 1e-9), 0, 1)); return k + 1 + (math.sqrt(2*c) - 1 if c < .5 else 1 - math.sqrt(2*(1 - c)))          # a difference of two rounded numbers is spread over two bins (triangle)
def corner(A, box=100, n=400):                    # the darkest corner of the frames, any bit depth
    N, H, W = A.shape; b = min(box, H//6*2, W//6*2); ix = np.unique(np.linspace(0, N - 1, n).astype(int)); y1, x1 = (H - b)//2*2, (W - b)//2*2
    with ThreadPoolExecutor(8) as ex: q = np.stack(list(ex.map(lambda i: (lambda f: np.stack([f[:b, :b], f[:b, x1:x1 + b], f[y1:y1 + b, :b], f[y1:y1 + b, x1:x1 + b]]))(np.asarray(A[i])), ix)), 1)
    return q[int(np.argmin(q.reshape(4, -1).mean(1)))]
def measure(A, bayer, log=print):
    """-> dict(gain, read_e, b (per colour, raw units), thr (raw units, -1: no hot-pixel removal; per colour), peak, dark, noise (raw units), sat, step)"""
    ix, q = sample(A); H, W = A.shape[1]//2*2, A.shape[2]//2*2; L = lat(bayer); mono = 'M' in bayer; top = int(q.max()); full = {np.dtype('uint8'): 255}.get(A.dtype, 65535); hs = np.bincount(q.reshape(-1), minlength=top + 1); v = np.nonzero(hs)[0]; step = int(np.gcd.reduce(v)) or 1; sat = top if top >= full or (hs[top] > 50 and hs[top] > 8*hs[max(0, top - 3*step):top].max()) else full + 1; C = corner(A); D = torch.as_tensor(q.astype(np.int32)); near = torch.full((len(ix),), -1, device=dev); near[:-1] = torch.as_tensor(np.where(np.diff(ix) == 1, np.arange(1, len(ix)), -1), device=dev); o = dict(gain={}, read_e={}, b={}, sat=sat, step=step); colours = (1,) if mono else (1, 0, 2); best = None
    chunk = max(2, int(1.2e8/(H*W)))//2*2; T = {}
    for ch in colours:
        dk = np.stack([C[:, a::2, b::2] for a, b in L[ch]]); sky, zeros = float(dk.mean()), float((dk == 0).mean()); g3 = D[:, L[ch][0][0]:H:2, L[ch][0][1]:W:2].to(dev); m5 = torch.nn.functional.avg_pool2d(g3[::4].float()[:, None], 5, 3)[:, 0]; pk = float(torch.topk(m5.reshape(-1), max(20, m5.numel()//20000)).values[-1]); lo = min(sky, float(torch.quantile(m5.reshape(-1)[::max(1, m5.numel()//1000000)], .02)))
        ed = torch.as_tensor(lo + (pk - lo)*np.linspace(.02, 1, 25)**1.6, device=dev, dtype=f32); acc = 0; lats = L[ch]
        for a, b in lats:
            g3 = D[:, a:H:2, b:W:2].to(dev)
            for k in range(0, len(g3), chunk): r = near[k:k + chunk].clone(); r = torch.where((r >= 0) & (r - k < min(chunk, len(g3) - k)), r - k, torch.full_like(r, -1)); s = stats(g3[k:k + chunk], ed, min(sat, full + .5), r); w = torch.stack([s[0], *(s[0]*s[1:])]); acc = acc + w
        n = acc[0].clamp(min=1); m, V, Z, X = [(acc[i]/n).cpu().numpy() for i in (1, 2, 3, 4)]; n = acc[0].cpu().numpy(); T[ch] = dict(m=m, V=V - np.clip(X, 0, None), Z=Z, n=n, sky=sky, zeros=zeros, pk=pk, vd=float(np.mean([hv(dk[i]) for i in range(len(dk))])), dk=dk)
        del g3
    peak = max(t['pk'] - t['sky'] for t in T.values())
    wide = max(1, round(math.sqrt(min(t['vd'] for t in T.values()))/step/3))*step; o['thr'] = {}
    for ch in colours:          # hot-pixel removal inside the camera?
        h = 0
        for a, b in L[ch]: g3 = D[:, a:H:2, b:W:2].to(dev); h = h + sum(hot(torch.div(g3[k:k + chunk], wide, rounding_mode='floor'), None, 120) for k in range(0, len(g3), chunk))
        c_ = cliff(h.cpu().numpy()[:119]); o['thr'][ch] = c_*wide if c_ > 0 else -1.0
    if o['thr'][1] < 0: o['thr'] = {ch: -1.0 for ch in colours}          # a property of the camera: all colours or none; the green shows it best
    else: o['thr'] = {ch: v if v > 0 else o['thr'][1] for ch, v in o['thr'].items()}
    clipped = all(T[ch]['zeros'] > .2 for ch in colours); Q = {}
    for ch in colours:
        t = T[ch]; m, V, n = t['m'], t['V'], t['n']; t['dark'] = dark = not clipped and t['pk'] - t['sky'] > 6*math.sqrt(max(t['vd'], 1/12)); lo = t['sky'] + .05*(t['pk'] - t['sky']) if dark else max(1.5*step, .03*t['pk']) if clipped else 0; ok = (n > 300) & (m > lo) & (m < min(sat, full)*.97); low = ok & (m < .55*min(sat, full)); g_ = float(np.median(V[low]/np.maximum(m[low] - t['sky'], 1e-3))) if low.sum() > 2 else float(np.min(V[ok]/np.maximum(m[ok] - t['sky'], 1e-3))) if ok.any() else 1.0; ok &= m + 5*np.sqrt(np.maximum(g_*(m - t['sky']), 0) + t['vd']) < sat          # nothing that touches the upper end
        if ok.sum() < 3: ok = (n > 40) & (m > lo) & (m < .8*sat)
        if ok.sum() > 1 and V[ok].max() > 0: Q[ch] = dict(m=m[ok], V=V[ok], Z=t['Z'][ok], n=n[ok], t=t, thr=o['thr'][ch], ch=ch)
    F = fit(list(Q.values()), step, True, False) if clipped and Q else {ch: fit([q], step, False, T[ch]['dark'])[ch] for ch, q in Q.items()}; good = {ch: v for ch, v in F.items() if v[3] < .3 and v[0] > 0}          # sky clipped at 0: one zero level and read noise (in electrons) for the three colours
    for ch in colours:
        t = T[ch]; dark = t['dark']; below = -(t['sky'] + .5*step*(t['sky'] > step))
        if ch in good: g, r_, b, sc = good[ch]; how = f'(noise fits to {100*sc:.0f} %)'
        elif good: g, r_, b, _ = next(iter(good.values())); b = below if not clipped else b; how = '(taken from another colour)'
        else: r_ = 1.3; g = max(math.sqrt(max(t['vd'] - step**2/12, 0)) if not clipped else zero_level(t['dk'], 1.0, 1.0, 1.0, o['thr'][ch], step)[1], .15*step)/r_; b = below if not clipped else 2*g; how = '(NOT measured, the target is too small or too faint: guessed from the dark noise)'
        o['gain'][ch], o['read_e'][ch], o['b'][ch] = g, r_, b; t['fit'] = f'gain {g:.4g} DN/e {how}, read noise {r_:.2f} e, zero level {-b:.2f} DN' + (' (sky clipped at 0)' if clipped else '' if dark else ' (no dark sky: from the noise)')
    o['sure'] = bool(good)
    if mono: [o[k].update({0: o[k][1], 2: o[k][1]}) for k in ('gain', 'read_e', 'b', 'thr')]
    o['clipped'] = clipped
    o['peak'] = max(T[ch]['pk'] + o['b'][ch] for ch in colours); o['dark'] = min(-o['b'][ch] for ch in colours); o['noise'] = min(math.sqrt(max(T[ch]['vd'], step**2/12)) for ch in colours)
    for ch in colours: log(f'   camera, {("red", "green", "blue")[ch] if not mono else "all pixels"}: ' + T[ch]['fit'])
    log(f'   target up to {o["peak"]/o["gain"][1]:.0f} electrons per pixel; ' + ('the camera removes hot pixels (threshold ' + ' '.join(f'{o["thr"][ch]:.1f}' for ch in colours) + ' DN)' if o['thr'][1] >= 0 else 'no hot-pixel removal by the camera') + (f'; raw numbers in steps of {step}' if step > 1 else '') + (f'; {100*over:.2g} % of the target is overexposed' + ('   WARNING: what is overexposed is lost and falsifies the rest: shorter exposure or lower gain' if over > .002 else '') if (over := float((q >= sat).sum()/max((q >= .5*min(sat, np.quantile(q, .9999))).sum(), 1))) > 1e-4 else '')); return o
class Fine(Detector):               # the camera with its original numbers (any bit depth), for the comparison
    def __init__(s, g, r, b, thr, step): super().__init__(g, r, b, thr); s.step = step
    def simulate(s, l, gen=None):
        from detector import rule; e = torch.randn(l.shape, device=l.device, generator=gen)*s.r; return torch.floor(rule((s.g*torch.poisson(l.clamp(min=0)/s.g, generator=gen) + s.g*e - s.b).clamp(min=0), s.thr)/s.step)*s.step
def fit(Q, step, clipped, dark):
    """gain, read noise (electrons), zero level (b: raw units below 0) with which the camera model shows the measured noise V and share of zeros Z at the brightnesses m, for the colours Q together -> {ch: (g, r, b, scatter)}"""
    for q in Q:          # brightness steps without a usable number (too few pixels) do not count
        ok = np.isfinite(q['m']) & np.isfinite(q['V']) & np.isfinite(q['Z']) & (q['n'] > 1); [q.__setitem__(a, np.asarray(q[a])[ok]) for a in ('m', 'V', 'Z', 'n')]
    N = len(Q); g0 = []
    for q in Q: t = q['t']; q['pd'] = t['sky'] + .5*step*(t['sky'] > step); q['vd'] = max(t['vd'], 1e-6); q['w'] = 1/np.sqrt(2/q['n'] + .05**2); m = q['m']; g0.append(math.log(max(np.average(q['V']/np.maximum(m - min(q['pd'], .9*m.min()), .3*m), weights=q['w']), 1e-6)*(1.6 if q['thr'] >= 0 else 1.0))); q['u'] = np.r_[0, np.geomspace(max(.02*m.max(), step*.3), 1.25*m.max(), 26)]
    def params(q, a, be, lr): g = math.exp(a); vd = q['vd']; return (g, math.sqrt(max(vd - step**2/12, .0004*g*g))/g, -q['pd']) if dark else (g, math.exp(lr), g*be) if clipped else (g, 1.5, -g*be)          # dark sky: its light and noise belong to the zero level and read noise
    def model(q, a, be, lr):
        g, r_, b = params(q, a, be, lr); d = Fine(g, r_, b, q['thr'], step); gen = torch.Generator(device=dev); gen.manual_seed(5); u = q['u']; s = torch.as_tensor(u + max(b, 0)*(u > 0), device=dev, dtype=f32); y = d.simulate(s[:, None, None].expand(-1, 384, 384).contiguous(), gen).float()[:, 1:-1, 1:-1]; ms = y.mean((1, 2), dtype=f64).cpu().numpy(); v = np.array([hv(z) for z in y]); z = (y == 0).float().mean((1, 2), dtype=f64).cpu().numpy(); return np.interp(q['m'], ms, v), np.interp(q['m'], ms, z)
    m = Q[0]['m']; be0 = 2.0 if clipped else max(0., m.min()/math.exp(g0[0])*.5); p = np.array(g0 + [be0, 0.0]); p0 = p.copy(); k = list(range(N)) + ([N, N + 1] if clipped else [] if dark else [N]); sd = np.array([9.]*N + [2.0 if clipped else 1e4, .35]); st = np.array([.06]*N + [.3 if clipped else max(.05*be0, .3), .15])
    def res(p, only=None, old=None):
        o = [] if old is None else list(old[:-1])
        for i, q in enumerate(Q):
            if only is not None and only != i: continue
            v, z = model(q, p[i], p[N], p[N + 1]); e = np.log(np.maximum(q['V'], 1e-9)/np.maximum(v, 1e-9))*q['w']; e = np.where(e > 1.5, 1.5 + .3*(e - 1.5), e); e = np.where(e < -4, -4 + .3*(e + 4), e); e = np.r_[e, (q['Z'] - z)/np.sqrt(.03**2 + .25/q['n']) if clipped else []]          # detail of the target can only add to the noise: too high counts less than too low
            if old is None: o.append(e)
            else: o[i] = e
        return o + [((p - p0)/sd)[k]]
    cat = np.concatenate; C = res(p); c = cat(C); lam = 1e-2
    for _ in range(14):
        J = np.stack([(cat(res(p + st*(np.arange(N + 2) == i), i if i < N else None, C if i < N else None)) - c)/st[i] for i in k], 1); ok = False
        for _ in range(5):
            H = J.T @ J; d = -np.linalg.solve(H + lam*np.diag(np.diag(H)) + 1e-12*np.eye(len(k)), J.T @ c); q = p.copy(); q[k] += np.clip(np.nan_to_num(d), -4*st[k], 4*st[k]); q[:N] = np.clip(q[:N], np.array(g0) - 5, np.array(g0) + 5); q[N + 1] = np.clip(q[N + 1], math.log(.3), math.log(8)); C2 = res(q); c2 = cat(C2)
            if c2 @ c2 < c @ c: ok = True; lam /= 4; break
            lam *= 5
        if not ok: break
        small = np.abs((q - p)/st)[k].max() < .05; p, C, c = q, C2, c2
        if small: break
    o = {}
    for i, q in enumerate(Q): v, z = model(q, p[i], p[N], p[N + 1]); e = np.abs(np.log(np.maximum(q['V'], 1e-9)/np.maximum(v, 1e-9))); q['t']['bins'] = (q['m'], q['V']/v, q['n']); o[q['ch']] = (*params(q, p[i], p[N], p[N + 1]), float(np.average(e, weights=q['w'])))
    return o
def refine(path, reg, crop, bayer, cam, log=print, n=512):
    """sky clipped at 0 (its true level is not in the numbers): gain, read noise and zero level once more, now that the frames are registered and the light at every pixel is known.  Noise power and share of zeros at every light
    level, from the sky to the centre of the target, must be those of simulated frames of the same light that get exactly the same treatment.  -> cam with better values"""
    import fmfbd as fm, memory; n = memory.fit(np.clip(1.1e8/(crop[2]*crop[3]), 12, n), 6); keep = fm.ZOOM, fm.BAYER;          # it needs a number of pixels, not of frames (512 frames of 448 x 480)
    fm.ZOOM, fm.BAYER = 1.0, bayer; colours = (1,) if 'M' in bayer else (1, 0, 2); N = len(reg); ix = np.unique(np.linspace(0, N - 1, n).astype(int)); step = float(cam['edges'][1]); Q = []; G = torch.exp(-.5*(torch.arange(-6, 7, device=dev).float()/2.)**2); G = G/G.sum(); low = lambda x: (lambda p: torch.nn.functional.conv2d(torch.nn.functional.conv2d(p, G.view(1, 1, 13, 1)), G.view(1, 1, 1, 13))[:, 0])(torch.nn.functional.pad(x[:, None], (6,)*4, mode='replicate')); K = K1.to(G); hp = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[:, None], K.view(1, 1, 5, 1)), K.view(1, 1, 1, 5))[:, 0]; k8 = torch.ones(1, 1, 3, 3, device=dev)/8; k8[0, 0, 1, 1] = 0
    try:
        for ch in colours:
            fr = fm.Frames(path, reg, ix, tuple(crop), ch); m = len(fr.D); F = fr.D[:, 0].contiguous(); D0 = detector(cam, ch); F, F8 = D0.lin(F), F; del fr; M = F.mean(0, keepdim=True); R = (low(F) + .5*step)/(low(M) + .5*step); hm = hp(M)[0]; mi = M[0, 2:-2, 2:-2]; g = cam['gain'][str(ch)]; ed = torch.as_tensor(np.geomspace(.6*step, max(float(M.max()), 4*step), 15), device=dev, dtype=f32); bv = torch.bucketize(mi.contiguous(), ed); en = torch.as_tensor(np.geomspace(2., 40., 9)*max(step, g/4), device=dev, dtype=f32)
            def look(x8, bv=bv, hm=hm, en=en, lin=D0.lin):          # noise power by light level, share of zeros by level of the eight neighbours
                x = lin(x8); h2 = (hp(x) - hp(x.mean(0, keepdim=True)))**2; b = bv.expand_as(h2).reshape(-1); one = lambda w, b, k: torch.bincount(b, weights=w.reshape(-1).double(), minlength=k); c = one(torch.ones_like(h2), b, 16).clamp(min=1); v = one(h2, b, 16)/c; ok = h2 < 30*v[b].view_as(h2); c = one(ok, b, 16); v = one(h2*ok, b, 16)/c.clamp(min=1); j = torch.bucketize(torch.nn.functional.conv2d(x[:, None], k8)[:, 0].contiguous(), en).reshape(-1); w = torch.bincount(j, minlength=10).double(); z = torch.bincount(j, weights=(x8[:, 1:-1, 1:-1] == 0).double().reshape(-1), minlength=10)/w.clamp(min=1); return [q.cpu().numpy() for q in (v, c, z, w)]
            v, c, z, w = look(F8); leak = torch.bincount(bv.reshape(-1), weights=(hm**2).double().reshape(-1), minlength=16).cpu().numpy()/np.maximum(torch.bincount(bv.reshape(-1), minlength=16).cpu().numpy(), 1); mm = torch.bincount(bv.reshape(-1), weights=mi.double().reshape(-1), minlength=16).cpu().numpy()/np.maximum(torch.bincount(bv.reshape(-1), minlength=16).cpu().numpy(), 1); full = float(D0.lin(torch.full((1,), 254, dtype=torch.uint8, device=dev))[0]); nz = (F8[:, 2:-2, 2:-2] == 0).double().mean(0); nz = torch.bincount(bv.reshape(-1), weights=nz.reshape(-1), minlength=16).cpu().numpy()/np.maximum(torch.bincount(bv.reshape(-1), minlength=16).cpu().numpy(), 1); use = (c > 2000) & (mm < .75*full) & (nz < next(v for v in (.003, .01, .03, .1, 1.) if ((c > 2000) & (mm < .75*full) & (nz < v)).sum() > 1 or v == 1.))          # noise: only where no pixel is cut off at 0 (the flicker of the air makes the rest unequal to a simulation)
            Q.append(dict(ch=ch, M=M, R=R, look=look, v=v, z=z, use=use, sv=np.sqrt(2/np.maximum(c/4, 1) + .02**2 + (.3*leak/np.maximum(v, 1e-9))**2), sz=np.sqrt(.25/np.maximum(w/4, 1) + .003**2 + (.06*z*(1 - z))**2), uz=(w > 800) & (z > .002), m=mm, n=c))
        nq = len(Q); S1 = str(1); p = np.array([math.log(cam['gain'][str(q['ch'])]) for q in Q] + [cam['b'][S1]/cam['gain'][S1], math.log(cam['read_e'][S1])]); p0 = np.r_[p[:nq], 2.5, 0.]; sd = np.r_[np.full(nq, .3), 4., .35]; st = np.r_[np.full(nq, .04), .25, .12]
        def res(p):
            o = []
            for i, q in enumerate(Q):
                g, be, rn = math.exp(p[i]), p[nq], math.exp(p[nq + 1]); d = detector(dict(cam, gain={str(q['ch']): g}, read_e={str(q['ch']): rn}, b={str(q['ch']): g*be}), q['ch']); gen = torch.Generator(device=dev); gen.manual_seed(5); top = float(q['M'].max()); u = np.r_[0, np.geomspace(.05*g, 1.3*(top + g*max(be, 0) + g), 40)]; y = d.lin(d.simulate(torch.as_tensor(u, device=dev, dtype=f32)[:, None, None].expand(-1, 256, 256).contiguous(), gen)).mean((1, 2), dtype=f64).cpu().numpy(); y = np.maximum.accumulate(y + 1e-9*np.arange(len(y))); S = torch.as_tensor(np.interp(q['M'].cpu().numpy(), y, u), device=dev, dtype=f32)*q['R']; x = torch.cat([d.simulate(S[a:a + 128].contiguous(), gen) for a in range(0, len(S), 128)]); v, _, z, _ = q['look'](x); e = np.log(np.maximum(q['v'], 1e-6)/np.maximum(v, 1e-6))/q['sv']; e = np.where(e > 3, 3 + .3*(e - 3), e); o += [e*q['use'], (q['z'] - z)/q['sz']*q['uz']]
            return np.concatenate(o + [(p - p0)/sd])
        c = res(p); lam = 1e-2; first = c @ c; p2 = np.r_[p[:nq], 2.5, 0.]; c2 = res(p2); p, c = (p2, c2) if c2 @ c2 < c @ c else (p, c)
        for _ in range(10):
            J = np.stack([(res(p + st*(np.arange(nq + 2) == i)) - res(p - st*(np.arange(nq + 2) == i)))/2/st[i] for i in range(nq + 2)], 1); ok = False
            for _ in range(5):
                H = J.T @ J; q_ = p - np.clip(np.linalg.solve(H + lam*np.diag(np.diag(H)), J.T @ c), -5*st, 5*st); c2 = res(q_)
                if c2 @ c2 < c @ c: ok = True; lam /= 4; break
                lam *= 6
            if not ok: break
            small = np.abs((q_ - p)/st).max() < .1; p, c = q_, c2
            if small: break
        err = np.sqrt(np.diag(np.linalg.inv(J.T @ J))*max(1., (c @ c)/max(sum(int(q['use'].sum() + q['uz'].sum()) for q in Q) - nq - 2, 1))); new = dict(cam, gain=dict(cam['gain']), read_e=dict(cam['read_e']), b=dict(cam['b'])); [new[k].update({str(q['ch']): float(f'{v:.5g}')}) for i, q in enumerate(Q) for k, v in (('gain', math.exp(p[i])), ('read_e', math.exp(p[nq + 1])), ('b', p[nq]*math.exp(p[i])))]
        if len(Q) == 1: [new[k].update({'0': new[k]['1'], '2': new[k]['1']}) for k in ('gain', 'read_e', 'b')]
        U = cam['unit']; nd = sum(int(q['use'].sum() + q['uz'].sum()) for q in Q)
        if c @ c > 2*nd: log(f'   camera on the registered frames: no agreement with the camera model (misfit {c @ c:.0f} for {nd} numbers), the first measurement stays'); return cam
        log(f'   camera, sky clipped at 0, measured on the registered frames: gain ' + ' '.join(f'{math.exp(p[i])/U:.3g}+-{err[i]*math.exp(p[i])/U:.2g}' for i in range(nq)) + f' DN/e ({"green red blue" if nq > 1 else "all"}), read noise {math.exp(p[nq + 1]):.2f}+-{err[nq + 1]*math.exp(p[nq + 1]):.2f} e, zero level {p[nq]:.2f}+-{err[nq]:.2f} e below 0  (misfit {first:.0f} -> {c @ c:.0f})'); new['refined'] = True; return new
    finally: fm.ZOOM, fm.BAYER = keep
def hv(x):                            # noise power of one pixel from the mixed fourth difference (robust against hot pixels)
    x = torch.as_tensor(np.asarray(x, np.float32) if not torch.is_tensor(x) else x, device=dev).float(); x = x if x.dim() == 3 else x[None]; k = K1.to(x); h = torch.nn.functional.conv2d(torch.nn.functional.conv2d(x[:, None], k.view(1, 1, 5, 1)), k.view(1, 1, 1, 5)); h2 = h*h; v = h2.mean(dtype=f64); ok = h2 < 30*v; return float((h2*ok).sum(dtype=f64)/ok.sum())
def zero_level(dk, g, r, b, thr, step):          # dark sky clipped at 0: zero level and noise from the share and the heights of the pixels that are not 0
    from scipy.special import ndtr; from scipy.optimize import minimize; v = np.bincount((dk//step).reshape(-1), minlength=8)[:40].astype(float); n = v.sum(); e = np.arange(len(v) + 1)*step*1.0
    if thr >= 0: v = v[:int(thr//step) + 1]; e = e[:len(v) + 1]; e[-1] = 1e9
    def nl(p): s = math.exp(p[1]); P = ndtr((e[1:] + p[0]*s)/s) - ndtr((e[:-1] + p[0]*s)/s); P[0] = ndtr((e[1] + p[0]*s)/s); return -float((v*np.log(P + 1e-12)).sum()/n) + .002*(p[1] - math.log(1.2*g))**2
    q = min((minimize(nl, [a, math.log(s*g)], method='Nelder-Mead') for a in (0., 1.5) for s in (.8, 2.)), key=lambda z: z.fun).x; s = math.exp(q[1]); return float(q[0]*s), s
def edges(o, dtype, most=250):
    """borders of the 256 codes in raw units.  8-bit files keep their numbers"""
    if dtype == np.uint8: return np.arange(257.)
    g = min(o['gain'].values()); p = o['dark']; sd = lambda x: math.sqrt(g*max(x - p, 0) + o['noise']**2); end = min(o['sat'], p + 1.35*o['peak'] + 8*sd(p + 1.35*o['peak'])); lo = max(0.0, p - 5*o['noise'])
    for f in np.arange(.3, 6, .05):
        e = [0.0] + ([lo] if lo >= o['step'] else [])
        while e[-1] < end and len(e) < 400: e.append(e[-1] + max(1, round(f*sd(e[-1])/o['step']))*o['step'])
        if len(e) <= most: break
    e = np.ceil(np.array(e)/o['step'])*o['step']; e = np.unique(e); o['fine'] = float(f); e = e[e < min(o['sat'], end)] if o['sat'] <= 65535 else e; e = np.r_[e, o['sat']] if o['sat'] <= 65535 and o['sat'] - e[-1] < 60*sd(o['sat']) else e; k = 256 - len(e); return np.r_[e, e[-1] + o['step']*np.arange(1, k + 2)] if k > 0 else np.r_[e[:256], e[255] + o['step']]          # unused codes follow above
def uneven(A, bayer, log=print, n=4000):
    """8-bit files: how wide each of the 256 numbers really is, per colour.  Many cameras convert to 10 or 12 bits, multiply red and blue by the white balance and only then cut to 8 bits: a number then holds e.g. sometimes 3 and
    sometimes 2 steps of the converter.  Taken as equal, they bend the brightness scale by some .1 % in a saw tooth, and the solver draws that as contour lines (Mars, ASI678MC).  One pair (m: converter steps per number, f: phase)
    must explain the whole pattern of too rare and too frequent numbers in the histogram.  -> {colour: 257 borders in raw numbers}, only for the colours where it does"""
    N, H, W = A.shape; ix = np.unique(np.linspace(0, N - 1, min(N, n)).astype(int)); L = lat(bayer); H, W = H//2*2, W//2*2; out = {}
    def one(q):
        h = np.zeros((2, 2, 256))
        for i in q: f = np.asarray(A[i])[:H, :W]; [[h.__setitem__((a, b), h[a, b] + np.bincount(f[a::2, b::2].reshape(-1), minlength=256)) for b in (0, 1)] for a in (0, 1)]
        return h
    with ThreadPoolExecutor(8) as ex: h4 = sum(ex.map(one, np.array_split(ix, 16)))
    for ch in ((1,) if 'M' in bayer else (0, 1, 2)):
        h = sum(h4[a, b] for a, b in L[ch]); top = np.nonzero(h > 2000)[0]
        if len(top) < 40: continue
        k = np.arange(6, top.max() + 1); g = np.log(h[np.clip(np.r_[k[0] - 4:k[-1] + 5], 0, 255)] + 1.); g = np.convolve(g, np.ones(3)/3, 'same'); k = k[abs(g[8:] - g[:-8]) < 1.2]          # not where the histogram falls steeply (sky, brightest numbers)
        if len(k) < 30: continue
        P = np.zeros((len(k), 256))          # what a parabola through 9 neighbouring numbers leaves: the brightness of the target changes the histogram smoothly (the noise of the frames is wider than a number)
        for i, c in enumerate(k): v = np.arange(max(c - 4, 0), min(c + 5, 256)); P[i, v] = -np.linalg.pinv(np.vander((v - c)/4., 3))[2]; P[i, c] += 1
        hp = torch.as_tensor(P, device=dev, dtype=f64); y = hp @ torch.as_tensor(np.log(np.maximum(h, 1.)), device=dev, dtype=f64); K = torch.arange(257., device=dev, dtype=f64); cap = .15; tot = float((y.clamp(-cap, cap)**2).sum())
        def bend(m, f): e = torch.ceil(m[:, None, None]*K - f[None, :, None]); return torch.log((e[..., 1:] - e[..., :-1]).clamp(min=.05)/m[:, None, None]) @ hp.T
        def left(m, f): return ((y - bend(m, f)).clamp(-cap, cap)**2).sum(-1)/tot
        best = (1., None, None); f = torch.arange(0, 1, .05, device=dev, dtype=f64)
        for m in torch.arange(.5, 16., 4e-4, device=dev, dtype=f64).split(400): r = left(m, f); i = int(r.argmin()); best = min(best, (float(r.reshape(-1)[i]), float(m[i//len(f)]), float(f[i % len(f)])), key=lambda v: v[0])
        if best[0] > .7: continue
        m = best[1] + torch.arange(-5e-4, 5.01e-4, 2e-5, device=dev, dtype=f64); f = best[2] + torch.arange(-.15, .151, .01, device=dev, dtype=f64); r = left(m, f); q = torch.nonzero(r <= r.min() + 1e-9).double().mean(0); m = float(m[0] + 2e-5*q[0]); f = float(f[0] + .01*q[1])
        b = bend(*[torch.tensor([v], device=dev, dtype=f64) for v in (m, f)])[0, 0]; w = np.diff(np.ceil(m*np.arange(257) - f))[k]; odd = np.nonzero(w != np.median(w))[0]; z = y.clamp(-1, 1)
        fit = [float((z[q] @ b[q])/(b[q] @ b[q]).clamp(min=1e-9)) for q in torch.arange(len(k), device=dev).chunk(3)]          # strength of the pattern, thirds of the brightness range by themselves: 1 if it is real
        if float(r.min()) > .4 or len(odd) < 4 or min(fit) < .6 or max(fit) > 1.5: continue
        e = np.ceil(m*np.arange(257) - f)/m; e = e - (e[:k[-1]] - np.arange(k[-1])).mean(); e[0] = 0.; out[ch] = np.maximum.accumulate(e)
        log(f'   the numbers of the file are not equally wide ({("red", "green", "blue")[ch] if "M" not in bayer else "all pixels"}): {m:.4f} steps of the converter each, so {math.floor(m)} or {math.ceil(m)} (explains {100*(1 - float(r.min())):.0f} % of the pattern in the histogram): taken into account')
    return out
def prepare(path, tag, bayer=None, log=print):
    A = rawio.open_raw(path); b = pattern(A, bayer, log); o = measure(A, b, log=log); e = edges(o, A.dtype); u = PEAK/max(o['peak'], 1e-6); out = path
    if A.dtype != np.uint8:
        out = f'data/{tag}_codes.npy'; lut = np.clip(np.searchsorted(e[1:256], np.arange(65536), side='right'), 0, 255).astype(np.uint8)
        if not (os.path.exists(out) and np.load(out, mmap_mode='r').shape == A.shape):
            Z = np.lib.format.open_memmap(out, 'w+', np.uint8, A.shape); f = lambda i: Z.__setitem__(slice(i, i + 32), lut[A[i:i + 32]])
            with ThreadPoolExecutor(12) as ex: list(ex.map(f, range(0, len(A), 32)))
            Z.flush(); del Z
        log(f'   {A.dtype} -> 256 codes, steps of {o["fine"]:.2f} x the noise: {out}')
    r5 = lambda v: float(f'{v:.5g}'); s = lambda q: {str(k): r5(v*u) for k, v in q.items()}; return out, b, dict(unit=r5(u), gain=s(o['gain']), b=s(o['b']), read_e={str(k): r5(v) for k, v in o['read_e'].items()}, thr={str(k): r5(v*u) if v >= 0 else -1.0 for k, v in o['thr'].items()}, clipped=bool(o['clipped']), edges=[r5(v*u) for v in e], **({'edges_ch': {str(k): [float(f'{x*u:.7g}') for x in v] for k, v in w.items()}} if A.dtype == np.uint8 and (w := uneven(A, b, log)) else {}))
def detector(cam, ch): k = str(ch); return Detector(cam['gain'][k], cam['read_e'][k], cam['b'][k], cam['thr'][k], 1.0, edges=cam.get('edges_ch', {}).get(k, cam['edges']))          # edges_ch: 8-bit files whose numbers are not equally wide (uneven)
if __name__ == '__main__':
    A = rawio.open_raw(sys.argv[1]); b = pattern(A, sys.argv[2] if len(sys.argv) > 2 else rawio.pattern(sys.argv[1], None)); print(f'{sys.argv[1]}: {A.shape} {A.dtype}, pattern {b}'); measure(A, b)
