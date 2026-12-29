"""contrast: how much contrast does the finished picture show, detail size by detail size (arcsec), and how much of it is real?  Measured on the target itself; nothing is assumed about it.
   contrast.py NAME[:BUDGET]          out/s15/NAME_nBUDGET_*.fits (render.py) and the statistics it was made from -> out/contrast_NAME_nBUDGET.{png,csv};   called by render.py at its end (CONTRAST=0: not)
   contrast.py moon NAME SETTINGS.json          the same for the whole-frame Moon (windows of patches.py, picture of moonfinal.py) -> out/contrast_NAME.{png,csv};   last step of moonchain.py
Size of a detail: one bright and one dark line together (period).
  true contrast     A/B, the picture that the frames give without any smoothing: far too noisy to look at, but its mean contrast is right.  Its noise is another one in each half of the frames and
                    drops out of the product of the two: <e0 e1>
  contrast kept     <picture x e>/<e0 e1>: share of the true contrast that the finished picture shows, without the noise that it has in common with e (measured on the two half pictures, each with e of its own and of
                    the other half).  Detail that only the smoothing rule made does not count
  stack             the same for the plain mean of the registered raw frames of the first half
  perfect telescope calculated from aperture, obstruction and colour band, without air
  detail, noise     rms brightness variation of this size in the picture relative to the brightness around: what both halves show, and half their difference
Everything on the inside of the target, 3.5 periods from its outline (the step at the limb would drown all detail); targets too small for that: outline included.  Errors: from blocks of the area (jackknife).
Limits: an error of the blur that is the same in both halves (wrong diameter of the telescope, vibration nobody modelled) changes the true contrast and is not seen here."""
import sys, os, json, math, csv, numpy as np, torch; sys.path[:0] = [p for p in ('scripts/fast', 'scripts') if p not in sys.path]; import memory; from scipy import ndimage as ndi; from astropy.io import fits
STEP, WIDE = 1.10, .10          # spacing of the sizes; width of one size class (sd of the logarithm)
RISE = 1.3               # where the halves agree by less than .3, the true contrast may not grow by more than this from one size to the next finer one
INSET, CELLS = 3.5, 30          # distance from the outline (periods); smallest area (periods squared) for a measurement
NAME = {'G': '', 'R': '0', 'B': '2'}
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; f64 = torch.float64
def perfect(P, D, eps, band):   # contrast of a perfect telescope for the periods P (arcsec), mean over the colour band (centre, sd in nm)
    def one(v):          # v = period limit / period; ring-shaped aperture (O'Neill)
        v = np.clip(np.asarray(v, float), 0, 1); e = eps; A = 2/np.pi*(np.arccos(v) - v*np.sqrt(1 - v*v)); u = np.clip(v/max(e, 1e-9), 0, 1); B = np.where(v < e, 2*e*e/np.pi*(np.arccos(u) - u*np.sqrt(1 - u*u)), 0); lo, hi = (1 - e)/2, (1 + e)/2; q = np.arccos(np.clip((1 + e*e - 4*v*v)/(2*e + 1e-12), -1, 1))
        C = np.where(v <= lo, -2*e*e, np.where(v < hi, 2*e/np.pi*np.sin(q) + (1 + e*e)/np.pi*q - 2*(1 - e*e)/np.pi*np.arctan((1 + e)/(1 - e + 1e-12)*np.tan(q/2)) - 2*e*e, 0)); return (A + B + C)/(1 - e*e)
    x = np.linspace(-2, 2, 21); w = np.exp(-x*x/2); return sum(q*one((band[0] + band[1]*t)*1e-9/D*206264.8/np.asarray(P)) for q, t in zip(w, x))/w.sum()
def full(q, Hf, Wf):          # statistics on the camera's grid -> on the picture's grid (fmfbd.Grid.fromq)
    if q.shape[-2:] == (Hf, Wf//2 + 1): return q
    h, c = q.shape[-2]//2, q.shape[-1]; o = np.zeros((*q.shape[:-2], Hf, Wf//2 + 1), q.dtype); o[..., :h, :c] = q[..., :h, :]; o[..., -h:, :c] = q[..., -h:, :]; return o
class Part:          # one window: pictures (all, even, odd), statistics of the halves, stack
    def __init__(s, R, A, B, py, px, stack=None, open_=False, aperture=True, factor=None):          # factor(k): contrast that the power of the frames adds to A/B (joint.missing)
        s.Hf, s.Wf = A.shape[-2], 2*(A.shape[-1] - 1); s.py, s.px = int(py), int(px); s.H, s.W = R.shape[1:]; t = lambda a: torch.as_tensor(np.asarray(a), device=dev); s.A, s.B = t(A).to(torch.complex128), t(B).to(f64); s.ky = torch.fft.fftfreq(s.Hf, device=dev, dtype=f64)[:, None]; s.kx = torch.fft.rfftfreq(s.Wf, device=dev, dtype=f64)[None]; s.k = torch.hypot(s.ky, s.kx); s.open = open_
        q = torch.zeros(3, s.Hf, s.Wf, device=dev, dtype=f64); s.cut = (..., slice(s.py, s.py + s.H), slice(s.px, s.px + s.W)); q[s.cut] = t(R.astype(np.float64)); s.R = torch.fft.rfft2(q)
        if aperture: s.R = s.R/(torch.cos(math.pi*s.ky/2)*torch.cos(math.pi*s.kx/2)).clamp(min=.3)**2          # files in camera pixels are means over a pixel; the picture itself (F times finer) is not
        s.E = torch.where(s.B > 1e-7*s.B.amax((1, 2), keepdim=True), s.A/s.B.clamp(min=1e-300), 0)*(1 if factor is None else t(factor(s.k.cpu().numpy()))); s.M = None if stack is None else torch.fft.rfft2(t(np.asarray(stack, float))); a = ndi.gaussian_filter(R[0].astype(float), 1.5); top = np.percentile(a, 99)
        if open_: s.dist = None; s.loc = torch.full((s.H, s.W), float(np.median(a)), device=dev, dtype=f64); s.on = t(np.ones_like(a, bool))
        else: m = a > .25*top; m = ndi.binary_opening(m, iterations=2) if m.sum() > 400 else m; s.dist = t(ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]); s.on = t(m); s.loc = t(np.maximum(ndi.gaussian_filter(R[0].astype(float), 10), .1*top)); s.top = float(a[m].mean())
        s.f0 = s.flux(s.R[0]); s.soft = None
        if open_: e = min(s.H, s.W)//4; r = [np.sin(.5*np.pi*np.clip((np.minimum(np.arange(n), n - 1 - np.arange(n)) - 4)/(e - 4), 0, 1))**2 for n in (s.H, s.W)]; w = torch.zeros(s.Hf, s.Wf, device=dev, dtype=f64); w[s.cut] = t(r[0][:, None]*r[1][None]); s.soft = w; s.R = s.window(s.R)          # cut out softly: a step at the border would count as detail
        s.E = torch.stack([s.onto(e) for e in s.E]); s.M = None if s.M is None else s.onto(s.M)
    def flux(s, F): return torch.fft.irfft2(F*torch.exp(-2*math.pi**2*4*s.k**2), s=(s.Hf, s.Wf))[s.cut][s.on].mean()
    def window(s, F): v = torch.fft.irfft2(F, s=(s.Hf, s.Wf)); return torch.fft.rfft2((v - v[s.cut].mean((-2, -1))[..., None, None])*s.soft)
    def onto(s, F):          # to the place and the brightness of the picture (colours lie beside green; the stack has its own scale)
        F = F*(s.f0/s.flux(F)); F = F if s.soft is None else s.window(F); w = s.k*torch.exp(-.5*(s.k/.06)**2)
        for _ in range(4): C = F*s.R[0].conj(); q = (w*s.k)**2*C.abs(); f = 2*math.pi; g = torch.stack([((w**2)*C.imag*(f*k_)).sum() for k_ in (s.ky, s.kx)]); Q = torch.stack([torch.stack([((w**2)*C.real*(f*a)*(f*b)).sum() for b in (s.ky, s.kx)]) for a in (s.ky, s.kx)]); d = torch.linalg.solve(Q, g).clamp(-3, 3); F = F*torch.exp(-2j*math.pi*(s.ky*d[0] + s.kx*d[1]))
        return F
    def inside(s, P, whole):          # pixels that count for the period P (px)
        if s.open: return s.soft[s.cut] > .98
        if whole: return torch.as_tensor(ndi.binary_dilation(s.on.cpu().numpy(), iterations=max(1, int(1.5*P))), device=dev)
        return s.dist > INSET*P
    def sums(s, P, whole):          # products of the size class P, block by block -> (blocks, products)
        m = s.inside(P, whole)
        if m.sum() < (4 if whole else CELLS)*P*P: return None
        w = torch.exp(-.5*(torch.log(s.k.clamp(min=1e-6)*P)/WIDE)**2); b = s.B.sum(0); ring = float((w*b).sum()/w.sum()); u = w*(b/max(ring, 1e-300)).clamp(max=1.)          # u: finer than the size asked for, the noise of A/B explodes; the same weight for all partners
        L = s.top if whole else s.loc; pic = lambda F, w_: (torch.fft.irfft2(F*w_, s=(s.Hf, s.Wf))[s.cut]/L)[..., m]; r, r0, r1 = pic(s.R, w); v = [pic(F, u) for F in (s.R[1], s.R[2], s.E[0], s.E[1], s.R[0])]; z = None if s.M is None else pic(s.M, u); p = [torch.ones_like(r), r*r, r0*r1, (r0 - r1)**2/4, v[2]*v[3], (v[0]*v[3] + v[1]*v[2])/2, v[2]**2, v[3]**2, v[4]*(v[2] + v[3])/2, (v[0]*v[2] + v[1]*v[3])/2] + ([z*v[3]] if z is not None else [])
        n = max(int(4*P), 8); yy, xx = torch.nonzero(m, as_tuple=True); i = (yy//n)*(s.W//n + 1) + xx//n; o = torch.zeros(int(i.max()) + 1, len(p), device=dev, dtype=f64).index_add_(0, i, torch.stack(p, 1)); f2 = (u*s.R[0].abs())**2; q = s.k > 0; g2 = (w*s.R[0].abs())**2; return o[o[:, 0] > 0].cpu().numpy(), math.exp(-float((f2[q]*s.k[q].log()).sum()/f2[q].sum())), float(g2[q].sum()/f2[q].sum())
def measure(parts, lod, sizes=None):          # parts: windows of one picture; lod: telescope's limit (px) -> table
    out = []; whole = not parts[0].open and int((parts[0].dist > INSET*2*lod).sum()) < CELLS*(2*lod)**2
    for P in (sizes if sizes is not None else lod*.70*STEP**np.arange(48)):
        if P > .45*min(parts[0].H, parts[0].W): break
        q = [v for v in (s.sums(P, whole) for s in parts) if v is not None]
        if not q: continue
        S = np.concatenate([v[0] for v in q]); n = len(S); T = S.sum(0); J = T[None] - S; half = lambda t: t[..., 5]/t[..., 4]; own = lambda t: (t[..., 9] - t[..., 5])/t[..., 4]          # own: noise that a half picture shares with its own frames
        f = lambda t: (lambda t: np.stack([np.sqrt(np.maximum(t[..., 4], 1e-30)/t[..., 0]), t[..., 8]/t[..., 4]/(1 + own(t)/2/np.maximum(half(t), 1e-3)), t[..., 10]/t[..., 4] if t.shape[-1] > 10 else np.nan*t[..., 0], np.sqrt(np.maximum(t[..., 2], 0)/t[..., 0]), np.sqrt(t[..., 3]/t[..., 0]), t[..., 4]/np.sqrt(t[..., 6]*t[..., 7]), half(t)], -1))(t)
        v = f(T); d = f(J); e = np.sqrt((n - 1)/n*((d - d.mean(0))**2).sum(0)) if n > 3 else np.full(v.shape, np.nan); p4 = T[4]/max(math.sqrt((n - 1)/n*((J[:, 4] - J[:, 4].mean())**2).sum()), 1e-30)
        fr = [float(torch.sqrt((s.B.sum(0)*w).sum()/w.sum()/s.B.sum(0).max())) for s in parts[:1] for w in [torch.exp(-.5*(torch.log(s.k.clamp(min=1e-6)*P)/WIDE)**2)]][0]; ok = (p4 > 4 or v[5] > .5) and e[1] < .12; up = math.sqrt(np.mean([v_[2] for v_ in q]))
        out.append(dict(px=P, px_eff=float(np.mean([v_[1] for v_ in q])), blocks=n, true=100*v[0]*up if ok else np.nan, true_e=100*e[0]*up, kept=100*v[1] if ok else np.nan, kept_e=100*e[1], stack=100*v[2] if ok else np.nan, stack_e=100*e[2], detail=100*v[3], noise=100*v[4], frames=100*fr, agree=v[5], half=100*v[6]))
    return out, whole
def cross(x, y, level):          # size where y falls to the level, coming from the coarse side (x falling)
    for i in range(1, len(x)):
        if np.isfinite(y[i]) and np.isfinite(y[i - 1]) and y[i] < level <= y[i - 1]: return float(math.exp(np.interp(level, [y[i], y[i - 1]], [math.log(x[i]), math.log(x[i - 1])])))
    return None
def load(name, budget, label=None, pics=None):          # a finished picture (render.py; pics: {colour: all, even, odd in camera pixels} instead of its files) with the statistics behind it -> {colour: Part}, facts
    pre = f'out/s15/{name}_n{budget:g}'; label = label or next(os.path.basename(f['file'])[5:-4] for f in json.load(open(pre + '_inputs.json'))['files'] if 'statistics' in f['role']); Z = np.load(f'data/fast_{label}.npz', allow_pickle=True); Hf, Wf = Z['x'].shape[1:]; o = {}; K = range(len(Z['tags'])); op = 'mean_0' in Z.files; n = Z['n'].sum(0) if 'n' in Z.files else np.ones(len(K))
    for c, q in NAME.items():
        if f'A{q}_0_0' not in Z.files or not os.path.exists(f'{pre}_{c}.fits'): continue
        A, B = [np.stack([full(sum(Z[f'{v}{q}_{h}_{k}'] for k in K), Hf, Wf) for h in (0, 1)]) for v in 'AB']; st = [Z[f'{t}_{k}'].astype(float)*n[k] for t in ('stack', 'mean') for k in K if f'{t}_{k}' in Z.files] if c == 'G' else []; o[c] = Part(fits.getdata(f'{pre}_{c}.fits') if pics is None else pics[c], A, B, *Z['pad'], stack=sum(st)/n.sum() if len(st) == len(K) else None, open_=op)
    mo = json.loads(str(Z['motion'])) if 'motion' in Z.files else {}; b = json.loads(str(Z['bands'])) if 'bands' in Z.files else {}; return o, dict(D=float(Z['D']) if 'D' in Z.files else .2, eps=float(Z['eps']) if 'eps' in Z.files else .465, pix=float(Z['pix']) if 'pix' in Z.files else .1054, bands={c: b.get(i, d) for c, i, d in (('R', '0', (620., 45.)), ('G', '1', (535., 45.)), ('B', '2', (465., 40.)))}, planet=mo.get('planet'), motion=mo, mono=bool(Z['mono']) if 'mono' in Z.files else False)
def table(parts, I):          # {colour: [Part, ...]} -> {colour: rows with sizes in arcsec}
    T = {}
    for c, p in parts.items():
        D, eps, pix = I['D'], I['eps'], I['pix']; lod = I['bands']['G'][0]*1e-9/D*206264.8/pix; q, w = measure(p, lod); I['whole'] = w
        q = q[::-1]; go = [i for i, r in enumerate(q) if np.isfinite(r['kept'])]; n = go[0] if go else 0          # coarse to fine: the measurement ends at the first size that the frames cannot decide, or where the true contrast seems to rise again (an error of the blur, blown up)
        while go and n + 1 < len(q) and np.isfinite(q[n + 1]['kept']) and (q[n + 1]['agree'] > .3 or q[n + 1]['true'] < RISE*q[n]['true']) and q[n + 1]['kept'] > 2*q[n + 1]['kept_e']: n += 1
        m = [dict(r, arcsec=r['px_eff']*pix) for r in q[go[0]:n + 1]] if go else []; I.setdefault('line', {})[c] = m; xe = np.log([r['px_eff'] for r in m])[::-1]
        for r in q:          # the frames weigh the coarser end of a size class more: values moved to the size they belong to (I['line']: the measured points where they lie)
            l = math.log(r['px']); r['arcsec'] = r['px']*pix; r['perfect'] = 100*float(perfect([r['arcsec']], D, eps, I['bands'][c])[0]); r['new'] = {k: float(np.interp(l, xe, [v[k] for v in m][::-1])) if len(m) and l >= xe[0] - .01 else np.nan for k in ('kept', 'kept_e', 'stack', 'stack_e', 'true', 'true_e')}
        for r in q: r.update(r.pop('new'))
        T[c] = q
    return T
def summary(T, I):          # the few numbers that matter, green first
    o = {}
    for c, q in T.items(): x = [r['arcsec'] for r in q]; g = lambda n: [r[n] for r in q]; sn = [d/max(n, 1e-9) for d, n in zip(g('detail'), g('noise'))]; l = I['line'][c]; X = [r['arcsec'] for r in l]; h = lambda n: [r[n] for r in l]; o[c] = dict(half=cross(X, h('kept'), 50.), eighty=cross(X, h('kept'), 80.), noise=cross(*zip(*[(u, v) for u, v in zip(x, sn) if u > .97*I['bands'][c][0]*1e-9/I['D']*206264.8]), 1.), stack10=cross(X, h('stack'), 10.), last=l[-1] if l else None)
    return o
def text(T, I, title):
    S = summary(T, I); lim = {c: I['bands'][c][0]*1e-9/I['D']*206264.8 for c in T}; o = [f'contrast by size of the detail, {title} (one bright and one dark line together):']; a = lambda v: f'{v:.2f}"' if v else '-'
    for c in T:
        s = S[c]; l = s['last']; o.append(f'   {dict(R="red", G="green", B="blue")[c] if len(T) > 1 or not I["mono"] or not I.get("planet") else "the filter used"}: 80 % of the true contrast at {a(s["eighty"])}, 50 % at {a(s["half"])}' + (f'; measurable down to {l["arcsec"]:.2f}" ({l["kept"]:.0f} +- {l["kept_e"]:.0f} %)' if l else '; not measurable') + (f'; real detail as strong as the noise at {a(s["noise"])}' if s['noise'] else '; real detail stronger than the noise down to the telescope\'s limit') + f'; telescope\'s limit {lim[c]:.2f}"' + (f'; plain stack of the frames: 10 % at {a(s["stack10"])}' if s['stack10'] else ''))
    if I['whole']: o.append('   (target too small to measure on its inside: its outline is included)')
    return '\n'.join(o)
def names_beside(fig, todo, l0, l1, ink, size):          # the name of every line beside it, at the first place where it touches no line, no other name and no border
    for ax, lines, marks in todo:
        log_ = ax.get_yscale() == 'log'; y0, y1 = [math.log(v) if log_ else v for v in ax.get_ylim()]; box = ax.get_position(); W, H = [v*72 for v in (box.width*fig.get_figwidth(), box.height*fig.get_figheight())]; tx = lambda u: (np.log(u) - l0)/(l1 - l0)*W; ty = lambda v: ((np.log(np.maximum(v, 1e-9)) if log_ else np.asarray(v, float)) - y0)/(y1 - y0)*H; q = []; C = []
        for n, u, v in lines: k = np.isfinite(v); X, Y = tx(np.asarray(u)[k]), ty(np.asarray(v)[k]); o = np.argsort(X); X, Y = X[o], Y[o]; t = np.arange(X[0], X[-1] + 1, 2.); C.append((t, np.interp(t, X, Y))); q.append((n, C[-1]))
        C += [(np.full(60, float(tx(u))), np.linspace(0, float(ty(v)), 60)) for u, v, _ in marks]          # the dotted line below a reading
        done = []
        def free(x_, y_, w, h): return 4 < x_ and x_ + w < W - 4 and 2 < y_ and y_ + h < H - 2 and all(x_ + w < a or x_ > a + c or y_ + h < b or y_ > b + d for a, b, c, d in done) and not any(((t > x_ - 5) & (t < x_ + w + 5) & (v > y_ - 5) & (v < y_ + h + 5)).any() for t, v in C)
        for u, v, n in marks:          # a reading on a line: left of the point, else right
            w, h = .58*size*len(n), 1.25*size; c = [(float(tx(u)) - w - g_, float(ty(v)) + e) for g_ in (8, 14, 24) for e in (-h/2, -h - 4, 4)] + [(float(tx(u)) + g_, float(ty(v)) + e) for g_ in (8, 14, 24) for e in (-h/2, 4)]; x_, y_ = next((p_ for p_ in c if free(*p_, w, h)), c[0]); done.append((x_, y_, w, h)); ax.text(x_/W, y_/H, n, transform=ax.transAxes, fontsize=size, color=ink, va='bottom')
        for n, (t, v) in q:
            r = n.split('\n'); w, h = .56*size*max(map(len, r)), 1.3*size*len(r); c = [(t[i] - w/2, v[max(i - int(w/4), 0):i + int(w/4) + 1].max() + g_ if up else v[max(i - int(w/4), 0):i + int(w/4) + 1].min() - g_ - h) for g_ in (6, 10, 16, 26) for up in (True, False) for f_ in (.3, .4, .2, .5, .6, .7, .1, .8, .9) for i in [int(f_*(len(t) - 1))]]; x_, y_ = next((p_ for p_ in c if free(*p_, w, h)), c[0]); done.append((x_, y_, w, h)); ax.text(x_/W, y_/H, n, transform=ax.transAxes, fontsize=size, color=ink, va='bottom', ha='left')
def plot(T, I, out, title):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker as tk; ink, soft, grid, blue, orange, gray, dark = '#1f1f1d', '#6b6a64', '#e4e3dc', '#2a78d6', '#d9591c', '#8a8982', '#52514e'; plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.edgecolor': grid, 'axes.labelcolor': soft, 'xtick.color': soft, 'ytick.color': soft, 'font.family': 'DejaVu Sans'})
    q = T.get('G') or next(iter(T.values())); c = 'G' if 'G' in T else next(iter(T)); lim = I['bands'][c][0]*1e-9/I['D']*206264.8; S = summary(T, I)[c]; g = lambda n: np.array([r[n] for r in q], float); x = g('arcsec'); fig, ax = plt.subplots(2, 1, figsize=(8.6, 9.4), sharex=True, facecolor='#fcfcfa', gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.2)); hi = x.max()*1.04; lo = lim*.72; xs = np.exp(np.linspace(math.log(lim*.9), math.log(hi), 300)); a = ax[0]
    a.plot(xs, 100*perfect(xs, I['D'], I['eps'], I['bands'][c]), color=gray, lw=1.6, ls=(0, (5, 3))); l = I['line'][c]; h = lambda n: np.array([r[n] for r in l], float); X = h('arcsec'); a.fill_between(X, h('kept') - h('kept_e'), h('kept') + h('kept_e'), color=blue, alpha=.16, lw=0); a.plot(X, h('kept'), color=blue, lw=2.2, marker='o', ms=4)
    st = np.isfinite(h('stack')) & (h('stack') > 2*h('stack_e')); names = [('This picture', blue, X, h('kept'), 12), ('Perfect telescope, no air\n(calculated)', gray, xs[::-1], 100*perfect(xs[::-1], I['D'], I['eps'], I['bands'][c]), 16)]
    if st.sum() > 3: a.plot(X[st], h('stack')[st], color=orange, lw=2.2, marker='o', ms=4); names.append(('Plain stack of\nthe raw frames', orange, X[st], h('stack')[st], -12))
    a.set_ylim(0, 112); a.yaxis.set_major_formatter(tk.PercentFormatter(decimals=0)); a.set_ylabel('contrast, % of the true contrast'); a.set_title(f'How much of the true contrast is left?   {title}', fontsize=12, loc='left', pad=12)
    marks = [(S['half'], 50., f'50 % at {S["half"]:.2f}"')] if S['half'] else []; todo = [(a, [(n, u, v) for n, col, u, v, dy in names], marks)]
    if S['half']: a.plot([S['half']]*2, [0, 50], color=blue, lw=1, ls=':')
    a = ax[1]; m = x > lo; dt = np.where(g('detail') > 0, g('detail'), np.nan); a.plot(x[m & (x >= lim*.98)], dt[m & (x >= lim*.98)], color=blue, lw=2.2, marker='o', ms=4); a.plot(x[m], g('noise')[m], color=dark, lw=2.2, marker='o', ms=4); a.set_yscale('log'); a.yaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:g} %')); a.yaxis.set_minor_formatter(tk.NullFormatter()); a.set_ylabel('variation of the brightness (rms)'); a.set_title('Details in the picture against its noise', fontsize=12, loc='left', pad=10); f = m & (x >= lim*.98); todo.append((a, [('Real detail (the same in both halves)', x[f], dt[f]), ('Noise', x[m], g('noise')[m])], [])); a.set_ylim(top=3*np.nanmax(dt[m]))
    if S['noise']: y = float(np.exp(np.interp(-math.log(S['noise']), -np.log(x), np.log(g('noise'))))); a.plot([S['noise']]*2, [a.get_ylim()[0], y], color=ink, lw=1, ls=':'); a.annotate(f'equal at {S["noise"]:.2f}"', (S['noise'], a.get_ylim()[0]), (-6, 8), textcoords='offset points', ha='right', fontsize=10)
    a.set_xscale('log'); a.set_xlim(hi, lo); tick = [v for v in (.05, .07, .1, .15, .2, .3, .4, .5, .6, .7, .8, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) if lo < v < hi]; a.xaxis.set_major_locator(tk.FixedLocator(tick)); a.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:g}"')); a.xaxis.set_minor_locator(tk.NullLocator()); a.set_xlabel('size of the detail: one bright and one dark line together (arcsec), finer to the right')
    for a in ax: a.axvspan(lim, lo, color='#efeee8', zorder=0); a.grid(True, which='major', color=grid, lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top', 'right')]
    ax[0].annotate(f'beyond the\ntelescope\'s\nlimit {lim:.2f}"', (math.sqrt(lim*lo), 104), ha='center', va='top', fontsize=9, color=soft)
    names_beside(fig, todo, math.log(hi), math.log(lo), ink, 10); fig.savefig(out, dpi=140, bbox_inches='tight', facecolor=fig.get_facecolor()); plt.close(fig)
def moon(name, out=None, log=print, most=48, each=None):          # finished picture of moonfinal.py with the windows (patches.py) behind it: contrast averaged over up to `most` windows spread over the frame
    import patches; out = out or name; res, V = patches.load(name); z = np.load(f'data/scratch_s16/moon_{out}.npz'); L = z['L']; a = [int(v) for v in V['area']]; ks = 1/np.array([40, 28, 19.2, 15, 12.9, 11, 9.9, 8.8, 7.9, 7.2]); fun = lambda k: np.interp(np.log(np.maximum(k, 1e-6)), np.log(ks), z['f']); q = [r for r in res if r['crop'][0] - a[0] >= 40 and r['crop'][1] - a[1] >= 40 and r['crop'][0] - a[0] + r['crop'][2] <= a[2] - 40 and r['crop'][1] - a[1] + r['crop'][3] <= a[3] - 40]; q = q[::max(1, -(-len(q)//most))]; P = []
    for r in q:
        y, x, h, w = [int(v) for v in r['crop']]; y, x = y - a[0], x - a[1]; Hf, Wf = r['x'].shape[-2:]; K = sorted({k for _, k in r['stats']}); A, B = [np.stack([full(sum(r['stats'][(i, k)][j] for k in K), Hf, Wf) for i in (0, 1)]) for j in (0, 1)]; v = Part(L[:, y:y + h, x:x + w], A, B, *r['pad'], open_=True, aperture=False, factor=fun); P.append(v if each is None else each(v, y, x))          # each: what to keep of a window (post.py)
    return P, float(V['limit']) if 'limit' in V else 5.3
def run_moon(name, D, eps, pix, band=(535., 45.), out=None, log=print):          # D in m, pix in arcsec
    with torch.no_grad(): P, _ = moon(name, out); I = dict(D=D, eps=eps, pix=pix, bands={c: tuple(band) for c in 'RGB'}, planet=None, mono=True); T = table({'G': P}, I)
    write(T, I, f'out/contrast_{out or name}', 'Moon, green', log); return T, I
COLS = ('arcsec', 'kept', 'kept_e', 'stack', 'stack_e', 'perfect', 'frames', 'true', 'true_e', 'detail', 'noise')
HEAD = ('period_arcsec', 'contrast_kept_%', 'error', 'plain_stack_%', 'error', 'perfect_telescope_%', 'single_frames_rms_%', 'true_contrast_rms_%', 'error', 'picture_real_detail_rms_%', 'picture_noise_rms_%')
def write(T, I, pre, title, log=print):
    with open(pre + '.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(('colour',) + HEAD); [w.writerow([c] + ['' if not np.isfinite(r[k]) else f'{r[k]:.4g}' for k in COLS]) for c, q in T.items() for r in q]
    plot(T, I, pre + '.png', title); log(text(T, I, title)); log(f'   wrote {pre}.png, {pre}.csv')
def run(name, budget=.44, label=None, log=print):
    with torch.no_grad(): p, I = load(name, budget, label); T = table({c: [v] for c, v in p.items()}, I)
    write(T, I, f'out/contrast_{name}_n{budget:g}', f'{next((q for q in ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune") if q.lower() in f"{I['planet']} {name}".lower()), name)}, {"green" if not I["mono"] else "one filter"}', log); return T, I
if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    sys.path[:0] = [q for q in ('scripts/fast', 'scripts') if q not in sys.path]
    if sys.argv[1] == 'moon':          # last step of moonchain.py: a failure here must not cost the picture
        try: t_ = json.load(open(sys.argv[3]))['telescope']; run_moon(sys.argv[2], t_['D'], t_['eps'], t_['pix'], t_.get('band', (535., 45.)))
        except Exception as e: print(f'no contrast plot: {type(e).__name__}: {e}')
    else: n, b = (sys.argv[1].split(':') + ['0.44'])[:2]; run(n, float(b))

