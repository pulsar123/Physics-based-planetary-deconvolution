"""post: last improvements of a finished picture (any result of render.py or of the whole-frame Moon).  A chain of independent steps with plain parameters, so that sliders can be put on top (gui.py).
   post.py NAME[:BUDGET] [step:key=value,...] ...               planet: out/s15/NAME_nBUDGET_*.fits
   post.py FILE.fits [step:key=value,...] ...                   the same from one file (planet or Moon) in any folder: NAME_nBUDGET_fine.fits, final_moon_full_NAME_linear.fits, or a copy with another name; it holds everything that is needed (onefile.py)
   post.py moon NAME SETTINGS.json [step:key=value,...] ...     Moon:   out/s15/final_moon_full_NAME_linear.fits (made before onefile.py: also data/scratch_s16/moon_NAME.npz, data/patches_NAME.npz)
   post.py: page with sliders in the browser, choose the picture there (gui.py);   post.py NAME[:BUDGET] or FILE.fits: the same with this picture.  The same page is the Finish tab of the application (app.py)
   Without steps but with name= or image=: detail ringing halo;   name=NEW: name of the result (default NAME_post);   image=png16 (default), tif16, png8 or jpg (8 bit, quality 100): file of the picture to look at; image=png16+fits, tif16+fits ...: the linear data as well;   existing files are only replaced after a question, or with overwrite=1
Steps (STEPS; a new one is a function step(P, **parameters) that changes P.v, P.half and returns a line of text):
  contrast   most = largest noise allowed (%): the point moves to coarser sizes until it is kept (default: MOST x the budget of the picture for the three automatic points, no limit for a size in arcsec)
             to = noise (default: where real detail and noise are equally strong), half, eighty (where the picture shows 50, 80 % of the true contrast), or a size in arcsec;  amount = 0..1
             The smoothing of the solver took contrast away.  A/B (contrast.py) is the same picture without any smoothing: what is missing in the finished picture is put back from there, for all sizes down to the point,
             nothing beyond it.  So the detail comes from the frames; it is not guessed by a sharpening filter.  Never asked for: sizes that the frames cannot decide (end of the curve in contrast.py)
             No new ringing: a sudden stop at the point would make waves beside every hard edge (limb, rings, crater shadows).  There the correction fades out slowly towards the point (soft): less than the full
             contrast, no waves; edge=0: not.  Nothing is drawn: drawing the edges beyond the point was tried and looked painted (FINDINGS 51)
             local=1: where real detail is not clearly stronger than the noise around it (dim areas, plains) nothing is boosted: there it would only bring blotches
             A colour stays unchanged where the detail gained is less than WORTH x the noise gained
  ringing    amount = 0..1: leftover waves beside the outline, found by themselves and taken out (waves.py)
  halo       amount = 0..1: false rings around satellites and around their shadows on the planet (halo.py);  at=X/Y or X/Y+X/Y...: also around these places of the picture, px from the upper left corner
  limb       amount = 0..1: brightness towards the limb rebuilt from the scattering law (falloff.py); takes out wide bands along the limb; only when asked for
  size       percent = pixels per arcsec in % of the raw frames, or pixel = arcsec per pixel, or width and/or height in pixels: size of the picture and of the linear data that are written (outsize.py); without this step: as solved
  color, detail, saturation, satellites, gamma, dither: only for the picture to look at (tone.py).  color: without this step the published overall colour of the planet is set (color:to=start: colours of the finished picture).  detail: contrast on all sizes, the slider of the page
Result: out/post_NAME_* : asinh or gamma2.2 .png/.jpg (the picture, non-linear brightness), recipe.json (source and all steps, to repeat them or to open the result again with the sliders), contrast.png (contrast against the size of the detail, before and after; only from the terminal).  linear.fits (only with image=...+fits).  The linear data before all steps stay in the files of render.py (self-contained), those after are marked: they cannot be processed twice
Chosen by hand: GENTLE, STEEP, BESIDE, SOFT, LOCAL, AROUND, WORTH, MOST, ROLL (below)"""
import sys, os, json, math, time, numpy as np, torch
sys.path[:] = ['scripts/fast', 'scripts'] + [q for q in sys.path if q not in ('scripts/fast', 'scripts')]          # always in this order
import contrast, onefile, show, tone; from astropy.io import fits; from scipy import ndimage as ndi
dev = contrast.dev; f64, f32 = torch.float64, torch.float32
GENTLE = 1.8           # brightness range over twice the width / over the width of an edge: 1 for a step, 2 for an even slope
STEEP = 15.            # smallest step that counts as a hard edge, % of full brightness: its waves (9 % of it) would be stronger than the noise
BESIDE = 1.0           # how far "beside" goes (periods)
SOFT = 1.20            # beside a hard edge the correction is made this much softer (round beam, fwhm in periods of the point)
LOCAL = (3., 5.)      # real detail / noise around a pixel (rms): no boost below the first, full boost above the second
AROUND = 1.5           # size of "around" (sd, periods)
WORTH = 2.5            # detail gained / noise gained (power, sizes just above the point) below which a colour stays unchanged
MOST = 2.0             # noise allowed for the automatic points, times the noise budget of the picture
ROLL = 1.25          # finer than the point the correction fades out within this factor
smooth = lambda u: (lambda q: q*q*(3 - 2*q))(u.clamp(0, 1))
def pool(v, r, sign=1):          # largest (smallest: sign -1) value within the radius r, round; v: (..., H, W)
    s = v.shape; v = sign*v.reshape(-1, 1, *s[-2:]); n = max(int(round(r)), 1); a = torch.arange(-n, n + 1, device=v.device); o = None
    for y in range(-n, n + 1):          # rows of a disk
        w = int(math.sqrt(max((r + .3)**2 - y*y, 0))); q = torch.nn.functional.max_pool2d(v, (1, 2*w + 1), 1, (0, w)); q = torch.roll(torch.nn.functional.pad(q, (0, 0, n, n), mode='replicate'), y, 2)[:, :, n:-n]; o = q if o is None else torch.maximum(o, q)
    return sign*o.reshape(s)
def hard(x, lod, step):          # where hard edges are: brightness steps higher than `step` within the width that the telescope leaves of an edge.  lod: telescope's limit, px of x
    r = .75*lod; h = pool(x, r) - pool(x, r, -1); h2 = pool(x, 2*r) - pool(x, 2*r, -1); return smooth(h/step - 1)*smooth((GENTLE - h2/h.clamp(min=1e-9))/.3) > 0          # a slope that goes on is no edge
def spread(v, sg):          # Gaussian mean, sg in px
    n = 2*int(3*sg) + 1; t = torch.arange(n, device=dev, dtype=v.dtype) - n//2; g = torch.exp(-.5*(t/sg)**2); g = g/g.sum(); q = torch.nn.functional.pad(v[None, None], (n//2,)*4, mode='reflect'); return torch.nn.functional.conv2d(torch.nn.functional.conv2d(q, g[None, None, :, None]), g[None, None, None, :])[0, 0]
IMAGES = dict(png16=('png', 16), tif16=('tif', 16), png8=('png', 8), jpg=('jpg', 8))
def write(P, o, p):          # picture to look at, p: 0..1, RGB; P.image: kind of file
    import cv2, show; e, n = IMAGES[getattr(P, 'image', 'png16').removesuffix('+fits')]; m = 2**n - 1; f = f'{o}{tone.tag(P)}.{e}'; u = np.empty(p.shape, np.uint16 if n == 16 else np.uint8)
    for i in range(0, len(p), 512): u[i:i + 512] = (np.clip(p[i:i + 512].astype(float), 0, 1)*m + .5).astype(u.dtype)
    show.warn(u, f); assert cv2.imwrite(f, u[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 100, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444] if e == 'jpg' else []), f'{f} could not be written'; return f
def linear(P, o, v):          # image=...+fits: the picture after all steps but colour, saturation, satellites' brightness, curve and grain; v: (R G B, H, W)
    if not getattr(P, 'image', '').endswith('+fits'): return
    h = fits.Header(); h['CONTENT'] = ('linear brightness', 'no curve, colours as the camera gave them')
    if getattr(P, 'eye', None): h['PD_EYE'] = (' '.join(P.eye), 'made for the eye: do not measure on it')
    h['CTYPE3'] = ('RGB', 'planes: red, green, blue'); h['PIXSCALE'] = (round(float(tone.pixel(P)), 6), 'arcsec per pixel'); h['PD_POST'] = (True, 'post-processing done'); fits.writeto(o + 'linear.fits', np.asarray(v, np.float32), h, overwrite=True)
def existing(P, name):          # -> files of an earlier result with this name.  Finished renders are never replaced
    import glob
    if isinstance(P, Moon): assert name != P.name, f'{name} is the name of a finished picture, choose another'; return sorted(f for t in ('recipe.json', 'contrast.png', 'linear.fits', 'asinh.*', 'gamma*') for f in glob.glob(f'out/post_{glob.escape(name)}_{t}'))
    a = sorted(glob.glob(f'out/post_{glob.escape(name)}_n{P.budget:g}_*')); b = sorted(glob.glob(f'out/s15/{glob.escape(name)}_n{P.budget:g}_*')); assert name != P.name and (a or not b), f'{name} is the name of a finished render, choose another'; return a
class Planet:          # v, half: (colour R G B, H, W), (even odd, colour, H, W), linear, on the fine grid
    def __init__(s, name, budget=.44):
        s.file = onefile.path(name, budget); s.far = s.file.startswith('/'); s.src = s.file if s.far else name; s.name, s.budget = onefile.label(s.file) if s.far else name, budget; s.parts, s.I = contrast.load(s.src, budget);          # far: opened by its place, all in one file
        s.T = contrast.table({c: [v] for c, v in s.parts.items()}, s.I); s.S = contrast.summary(s.T, s.I); s.cols = [c for c in 'RGB' if c in s.parts]
        s.head = fits.getheader(s.file); s.v = torch.as_tensor(fits.getdata(s.file).astype(np.float64), device=dev); p = s.parts['G']; s.F = s.v.shape[1]//p.H; s.pix = s.I['pix']/s.F; s.lod = s.I['bands']['G'][0]*1e-9/s.I['D']*206264.8/s.pix; s.raw = onefile.rawscale(s.file, s.head)
        if len(s.cols) == 1: s.v = s.v[:1]
        s.half = []
        for i, c in enumerate(s.cols): q = s.parts[c]; r = torch.stack([s.finer(q.R[j] - q.R[0], q) for j in (1, 2)]); s.half.append(s.v[i] + r)          # half pictures on the fine grid: what differs from the whole is coarse enough for the camera's pixels
        s.half = torch.stack(s.half, 1)
        a = ndi.gaussian_filter(s.v[s.cols.index('G')].cpu().numpy(), 1.5*s.F); s.top = float(np.percentile(a, 99)); m = a > .1*s.top; s.dist = torch.as_tensor(ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1], device=dev)          # px inside the target
        s.quiet = s.dist > .25*float(s.dist.max()); s.planet = next((q for q in tone.ALBEDO if q in f'{s.I["planet"]} {name}'.lower()), None) or os.environ.get('TARGET', '').lower() or None; s.white = (s.head['WHITE_R'], s.head['WHITE_B']) if 'WHITE_R' in s.head else None; s.gain = (1., 1., 1.); s.first_ = s.v.clone(); s.far_ = onefile.sats(s.file) if len(s.cols) == 3 else []          # satellites far from the planet, solved in windows of their own
        if len(s.cols) == 3: tone.step_color(s, to='start')
    def finer(s, X, p):          # spectrum on the camera's grid -> picture on the fine grid
        F = s.F; h, w = p.Hf//2, p.Wf//2; o = torch.zeros(p.Hf*F, p.Wf*F//2 + 1, dtype=torch.complex128, device=dev); o[:h, :w] = X[:h, :w]; o[-h + 1:, :w] = X[-h + 1:, :w]; return torch.fft.irfft2(o*F*F, s=(p.Hf*F, p.Wf*F))[p.py*F:(p.py + p.H)*F, p.px*F:(p.px + p.W)*F]
    def missing(s, c, w):          # what the frames show more than the picture, sizes weighted by w(k) (cycles per camera pixel): all, even, odd
        p = s.parts[c]; b = p.B; e = (p.E*b).sum(0)/b.sum(0).clamp(min=1e-300); g = w(p.k); return torch.stack([s.finer(g*(q - r), p) for q, r in zip((e, p.E[0], p.E[1]), p.R)])
    def filtered(s, D, w, c):          # w(k) applied to pictures on the fine grid, k in cycles per camera pixel
        p = s.parts[c]; F = s.F; q = torch.zeros(*D.shape[:-2], p.Hf*F, p.Wf*F, dtype=f64, device=dev); cut = (..., slice(p.py*F, (p.py + p.H)*F), slice(p.px*F, (p.px + p.W)*F)); q[cut] = D
        k = torch.hypot(torch.fft.fftfreq(p.Hf*F, device=dev, dtype=f64)[:, None], torch.fft.rfftfreq(p.Wf*F, device=dev, dtype=f64)[None])*F; return torch.fft.irfft2(torch.fft.rfft2(q)*w(k), s=q.shape[-2:])[cut]
    def out(s, name):          # -> start of the file names
        o = f'out/post_{name}_n{s.budget:g}_'; write(s, o, tone.picture(s) if len(s.cols) == 3 else tone.grained(s, tone.curve(s, np.moveaxis(np.repeat(tone.sized(s, s.v).cpu().numpy(), 3, 0), 0, -1), *tone.scale(s, np.repeat(s.first_.cpu().numpy(), 3, 0))))); linear(s, o, np.repeat(a, 3//len(a), 0)) if (a := tone.sized(s, tone.beyond(s, s.v, (1., 1., 1.))).cpu().numpy() if getattr(s, 'image', '').endswith('+fits') else None) is not None else None; return o
    def coarse(s):          # {colour: all, even, odd} in camera pixels, as in the files of render.py
        F = s.F; V = torch.cat([s.v[None], s.half]); k = torch.tensor([.25, .5, .25], device=dev, dtype=f64); q = V.reshape(-1, 1, *V.shape[-2:]); q = torch.nn.functional.conv2d(torch.nn.functional.pad(q, (1, 1, 1, 1), mode='replicate'), (k[:, None]*k[None])[None, None])[..., ::2, ::2] if F == 2 else q[..., ::F, ::F]
        q = q.reshape(3, len(s.cols), *[n//F for n in V.shape[-2:]]).cpu().numpy().astype(np.float32); return {c: q[:, i] for i, c in enumerate(s.cols)}
    def noise(s, i): d = (s.half[0, i] - s.half[1, i])/2; return 100*float(d[s.quiet].std())/s.top/max(float(s.v[i][s.quiet].median()/s.v[s.cols.index('G')][s.quiet].median()), 1e-6)
    def check(s, name): p, I = contrast.load(s.src, s.budget, pics=s.coarse()); T = contrast.table({c: [v] for c, v in p.items()}, I); print(contrast.text(T, I, f'{name}, green')); return T, I
class Moon:          # whole-frame Moon: v = brightness of moonfinal.py; the correction is put together from all windows and goes into every colour alike
    dist = None; F = 1; cols = ['G']; budget = .44; planet = None; white = None; gain = (1., 1., 1.)
    def __init__(s, name, cfg=None):
        import finish; s.src, s.file = name, onefile.moonfile(name); s.name = onefile.label(s.file) if name.lower().endswith(('.fits', '.fit')) else name; *t, band = onefile.mooninfo(name, cfg); t = dict(zip(('D', 'eps', 'pix'), t)); s.I = dict(D=t['D'], eps=t['eps'], pix=t['pix'], bands={c: band for c in 'RGB'}, planet=None, mono=True); s.pix = s.raw = t['pix']; s.lod = band[0]*1e-9/t['D']*206264.8/s.pix
        P, _ = contrast.moon(name); s.T = contrast.table({'G': P}, s.I); s.S = contrast.summary(s.T, s.I); del P; z = onefile.moonread(name)[2]; L = torch.as_tensor(z['L'].astype(np.float64), device=dev); s.v, s.half, s.old = L[:1].clone(), L[1:, None].clone(), L[0].clone(); s.H, s.W = L.shape[1:]; s.top = float(z['peak'])
        def keep(p, y, x): s.k = p.k; s.box = (p.Hf, p.Wf, p.cut); b = p.B; e = (p.E*b).sum(0)/b.sum(0).clamp(min=1e-300); return y, x, p.soft[p.cut].to(f32), (torch.stack([e, p.E[0], p.E[1]]) - p.R).to(torch.complex64)
        s.win, _ = contrast.moon(name, most=10**9, each=keep); s.sum = torch.zeros(s.H, s.W, device=dev, dtype=f64)
        for y, x, m, _ in s.win: s.sum[y:y + m.shape[0], x:x + m.shape[1]] += m
        g = ndi.gaussian_filter(z['L'][0], 2); st = np.hypot(*np.gradient(g)); m = (st < np.quantile(st[::4, ::4], .75)) & (g > .3); m[:60] = m[-60:] = False; m[:, :60] = m[:, -60:] = False; s.quiet = torch.as_tensor(m, device=dev); s.grain = finish.grain
    def missing(s, c, w):
        o = torch.zeros(3, s.H, s.W, device=dev, dtype=f64); g = w(s.k).to(f32); Hf, Wf, cut = s.box
        for y, x, m, D in s.win: o[:, y:y + m.shape[0], x:x + m.shape[1]] += torch.fft.irfft2(D*g, s=(Hf, Wf))[cut]
        return o/s.sum.clamp(min=.5)          # border of the frame, seen by no window: nothing added
    def frame(s): h = fits.getheader(s.file); return h['NAXIS2'], h['NAXIS1']
    def filtered(s, D, w, c): n = 32; q = torch.nn.functional.pad(D.reshape(-1, 1, s.H, s.W), (n,)*4, mode='reflect'); h, l = q.shape[-2:]; k = torch.hypot(torch.fft.fftfreq(h, device=dev, dtype=f64)[:, None], torch.fft.rfftfreq(l, device=dev, dtype=f64)[None]); return torch.fft.irfft2(torch.fft.rfft2(q)*w(k), s=(h, l))[..., n:-n, n:-n].reshape(D.shape)
    def noise(s, i): return s.grain(((s.half[0, 0] - s.half[1, 0])/2).cpu().numpy(), s.quiet.cpu().numpy(), s.top)
    def out(s, name):
        import show; D = (s.v[0] - s.old).cpu().numpy(); f = s.file; a = fits.getdata(f).astype(np.float64); h, w = a.shape[1:]; L = s.old.cpu().numpy(); g = a[1]; b = min(((float(np.std((g - L[y:y + h, x:x + w])[::7, ::7])), y, x) for y in range(0, s.H - h + 1, 4) for x in range(0, s.W - w + 1, 4))); assert b[0] < .2*float(np.std(g[::7, ::7])), f'{f} does not belong to moon_{s.name}.npz'; a = np.maximum(a + D[b[1]:b[1] + h, b[2]:b[2] + w], 0)
        o = f'out/post_{name}_'; top = float(np.quantile(a[:, ::3, ::3], .9999)); a = tone.sized(s, a); a = a if isinstance(a, np.ndarray) else a.numpy(); v = np.moveaxis(a, 0, -1); write(s, o, tone.grained(s, show.curve(*(lambda q, t: (q, 1., t))(*show.fit(v, top))) if not getattr(s, 'gamma', None) else tone.curve(s, v, 1., top))); linear(s, o, a)
        return o
    def check(s, name):
        s.win = None; b = s.I['bands']['G']; I = dict(D=s.I['D'], eps=s.I['eps'], pix=s.I['pix'], bands={c: tuple(b) for c in 'RGB'}, planet=None, mono=True)
        p, _ = contrast.moon(s.src, torch.cat([s.v, s.half[:, 0]]).cpu().numpy().astype(np.float32))          # only for the plot
        T = contrast.table({'G': p}, I); print(contrast.text(T, I, f'{name}, Moon, green')); return T, I
def point(P, c, to):          # size (arcsec) down to which the contrast is asked for, and why
    S, l = P.S[c], P.I['line'][c]
    if not l: return None, 'not measurable'
    last = l[-1]['arcsec']
    if str(to) == 'noise' and not S['noise']: return last, 'finest size that the frames decide; real detail is stronger than the noise down to there'
    v = {'noise': S['noise'] or last, 'half': S['half'] or last, 'eighty': S['eighty'] or last}.get(str(to)); v = float(to) if v is None else v; return (v, str(to)) if v >= last else (last, f'{to} asked for; the frames decide nothing finer')
def step_contrast(P, to='noise', amount=1., most=None, local=1, edge=1, **kw):
    T = []; roll, soft = [float(kw.get(n, d)) for n, d in (('roll', ROLL), ('soft', SOFT))]; P.map = {}; P.asked = {}; P.first = P.v[P.cols.index('G')].clone()
    for i, c in enumerate(P.cols):
        p0, why = point(P, c, to)
        if p0 is None: T.append(f'{c}: {why}'); continue
        l = P.I['line'][c]; X = torch.stack([P.v[i], P.half[0, i], P.half[1, i]]).clone(); n0 = P.noise(i); cap = float(most) if most is not None else MOST*P.budget if str(to) in ('noise', 'half', 'eighty') else math.inf; sc = X.new_tensor([1., 2**.5, 2**.5])[:, None, None]
        edge_ = hard(P.first, P.lod, STEEP/100*P.top)
        on = P.dist > 0 if P.dist is not None else torch.ones_like(P.quiet); out = None if P.dist is None else torch.as_tensor(ndi.distance_transform_edt(~on.cpu().numpy()), device=dev)
        def trial(p0):          # new pictures (all, even, odd) for this point
            q = p0/P.I['pix']; r = p0/P.pix; w = lambda k: smooth(1 - torch.log(k.clamp(min=1e-9)*q)/math.log(roll)); D = P.missing(c, w); m = 1. if out is None else 1 - smooth((out/r - .75)/.75); near = torch.zeros_like(X[0]); u = torch.ones_like(X[0])
            if int(float(edge)): near = smooth(spread(pool(edge_.to(f64), BESIDE*r), .25*r)*1.5); D = D + near*(P.missing(c, lambda k: w(k)*torch.exp(-2*math.pi**2*(soft*q/2.3548)**2*k*k)) - D)          # beside a hard edge the correction fades out slowly towards the point instead of stopping there
            Z = X + D*m
            if int(float(local)):          # real detail against noise in the new picture, sizes from the point to twice the point, around every pixel (edges not counted)
                band = lambda k: torch.exp(-.5*((torch.log(k.clamp(min=1e-9)*q) + .35)/.25)**2); b = P.filtered(Z[1:], band, c); k = (on & (near < .1)).to(f64); sg = AROUND*r; S, N, K = spread(b[0]*b[1]*k, sg), spread((b[0] - b[1])**2/4*k, sg), spread(k, sg); sn = (S.clamp(min=0)/N.clamp(min=1e-30)).sqrt()*(K > .02); u = torch.maximum(smooth((sn - LOCAL[0])/(LOCAL[1] - LOCAL[0])), near); P.map[c] = u
            return X + float(amount)*(Z - X)*u*m
        before = lambda p: float(np.interp(-math.log(p), [-math.log(r['arcsec']) for r in l], [r['kept'] for r in l]))/100
        def put(Y): P.v[i], P.half[0, i], P.half[1, i] = Y; return P.noise(i)
        Y = trial(p0); n1 = put(Y)
        if n1 > max(cap, 1.02*n0):          # too noisy: the finest point that keeps the noise allowed
            lo, hi = p0, 4*p0
            for _ in range(7): m = math.sqrt(lo*hi); lo, hi = (lo, m) if put(trial(m)) <= max(cap, 1.02*n0) else (m, hi)
            why = f'instead of {p0:.2f}": there the noise would be {n1:.2f} %, more than the {cap:.2f} % allowed'; p0 = hi; Y = trial(p0)
        kept = before(p0); q = p0/P.I['pix']; band = lambda k: torch.exp(-.5*((torch.log(k.clamp(min=1e-9)*q) + .35)/.25)**2); x_, y_ = P.filtered(X[1:], band, c), P.filtered(Y[1:], band, c)          # sizes from the point to twice the point
        real, noisy = float((y_[0]*y_[1] - x_[0]*x_[1])[on].mean()), float(((y_[0] - y_[1])**2 - (x_[0] - x_[1])**2)[on].mean())/4; worth = real/max(noisy, 1e-30)          # what the picture gains in detail that both halves of the frames show, against what it gains in noise (power)
        if real <= 0 or 0 < worth < WORTH: put(X); T.append(f'{c}: left unchanged: down to {p0:.2f}" the correction would bring too much noise for the detail gained ({worth:.1f} x, at least {WORTH:g} x asked for)'); continue
        P.asked[c] = p0; put(torch.where(X >= 0, Y.clamp(min=0), Y)); T.append(f'{c}: contrast asked for down to {p0:.2f}" ({why}; {100*kept:.0f} % there before); detail gained ' + (f'{worth:.0f} x noise gained (power)' if noisy > 0 else 'without more noise') + f'; noise {n0:.2f} -> {P.noise(i):.2f} %; boosted less or not at all (too little detail against the noise): {100*float((P.map[c] < .5)[on].double().mean()) if c in P.map else 0:.0f} % of the picture')
    return '\n   '.join(T)
def step_limb(P, amount=1., width=1.):          # brightness towards the limb rebuilt from the scattering law and the exact geometry of the date; falloff.py.  Only when asked for
    import falloff; mo = P.I.get('motion') or {}
    if not mo.get('utc') or mo.get('tilt') is None: return 'left unchanged: date and orientation of the planet are not known'
    if P.dist is None: return 'left unchanged: no dark sky beside the target'
    if getattr(P, 'raised', False):          # contrast was raised for the eye: the scattering law holds only for the brightness before.  The correction is found there (its ringing taken out as well) and put on top of this picture
        now = P.v, P.half; P.v, P.half, P.raised = P.first_.clone(), torch.stack([P.first_, P.first_]), False
        try: step_ringing(P); mid = P.v.clone(); t = step_limb(P, amount, width); f = (P.v/mid.clamp(min=1e-9*P.top)).clamp(.5, 2)
        finally: P.v, P.half = now; P.raised = True
        P.v = P.v*f; P.half = P.half*f; return t
    b = 2 if P.v[0].numel() > 4e6 and P.lod > 8 else 1; V = (torch.nn.functional.avg_pool2d(P.v[None], b)[0] if b > 1 else P.v).cpu().numpy(); unit = P.lod/5.24/b          # large pictures: found on half the grid (the correction is smooth), four times quicker and smaller
    geo = falloff.globe(mo['planet'], mo['utc'], V[P.cols.index('G')], P.pix*b, unit, int(mo.get('mirror') or 1), float(mo['tilt'])); R = [falloff.rebuild(v, geo, unit, float(width)) for v in V]; bad = next((q['why'] for _, q in R if 'why' in q), None)
    if bad: return 'left unchanged: ' + bad          # all colours or none: no coloured rims
    F = np.stack([r[0] for r in R]); F = falloff.even(V, F, geo, unit, float(width), [P.cols.index(c) for c in 'RGB'], tone.LUM) if len(P.cols) == 3 and any(q.get('rim') for _, q in R) else F
    f = torch.as_tensor(F, device=dev); f = torch.nn.functional.interpolate(torch.nn.functional.pad(f[None], (0, 1, 0, 1), mode='replicate'), scale_factor=b, mode='bilinear', align_corners=False)[0, :, :P.v.shape[1], :P.v.shape[2]] if b > 1 else f; f = 1 + float(amount)*(f - 1); P.v = P.v*f; P.half = P.half*f
    return ('bright rim just inside the limb taken out, its colour evened (the wider fall-off is left alone: the law does not hold well enough); largest change ' if any(q.get('rim') for _, q in R) else 'rebuilt from the law; largest change ') + ', '.join(f'{c} {100*q["top"]:.1f} % (strength of the fall-off {q["k"].mean():.2f})' for c, (_, q) in zip(P.cols, R))

def step_ringing(P, amount=1.):          # leftover waves beside hard edges: waves.py; every colour on its own (its waves have its own length), the edges from green
    import waves; T = []; e = hard(P.v[P.cols.index('G')], P.lod, STEEP/100*P.top); g = P.I['bands']['G'][0]
    if P.dist is None: return 'left unchanged: no dark sky beside the target, so ringing cannot be told from detail'
    n = ndi.label((P.v.amax(0) > .1*P.top).cpu().numpy()); k = np.bincount(n[0].ravel()); k[0] = 0; o_ = torch.as_tensor((n[0] > 0) & (n[0] != k.argmax()), device=dev); sky = (P.dist <= 0) & (pool(o_.to(f64), 1.5*P.lod) < .5)          # satellites and their surroundings are no sky
    for i, c in enumerate(P.cols):
        top = P.top*float(P.v[i][P.quiet].median()/P.v[P.cols.index('G')][P.quiet].median()); d, o = waves.remove(P.v[i], P.lod*P.I["bands"][c][0]/g, e, sky, spread, pool)
        if not o['n']: T.append(f'{c}: no hard edges'); continue
        old = P.v[i].clone(); P.v[i] = old + float(amount)*d; P.v[i] = torch.where(old >= 0, P.v[i].clamp(min=0), P.v[i]); P.half[:, i] += P.v[i] - old
        T.append(f'{c}: waves parallel to hard edges taken out: {100*o["sky"]/top:.2f} % in the sky beside the target, {100*o["disk"]/top:.2f} % on the target (rms; strongest {100*o["top"]/top:.1f} %)')
    return '\n   '.join(T)
def compare(P, T, I, out, title, asked=None):          # contrast and noise against the size of the detail, before and after
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker as tk; ink, soft, line, blue, orange, gray = '#1f1f1d', '#6b6a64', '#e4e3dc', '#2a78d6', '#d9591c', '#8a8982'; plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.edgecolor': line, 'axes.labelcolor': soft, 'xtick.color': soft, 'ytick.color': soft, 'font.family': 'DejaVu Sans'})
    c = 'G' if 'G' in T else next(iter(T)); lim = I['bands'][c][0]*1e-9/I['D']*206264.8; get = lambda q, n: np.array([r[n] for r in q], float); a0, a1, b0, b1 = P.I['line'][c], I['line'][c], P.T[c], T[c]; hi, lo = max(get(b0, 'arcsec'))*1.04, lim*.8; fig, ax = plt.subplots(2, 1, figsize=(8.6, 9.), sharex=True, facecolor='#fcfcfa', gridspec_kw=dict(height_ratios=[1.3, 1], hspace=.2)); xs = np.exp(np.linspace(math.log(lim*.9), math.log(hi), 300)); pf = 100*contrast.perfect(xs, I['D'], I['eps'], I['bands'][c]); todo = []
    ax[0].plot(xs, pf, color=gray, lw=1.6, ls=(0, (5, 3))); names = [('Perfect telescope, no air', xs[::-1], pf[::-1])]
    for q, col, n in ((a0, orange, 'Before'), (a1, blue, 'After')): x, y, e = get(q, 'arcsec'), get(q, 'kept'), get(q, 'kept_e'); ax[0].fill_between(x, y - e, y + e, color=col, alpha=.16, lw=0); ax[0].plot(x, y, color=col, lw=2.2, marker='o', ms=4, label=n); names.append((n, x, y))
    top = max(112, 1.08*np.nanmax([*get(a0, 'kept'), *get(a1, 'kept')])); ax[0].set_ylim(0, top); ax[0].axhline(100, color=soft, lw=.8); todo.append((ax[0], names[:1], [])); names = []
    for q, col, n in ((b0, orange, 'Noise before'), (b1, blue, 'Noise after')): x, y = get(q, 'arcsec'), get(q, 'noise'); m = x > lo; ax[1].plot(x[m], y[m], color=col, lw=2.2, marker='o', ms=4, label=n); names.append((n, x[m], y[m]))
    ax[1].set_yscale('log'); ax[1].set_ylim(top=3*max(np.nanmax(v[2]) for v in names)); ax[0].set_title(f'Contrast of the picture, share of the true contrast   {title}', fontsize=12, loc='left', pad=10); ax[1].set_title('Noise in the picture', fontsize=12, loc='left', pad=10); ax[0].set_ylabel('contrast, % of the true contrast'); ax[1].set_ylabel('variation of the brightness (rms)'); ax[0].yaxis.set_major_formatter(tk.PercentFormatter(decimals=0)); ax[1].yaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:g} %')); ax[1].yaxis.set_minor_formatter(tk.NullFormatter())
    for a in ax: a.set_xscale('log'); a.set_xlim(hi, lo); a.axvspan(lim, lo, color='#efeee8', zorder=0); a.grid(True, which='major', color=line, lw=.8); a.set_axisbelow(True); [a.spines[k].set_visible(False) for k in ('top', 'right')]; a.legend(loc='lower left' if a is ax[0] else 'upper left', frameon=False)
    if asked: [a.axvline(asked, color=ink, lw=1, ls=':') for a in ax]; ax[1].annotate(f'boosted down to {asked:.2f}"', (asked, 0), xycoords=('data', 'axes fraction'), xytext=(-6, 8), textcoords='offset points', ha='right')
    ax[1].xaxis.set_major_locator(tk.FixedLocator([v for v in (.1, .15, .2, .3, .4, .5, .6, .7, .8, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) if lo < v < hi])); ax[1].xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:g}"')); ax[1].xaxis.set_minor_locator(tk.NullLocator()); ax[1].set_xlabel('size of the detail: one bright and one dark line together (arcsec), finer to the right; shaded: beyond the telescope\'s limit')
    contrast.names_beside(fig, todo, math.log(hi), math.log(lo), ink, 10); fig.savefig(out, dpi=140, bbox_inches='tight', facecolor=fig.get_facecolor()); plt.close(fig); print(f'   wrote {out}')
def spots(P, at=None):          # [(name, y, x, on the planet?)], px of the fine grid
    import points; F = P.F; o = [(t.get('name') or 'satellite', t.get('kind', 'sky'), (t['y'] + .5)*F - .5, (t['x'] + .5)*F - .5) for t in (P.I.get('motion') or {}).get('sats') or []]
    if P.dist is None: return []
    for y, x, _ in tone.places(P):
        if all(math.hypot(y - q[2], x - q[3]) > 1.5*P.lod for q in o): o.append(('satellite', 'sky', float(y), float(x)))
    for q in str(at).split('+') if at else []: x, y = map(float, q.split('/')); o.append((f'place {x:g}/{y:g}', 'given', y, x))
    return [q for q in o if 0 < q[2] < P.v.shape[1] - 1 and 0 < q[3] < P.v.shape[2] - 1]
def rings(P, at=None):          # false rings around satellites and their shadows: halo.py; every colour on its own, the place from green -> [spot], nothing is changed yet
    import halo; S = spots(P, at); o = []; H, W = P.v.shape[1:]
    if not S: return o
    V = P.v.cpu().numpy(); gi = P.cols.index('G'); g0 = P.I['bands']['G'][0]; e = hard(P.v[gi], P.lod, STEEP/100*P.top); on = (P.dist > 0).cpu().numpy(); yy, xx = np.mgrid[:H, :W]; at_ = [halo.centre(V[gi], y, x, P.lod) for _, _, y, x in S]; dist = [np.hypot(yy - y, xx - x) for y, x in at_]; e = e.cpu().numpy()
    for d in dist: e[d < 1.6*P.lod] = False          # the spots themselves are no edges of the planet
    out = ndi.distance_transform_edt(~e) if e.any() else np.full((H, W), 1e9); inner, outer = ndi.distance_transform_edt(on), ndi.distance_transform_edt(~on)          # the correction ends smoothly at the outline
    for j, (name, kind, _, _) in enumerate(S):
        y, x = at_[j]; here = bool(on[int(round(y)), int(round(x))]) if kind in ('front', 'shadow', 'given') else False; a = []; C = []; q = {'front': f'{name}, in front of the planet', 'shadow': f'shadow of {name}'}.get(kind, name)
        for i, c in enumerate(P.cols):
            l = P.lod*P.I['bands'][c][0]/g0; bad = (out < halo.CLEAR*l) | (on != here if here else outer < halo.CLEAR*l) & (dist[j] > 1.6*l)
            for m in range(len(S)):
                if m != j: bad = bad | (dist[m] < 1.6*l) & (dist[j] > 1.2*l)
            s, f, r = halo.ring(V[i], y, x, l, bad, None if not here else float((P.I.get('motion') or {}).get('tilt') or 0.))
            if f is None: a.append(f'{c} left ({r["why"]})'); C.append(None); continue
            ref = r['level'] if here else r['spot']; a.append(f'{c} {100*r["ring"]/ref:+.1f} %' if abs(ref) > 0 else c)
            C.append((s, f*halo.ease((inner if here else outer)[s]/(.5*l) + (dist[j][s] < 1.6*l)*(not here)), r['spot']*np.exp(-dist[j][s]**2/2/(r['half']*l/1.1774)**2), r))
        g = C[gi]; L = []          # strength of the spot in every colour, also where its ring could not be measured: with the shape it has in green
        for i, p in enumerate(C if g else []):
            r_ = dist[j][g[0]]/P.lod; v = V[i][g[0]]; near, wide = r_ < .3, (r_ > 1.5) & (r_ < 2.4) & (on[g[0]] == here); k_ = np.exp(-r_**2/2/(g[3]['half']/1.1774)**2); L.append(p[3]['spot']*np.exp(-dist[j][g[0]]**2/2/(p[3]['half']*P.lod*P.I['bands'][P.cols[i]][0]/g0/1.1774)**2) if p else k_*(v[near].mean() - np.median(v[wide]))/k_[near].mean() if wide.any() else 0*k_)
        o.append(dict(core=(g[0], L) if g else None, name=name, kind=kind, y=y, x=x, here=here, parts=C, text=f'{q} (x {x:.0f}, y {y:.0f}): strongest ring ' + ', '.join(a) + (' of the brightness there' if here else ' of the satellite')))
    return o
def step_halo(P, amount=1., at=None):
    if getattr(P, 'raised', False):          # step detail took them out before it raised the contrast, so that they could not grow with it
        return P.ringed or 'left unchanged: no satellite in front of the planet or close beside it (satellites farther out are not touched by this step)'
    S = rings(P, at)
    if not S: return 'left unchanged: no satellite in front of the planet or close beside it (satellites farther out are not touched by this step)'
    return ringless(P, S, amount)
def ringless(P, S, amount):
    old = P.v; n = P.v.clone()
    for q in S:
        for i, c in enumerate(q['parts']):
            if c: n[(i, *c[0])] += float(amount)*torch.as_tensor(c[1], device=dev)
    n = torch.where(old >= 0, n.clamp(min=0), n); some = bool((n != old).any()); P.half = P.half + (n - old); P.v = n; return ('taken out:' if some else 'left unchanged:') + '\n   ' + '\n   '.join(q['text'] for q in S)
def linked(steps):          # step detail must know how much of the rings around satellites is to go
    h = next((a for n, a in steps if n == 'halo'), None); return [(n, dict(a, rings=float(h.get('amount', 1)), **({'at': h['at']} if h.get('at') else {}))) if n == 'detail' and h is not None else (n, a) for n, a in steps]
def step_edge(P, amount=1.):          # outline no sharper than the detail inside: edgesoft.py
    import edgesoft
    if P.dist is None: return 'left unchanged: no dark sky beside the target'
    if getattr(P, 'off_', None) is None and P.planet == 'saturn':          # the globe only: its rings end sharply in truth, and are full of fine detail
        import falloff; mo = P.I.get('motion') or {}
        if not mo.get('utc') or mo.get('tilt') is None: return 'left unchanged: date and orientation are not known, so globe and rings cannot be told apart'
        gl, u, v, d, p, _ = falloff.globe('saturn', mo['utc'], P.first_[P.cols.index('G')].cpu().numpy(), P.pix, P.lod/5.24, int(mo.get('mirror') or 1), float(mo['tilt'])); free = ndi.distance_transform_edt(~gl.ringzone(u, v, .02)); P.off_ = torch.as_tensor((np.abs(d) + 2*np.clip(1.2*P.lod - free, 0, None)).astype('f4'), device=dev)          # fades out towards the rings
    if getattr(P, 'off_', None) is None: import points; on = points.globe((P.dist > 0).cpu().numpy()); P.off_ = torch.as_tensor(np.where(on, ndi.distance_transform_edt(on), ndi.distance_transform_edt(~on)).astype('f4'), device=dev)
    P.v, h, a = edgesoft.soften(P.v, list(P.half), P.off_, P.lod, float(amount)); P.half = torch.stack(h); return f'outline made no sharper than {float(amount)*edgesoft.FINEST:.2g} x the telescope\'s limit; its sharpest tenth was ' + ', '.join(f'{c} {v:.2f}' for c, v in zip(P.cols, a))
STEPS = {'contrast': step_contrast, 'ringing': step_ringing, 'halo': step_halo, 'limb': step_limb, 'edge': step_edge, **tone.STEPS}; ORDER = ('size', 'color', 'contrast', 'detail', 'saturation', 'ringing', 'halo', 'limb', 'edge', 'satellites', 'gamma', 'dither')
def run(P, steps, name, log=print):          # steps: [(step, parameters)]
    R = []; steps = sorted(steps, key=lambda q: ORDER.index(q[0]))          # always in this order, whatever the order of the call: first what makes the picture, then the repairs (they also remove what the first ones made visible), then the display
    P.plan_ = None; steps = linked(steps); P.eye = [n for n, _ in steps if n in ('detail', 'saturation', 'edge')]
    for n, a in steps: t = STEPS[n](P, **a); log(f'{n}: {t}'); R.append(dict(step=n, parameters=a, result=t))
    os.makedirs('out', exist_ok=True); o = P.out(name); k = getattr(P, 'dimmed', 1.); k > 1.005 and log(f'brightness x {1/k:.3f}, so that no colour is cut off at white'); json.dump(dict(source=getattr(P, 'src', P.name), budget=P.budget, image=getattr(P, 'image', 'png16'), pixscale=round(float(tone.pixel(P)), 6), rawscale=P.raw and round(float(P.raw), 6), steps=R), open(o + 'recipe.json', 'w'), indent=1); return o
def parse(a): n, _, q = a.partition(':'); assert n in STEPS, f'{n}: no step; known: {" ".join(STEPS)}'; return n, dict(v.split('=') for v in q.split(',') if v)
if __name__ == '__main__':
    torch.set_grad_enabled(False); t0 = time.time(); a = sys.argv[1:]; name = next((v[5:] for v in a if v.startswith('name=')), None); opt = dict(v.split('=') for v in a if v.startswith(('image=', 'overwrite='))); a = [v for v in a if not v.startswith(('name=', 'image=', 'overwrite='))]; assert opt.get('image', 'png16').removesuffix('+fits') in IMAGES, 'image: ' + ', '.join(IMAGES) + ', each also with +fits'
    a = [os.path.abspath(v) if v.lower().endswith(('.fits', '.fit')) else v for v in a]; far = next((v for v in a[:2] if v.endswith(('.fits', '.fit', '.FITS', '.FIT'))), None)          # one file with everything in it, anywhere
    if far and not os.path.exists(far): sys.exit(f'{far} does not exist')
    if far and a[0] == far and onefile.ours(far) == 'moon': a = ['moon'] + a
    top = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if not os.path.isdir('out/s15') and os.path.isdir(top + '/out/s15'): os.chdir(top)          # started from another folder
    a = [v for v in a if v not in ('gui', 'browser')]
    if not a or (len(a) == 1 and a[0] != 'moon' and not name and not opt):          # no steps: page with sliders
        import gui
        pick = gui.which(far) or sys.exit(gui.refused(far)) if far else tuple((a[0].split(':') + ['0.44'])[:2]) if a else None
        pick = pick if far else pick and (gui.which(f'{pick[0]}_n{float(pick[1]):g}_') or pick)
        if pick and len(pick) < 3: sys.exit(f'No finished picture "{pick[0]}" with a noise of {pick[1]} % in {os.path.abspath("out/s15")}.   Without a name, you choose one in the page')
        gui.serve(Planet(gui.sliders(pick[2])[0] if pick[2] else pick[0], float(pick[1])) if pick else None, recipe=pick[2] if pick else None); sys.exit()
    import gui
    w = None if a[0] == 'moon' else gui.which(far) or sys.exit(gui.refused(far)) if far else gui.which('{}_n{:g}_'.format(*(lambda n, b='.44': (n, float(b)))(*a[0].split(':'))))
    if a[0] != 'moon' and (w is None or w[2]): sys.exit(f'No finished picture "{a[0]}" in {os.path.abspath("out/s15")}' if w is None else f'{w[0]} was made from {json.load(open(w[2]))["source"]}: give the steps for that one')
    if a[0] == 'moon': n = a[1]; cfg = a[2] if len(a) > 2 and a[2].endswith('.json') else None; P = Moon(n, cfg); a = a[2:] if cfg else a[1:]
    else: n, b = w[:2] if far else (a[0].split(':') + ['0.44'])[:2]; P = Planet(n, float(b))
    n = P.name if far else n
    st = [parse(v) for v in a[1:]] or [('contrast' if isinstance(P, Moon) else 'detail', {}), ('ringing', {}), ('halo', {})] + [('edge', {})]*(not isinstance(P, Moon))
    if not isinstance(P, Moon) and P.planet in tone.ALBEDO and len(P.cols) == 3 and P.dist is not None and not any(q == 'color' for q, _ in st): st = [('color', dict(to='published'))] + st          # the planet's own colour, unless another one is asked for (color:to=start: as the camera gave it)
    name = name or n + '_post'; P.image = opt.get('image', 'png16')
    try: there = existing(P, name)
    except AssertionError as e: sys.exit(f'Nothing written: {e}')
    if there and opt.get('overwrite') != '1':
        print(f'{len(there)} files of an earlier result "{name}" exist, for example {there[0]}')
        if not sys.stdin.isatty() or input('Replace them? [y/N] ').strip().lower() not in ('y', 'yes'): sys.exit('Nothing written.  Choose another name with name=NEW, or replace them with overwrite=1')
    try: o = run(P, st, name)
    except ValueError as e: sys.exit(f'post: {e}')
    print(f'wrote {o}*   [{time.time() - t0:.0f}s]')
    if int(os.environ.get('CONTRAST', 1)): T, I = P.check(name); compare(P, T, I, o + 'contrast.png', (n + ', green') if len(T) > 1 or a[0] == 'moon' else n, getattr(P, 'asked', {}).get('G'))
