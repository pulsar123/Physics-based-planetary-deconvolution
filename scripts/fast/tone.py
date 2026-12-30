"""tone: from the linear picture to the picture to look at.  Steps of post.py: color, detail, saturation, satellites, gamma, dither
  color       to=average: the average of the whole target, rings included, becomes white; to=camera: white of the camera measured on moonlight (settings "white"); to=planet: overall colour of the planet from published photometry (ALBEDO); to=rings: Saturn, published colour of its B ring (ringcolor.py); to=published: the planet's, for Saturn the mean of globe and ring (geometric mean of the two corrections); to=auto: camera if known, else planet; r=, b=: by hand
              two numbers for the whole picture: no detail comes from the reference
  detail      amount = 0 as it is, 1 contrast on all sizes as in the best published pictures, 1.5 stronger still (detail.py)
  saturation  amount = 1 unchanged, 0 one colour everywhere, 2 twice the differences.  The average colour of the target (globe and rings) and the brightness of every point stay as they are.  Colour noise is measured from the two halves of the frames: each size of colour detail is kept by its share of real signal, as much as needed
              that the colour noise is at most noise x what it was before (default 1: never more; .5: half, also useful with amount=1)
  satellites  boost = 1 as they are ... 100: satellites found beside the target, that much brighter against it (points.py)
  gamma       value = .5 dark parts darker still, 1 linear ... 3 dark parts very bright; brightness^(1/value).  Without this step: the asinh curve
  dither      amount = rms of fine grain in % of full brightness, size (px)"""
import math, numpy as np, torch; from scipy import ndimage as ndi
SPARE = .3
DARK = .12          # share of full brightness (linear) below which colour differences are raised less: in dark gaps of the rings the colour is mostly the unequal sharpness of the three colours
f64 = torch.float64; LUM = (.2126, .7152, .0722)
WAVE = (436, 469, 549, 616, 641)          # nm: B, g', V, r', Rc
ALBEDO = dict(mercury=(.105, .130, .142, .169, .158), venus=(.658, .664, .689, .712, .658), mars=(.088, .111, .170, .245, .250), jupiter=(.443, .509, .538, .575, .513), saturn=(.339, .436, .499, .618, .646), uranus=(.561, .559, .488, .355, .264), neptune=(.562, .533, .442, .307, .226))
# geometric albedo = colour against sunlight.  Mallama, Krobusek & Pavlov 2017, Icarus 282, 19 (arXiv 1609.05048), Table 7.  Saturn: globe without rings, by the authors' own words uncertain by 10 % or more in red
MOON = (1.10, .87)          # moonlight against sunlight, red (620 nm) and blue (465 nm) against green (535 nm), rounded: B-V of the Moon .92, of the Sun .65.  A white measured on moonlight takes the Moon for white
def published(planet, bands): v = {c: float(np.interp(bands[c][0], WAVE, ALBEDO[planet])) for c in 'RGB'}; return v['R']/v['G'], v['B']/v['G']
def light(P):          # red and blue light of the target against green, as the camera gives it.  Saturn: inside of the globe only (its rings have another colour)
    m = P.quiet if P.planet == 'saturn' else P.dist > 0; t = [float(v[m].sum()) for v in P.v]; return t[0]/t[1], t[2]/t[1]
def have_(P): t = [float(v[target(P)].sum()) for v in P.v]; return t[0]/t[1], t[2]/t[1]          # red and blue light of the whole target (globe and rings) against green
def step_color(P, to='auto', r=None, b=None):
    if len(P.cols) < 3 or P.dist is None: return 'left unchanged: the picture has one colour only'
    have = light(P); ref = published(P.planet, P.I['bands']) if P.planet in ALBEDO else None
    if to == 'start': import saturnfinal as sf; P.gain = (1/P.white[0], 1., 1/P.white[1]) if P.white else (lambda t: (t[0], 1., t[1]))(sf.TINT.get(P.planet, (1., 1.))); return 'as in the finished picture'          # colours of saturnfinal.py
    if r or b: P.gain = (float(r or 1), 1., float(b or 1)); why = 'by hand'
    elif to == 'average': P.gain = (1/have_(P)[0], 1., 1/have_(P)[1]); return f'average of the whole target made white: red x {P.gain[0]:.3f}, blue x {P.gain[2]:.3f}'
    elif to == 'rings':
        import ringcolor; assert ringcolor.known(P), 'to=rings: only for Saturn in three colours, with date and orientation known'; x, y, why = ringcolor.gain(P); P.gain = (x, 1., y)
    elif to == 'published':
        import ringcolor; assert ref, 'the colour of this planet is not known'; p = ref[0]/have[0], ref[1]/have[1]; ring = ringcolor.known(P); q = ringcolor.gain(P) if ring else p; P.gain = (math.sqrt(p[0]*q[0]), 1., math.sqrt(p[1]*q[1])); why = 'mean of the published colours of globe and B ring' if ring else f'published colour of {P.planet.capitalize()}' + (' (globe only: date or orientation of the picture not known)' if P.planet == 'saturn' else '')
    elif to == 'camera' or (to == 'auto' and P.white): assert P.white, 'white of this camera is not known (settings "white")'; P.gain = (MOON[0]/P.white[0], 1., MOON[1]/P.white[1]); why = 'white of the camera, measured on moonlight, with the Moon\'s own colour put back'
    else:
        if ref is None: return 'left unchanged: neither the camera\'s white nor the planet is known'
        P.gain = (ref[0]/have[0], 1., ref[1]/have[1]); why = f'published colour of {P.planet.capitalize()}'
    return f'{why}: red x {P.gain[0]:.3f}, blue x {P.gain[2]:.3f}; the planet is now {have[0]*P.gain[0]:.2f} : 1 : {have[1]*P.gain[2]:.2f} (red : green : blue, sunlight = 1 : 1 : 1)' + (f'; published {ref[0]:.2f} : 1 : {ref[1]:.2f}' if ref else '')
def target(P): return P.dist > 0
def edged(P):          # px inside the target, its dark parts included; from the finished picture
    import detail; a = ndi.gaussian_filter(P.first_[P.cols.index('G')].cpu().numpy(), .15*P.lod); n, k = ndi.label(a > detail.EDGE*P.top); s = (P.dist > 0).cpu().numpy(); t = np.unique(n[s]); m = np.isin(n, t[t > 0]); P.edge_ = torch.as_tensor(ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1], device=P.v.device); return P.edge_
def step_detail(P, amount=1.):          # contrast on all sizes and darker middle tones, one number: detail.py.  Works on the brightness as it is shown; every colour gets the same factor
    import detail, show; from post import hard, pool, spread, STEEP
    if P.dist is None: return 'left unchanged: no dark sky beside the target'
    amount = float(amount); w = P.v.new_tensor(LUM)[:, None, None]; three = len(P.cols) == 3; light_ = lambda v: (gained(P, v)*w).sum(0) if three else v[0]; m, top = scale_(P); a, b = .5*m, math.asinh(top/(.5*m)); dist = P.edge_ if getattr(P, 'edge_', None) is not None else edged(P); on = dist > 0; y, x = torch.where(on); r = 4; H, W = on.shape
    box = slice(max(int(y.min()) - r, 0), int(y.max()) + r + 1), slice(max(int(x.min()) - r, 0), int(x.max()) + r + 1); on = on[box]; L = torch.stack([light_(v)[box] for v in (P.v, P.half[0], P.half[1])]).clamp(min=1e-4*top); h = max(1, int(round(P.lod/8)))
    p = torch.asinh(L/a)/b; key = (tuple(P.gain), float(P.v[:, ::50, ::50].sum())); kept = getattr(P, 'sep_', None)
    if kept and kept[0] == key: D, rest, share, near = kept[1]          # window: the slow part, the same for every position of the slider
    else:
        P.sep_ = None; D, rest = detail.separate(p, on, h); f = on.to(torch.float32); share = detail.shares(D, f, h); e = hard(P.v[P.cols.index('G')], P.lod, STEEP/100*P.top); near = (spread(pool(e.to(f64), 1.5*P.lod), .4*P.lod)*1.5).clamp(0, 1)[box].to(torch.float32); P.sep_ = (key, ([d.half() for d in D], rest, [w.half() for w in share], near)) if getattr(P, 'keep', False) else None
    inside = (dist[box]/P.lod).clamp(0, 1).to(torch.float32); inside = inside*inside*(3 - 2*inside)*detail.even(p[0].to(torch.float32), P.lod); R = float(dist.max()); q, n0, n1, k = detail.raise_(D, rest, share, near, inside, h, P.lod, amount, P.quiet[box], R)          # inside: nothing is raised at the outline itself, or a thin line would stay between raised and untouched; q = q.to(f64).clamp(min=0)
    full = max(1., float(torch.quantile(q[0][on][::7], .9995))/float(torch.quantile(p[0][on][::7], .9995))); q = q/full; new = a*torch.sinh(q*b)/L; dim = float(torch.median(torch.sinh(p[0][on][::7]/full*b)/torch.sinh(p[0][on][::7]*b))) if full > 1 else 1.; g = torch.full((3, H, W), dim, device=P.v.device, dtype=f64); g[(slice(None), *box)] = torch.where(on, new, dim); P.v = P.v*g[0]; P.half = P.half*g[1:, None]; P.deep = 1 + detail.DEEP*amount; P.raised = True
    return f'contrast x {" ".join(f"{1 + amount*(detail.factor(h*2**j/P.lod) - 1):.2f}" for j in range(len(D)))} for details of {" ".join(f"{h*2**j*2.355*P.pix:.2g}" for j in range(len(D)))} arcsec (fwhm), middle tones ^{P.deep:.2f}; fine detail that both halves of the frames show {n0[1]:.2f} -> {n1[1]:.2f} %, noise {n0[0]:.2f} -> {n1[0]:.2f} % of full brightness' + (f' (held back where noise is strong, x {k:.1f})' if k > 1 else '')
def step_saturation(P, amount=2., noise=1.):          # the differences from the average colour of the whole target grow, the average itself stays
    if len(P.cols) < 3 or P.dist is None: return 'left unchanged: the picture has one colour only'
    a, b, p = saturate(P, float(amount), float(noise)); return f'differences from the average colour x {float(amount):g}; average colour and brightness unchanged; colour noise {a:.2f} -> {b:.2f} % of the brightness' + (f' (without control it would be {a*float(amount):.2f} %)' if p > 0 else '')
def step_gamma(P, value=2.2): assert float(value) > 0; P.gamma = float(value); return f'brightness^(1/{float(value):g}) instead of the asinh curve'
def places(P):
    import points
    if getattr(P, 'found_', None) is None: P.found_ = points.find(P)
    return P.found_
def step_satellites(P, boost=10.):
    assert float(boost) >= 1, 'boost: 1 or more'; t = places(P); P.boost = float(boost) if t else 1.
    return f'{len(t)} found ({", ".join(f"{z:.2g} %" for *_, z in t)} of the brightness of the target), shown x {float(boost):g}' if t else 'none found beside the target'
def step_dither(P, amount=.8, size=.45): P.grain_ = (float(amount), float(size)); return f'{float(amount):g} % grain'          # fine grain made by the computer
def gained(P, V): return V*V.new_tensor(P.gain)[:, None, None]
def saturate(P, amount, most):          # changes P.v and P.half (kept in the colours of the camera, P.gain comes on top)
    V = gained(P, P.v); w = V.new_tensor(LUM)[:, None, None]; e = .03*P.top; Q = []; f32 = torch.float32; torch.cuda.empty_cache() if V.is_cuda else None          # the plans of the FFT need memory of their own
    if getattr(P, 'near_', None) is None: i = ndi.distance_transform_edt((P.dist < 1.5*P.F).cpu().numpy(), return_distances=False, return_indices=True); P.near_ = [torch.as_tensor(q, device=V.device) for q in i]          # beyond the outline the colour of the nearest point of the target goes on: nothing bleeds in or out
    for v in (P.v, P.half[0], P.half[1]): v = gained(P, v); L = (v*w).sum(0); Q.append(((v - L)/(L.clamp(min=0) + e))[:, P.near_[0], P.near_[1]].to(f32))
    n = 32; Q0 = Q; Q_ = [torch.nn.functional.pad(q[None], (n,)*4, mode='reflect')[0] for q in Q]; H, W = Q_[0].shape[-2:]; del Q; X = torch.stack([torch.fft.rfft2(q) for q in Q_]); del Q_; k = torch.hypot(torch.fft.fftfreq(H, device=V.device, dtype=f64)[:, None], torch.fft.rfftfreq(W, device=V.device, dtype=f64)[None]); m = 120; j = (k*2*m).long().clamp(max=m - 1); av = lambda a: torch.zeros(m, device=V.device, dtype=f64).index_add_(0, j.reshape(-1), a.reshape(-1).to(f64))
    N = av(((X[1] - X[2]).abs()**2/4).sum(0)); S = av((X[1]*X[2].conj()).real.sum(0)).clamp(min=0); g = torch.nn.functional.pad(torch.stack([S, N])[None], (2, 2), mode='replicate'); S, N = torch.nn.functional.avg_pool1d(g, 5, 1)[0]; share = torch.cummin(S/(S + N).clamp(min=1e-300), 0)[0].clamp(1e-3, 1); pos = (k*2*m - .5).clamp(0, m - 1.001); i0 = pos.long(); share = share[i0]*(1 - pos + i0) + share[i0 + 1]*(pos - i0); share = share.to(f32); back = lambda a: torch.fft.irfft2(a, s=(H, W))[..., n:-n, n:-n].to(f64)
    d = (X[1] - X[2])/2; sd = lambda f: 100*float(back(d*f)[:, P.quiet].pow(2).mean().sqrt()); a = sd(torch.ones_like(share)); p = 0.
    if amount*1.0 > most:          # weight share^p: the smallest p that keeps the noise allowed
        lo, hi = 0., 8.
        for _ in range(9): c = (lo + hi)/2; lo, hi = (c, hi) if amount*sd(share**c) > most*a else (lo, c)
        p = hi
    f = amount*share**p; f[0, 0] = amount; on = target(P); gain = V.new_tensor(P.gain)[:, None, None]; t = (P.dist/(1.5*P.F)).clamp(0, 1); old = [V, gained(P, P.half[0]), gained(P, P.half[1])]
    for i, v in enumerate(old):          # q: colour of every point (its light minus grey, per brightness); q0: the average, weighted with the light.  new = v + (f - 1)(q - q0)
        l = (v*w).sum(0).clamp(min=0) + e; l0 = l if i == 0 else l0; q0 = (Q0[i]*(l*on)).sum((1, 2))/(l*on).sum() if i == 0 else q0; d_ = back(X[i]*f) - Q0[i] - (amount - 1)*q0[:, None, None]; d_ = d_*(l0*l0/(l0*l0 + (DARK*P.top)**2) if amount > 1 else 1.); d_ = d_ - (d_*l*t).sum((1, 2), keepdim=True)/(l*t).sum(); n_ = torch.where(v >= 0, (v + t*d_*l).clamp(min=0), v)/gain
        if i == 0: P.v = n_
        else: P.half[i - 1] = n_
    return a, sd(f), p
def curve(P, v, m, top): import show; p = show.curve(v, m, top, soft=.5) if not getattr(P, 'gamma', None) else np.clip(np.asarray(v)/top, 0, 1)**(1/P.gamma); k = getattr(P, 'deep', None) or 1.; return p if k == 1 else p*((p*p + SPARE**2)/(1 + SPARE**2))**((k - 1)/2)          # k: darker middle tones of step detail, about p^k; the darkest ones (Saturn's C ring) are spared
def grained(P, p):          # p: finished picture 0..1 (H, W, colour); the same grain everywhere on the target, none on the dark sky
    if not getattr(P, 'grain_', None) or P.grain_[0] == 0: return p
    a, sz = P.grain_; q = getattr(P, 'noise_', None)
    if q is None or q[0] != (sz, p.shape[:2]): n = ndi.gaussian_filter(np.random.default_rng(1).standard_normal(p.shape[:2]), sz); q = P.noise_ = ((sz, p.shape[:2]), n/n.std())
    return np.clip(p + (q[1]*a/100*np.clip(p.mean(-1)/.25, 0, 1))[..., None], 0, 1)
def scale(P, v0): v = np.moveaxis(v0, 0, -1); g = v[..., 1]; top = 1.03*np.percentile(v, 99.95); return float(np.median(v[g > .3*top])), float(top)          # brightness curve from the picture before all steps: before and after can be compared
def lit(P):
    import points; V = gained(P, P.v); return points.boost(V, P.found_, P.boost, P.lod) if getattr(P, 'boost', None) else V
def beyond(P, V, gain=None):          # V: (3, H, W), linear, colours set -> with the satellites that have a window of their own, each at its place (beside.py); the picture grows
    if not getattr(P, 'far_', None) or len(V) != 3: return V
    import beside; o, _ = beside.paste(V.cpu().numpy(), [(d, q.astype(np.float64)*np.array(gain or P.gain)[:, None, None]) for d, q in P.far_]); return torch.as_tensor(o, device=V.device)
def scale_(P):          # the same for every position of the sliders: kept
    k = tuple(P.gain), len(P.cols)
    if getattr(P, 'scale__', (None,))[0] != k: P.scale__ = k, scale(P, (gained(P, P.first_) if len(P.cols) == 3 else P.first_).cpu().numpy())
    return P.scale__[1]
def picture(P):          # curve() on the card
    v = beyond(P, lit(P)); m, top = scale_(P); p = (torch.asinh(v.clamp(min=0)/(.5*m))/math.asinh(top/(.5*m))).clamp(0, 1) if not getattr(P, 'gamma', None) else (v/top).clamp(0, 1)**(1/P.gamma); k = getattr(P, 'deep', None) or 1.
    if k != 1: p = p*((p*p + SPARE**2)/(1 + SPARE**2))**((k - 1)/2)
    return grained(P, p.permute(1, 2, 0).cpu().numpy())
def tag(P): return f'gamma{P.gamma:g}' if getattr(P, 'gamma', None) else 'asinh'
STEPS = dict(color=step_color, detail=step_detail, saturation=step_saturation, satellites=step_satellites, gamma=step_gamma, dither=step_dither)
