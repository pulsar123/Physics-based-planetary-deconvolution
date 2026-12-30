"""tone: from the linear picture to the picture to look at.  Steps of post.py: color, saturation, satellites, gamma, dither.  Always applied in this order, whatever the order of the call; the linear FITS files of render.py never contain any of them
  color       real colours.  to=camera: white of the camera measured on moonlight (settings "white"); to=planet: overall colour of the planet from published photometry (ALBEDO); to=rings: Saturn, published colour of its B ring (ringcolor.py); to=published: the planet's, for Saturn the mean of globe and ring (geometric mean of the two corrections); to=auto: camera if known, else planet; r=, b=: by hand
              two numbers for the whole picture: no detail comes from the reference
  saturation  amount = 1 unchanged, 0 grey, 2 twice as strong.  Brightness stays exactly as it is.  Colour noise is measured from the two halves of the frames: each size of colour detail is kept by its share of real signal, as much as needed
              that the colour noise is at most noise x what it was before (default 1: never more; .5: half, also useful with amount=1)
  satellites  boost = 1 as they are ... 100: satellites found beside the target, that much brighter against it (points.py)
  gamma       value = .5 dark parts darker still, 1 linear ... 3 dark parts very bright; brightness^(1/value).  Without this step: the asinh curve
  dither      amount = rms of fine grain in % of full brightness, size (px)"""
import math, numpy as np, torch; from scipy import ndimage as ndi
f64 = torch.float64; LUM = (.2126, .7152, .0722)
WAVE = (436, 469, 549, 616, 641)          # nm: B, g', V, r', Rc
ALBEDO = dict(mercury=(.105, .130, .142, .169, .158), venus=(.658, .664, .689, .712, .658), mars=(.088, .111, .170, .245, .250), jupiter=(.443, .509, .538, .575, .513), saturn=(.339, .436, .499, .618, .646), uranus=(.561, .559, .488, .355, .264), neptune=(.562, .533, .442, .307, .226))
# geometric albedo = colour against sunlight.  Mallama, Krobusek & Pavlov 2017, Icarus 282, 19 (arXiv 1609.05048), Table 7.  Saturn: globe without rings, by the authors' own words uncertain by 10 % or more in red
MOON = (1.10, .87)          # moonlight against sunlight, red (620 nm) and blue (465 nm) against green (535 nm), rounded: B-V of the Moon .92, of the Sun .65.  A white measured on moonlight takes the Moon for white
def published(planet, bands): v = {c: float(np.interp(bands[c][0], WAVE, ALBEDO[planet])) for c in 'RGB'}; return v['R']/v['G'], v['B']/v['G']
def light(P):          # red and blue light of the target against green, as the camera gives it.  Saturn: inside of the globe only (its rings have another colour)
    m = P.quiet if P.planet == 'saturn' else P.dist > 0; t = [float(v[m].sum()) for v in P.v]; return t[0]/t[1], t[2]/t[1]
def step_color(P, to='auto', r=None, b=None):
    if len(P.cols) < 3 or P.dist is None: return 'left unchanged: the picture has one colour only'
    have = light(P); ref = published(P.planet, P.I['bands']) if P.planet in ALBEDO else None
    if to == 'start': import saturnfinal as sf; P.gain = (1/P.white[0], 1., 1/P.white[1]) if P.white else (lambda t: (t[0], 1., t[1]))(sf.TINT.get(P.planet, (1., 1.))); return 'as in the finished picture'          # colours of saturnfinal.py
    if r or b: P.gain = (float(r or 1), 1., float(b or 1)); why = 'by hand'
    elif to == 'rings':
        import ringcolor; assert ringcolor.known(P), 'to=rings: only for Saturn in three colours, with date and orientation known'; x, y, why = ringcolor.gain(P); P.gain = (x, 1., y)
    elif to == 'published':
        import ringcolor; assert ref, 'the colour of this planet is not known'; p = ref[0]/have[0], ref[1]/have[1]; ring = ringcolor.known(P); q = ringcolor.gain(P) if ring else p; P.gain = (math.sqrt(p[0]*q[0]), 1., math.sqrt(p[1]*q[1])); why = 'mean of the published colours of globe and B ring' if ring else f'published colour of {P.planet.capitalize()}' + (' (globe only: date or orientation of the picture not known)' if P.planet == 'saturn' else '')
    elif to == 'camera' or (to == 'auto' and P.white): assert P.white, 'white of this camera is not known (settings "white")'; P.gain = (MOON[0]/P.white[0], 1., MOON[1]/P.white[1]); why = 'white of the camera, measured on moonlight, with the Moon\'s own colour put back'
    else:
        if ref is None: return 'left unchanged: neither the camera\'s white nor the planet is known'
        P.gain = (ref[0]/have[0], 1., ref[1]/have[1]); why = f'published colour of {P.planet.capitalize()}'
    return f'{why}: red x {P.gain[0]:.3f}, blue x {P.gain[2]:.3f}; the planet is now {have[0]*P.gain[0]:.2f} : 1 : {have[1]*P.gain[2]:.2f} (red : green : blue, sunlight = 1 : 1 : 1)' + (f'; published {ref[0]:.2f} : 1 : {ref[1]:.2f}' if ref else '')
def step_saturation(P, amount=1.25, noise=1.):
    if len(P.cols) < 3 or P.dist is None: return 'left unchanged: the picture has one colour only'
    P.sat = (float(amount), float(noise)); saturate(P); a, b, p = P.satinfo; return f'colour x {float(amount):g}, brightness unchanged; colour noise {a:.2f} -> {b:.2f} % of the brightness' + (f' (without control it would be {a*float(amount):.2f} %)' if p > 0 else '')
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
def saturate(P):          # -> (3, H, W), linear
    V = gained(P, P.v)
    if not getattr(P, 'sat', None): return V
    amount, most = P.sat; w = V.new_tensor(LUM)[:, None, None]; e = .03*P.top; Q = []
    if getattr(P, 'near_', None) is None: i = ndi.distance_transform_edt((P.dist < 1.5*P.F).cpu().numpy(), return_distances=False, return_indices=True); P.near_ = [torch.as_tensor(q, device=V.device) for q in i]          # beyond the outline the colour of the nearest point of the target goes on: nothing bleeds in or out
    for v in (P.v, P.half[0], P.half[1]): v = gained(P, v); L = (v*w).sum(0); Q.append(((v - L)/(L.clamp(min=0) + e))[:, P.near_[0], P.near_[1]])
    n = 32; Q = torch.nn.functional.pad(torch.stack(Q), (n,)*4, mode='reflect'); H, W = Q.shape[-2:]; X = torch.fft.rfft2(Q); k = torch.hypot(torch.fft.fftfreq(H, device=V.device, dtype=f64)[:, None], torch.fft.rfftfreq(W, device=V.device, dtype=f64)[None]); m = 120; j = (k*2*m).long().clamp(max=m - 1); av = lambda a: torch.zeros(m, device=V.device, dtype=f64).index_add_(0, j.reshape(-1), a.reshape(-1))
    N = av(((X[1] - X[2]).abs()**2/4).sum(0)); S = av((X[1]*X[2].conj()).real.sum(0)).clamp(min=0); g = torch.nn.functional.pad(torch.stack([S, N])[None], (2, 2), mode='replicate'); S, N = torch.nn.functional.avg_pool1d(g, 5, 1)[0]; share = torch.cummin(S/(S + N).clamp(min=1e-300), 0)[0].clamp(1e-3, 1); pos = (k*2*m - .5).clamp(0, m - 1.001); i0 = pos.long(); share = share[i0]*(1 - pos + i0) + share[i0 + 1]*(pos - i0); back = lambda a: torch.fft.irfft2(a, s=(H, W))[..., n:-n, n:-n]
    d = (X[1] - X[2])/2; sd = lambda f: 100*float(back(d*f)[:, P.quiet].pow(2).mean().sqrt()); a = sd(torch.ones_like(share)); p = 0.
    if amount*1.0 > most:          # weight share^p: the smallest p that keeps the noise allowed
        lo, hi = 0., 8.
        for _ in range(9): c = (lo + hi)/2; lo, hi = (c, hi) if amount*sd(share**c) > most*a else (lo, c)
        p = hi
    f = amount*share**p; P.satinfo = (a, sd(f), p); L = (V*w).sum(0); new = L + back(X[0]*f)*(L.clamp(min=0) + e); t = (P.dist/(1.5*P.F)).clamp(0, 1); return torch.where(V >= 0, (V + t*(new - V)).clamp(min=0), V)
def curve(P, v, m, top): import show; return show.curve(v, m, top, soft=.5) if not getattr(P, 'gamma', None) else np.clip(np.asarray(v)/top, 0, 1)**(1/P.gamma)
def grained(P, p):          # p: finished picture 0..1 (H, W, colour); the same grain everywhere on the target, none on the dark sky
    if not getattr(P, 'grain_', None) or P.grain_[0] == 0: return p
    a, sz = P.grain_; q = getattr(P, 'noise_', None)
    if q is None or q[0] != (sz, p.shape[:2]): n = ndi.gaussian_filter(np.random.default_rng(1).standard_normal(p.shape[:2]), sz); q = P.noise_ = ((sz, p.shape[:2]), n/n.std())
    return np.clip(p + (q[1]*a/100*np.clip(p.mean(-1)/.25, 0, 1))[..., None], 0, 1)
def scale(P, v0): v = np.moveaxis(v0, 0, -1); g = v[..., 1]; top = 1.03*np.percentile(v, 99.95); return float(np.median(v[g > .3*top])), float(top)          # brightness curve from the picture before all steps: before and after can be compared
def lit(P):
    import points; V = saturate(P); return points.boost(V, P.found_, P.boost, P.lod) if getattr(P, 'boost', None) else V
def beyond(P, V, gain=None):          # V: (3, H, W), linear, colours set -> with the satellites that have a window of their own, each at its place (beside.py); the picture grows
    if not getattr(P, 'far_', None) or len(V) != 3: return V
    import beside; o, _ = beside.paste(V.cpu().numpy(), [(d, q.astype(np.float64)*np.array(gain or P.gain)[:, None, None]) for d, q in P.far_]); return torch.as_tensor(o, device=V.device)
def picture(P): v = np.moveaxis(beyond(P, lit(P)).cpu().numpy(), 0, -1); return grained(P, curve(P, v, *scale(P, gained(P, P.first_).cpu().numpy())))
def tag(P): return f'gamma{P.gamma:g}' if getattr(P, 'gamma', None) else 'asinh'
STEPS = dict(color=step_color, saturation=step_saturation, satellites=step_satellites, gamma=step_gamma, dither=step_dither)
