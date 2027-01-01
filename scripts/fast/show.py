"""show: pictures for the eye.  Non-linear (asinh, gamma-like) brightness curve over the full range: nothing is clipped at the bright end, dark ground stays visible.  FITS files stay linear.
  curve(v, m, top)   brightness -> 0..1;  m: median of the target, top: brightness shown as white (default: the maximum);  m = 0: linear, no stretch
  white(v, top)      the brightness to show as white: top, or more where a colour of v goes beyond it, so that no colour is ever cut off.  Every picture, shown or saved, takes its white from here
  fit(v, top)        -> v, white: the same for pictures in which a few small spots (crater rims in full sun) are far brighter than all the rest: more than MOST above top, only these spots are compressed, smoothly and in their order, and the rest stays as it is
  full(u)            share of the values of every colour (%) that lie at the upper limit of the finished file u (8 or 16 bit): 0 with white(); warn(u, f) says so if not
  dither(p, amount)  fine grain for a finished picture p (0..1, after the curve): random numbers from the computer, NOT from the frames, so only for pictures to look at, never for FITS or TIFF data.  Why: noise and detail of the frames end at
                     the telescope's limit; an enlarged picture has no texture at all below it, which the eye reads as paint.  amount: rms in % of full brightness; like photon noise it grows with the root of the brightness, brightness only, no colour
  panel(v, text)     8-bit grey or colour (RGB in, BGR out) picture with a label that always names the curve; the same settings must be used for every picture of a comparison"""
import math, numpy as np, cv2
NOTE = 'non-linear brightness (asinh)'
HEAD = 1.01          # the brightest value of a picture lies 1 % below the limit of the file: a value at the limit itself always means that something was cut off
def white(v, top=0.): return max(float(top), HEAD*float(v.max()))          # v: numpy or torch
MOST = 1.25
def fit(v, top):
    mx, top = float(v.max()), float(top)
    if HEAD*mx <= MOST*top: return v, white(v, top)
    k, T = .9*top, top/HEAD; lo, hi = 1e-9*top, 1e3*mx          # above k: k + a' log(1 + (v - k)/a), slope 1 at k, the brightest place at T
    for _ in range(80): a = math.sqrt(lo*hi); lo, hi = (a, hi) if a*math.log1p((mx - k)/a) < T - k else (lo, a)
    import torch; n = torch if isinstance(v, torch.Tensor) else np; x = n.clip(v - k, 0, None); return n.where(v > k, k + a*n.log1p(x/a), v), top
def full(u): u = u.reshape(-1, u.shape[-1]) if u.ndim == 3 else u.reshape(-1, 1); return 100*(u == np.iinfo(u.dtype).max).mean(0)
def warn(u, f, log=print):          # u: RGB
    q = full(u)
    if q.max() > 0: log(f'WARNING: {f}: brightness cut off at white in ' + ', '.join(f'{c} {v:.2g} %' for c, v in zip(('red', 'green', 'blue') if len(q) == 3 else ('brightness',), q) if v > 0) + ' of all pixels')
    return q
def curve(v, m=None, top=None, soft=.6):
    v = np.clip(np.asarray(v, float), 0, None); m = float(np.median(v)) if m is None else m; top = float(v.max()) if top is None else top
    if m == 0: return np.clip(v/top, 0, 1)
    return np.clip(np.arcsinh(v/(soft*m))/np.arcsinh(top/(soft*m)), 0, 1)
CEIL = .996          # 254 of 255
def under(p): return np.clip(np.where(p > CEIL, 2*CEIL - p, p), 0, CEIL)          # grain that would go beyond white is mirrored: no heap of equal values at the limit
def dither(p, amount=1., size=.45, seed=1):
    from scipy import ndimage as ndi
    n = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(p.shape[:2]), size); n *= amount/100/n.std()*np.sqrt(np.clip(p.mean(-1) if p.ndim == 3 else p, 0, 1)/.8); return under(p + (n[..., None] if p.ndim == 3 else n))
def panel(v, text, m=None, top=None, zoom=2):
    a = (255*curve(v, m, top) + .5).astype(np.uint8); a = a[..., ::-1] if a.ndim == 3 else a; a = cv2.resize(a, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    b = np.zeros((34,) + a.shape[1:], np.uint8); cv2.putText(b, f'{text} - {NOTE}', (8, 24), 0, .6, (255,)*3, 1, cv2.LINE_AA); return np.vstack([b, a])
