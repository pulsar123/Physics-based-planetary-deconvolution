"""show: pictures for the eye.  Non-linear (asinh, gamma-like) brightness curve over the full range: nothing is clipped at the bright end, dark ground stays visible.  FITS files stay linear.
  curve(v, m, top)   brightness -> 0..1;  m: median of the target, top: brightness shown as white (default: the maximum)
  dither(p, amount)  fine grain for a finished picture p (0..1, after the curve): random numbers from the computer, NOT from the frames, so only for pictures to look at, never for FITS or TIFF data.  Why: noise and detail of the frames end at
                     the telescope's limit; an enlarged picture has no texture at all below it, which the eye reads as paint.  amount: rms in % of full brightness; like photon noise it grows with the root of the brightness, brightness only, no colour
  panel(v, text)     8-bit grey or colour (RGB in, BGR out) picture with a label that always names the curve; the same settings must be used for every picture of a comparison"""
import numpy as np, cv2
NOTE = 'non-linear brightness (asinh)'
def curve(v, m=None, top=None, soft=.6):
    v = np.clip(np.asarray(v, float), 0, None); m = float(np.median(v)) if m is None else m; top = float(v.max()) if top is None else top
    return np.clip(np.arcsinh(v/(soft*m))/np.arcsinh(top/(soft*m)), 0, 1)
def dither(p, amount=1., size=.45, seed=1):
    from scipy import ndimage as ndi
    n = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(p.shape[:2]), size); n *= amount/100/n.std()*np.sqrt(np.clip(p.mean(-1) if p.ndim == 3 else p, 0, 1)/.8); return np.clip(p + (n[..., None] if p.ndim == 3 else n), 0, 1)
def panel(v, text, m=None, top=None, zoom=2):
    a = (255*curve(v, m, top) + .5).astype(np.uint8); a = a[..., ::-1] if a.ndim == 3 else a; a = cv2.resize(a, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    b = np.zeros((34,) + a.shape[1:], np.uint8); cv2.putText(b, f'{text} - {NOTE}', (8, 24), 0, .6, (255,)*3, 1, cv2.LINE_AA); return np.vstack([b, a])
