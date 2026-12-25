"""show: pictures for the eye.  Non-linear (asinh, gamma-like) brightness curve over the full range: nothing is clipped at the bright end, dark ground stays visible.  FITS files stay linear.
  curve(v, m, top)   brightness -> 0..1;  m: median of the target, top: brightness shown as white (default: the maximum)
  panel(v, text)     8-bit grey or colour (RGB in, BGR out) picture with a label that always names the curve; the same settings must be used for every picture of a comparison"""
import numpy as np, cv2
NOTE = 'non-linear brightness (asinh)'
def curve(v, m=None, top=None, soft=.6):
    v = np.clip(np.asarray(v, float), 0, None); m = float(np.median(v)) if m is None else m; top = float(v.max()) if top is None else top
    return np.clip(np.arcsinh(v/(soft*m))/np.arcsinh(top/(soft*m)), 0, 1)
def panel(v, text, m=None, top=None, zoom=2):
    a = (255*curve(v, m, top) + .5).astype(np.uint8); a = a[..., ::-1] if a.ndim == 3 else a; a = cv2.resize(a, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    b = np.zeros((34,) + a.shape[1:], np.uint8); cv2.putText(b, f'{text} - {NOTE}', (8, 24), 0, .6, (255,)*3, 1, cv2.LINE_AA); return np.vstack([b, a])
