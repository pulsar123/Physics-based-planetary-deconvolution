"""finish: result of whole.py (NAME) or moonfinal.py (NAME = its .npz file, with its peak) -> pictures and files.   finish.py NAME OUT [budget=.44] [crop=170,48,1840,3332] [white=0 (automatic)] [grain=0]
  noise = half the difference of the two independent halves, details below 14 px, quiet three quarters of the picture, in % of the peak; brightness and colour are reported separately
  the picture is softened with a round beam only if the brightness noise is above the budget
  grain: also out/OUT_asinh_grain.png with fine grain made by the computer (rms, % of full brightness), for the eye only: never in the linear files
  writes out/OUT_asinh.png (16 bit, non-linear), out/s15/OUT_linear.fits (working data for post.py: linear, median of green = 1)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2, show; from astropy.io import fits; from scipy import ndimage as ndi
def beam(v, f): return ndi.gaussian_filter(v, f/2.3548, mode='nearest') if f > 0 else v
def grain(v, m, pk): return 100*float((v - beam(v, 14.))[m].std())/pk
def main(name, out, budget=.44, crop=None, white=0., fine=0.):
    z = np.load(name if name.endswith('.npz') else f'data/scratch_s15/whole_{name}.npz'); y, x, h, w = crop or (48, 48, z['L'].shape[1] - 96, z['L'].shape[2] - 96); e = (slice(y, y+h), slice(x, x+w)); L = z['L'][(slice(None),) + e].astype(np.float32); C = z['C'][(slice(None),) + e]; peak = float(z['peak'])
    g = ndi.gaussian_filter(L[0], 2); st = np.hypot(*np.gradient(g)); m = (st < np.quantile(st[::4, ::4], .75)) & (g > .3); m[:20] = m[-20:] = False; m[:, :20] = m[:, -20:] = False; d = (L[1] - L[2])/2; f = 0.
    while grain(beam(d, f), m, peak) > budget and f < 5: f = f*1.05 if f else .8
    V = np.moveaxis(beam(L[0], f)[None] + C, 0, -1); V = np.maximum(V, 0); top = white or float(np.quantile(V[::3, ::3], .9999)); u = lambda a: (np.clip(a, 0, 1)*65535 + .5).astype(np.uint16)
    print('brightness noise %.2f %% of the peak (before softening %.2f %%), beam %.1f px; darkest %.3f, deepest shadow in the data %.3f of the median; white at %.1f' % (grain(beam(d, f), m, peak), grain(d, m, peak), f, V[..., 1].min(), float(z['floor']) if 'floor' in z else float('nan'), top))
    p = show.curve(V, 1., top) if white else show.curve(*(lambda v, t: (v, 1., t))(*show.fit(V, top))); cv2.imwrite(f'out/{out}_asinh_grain.png', u(show.dither(p, fine))[..., ::-1]) if fine > 0 else None
    show.warn(u(p), f'out/{out}_asinh.png'); cv2.imwrite(f'out/{out}_asinh.png', u(p)[..., ::-1]); os.makedirs('out/s15', exist_ok=True); fits.writeto(f'out/s15/{out}_linear.fits', np.moveaxis(V, -1, 0).astype(np.float32), overwrite=True); print(f'written out/{out}_asinh.png', V.shape); return V
if __name__ == '__main__':
    if len(sys.argv) < 3: sys.exit(__doc__)
    a = dict(v.split('=') for v in sys.argv[3:]); main(sys.argv[1], sys.argv[2], float(a.get('budget', .44)), [int(v) for v in a['crop'].split(',')] if 'crop' in a else None, float(a.get('white', 0)), float(a.get('grain', 0)))
