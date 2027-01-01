"""final picture of a planet (any) from a finished render, non-linear brightness (asinh), PNG 16 bit.   saturnfinal.py NAME[:BUDGET] [REFERENCE]      out/s15/NAME_n0.44_* -> out/final_NAME_n0.44_ (env TARGET=saturn: out/final_saturn_NAME...)asinh.png
env GRAIN=1: also asinh_grain.png, the same with fine grain made by the computer (show.dither, rms 1 % of full brightness), to look at only.
The brightness curve is taken from REFERENCE (default: the picture itself); name one to compare versions directly.  White of the camera: from the render's file (settings "white").
Not known (a new camera without a capture of the Moon): the render has made the planet grey on average, and here it gets the overall colour that the whole planet has in sunlight (TINT; two numbers per planet, for the eye only, no detail; linear files stay grey on average)."""
import os, sys, numpy as np, cv2; sys.path[:0] = ['scripts/fast', 'scripts']; import show; from astropy.io import fits
TINT = dict(mercury=(1.12, .87), venus=(1.03, .90), mars=(1.75, .60), jupiter=(1.06, .86), saturn=(1.09, .80), uranus=(.73, 1.03), neptune=(.58, 1.07), moon=(1.10, .88))          # light of the whole planet / light of the Sun, red (620 nm) and blue (465 nm) against green (535 nm), rounded.  Saturn, Uranus, Neptune: measured with the SV705C against the Moon; the others: usual values of the literature
def split(n): return (n.split(':') + ['0.44'])[:2]          # NAME or NAME:BUDGET
def colour(n):
    f = 'out/s15/{}_n{}_fine.fits'.format(*split(n)); a = fits.getdata(f).astype(float); h = fits.getheader(f); g = a.ndim == 3 and not np.array_equal(a[0], a[1]); w = (h['WHITE_R'], h['WHITE_B']) if g and 'WHITE_R' in h else [1/q for q in TINT.get(os.environ.get('TARGET', '').lower(), (1., 1.))] if g else (1., 1.); return np.stack([a[0]/w[0], a[1], a[2]/w[1]], -1)
def far(n, v):          # with the satellites that were solved in windows of their own (beside.py); v: (H, W, 3) of colour()
    import onefile, beside; f = 'out/s15/{}_n{}_fine.fits'.format(*split(n)); S = onefile.sats(f)
    if not S: return v
    a = fits.getdata(f).astype(float); w = np.array([float(np.sum(v[..., i]*a[i])/np.sum(a[i]**2)) for i in range(3)]); return np.moveaxis(beside.paste(np.moveaxis(v, -1, 0), [(d, q*w[:, None, None]) for d, q in S])[0], 0, -1)
def scale(ref): v = colour(ref); g = v[..., 1]; top = 1.03*np.percentile(v, 99.95); return float(np.median(v[g > .3*top])), float(top)
def eye(n, ref=None, soft=.5): m, top = scale(ref or n); v, top = show.fit(far(n, colour(n)), top); return show.curve(v, m, top, soft=soft)
if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    n = sys.argv[1]; f = '{}_n{}_'.format(*split(n)); o = 'out/final_' + (os.environ['TARGET'] + '_' if os.environ.get('TARGET') else '') + f; p = eye(n, *sys.argv[2:3]); G = float(os.environ.get('GRAIN', 0)); [(show.warn(u := (65535*q + .5).astype(np.uint16), o + t), cv2.imwrite(o + t, u[..., ::-1])) for t, q in [('asinh.png', p)] + ([('asinh_grain.png', show.dither(p, G))] if G else [])]
    print('wrote', o + 'asinh.png' + (' and asinh_grain.png' if G else ''))
