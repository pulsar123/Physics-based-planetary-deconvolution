"""ringcolor: Saturn's B ring as a colour reference (step color:to=rings of post.py).  The ring is ice and dust without weather, so its colour does not change with season or storms as the globe's does
published   brightness (I/F) of the B ring, 100 000 - 107 000 km from the centre, measured with the Hubble telescope against sunlight: arXiv 1007.0349, Table 5: ring opening (deg), then for 439, 555, 675 nm the brightness at 6 deg Sun-Saturn-Earth
            and how many times brighter it is at .5 deg.  In between: straight in the logarithm of the angle, as in their fits; opening: straight between the rows; colour bands: straight between the wavelengths
measured    the same strip of the ring in the picture, placed by the calculated geometry of the date.  Only the two ends of the ring (AROUND deg), where the strip is wide enough for the telescope's blur
Two numbers for the whole picture come out, red and blue against green: no detail comes from the reference"""
import math, numpy as np
WAVE = (439., 555., 675.); INNER, OUTER, SATURN, AROUND = 100000., 107000., 60268., 25.
TABLE = ((4.5, .2799, 1.5543, .3665, 1.5024, .4114, 1.4900), (10.2, .3264, 1.4175, .4294, 1.3537, .4954, 1.3211), (15.4, .3428, 1.3628, .4477, 1.3178, .5154, 1.2886), (20.1, .3492, 1.3389, .4580, 1.2877, .5261, 1.2713), (23.6, .3534, 1.3238, .4650, 1.2739, .5354, 1.2619), (26.1, .3528, 1.3177, .4696, 1.2652, .5373, 1.2436))
def known(P): mo = P.I.get('motion') or {}; return P.planet == 'saturn' and P.dist is not None and len(P.cols) == 3 and bool(mo.get('utc')) and mo.get('tilt') is not None
def published(bands, opening, phase):          # -> red/green, blue/green
    T = np.array(TABLE); a = np.clip(math.log(max(phase, 1e-3)/6.)/math.log(.5/6.), 0, 1); I = [np.interp(abs(opening), T[:, 0], T[:, 1 + 2*i]*T[:, 2 + 2*i]**a) for i in range(3)]; v = {c: float(np.interp(bands[c][0], WAVE, I)) for c in 'RGB'}; return v['R']/v['G'], v['B']/v['G']
def measured(P):          # -> red/green, blue/green as the camera gives them, the same from every end of the ring, pixels, geometry
    import falloff, ephem; mo = P.I['motion']; V = P.first_.cpu().numpy(); g = ephem.geometry('saturn', mo['utc']); _, u, v, *_ = falloff.globe('saturn', mo['utc'], V[1], P.pix, P.lod/5.24, int(mo.get('mirror') or 1), float(mo['tilt'])); s = max(abs(math.sin(math.radians(g['B_earth']))), 1e-3); w = v/s; r = np.hypot(u, w)*SATURN; m = (r > INNER) & (r < OUTER) & (np.abs(w) < math.tan(math.radians(AROUND))*np.abs(u)); f = lambda q: (V[0][q].sum()/V[1][q].sum(), V[2][q].sum()/V[1][q].sum())
    assert m.sum() > 30, 'the B ring is too small in this picture'; return f(m), [f(m & (u < 0)), f(m & (u > 0))], m, g
def gain(P):          # -> gains for red and blue, text
    if getattr(P, 'ring_', None) is None: P.ring_ = measured(P)
    (r, b), ends, m, g = P.ring_; R, B = published(P.I['bands'], g['B_earth'], g['phase']); d = 100*max(abs(x/y - 1) for x, y in zip(*ends)); return R/r, B/b, f'published colour of the B ring, {R:.2f} : 1 : {B:.2f} (ring open {abs(g["B_earth"]):.1f} deg, Sun-Saturn-Earth {g["phase"]:.1f} deg); both ends of the ring agree within {max(d, .1):.1f} %'
