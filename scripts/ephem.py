"""Planet geometry from astropy's built-in ephemeris (offline): angular radius, sub-observer/sub-solar latitude,
pole position angle, phase angle and the bright-limb direction."""
import numpy as np, warnings
warnings.filterwarnings('ignore')
from astropy.time import Time
from astropy.coordinates import get_body, get_sun, SkyCoord, GCRS
import astropy.units as u
POLES = {'saturn': (40.589, 83.537), 'uranus': (257.311, -15.175), 'neptune': (299.36, 43.46)}
REQ = {'saturn': 60268., 'uranus': 25559., 'neptune': 24764.}   # km
FLAT = {'saturn': 0.09796, 'uranus': 0.02293, 'neptune': 0.0171}
def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec); return np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
def geometry(name, t):
    T = Time(t); b = get_body(name, T); s = get_sun(T)
    pe = b.cartesian.xyz.to(u.km).value                    # Earth -> planet (geocentric, light-time corrected)
    ps = pe - s.cartesian.xyz.to(u.km).value                # Sun -> planet
    pole = unit(*POLES[name]); d = np.linalg.norm(pe)
    to_e = -pe/d; to_s = -ps/np.linalg.norm(ps)
    B = np.degrees(np.arcsin(to_e @ pole)); Bs = np.degrees(np.arcsin(to_s @ pole))
    phase = np.degrees(np.arccos(to_e @ to_s))
    # sky frame at planet: north = projected celestial pole, east
    los = pe/d; ncp = np.array([0, 0, 1.]); north = ncp - (ncp @ los)*los; north /= np.linalg.norm(north); east = np.cross(north, los)
    def pa(v):
        v = v - (v @ los)*los; return np.degrees(np.arctan2(v @ east, v @ north)) % 360
    return dict(ang_radius_arcsec=np.degrees(np.arctan(REQ[name]/d))*3600, B_earth=B, B_sun=Bs, phase=phase,
                pole_PA=pa(pole), sun_PA=pa(to_s), dist_km=d, flat=FLAT[name], to_e=to_e, to_s=to_s, pole=pole, east=east, north=north)
if __name__ == '__main__':
    for n, t in (('saturn', '2026-11-21T01:06:18'), ('neptune', '2026-11-21T01:50:02'), ('uranus', '2026-11-21T02:14:58')):
        g = geometry(n, t)
        print(f"{n:8s} eq radius {g['ang_radius_arcsec']:.3f}\"  B_earth {g['B_earth']:+.2f}  B_sun {g['B_sun']:+.2f}  phase {g['phase']:.2f}  pole PA {g['pole_PA']:.1f}  sun PA {g['sun_PA']:.1f}")
