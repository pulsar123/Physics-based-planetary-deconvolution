"""transits: known satellites in front of their planet, their shadows on it, and satellites in the sky beside it: where each was at every moment of the capture.
Three things move differently over one another: the clouds turn with the globe, a satellite in front of them runs on its orbit, and its shadow runs over the curved globe.  derotate.py needs the ways of all three.
  satellite   place in space relative to the planet (JPL Horizons, answers are kept in data/space_*.json; sent: the number of the body and the time, nothing else), at the time when the light left
  shadow      the line from the Sun through the satellite, cut with the flattened globe; the point must lie on the side that we see
Places are arcsec to the east and north of the planet's centre, times are seconds from the moment `when`.  Only places are taken from outside: how bright, how dark and how large things look comes from the frames.
A satellite behind the planet, seen from the Sun, is eclipsed: marked, nothing is looked for there (Ganymede beside Jupiter, 2022-09-10).
Not covered: shadows on the rings, satellites behind the rings, eclipses of one satellite by another"""
import os, json, math, re, time, datetime as dt, urllib.parse, urllib.request, numpy as np
import faint; AS = 180/math.pi*3600; TT = 69.18          # s: time scale of the vectors (TDB) ahead of UTC since 2017
RADIUS = {'Phobos': 11, 'Deimos': 6, 'Io': 1822, 'Europa': 1561, 'Ganymede': 2631, 'Callisto': 2410, 'Amalthea': 84, 'Mimas': 198, 'Enceladus': 252, 'Tethys': 531, 'Dione': 561, 'Rhea': 764, 'Titan': 2575, 'Hyperion': 135, 'Iapetus': 734, 'Miranda': 236, 'Ariel': 579, 'Umbriel': 585, 'Titania': 789, 'Oberon': 761, 'Triton': 1353, 'Proteus': 210}          # km; others count as 50
def vectors(n, planet, a, b):      # satellite n relative to the planet's centre (km, axes of the sky J2000), every minute from a to b (TDB)
    f = lambda t: t.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]; q = dict(format='text', COMMAND=f"'{n}'", OBJ_DATA="'NO'", MAKE_EPHEM="'YES'", EPHEM_TYPE="'VECTORS'", CENTER=f"'500@{faint.BODY[planet]}'", REF_PLANE="'FRAME'", REF_SYSTEM="'ICRF'", VEC_TABLE="'1'", OUT_UNITS="'KM-S'", START_TIME=f"'{f(a)}'", STOP_TIME=f"'{f(b)}'", STEP_SIZE="'1 min'", CSV_FORMAT="'YES'")
    for i in range(3):
        try: s = urllib.request.urlopen('https://ssd.jpl.nasa.gov/api/horizons.api?' + urllib.parse.urlencode(q), timeout=20).read().decode(); break
        except OSError:
            if i == 2: raise
            time.sleep(2)
    assert '$$SOE' in s, s[:300]; r = [l.split(',') for l in s.split('$$SOE')[1].split('$$EOE')[0].strip().split('\n')]
    return dict(name=re.search(r'Target body name: (.+?) \(', s)[1], jd=[float(l[0]) for l in r], r=[[float(v) for v in l[2:5]] for l in r])
def space(planet, a, b, light, log=print):          # all satellites while the light left that arrived from a to b (UTC); light: its travel time, s
    A, B = [t - dt.timedelta(seconds=light - TT) for t in (a - dt.timedelta(minutes=2), b + dt.timedelta(minutes=2))]; f = f'data/space_{planet}_{a:%Y%m%dT%H%M%S}_{b:%H%M%S}.json'
    if not os.path.exists(f): log(f'asking JPL Horizons where the satellites of {planet} were (sent: their numbers and the time)'); d = [vectors(n, planet, A, B) for n in faint.MOONS[planet]]; json.dump(d, open(f, 'w'))
    return json.load(open(f))
def shadow(p, sun, pole, a, c):    # where the shadow of a satellite at p falls on the globe (radii a, c km) -> point and its upward direction, or None
    M = np.eye(3)/a**2 + np.outer(pole, pole)*(1/c**2 - 1/a**2); A, B, C = sun @ M @ sun, -2*(sun @ M @ p), p @ M @ p - 1; D = B*B - 4*A*C
    if D < 0 or p @ sun < 0: return None          # it misses the globe, or the satellite is on the night side
    h = p - sun*((-B - math.sqrt(D))/(2*A)); n = M @ h; return h, n/np.linalg.norm(n)
def eclipsed(planet, a, b, log=lambda *q: None):          # names of the satellites in the shadow of their planet all the time from a to b (UTC): the ephemeris says where they are, but nothing is to be seen there
    import ephem; mid = a + (b - a)/2; g = ephem.geometry(planet, mid.isoformat()); r = ephem.REQ[planet]; c = r*(1 - g['flat']); S = g['to_s']; M = np.eye(3)/r**2 + np.outer(g['pole'], g['pole'])*(1/c**2 - 1/r**2); o = []
    for m in space(planet, a, b, g['dist_km']/299792.458, log):          # the way of the sunlight to the satellite goes through the globe (half-shadow left out: 1 % of the radius for Io, 7 % for Callisto)
        R = np.array(m['r']); t = R @ S; d = R - t[:, None]*S; f = np.einsum('ij,jk,ik->i', d, M, d) - (d @ M @ S)**2/(S @ M @ S)
        if ((t < 0) & (f < 1)).all(): o.append(m['name'])
    return o
def tracks(planet, when, before, after, log=print):          # -> [{name, kind: front | shadow | sky, size (arcsec), t, e, n}] from `before` to `after` seconds around `when` (UTC)
    import ephem; t0 = dt.datetime.fromisoformat(when); g = ephem.geometry(planet, when); a = ephem.REQ[planet]; c = a*(1 - g['flat']); k = AS/g['dist_km']; light = g['dist_km']/299792.458; E, N, P, S, V = g['east'], g['north'], g['pole'], g['to_s'], g['to_e']; o = []
    f_ = g['flat']; b = math.radians(g['B_earth']); minor = math.hypot((1 - f_)*math.cos(b), math.sin(b)); q = math.radians(g['pole_PA']); inside = lambda e, n: math.hypot(e*math.cos(q) - n*math.sin(q), (e*math.sin(q) + n*math.cos(q))/minor) < g['ang_radius_arcsec']
    out = eclipsed(planet, t0 - dt.timedelta(seconds=before), t0 + dt.timedelta(seconds=after), log)
    for m in space(planet, t0 - dt.timedelta(seconds=before), t0 + dt.timedelta(seconds=after), light, log):
        R = np.array(m['r']); far = R @ V; t = (np.array(m['jd']) - 2440587.5)*86400 - TT + light - far/299792.458 - (t0 - dt.datetime(1970, 1, 1)).total_seconds(); e, n = R @ E*k, R @ N*k; size = 2*RADIUS.get(m['name'], 50)*k; one = lambda kind, e, n, t: o.append(dict(name=m['name'], kind=kind, size=round(size, 4), t=[round(float(v), 2) for v in t], e=[round(float(v), 4) for v in e], n=[round(float(v), 4) for v in n]))
        on = [inside(x, y) for x, y in zip(e, n)]
        if not all(on) or far[0] > 0: one('front' if any(on) else 'eclipsed' if m['name'] in out else 'sky', e, n, t) if far[0] > 0 or not any(on) else None          # behind the globe: nothing to see
        h = [shadow(r, S, P, a, c) for r in R]; ok = [i for i, v in enumerate(h) if v is not None and v[1] @ V > .05]
        if len(ok) > 1: H = np.array([h[i][0] for i in ok]); one('shadow', H @ E*k, H @ N*k, (t + far/299792.458)[ok] - H @ V/299792.458 + (R[ok] @ S - H @ S)/299792.458)          # the shadow arrives later than the light passes the satellite, and is seen from its own distance
    return o
def told(L, geo, shift, edge, kinds=('front', 'shadow')):          # -> satellites.Sat for the solver, places in px relative to the globe of the solution; shift: s from `when` to the reference time, edge: margin (y, x) of the full grid around the window
    import satellites as sa, fmfbd as fm; k = geo.R/float(geo.g['ang_radius_arcsec']); m = geo.mirror; a = math.radians(geo.tilt + m*geo.g['pole_PA']); o = []
    for q in L:
        if q['kind'] not in kinds: continue
        t = np.array(q['t']) - shift; e, n = np.array(q['e'])*k, np.array(q['n'])*k; u = -m*e; y, x = -(n*math.cos(a) - u*math.sin(a)), u*math.cos(a) + n*math.sin(a); y0, x0 = np.interp(0., t, y), np.interp(0., t, x)
        if q['kind'] == 'shadow' and not t[0] <= 0 <= t[-1]: continue          # not there at the moment of the picture
        s = sa.Sat(geo.p[0] - edge[0] + y0, geo.p[1] - edge[1] + x0, reach=9.*fm.UNIT + q['size']*k/2); s.way = (t, y - y0, x - x0); s.kind, s.name = q['kind'], q['name']; o.append(s)
    return o
def say(L, T):          # in words
    w = {'eclipsed': 'in the shadow of the planet, not to be seen', 'front': 'in front of the disk', 'shadow': 'shadow on the disk'}; g = lambda q: (float(np.interp(0, q['t'], q['e'])), float(np.interp(0, q['t'], q['n']))); return [f'{q["name"]}: {w[q["kind"]]}, {g(q)[0]:+.2f} arcsec east, {g(q)[1]:+.2f} north of the centre; moves {math.hypot(np.interp(T/2, q["t"], q["e"]) - np.interp(-T/2, q["t"], q["e"]), np.interp(T/2, q["t"], q["n"]) - np.interp(-T/2, q["t"], q["n"])):.2f} arcsec during the capture' for q in L if q['kind'] in w and q['size'] > .02]
if __name__ == '__main__':
    import sys; sys.path[:0] = ['scripts/fast', 'scripts']; p, when, T = sys.argv[1], sys.argv[2], float(sys.argv[3])
    for l in say(tracks(p, when, T/2, T/2), T): print(l)
