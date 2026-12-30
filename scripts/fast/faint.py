"""faint: known satellites that are too faint for any single frame or for the blind search (satellites.py), looked for where the ephemeris says they are.
All frames are added along the predicted way of every satellite ("synthetic tracking").  A blind search tries millions of tracks and needs signal/noise 8; here there is one track per moon, and 5 is enough.
  1. where and how bright: JPL Horizons (needs the internet once; answers are kept in data/moons_*.json).  What is sent: the number of the satellite and the time.  Nothing else
  2. near the planet: the slots of the solution (derotate.py): what the frames saw and the picture does not explain, filtered with every frame's own blur.  Needs data/slots_RUN.npz (a run with derotation)
  3. whole sensor (--wide): the raw frames in stretches of time, the planet's glow taken off, added along the way
Noise: the same sum along the same way displaced to other places at the same distance from the planet: leftovers of the planet's light count as noise.  No satellite is painted into any picture.
Limit: the faintest satellite that would stand out by SURE times the noise there; its light is measured with the planet's own light as the standard.
usage: faint.py RUN [--wide | --wide-only] [--settings FILE] [--north DEG [--mirror]] [--clock SECONDS] [--inject MAG]    writes out/faint_RUN.png and data/faint_RUN.json
   --wide: near the planet and the whole sensor; --wide-only: only the whole sensor;  --settings: settings file, for a run without derotation (whole sensor only)
   --north: direction of north in the picture, degrees clockwise from up, if the settings do not have it
   --clock: the computer's clock was slow by so much
   --inject MAG: test: artificial moons of this magnitude are added to the data at places beside the predicted ways and looked for in the same way (never written to a picture or a solution)"""
import sys, os, json, math, re, time, datetime as dt, urllib.parse, urllib.request, numpy as np
from scipy import ndimage as ndi
MOONS = {'mars': (401, 402), 'jupiter': (501, 502, 503, 504, 505, 514, 516, 515), 'saturn': (601, 602, 603, 604, 605, 606, 607, 608, 610, 611, 616, 617, 612, 615, 613, 614), 'uranus': (701, 702, 703, 704, 705, 715), 'neptune': (801, 802, 808)}
BODY = {'mars': 499, 'jupiter': 599, 'saturn': 699, 'uranus': 799, 'neptune': 899}; SURE = 5.0; SLIP = 2.          # signal/noise that counts; px: how far beside the predicted place the light may lie
def horizons(n, a, b):            # -> name, magnitude, [[minutes from a, arcsec to the east, arcsec to the north]]
    f = lambda t: t.strftime('%Y-%m-%d %H:%M'); q = dict(format='text', COMMAND=f"'{n}'", OBJ_DATA="'NO'", MAKE_EPHEM="'YES'", EPHEM_TYPE="'OBSERVER'", CENTER="'500@399'", START_TIME=f"'{f(a)}'", STOP_TIME=f"'{f(b)}'", STEP_SIZE="'1 min'", QUANTITIES="'6,9'", CSV_FORMAT="'YES'", EXTRA_PREC="'YES'")
    for i in range(3):            # busy now and then
        try: s = urllib.request.urlopen('https://ssd.jpl.nasa.gov/api/horizons.api?' + urllib.parse.urlencode(q), timeout=20).read().decode(); break
        except OSError:
            if i == 2: raise
            time.sleep(2)
    assert '$$SOE' in s, s[:300]; r = [l.split(',') for l in s.split('$$SOE')[1].split('$$EOE')[0].strip().split('\n')]; num = lambda v: float(v) if re.fullmatch(r'\s*-?[\d.]+\s*', v) else None
    return dict(name=re.search(r'Target body name: (.+?) \(', s)[1], mag=num(r[0][6]), way=[[i, num(v[3]) or 0., num(v[4]) or 0.] for i, v in enumerate(r)])
def ephemeris(planet, a, b, log=print):
    a = a.replace(second=0, microsecond=0) - dt.timedelta(minutes=1); b = b.replace(second=0, microsecond=0) + dt.timedelta(minutes=2); f = f'data/moons_{planet}_{a:%Y%m%dT%H%M}_{b:%H%M}.json'
    if not os.path.exists(f):
        log(f'asking JPL Horizons for the satellites of {planet} (sent: their numbers and the time)')
        try: d = dict(start=a.isoformat(), planet=horizons(BODY[planet], a, b), moons=[horizons(n, a, b) for n in MOONS[planet]])
        except OSError as e: sys.exit(f'no answer from JPL Horizons ({e}): the search for known satellites needs the internet once')
        json.dump(d, open(f, 'w'))
    d = json.load(open(f))
    try: import transits; dark = transits.eclipsed(planet, a, b, log)
    except (OSError, AssertionError): dark = []          # no internet: only this remark is missing
    for m in d['moons']: m['dark'] = m['name'] in dark
    return d
class Way:                        # place of a satellite relative to the planet's centre in the picture (px down, px right); north: degrees clockwise from up, m: -1 mirrored
    def __init__(s, q, start, t0, pix, north, m): w = np.array(q['way']); s.t = w[:, 0]*60 + (dt.datetime.fromisoformat(start) - t0).total_seconds(); s.x, s.y = w[:, 1]/pix, w[:, 2]/pix; s.name, s.mag = q['name'], q['mag']; s.n, s.m = math.radians(north), m
    def __call__(s, t): e, n = np.interp(t, s.t, s.x), np.interp(t, s.t, s.y); u = -s.m*e; return -(n*math.cos(s.n) - u*math.sin(s.n)), u*math.cos(s.n) + n*math.sin(s.n)
SEEN = .3          # share of the stretches of time that must have seen a place, if the planet wandered
def clean(z): return 1.4826*float(np.median(np.abs(z - np.median(z)))) if len(z) else float('nan')
class Slots:
    """what the frames of every slot saw beyond the planet, on the grid of the solution"""
    def __init__(s, run, log=print):
        import torch, derotate, satellites as sa, fmfbd as fm; s.torch, s.sa = torch, sa; s.P = P = derotate.reload(run, log=lambda *a: None); P.moves[0].sats = []; geo = P.geo_; g = P.g; ST = [[torch.cat([P.slotAB[(h, k)][i] for k in range(len(P.caps))]) for i in (0, 1)] for h in (0, 1)]; s.S = S = sa.Search(g, geo, P.moves[0], P.x, ST, P.times); s.dev = sa.dev; s.ts = np.asarray(P.times, float); s.c = np.array(geo.p[:2]); X = (P.x[0] + P.x[1]).double()/2; r = torch.hypot(S.oy - s.c[0], S.ox - s.c[1]); on = S.far <= 0; s.total = float((X - X[S.good > 0].median())[S.far < 5*fm.UNIT].sum()); s.g = g; s.r = (r/(6*fm.UNIT)).long(); s.all = S.N; s.raw = None; s.U = fm.UNIT
        x = [torch.where(S.good > 0, X[S.good > 0].median(), q.double()) for q in P.x]; P_ = [P.moves[0].spectra(q) for q in x]; s.raw = torch.stack([S.image(ST[h][0] - ST[h][1]*P_[h]) for h in (0, 1)]); s.names = P.sats; s.good = S.good.cpu().numpy() > 0; s.scale = 1.          # the same without taking the mean away, for moons that hardly move
    def paths(s, way): p = np.array([way(t) for t in s.ts]); return s.torch.as_tensor(p + s.c, device=s.dev)
    def map(s, way, h=(0, 1)):    # every pixel: the sum along the way as if it began beside the predicted place by the same amount; -> light (planet's units), weight share
        t = s.torch; S = s.S; p = s.paths(way); mid = p[len(p)//2]; d = p - mid; go = float((p[-1] - p[0]).norm()); N = s.all if go > 1.5*s.sa.MOVE*s.U else s.raw; num = 0; den = 0
        ph = t.exp(2j*math.pi*(S.ky[None]*d[:, 0, None, None] + S.kx[None]*d[:, 1, None, None])).to(t.complex64); G = t.fft.rfft2(S.good)
        for i in h: num = num + t.fft.irfft2((t.fft.rfft2(N[i]*S.good)*ph).sum(0), s=(S.a, S.b)); den = den + t.fft.irfft2((G[None]*ph*S.D[i][:, None, None].float()).sum(0), s=(S.a, S.b))
        full = sum(float(S.D[i].sum()) for i in h); ok = den > .5*full; o = float(S.own(go)) if N is s.all else 1.
        I = t.where(ok, num/(den*o).clamp(min=.02*full), t.zeros_like(num)).cpu().numpy(); ok = ok.cpu().numpy()
        if N is s.raw: I = np.where(ok, I - ndi.median_filter(np.where(ok, I, np.median(I[ok]) if ok.any() else 0.), int(8*s.U) | 1), 0.)/s.keep(mid.cpu().numpy(), ok)          # glow of the planet that the solution left: smooth, a satellite is a point
        return I, ok, mid.cpu().numpy(), go
    def keep(s, m, ok):           # share of a satellite's light that this leaves
        t = s.torch; S = s.S; m = np.clip(m.round(), 0, np.array(ok.shape) - 1); p = t.as_tensor(m, device=s.dev).double(); ph = s.g.toq(t.exp(-2j*math.pi*(S.ky[None]*p[0] + S.kx[None]*p[1]))); M = S.image(S.B[0][:1]*ph)[0].cpu().numpy(); i = tuple(m.astype(int)); return float(np.clip((M - ndi.median_filter(M, int(8*s.U) | 1))[i]/M[i], .05, 1.)) if M[i] > 0 else 1.
    def add(s, way, off, light):  # artificial moon
        t = s.torch; S = s.S; p = s.paths(way) + t.as_tensor(np.array(off, float), device=s.dev); ph = s.g.toq(t.exp(-2j*math.pi*(S.ky[None]*p[:, 0, None, None] + S.kx[None]*p[:, 1, None, None]))); M = t.stack([S.image(S.B[h]*ph) for h in (0, 1)]); s.raw = s.raw + light*M; s.all = s.all + light*t.stack([S.still(M[h], h) for h in (0, 1)])
def compass(s, W, far, sig):          # which way is north?  All satellites together, for every direction and both senses, on the plain sum: a telescope that was turned over at the meridian shows the sky upside down
    num = sum(ndi.shift(m, np.array(s.c0) - c, order=1) for _, _, m, k, c, w in s.L)/len(s.L); ok = ndi.binary_erosion(np.min([k for _, _, _, k, _, _ in s.L], 0), iterations=10) & (far > 12); I = ndi.gaussian_filter(num, sig); Z = np.zeros_like(I); r = (far/6).astype(int)
    for q in range(r.max() + 1):
        v = ok & (abs(r - q) < 2)
        if v.sum() > 300: n = ok & (r == q); Z[n] = (I[n] - np.median(I[v]))/clean(I[v])
    Z = ndi.maximum_filter(Z, 3); o = []
    for m in (1, -1):
        for a in range(0, 360):
            z = []
            for w in W: w.n, w.m = math.radians(a), m; p = np.round(np.array(w(0.)) + s.c0).astype(int); z.append(Z[tuple(p)] - .9*max(Z[tuple(p)] - 8., 0.) if (p >= 0).all() and (p < Z.shape).all() and ok[tuple(p)] else 0.)
            o.append((sum(z)/math.sqrt(max(sum(q != 0 for q in z), 1)), a, m, sum(q != 0 for q in z)))
    return o
def judge(I, ok, mid, halves, dist, slip, skip=()):          # -> signal/noise of the best place within slip px of the predicted one, light there, noise there
    H, W = I.shape; yy, xx = np.indices((H, W)); d = np.hypot(yy - mid[0], xx - mid[1]); at = ok & (d <= slip)
    if not at.any(): return None
    i = np.argmax(np.where(at, I, -np.inf)); y, x = divmod(int(i), W); r = dist(yy, xx); w = 6
    far = ok & (d > 12) & np.all([np.hypot(yy - q[0], xx - q[1]) > 14 for q in skip] or [np.ones((H, W), bool)], 0)
    while (n := far & (np.abs(r - r[y, x]) < w)).sum() < 600 and w < 40: w *= 1.4
    v = I[n]; sd = clean(v)
    near = far & (d < 45); sd = max(sd, clean(I[near])) if near.sum() > 300 else sd; m = float(np.median(v)); h = [(float(q[y, x]) - float(np.median(q[n])))/max(clean(q[n]), 1e-30) for q in halves]
    return dict(z=(float(I[y, x]) - m)/sd, light=float(I[y, x]) - m, noise=sd, halves=h, off=(float(y - mid[0]), float(x - mid[1])), at=(y, x))
class Wide:
    """raw frames of the whole sensor in stretches of time, in the planet's frame, without its glow.  A planet that wanders over the sensor (no or poor tracking) shows more sky than one frame holds: the canvas
    is the sensor and a border P (rows, columns) as wide as it wandered; every place counts with the stretches that saw it"""
    def __init__(s, caps, tref, zoom, minutes=2., log=print):
        import rawio; from concurrent.futures import ThreadPoolExecutor; s.B = []; t0 = time.time(); s.caps = caps; R_ = {}
        for c in caps: r = np.load(f'data/reg_{c["tag"]}.npz')['shift'].mean(1)[:c['N']]; R_[c['tag']] = np.round(r - r.mean(0)).astype(int)
        far = np.max([np.percentile(np.abs(d), 99.9, 0) for d in R_.values()], 0); s.P = tuple(max(40, int(v) + 2) for v in far[::-1]); s.wander = max(s.P) > 40; PY, PX = s.P; go = max(np.ptp(np.percentile(d, (.1, 99.9), 0), 0).max() for d in R_.values())
        for c in caps:
            A = rawio.open_raw(c.get('path') or f'data/{c["tag"]}.npy'); N, H, W = A.shape; d = R_[c['tag']]; import memory; nb = int(np.clip(max(round(N*c['dt']/6e4/minutes), math.ceil(go/200) if s.wander else 0), 2, np.clip(.5*memory.main()/len(caps)/(56*(H + 2*PY)*(W + 2*PX)), 2, 12))); e = np.linspace(0, N, 2*nb + 1).astype(int)
            def one(b):
                a = np.zeros((H + 2*PY, W + 2*PX), np.float32); w = np.zeros_like(a)
                for i in range(e[b], e[b + 1]):
                    dx, dy = PX - d[i][0], PY - d[i][1]
                    if 0 <= dx <= 2*PX and 0 <= dy <= 2*PY: a[dy:dy + H, dx:dx + W] += A[i]; w[dy:dy + H, dx:dx + W] += 1
                return a, w, (c.get('start', 0.) + (e[b] + e[b + 1])/2*c['dt']/1000) - tref
            with ThreadPoolExecutor(6) as ex: s.B += [(k % 2, *q) for k, q in enumerate(ex.map(one, range(2*nb)))]          # neighbours: the two independent halves
        log(f'whole sensor: {sum(c["N"] for c in caps)} frames in {len(s.B)} stretches' + (f'; the planet wandered over {go:.0f} px, so {s.B[0][1].shape[1]} x {s.B[0][1].shape[0]} px of sky were seen' if s.wander else '') + f' [{time.time() - t0:.0f}s]'); s.L = []; s.F = []
        M = [q[1]/np.maximum(q[2], 1) for q in s.B]; K = [q[2] > .5*q[2].max() for q in s.B]; b = ndi.gaussian_filter(M[0], 2); on = b > .3*np.percentile(b, 99.8); s.c0 = ndi.center_of_mass(on); s.total = []
        for (h, _, w, t), m, k in zip(s.B, M, K): g = ndi.gaussian_filter(m, 2); on = g > .3*np.percentile(g, 99.8); c = ndi.center_of_mass(on); bg = np.median(m[k]); tot = float((m - bg)[ndi.binary_dilation(on, iterations=10)].sum()); s.F.append(m/tot); s.L.append((h, t, np.where(k, s.flat(m, k, *c), 0)/tot, k, c, 1.))
        s.on = on; s.H, s.W = M[0].shape; g, E, R = camera(caps[0]); s.tot_e = float(np.median([float((m - np.median(m[k]))[ndi.binary_dilation(s.on, iterations=10)].sum()) for m, k in zip(M, K)]))/g; s.g, s.E, s.R = g, E, R
    def bright(s, way, at, pix):          # light within 1.3 arcsec (more if the blur is wide) of a moon that is clear without any filter (the big ones are small disks)
        num = 0; den = 0; mid = np.array(way(np.median([q[1] for q in s.L])))
        for (hh, t, _, k, c, w), m in zip(s.L, s.F): d = mid - np.array(way(t)) + s.c0 - np.array(c); num = num + ndi.shift(np.where(k, m, 0) if s.wander else m, d, order=1); den = den + (ndi.shift(k.astype(np.float32), d, order=1) if s.wander else 1.)
        num = num/np.maximum(den, 1e-3)
        y, x = np.indices(num.shape); r = np.hypot(y - at[0], x - at[1])*pix; q = num - np.median(num[(r > 1.6) & (r < 2.2)]); wide = 2*pix*math.sqrt((q[r < 1.3] > .5*q[r < 1.3].max()).sum()/math.pi); k = max(1., wide/1.05)          # small telescope, bad air: the circle grows with the width of the blur
        return float((num[r < 1.3*k] - np.median(num[(r > 1.6*k) & (r < 2.2*k)])).sum())
    def true(s, f, sig, ratio=np.geomspace(1e-7, .1, 240)):          # share of the planet's light that a point must have to show as the share f in raw numbers, through the camera
        n = int(4*sig) + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1]; k = np.exp(-(y*y + x*x)/2/sig**2); k /= k.sum(); o = np.array([(np.interp(q*s.tot_e*k, s.E, s.R)*k).sum() for q in ratio])*4*math.pi*sig**2/s.g/s.tot_e; o = np.maximum.accumulate(o + np.arange(len(o))*1e-18); return float(np.exp(np.interp(f, o, np.log(ratio))))
    def flat(s, M, K, cy, cx, step=5, nt=24):          # without what is smooth in distance and direction from the planet
        yy, xx = np.indices(M.shape); r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx); nr = int(r.max()/step) + 2; j = (r/step).astype(int)*nt + ((th + np.pi)/(2*np.pi)*nt).astype(int) % nt; v, l = M[K], j[K]; o = np.argsort(l); v, l = v[o], l[o]; e = np.searchsorted(l, np.arange(nr*nt + 1)); T = np.array([np.median(v[a:b]) if b - a > 8 else np.nan for a, b in zip(e[:-1], e[1:])]).reshape(nr, nt); m = np.array([np.nanmedian(q) if np.isfinite(q).any() else np.nan for q in T]); on = np.flatnonzero(np.isfinite(m)); m = np.interp(np.arange(nr), on, m[on]); T = np.where(np.isnan(T), m[:, None], T); T = ndi.median_filter(T, (1, 5), mode='wrap'); return M - ndi.map_coordinates(np.hstack([T[:, -2:], T, T[:, :2]]), [np.clip(r/step - .5, 0, nr - 1), (th + np.pi)/(2*np.pi)*nt + 1.5], order=1)
    def map(s, way, sig, h=(0, 1)):
        num = np.zeros((s.H, s.W)); den = np.zeros_like(num); mid = np.array(way(np.median([q[1] for q in s.L]))); p0, p1 = [np.array(way(f([q[1] for q in s.L]))) for f in (min, max)]
        for hh, t, m, k, c, w in s.L:
            if hh in h: d = np.array(way(t)) - mid + np.array(c) - s.c0; num += w*ndi.shift(m, -d, order=1); den += w*ndi.shift(k.astype(np.float32), -d, order=1)
        ok = ndi.binary_erosion(den > (SEEN if s.wander else .9)*den.max(), iterations=8); I = np.where(den > 0, num/np.maximum(den, 1e-9), 0); return ndi.gaussian_filter(I, sig)*4*math.pi*sig**2, ok, mid + s.c0, float(np.hypot(*(p1 - p0)))          # light of a point whose blur is sig
def camera(c):                    # what the camera makes of dim light in the dark sky: electrons per pixel -> mean raw number, by simulated frames.  A sky that is clipped at 0 swallows most of it, and a hot-pixel filter more
    if 'setting' in c: g, r, b, thr, sh = 1.76*10**((c['setting'] - 484)/200)*(c.get('wb') or 128)/128, .8, (c.get('be') or 2.6), 4.*(c.get('wb') or 128)/128 if c.get('hotfilter', True) else None, (c.get('share') or {}).get('1', .1)
    else: q = c['cam']; g, r, b, thr, sh = q['gain']['1'], q['read_e']['1'], q['b']['1']/q['gain']['1'], None, 0.
    rng = np.random.default_rng(3); n = 600; E = np.r_[0., np.geomspace(.003, 3000, 36)]; o = []
    for e in E:
        v = 0
        for _ in range(6):
            x = rng.poisson(e, (n, n)) + rng.normal(0, 1, (n, n))*np.where(rng.random((n, n)) < sh, 1.7, r) - b
            if thr is not None: R = lambda d, k: np.roll(x, (d, k), (0, 1)); mv, mh = np.maximum(R(1, 0), R(-1, 0)), np.maximum(R(0, 1), R(0, -1)); x = np.where(x > np.maximum(mv, mh) + thr/g, np.minimum(mv, mh), x)
            v += np.clip(np.floor(g*x + (0 if thr is not None else .5)), 0, None).mean()/6
        o.append(v)
    return g, E, np.maximum.accumulate(np.array(o) - o[0])
def main(a):
    run = a[0]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d; Y = np.load(f'data/slots_{run}.npz', allow_pickle=True) if os.path.exists(f'data/slots_{run}.npz') else None; sys.path.append('scripts'); import ephem
    if Y is not None: cfg = json.loads(str(Y['cfg'])); q = json.loads(str(Y['motion'])); zoom = float(np.load(f'data/fast_{run}.npz')['zoom']); pix = cfg['telescope']['pix']*zoom; tref = q['tref']
    else: cfg = json.load(open(opt('--settings') or sys.exit(f'data/slots_{run}.npz is missing (a run without derotation): give the settings file, --settings scripts/fast/NAME.json, for a search in the raw frames'))); q = dict(cfg.get('derotate') or {}); zoom = 1.; pix = cfg['telescope']['pix']; tref = None
    caps = cfg['captures']; planet = q.get('planet') or sys.exit('the planet is not named in the settings'); import rawio
    for c in caps: c['N'] = c.get('N') or c.get('frames') or len(rawio.open_raw(c.get('path') or f'data/{c["tag"]}.npy'))
    c = caps[0]; mid = c.get('start', 0.) + c['N']*c['dt']/2000; tref = mid if tref is None else tref; t0 = dt.datetime.fromisoformat(q['utc'] if q.get('utc') else c['middle']) + dt.timedelta(seconds=tref - mid + float(opt('--clock', 0))); ends = [(c.get('start', 0.) - tref, c.get('start', 0.) - tref + c['N']*c['dt']/1000) for c in caps]; lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
    E = ephemeris(planet, t0 + dt.timedelta(seconds=lo), t0 + dt.timedelta(seconds=hi)); pa = ephem.geometry(planet, t0.isoformat())['pole_PA']; mir = -1 if '--mirror' in a else 1 if '--north' in a else q.get('mirror') or 1; north = float(opt('--north')) if '--north' in a else q['north'] if q.get('north') is not None else q['tilt'] + mir*pa if q.get('tilt') is not None else None
    if north is None: sys.exit('the direction of north in the picture is not known: --north DEG (and --mirror)')
    way = lambda p, north=north, mir=mir: [Way(m, E['start'], t0, p, north, mir) for m in E['moons'] if not m.get('dark')]; dark = [m['name'] for m in E['moons'] if m.get('dark')]; mag = lambda f: E['planet']['mag'] - 2.5*math.log10(max(f, 1e-12)); print(f'{planet} {t0:%Y-%m-%d %H:%M:%S} UTC, magnitude {E["planet"]["mag"]:.1f}; north {north:+.1f} degrees clockwise from up' + (', mirrored' if mir < 0 else '')); out = {}; pics = []
    if dark: print(f'in the shadow of {planet}, not to be seen: {", ".join(dark)}')
    def report(L, where):
        print(f'{where}:\n   satellite    magnitude  distance   moves   signal/noise (halves)      measured  limit there   result')
        for w, r, go, R in L:
            z = r['z']; both = min(r['halves']) > .35*z; lim = mag(r.get('need', SURE*r['noise'])); seen = r.get('true', r['light']); hit = z > SURE and both; dim = w.mag is not None and hit and abs(mag(seen) - w.mag) > 1.5; res = ('FOUND' + (', but its brightness does not fit' if dim else '')) if hit else ('should have been seen' if w.mag is not None and w.mag < lim - .7 else 'too faint here')
            m_ = f'{mag(seen):5.1f}' if r['light'] > 0 and z > 2 else '    -'; print(f'   {w.name:12s} {w.mag if w.mag is not None else float("nan"):6.1f}  {R:8.1f}"  {go:5.1f} px   {z:6.1f} ({r["halves"][0]:.1f} {r["halves"][1]:.1f})' + ' '*6 + f'{m_}     {lim:5.1f}        {res}'); out[w.name] = dict(where=where, mag=w.mag, z=z, halves=r['halves'], limit=lim, found=bool(hit), measured=mag(seen) if r['light'] > 0 else None, off_px=r['off'])
        for w, r, go, R in L:         # what the place of a clear one says about clock and direction
            o = np.array(r['off'])*pix_[0]; a, b = np.array(w(0.))*pix_[0], np.array(w(60.))*pix_[0]; q = a + o; far_, was, step = np.hypot(*q), np.hypot(*a), np.hypot(*b) - np.hypot(*a)          # the distance does not depend on the direction of north
            if r['z'] > 8 and np.hypot(*o) > .6: k = (far_ - was)/step if abs(step) > .02 else 0.; turn = (math.degrees(math.atan2(q[0], q[1]) - math.atan2(a[0], a[1])) + 180) % 360 - 180; print(f'   {w.name} lies {np.hypot(*o):.1f} arcsec beside its predicted place: {far_:.1f} instead of {was:.1f} arcsec from the planet' + (f', as if the clock of the capture were {abs(k):.0f} min {"slow" if k > 0 else "fast"} (then: --clock {k*60:+.0f})' if 1 < abs(k) < 120 else '') + (f', and {turn:+.1f} degrees around it' if abs(turn) > .3 else ''))
    pix_ = [pix]
    rest = {w.name for w in way(pix)}
    if Y is not None and '--wide-only' not in a:
        pix_[0] = pix/zoom
        s = Slots(run); W = way(pix/zoom); D = s.S.far.cpu().numpy(); dist = lambda y, x: D; L = []; F = []
        if '--inject' in a:
            f = 10**(-.4*(float(opt('--inject')) - E['planet']['mag']))*s.total; rng = np.random.default_rng(1); J = []; no = []; keep = s.all, s.raw; own = [s.map(w)[2] for w in W]
            for w in W:
                s.all, s.raw = keep; I, ok, m, go = s.map(w); hs = [s.map(w, (h,))[0] for h in (0, 1)]          # places without a moon first: how often does noise pass for one?
                for _ in range(40):
                    o = rng.normal(0, 25*s.U, 2); r = judge(I, ok, m + o, hs, dist, SLIP*s.U) if ok[tuple(np.clip((m + o).round().astype(int), 0, np.array(ok.shape) - 1))] and all(np.hypot(*(m + o - q)) > 15*s.U for q in own) else None; no.append(r['z'] > SURE and min(r['halves']) > .35*r['z']) if r else None
                for _ in range(4):
                    o = rng.normal(0, 25*s.U, 2)
                    if not ok[tuple(np.clip((m + o).round().astype(int), 0, np.array(ok.shape) - 1))]: continue
                    s.all, s.raw = keep; s.add(w, o, f); I, ok, m, go = s.map(w); r = judge(I, ok, m + o, [s.map(w, (h,))[0] for h in (0, 1)], dist, SLIP*s.U)
                    if r: J.append((r['z'], r['light']/f, SURE*r['noise']/f)); print(f'   test moon of magnitude {opt("--inject")} on the way of {w.name} + ({o[0]:+.0f}, {o[1]:+.0f}) px: signal/noise {r["z"]:.1f}, light {r["light"]/f:.2f} of what was put in; expected limit {mag(SURE*r["noise"]/s.total):.1f}')
            print(f'   {sum(j[0] > SURE for j in J)} of {len(J)} found' + (f'; light on average {np.median([j[1] for j in J]):.2f}' if J else '') + f'; at {len(no)} places without a moon {sum(no)} false finds'); return
        places = [s.map(w)[2] for w in W]
        for i, w in enumerate(W):
            I, ok, m, go = s.map(w); r = judge(I/s.total, ok, m, [s.map(w, (h,))[0] for h in (0, 1)], dist, SLIP*s.U, [p for j, p in enumerate(places) if j != i])
            if r: L.append((w, r, go, float(np.hypot(*w(0.)))*pix/zoom)); rest.discard(w.name); pics.append((w.name, r, I/s.total/r['noise'], m))
        report(L, 'near the planet, from the solution') if L else print('no known satellite in the window')
    if '--wide' in a or '--wide-only' in a or Y is None:
        pix_[0] = pix
        s = Wide(caps, tref, zoom); W = [w for w in way(pix) if w.name in rest or Y is None]; yy, xx = np.indices((s.H, s.W)); far = ndi.distance_transform_edt(~s.on); dist = lambda y, x: far; L = []; pl = [np.array(w(np.median([q[1] for q in s.L]))) + s.c0 for w in way(pix)]
        V = [w for w in way(pix) if w.mag is not None and w.mag < 17]; o = compass(s, V, far, max(.26/pix, 1.)) if V else []
        if o:
            b = max(o); one = b[3] < 2; b = b if not one else max(q for q in o if q[2] == mir); alt = max(q for q in o if q[2] == -mir) if one else None          # one satellite alone cannot tell a mirrored picture from an upright one
            here = max(q for q in o if q[2] == mir and abs((q[1] - north + 180) % 360 - 180) <= 1.01); print(f'   direction of north: {north:+.0f} degrees gives signal/noise {here[0]:.1f} for all satellites together, the best of all directions is {b[1]:+d}' + (', mirrored' if b[2] < 0 else '') + f' with {b[0]:.1f}' + ('' if b[0] < (10 if one else 6) or b[0] < here[0] + 3 or b[2] == mir and abs((b[1] - north + 180) % 360 - 180) < 20 else f'  -> WRONG DIRECTION?  A telescope that was turned over at the meridian shows the sky upside down.  Try --north {b[1]}' + (' --mirror' if b[2] < 0 else '') + ('' if alt is None else f', or, just as good, --north {alt[1]}' + (' --mirror' if alt[2] < 0 else ' (not mirrored)'))))
        for w in W:
            best = None
            for sig in [max(q/pix, 1.) for q in (.16, .26, .42, .65)]:          # widths of the blur (arcsec, sigma): the best one counts
                I, ok, m, go = s.map(w, sig); ok = ok & (far > 6); r = judge(I, ok, m, [s.map(w, sig, (h,))[0] for h in (0, 1)], dist, max(.26/pix, 1.5), [p for p in pl if np.hypot(*(p - m)) > 1])
                if w.mag is not None and w.mag < 9:          # a bright one may lie further away: wrong clock, wrong direction
                    r2 = judge(I, ok, m, [s.map(w, sig, (h,))[0] for h in (0, 1)], dist, 3./pix); r = r2 if r2 and min(r2['halves']) > 30 and r2['light'] > 3*max(r['light'] if r else 0., 0.) or r is None else r
                if r and (best is None or r['z'] > best[1]['z']): best = (w, dict(r, true=s.true(r['light'], sig) if r['light'] > 0 else 0., need=s.true(SURE*r['noise'], sig)), go, float(np.hypot(*w(0.)))*pix, I)
            if best and min(best[1]['halves']) > 30: best[1]['true'] = s.bright(w, best[1]['at'], pix)
            if best: L.append(best[:4]); pics.append((w.name, best[1], best[4]/best[1]['noise'], m))
        report(L, 'whole sensor, from the raw frames'); [rest.discard(q[0].name) for q in L]
    if rest: print('   outside the frames or in front of/behind the planet: ' + ', '.join(sorted(rest)))
    if pics:
        import cv2; T = []
        for n, r, I, m in pics:
            k = 24; J = np.pad(I, k, constant_values=0)[int(round(m[0])):int(round(m[0])) + 2*k + 1, int(round(m[1])):int(round(m[1])) + 2*k + 1]; J = (255*np.clip((J + 4)/16, 0, 1)).astype(np.uint8); J = cv2.cvtColor(cv2.resize(J, (245, 245), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); cv2.circle(J, (122, 122), 26, (0, 190, 255), 1); cv2.putText(J, f'{n}  S/N {r["z"]:.1f}', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (120, 255, 120), 1, cv2.LINE_AA); T.append(np.pad(J, ((3, 3), (3, 3), (0, 0))))
        c = min(5, len(T)); T += [np.zeros_like(T[0])]*(-len(T) % c); cv2.imwrite(f'out/faint_{run}.png', np.vstack([np.hstack(T[i:i + c]) for i in range(0, len(T), c)])); print(f'wrote out/faint_{run}.png: every predicted place in units of the noise (-4 black, 12 white), linear')
    json.dump(dict(run=run, utc=t0.isoformat(), north=north, mirror=mir, moons=out), open(f'data/faint_{run}.json', 'w'), indent=1)
if __name__ == '__main__': main(sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
