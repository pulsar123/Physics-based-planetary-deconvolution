"""look: what the tabs Captures and Orientation of the application (app.py) show, without the graphics card, so that it works while a run goes on.  Nothing here enters a result:
  browse(folder)            captures and folders in it          info(path)  what is known about a capture: camera, exposure, times, light level, planet by the name of the file
  frame(path, i), mean(path) single frame and mean picture (a few dozen frames, moved onto each other), as JPEG;   about(path)  where the target is, its axis
  geometry(planet, time)    outline of globe, night side, rings, shadow, direction of the Sun from the ephemeris, in radii of the globe, for both senses of the picture;   satellites(...)  from JPL Horizons (sent: numbers of the bodies, time)
  fit(path, ...)            scale and direction measured on the mean picture (disksize.py, ringsize.py)          save(file, ...)  scale, direction, mirrored -> settings file; the old one is kept in data/settings_old"""
import os, sys, re, json, math, time, glob, shutil, threading, functools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import cv2, rawio, limbsmooth as ls; from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
FILES = ('.ser', '.npy', '.fit', '.fits'); PICS = ('.png', '.tif', '.tiff', '.fit', '.fits'); RINGS = (1.239, 1.526, 1.951, 2.027, 2.2694); ONE = threading.Lock()          # ring edges: ringsize.EDGES
WORDS = dict(mercury='mercury|merkur', venus='venus|ven', mars='mars|mar', jupiter='jupiter|jup', saturn='saturn|sat', uranus='uranus|ura', neptune='neptune|neptun|nep')
MOON = r'(?<![a-z])(moon|mond|lune|luna|lunar)(?![a-z])'          # in the name of the file or of its folder: the whole-frame Moon
full = lambda p: os.path.normpath(os.path.join(ROOT, os.path.expanduser(p)))
def typed(p):          # a path as a person writes or pastes it: quotes, and under WSL the Windows forms D:\\folder and \\\\wsl.localhost\\Ubuntu\\folder
    p = str(p).strip().strip('"\'')
    if os.name == 'nt' or '\\' not in p and not re.match(r'[A-Za-z]:', p): return p
    p = p.replace('\\', '/'); m = re.match(r'//wsl(?:\$|\.localhost)/[^/]+(/.*)?$', p, re.I)
    if m: return m[1] or '/'
    m = re.match(r'([A-Za-z]):(.*)$', p); return next((f'/mnt/{c}{m[2]}' for c in (m[1].upper(), m[1].lower()) if os.path.isdir(f'/mnt/{c}')), p) if m else p
def windows(p):          # the same place as the Explorer of Windows writes it; '' if this is not WSL
    d = os.environ.get('WSL_DISTRO_NAME'); m = re.match(r'/mnt/([A-Za-z])(/.*)$', p); b = lambda s: s.replace('/', '\\'); return '' if not d else f'{m[1].upper()}:{b(m[2])}' if m else f'\\\\wsl.localhost\\{d}{b(p)}'
def pictures(d):          # names of the single frames in a folder, in order; [] if it is not a capture
    try: f = [q for q in os.listdir(d) if q.lower().endswith(PICS)]
    except OSError: return []
    return sorted(f, key=lambda f: [int(v) if v.isdigit() else v for v in re.split(r'(\d+)', f)]) if len(f) > 20 else []
def browse(d=''):
    d = full(d or ('External_data' if os.path.isdir(full('External_data')) else '.')); o = dict(folder=d, up=os.path.dirname(d), folders=[], captures=[])
    if not os.path.isdir(d): raise ValueError(f'{d}: no such folder')
    try: L = sorted(os.scandir(d), key=lambda e: e.name.lower())
    except PermissionError: raise ValueError(f'{d}: this folder may not be read')
    for e in L:
        try:
            if e.name.startswith('.'): continue
            if e.is_dir(): o['folders'].append(e.name)
            elif e.name.lower().endswith(FILES) and not (e.name.lower().endswith('.npy') and e.stat().st_size < 3e7): o['captures'].append(dict(name=e.name, size=e.stat().st_size))
        except OSError: pass
    n = len(pictures(d)); o['frames'] = n; return o
class Pictures:          # a folder of single frames, read when asked for
    def __init__(s, d): s.f = [os.path.join(d, q) for q in pictures(d)]; a = s[0]; assert a.ndim == 2, f'{d}: raw frames of one channel are needed'; s.shape = (len(s.f), *a.shape); s.dtype = a.dtype
    def __len__(s): return len(s.f)
    def __getitem__(s, i):
        if s.f[i].lower().endswith(('.fit', '.fits')): from astropy.io import fits; a = np.asarray(fits.getdata(s.f[i])); return a.astype(a.dtype.newbyteorder('='))
        return cv2.imread(s.f[i], cv2.IMREAD_UNCHANGED)
@functools.lru_cache(8)
def _open(p, stamp):
    if os.path.isdir(p): return Pictures(p)
    if p.lower().endswith(('.fit', '.fits')): from astropy.io import fits; return fits.open(p, memmap=True)[0].data
    try: return rawio.open_raw(p)
    except AssertionError as e: raise ValueError(str(e))
def opened(path):
    p = full(path)
    if not (os.path.isdir(p) and pictures(p) or os.path.isfile(p) and p.lower().endswith(FILES)): raise ValueError(f'{path}: not a capture')
    A = _open(p, os.path.getmtime(p))
    if len(A.shape) != 3 or len(A) < 1: raise ValueError(f'{path}: no raw frames in it')
    return p, A
def tag(path):          # short name of a capture: the one it had before, so that what has been measured on it is found again
    p = full(path); st = os.stat(p); used = set()
    for f in glob.glob(os.path.join(ROOT, 'data', '*.source.json')):
        q = json.load(open(f)); t = os.path.basename(f)[:-12]; used.add(t)
        if q.get('path') == p and q.get('size') == st.st_size and q.get('time') == int(st.st_mtime): return t
    for f in glob.glob(os.path.join(HERE, '*.json')):
        try: used |= {c['tag'] for c in json.load(open(f)).get('captures', [])}
        except (OSError, ValueError, AttributeError, KeyError, TypeError): pass
    m = re.search(r'(20\d\d)[-_]?(\d\d)[-_]?(\d\d)(?:[-_T ]?(\d{4}))?', os.path.basename(p)); b = (planet(p)[:3] or 'cap') + (''.join(v or '' for v in m.groups())[2:] if m else ''); t = b; n = 1
    while t in used or os.path.exists(os.path.join(ROOT, 'data', f'reg_{t}.npz')): n += 1; t = f'{b}_{n}'
    return t
def planet(p):          # by the words in the name of the file, then of its folder
    for w in (os.path.basename(p), os.path.basename(os.path.dirname(p))):
        for k, v in WORDS.items():
            if re.search(rf'(?<![a-z])({v})(?![a-z])', w.lower()): return k
    return ''
def info(path):
    p, A = opened(path); N, H, W = A.shape; s = rawio.settings(p); b = 8*A.dtype.itemsize; ix = np.unique(np.linspace(0, N - 1, 16).astype(int)); q = np.stack([np.asarray(A[int(i)])[:H//2*2, :W//2*2] for i in ix]); top = float(q.max()); depth = 8 if b == 8 else (rawio.header(p)['depth'] if p.lower().endswith('.ser') else 16); unit = 2.**depth - 1
    if top > unit: unit = 65535.
    m = q > .3*np.percentile(q, 99.9); c = rawio.pattern(p, '') if p.lower().endswith('.ser') else ''; W_ = []; clip = rawio.said(rawio.overexposed(q, c or 'MMMM', unit))
    if clip: W_.append(clip)
    if 'texp' not in s: W_.append('No exposure time found beside the capture: enter it under Expert settings, or it is taken from the time stamps')
    if s.get('texp', 0) > 60: W_.append('Long exposures average over the air: less detail can be found')
    if s.get('gaps', 0) > .02: W_.append(f'{100*s["gaps"]:.0f} % of the frames came late (dropped frames)')
    mid = rawio.middle(p); pl = planet(p) or 'moon'*bool(re.search(MOON, os.path.basename(p).lower()) or re.search(MOON, os.path.basename(os.path.dirname(p)).lower())); W_ += [] if mid else ['No date and time found: enter the middle of the capture (UTC)']
    return dict(path=p, name=os.path.basename(p), tag=tag(p), frames=N, height=H, width=W, bits=b, depth=depth, pattern=c, camera=rawio.camera_name(p) or s.get('camera', ''), pixel_um=rawio.pixel_um(p) if p.lower().endswith('.ser') else None, texp=s.get('texp'), dt=s.get('dt'), filter=s.get('filter', ''), middle=mid, planet=pl, level=top/unit, warnings=W_, textfile=os.path.basename(rawio.textfile(p).get('[file]', '')))
def jpeg(a, q=90): return cv2.imencode('.jpg', a[..., ::-1] if a.ndim == 3 else a, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
def show(a, faint=False, lin=False):          # non-linear brightness (asinh), lin: linear, no stretch; faint: what is a few thousandths of the target
    g = a.mean(-1) if a.ndim == 3 else a; lo = np.percentile(g, 3); top = max(np.percentile(ndi.uniform_filter(g, 3), 99.9) - lo, 1e-9); k = 2000. if faint else 6.; import show as sh; _, top = sh.fit(cv2.blur(a, (3, 3)) - lo, top); x, top = sh.fit(a - lo, top); x = np.clip(x/top, 0, 1)          # white: the brightest place of any colour
    return (255*(x if lin and not faint else np.arcsinh(k*x)/np.arcsinh(k)) + .5).astype(np.uint8)
def frame(path, i, lin=False):
    p, A = opened(path); a = np.asarray(A[int(np.clip(i, 0, len(A) - 1))]).astype(np.float32); c = rawio.pattern(p, '') if p.lower().endswith('.ser') else ''
    return jpeg(show(a if c == 'MMMM' else cv2.blur(a, (2, 2)), lin=lin))          # 2 x 2 px together: the colour filters would show as a chequered pattern
@functools.lru_cache(4)
def _mean(p, stamp, reg, bayer):
    A = _open(p, stamp); N, H, W = A.shape; n = int(np.clip(1.3e8/(H*W), 12, 64)); ix = np.unique(np.linspace(0, N - 1, n).astype(int)); F = lambda i: np.asarray(A[int(i)]); m = np.zeros((3, H, W), np.float32)
    for k, c in enumerate(bayer): m[slice(None) if c == 'M' else 'RGB'.index(c), k//2::2, k % 2::2] = 1
    if reg: s = np.load(reg)['shift'].mean(1); s = np.round(s[ix] - s[ix].mean(0)).astype(int) if len(s) == N else None
    if not reg or s is None:
        def at(i): a = cv2.blur(F(i).astype(np.float32), (9, 9))[::4, ::4]; t = a > np.percentile(a, 5) + .3*(a.max() - np.percentile(a, 5)); l, k = ndi.label(t); t = l == 1 + np.argmax(ndi.sum(t, l, range(1, k + 1))); return (*[4*v for v in ndi.center_of_mass(t)[::-1]], sum(int(v.any()) for v in (t[0], t[-1], t[:, 0], t[:, -1])))
        with ThreadPoolExecutor(6) as ex: q = np.array(list(ex.map(at, ix)))
        if np.median(q[:, 2]) > 1: r = F(ix[len(ix)//2]); q[:, :2] = [rawio.displacement(np.array(r), np.array(F(i)))[1::-1] for i in ix]          # larger than the sensor
        s = np.round(q[:, :2] - np.median(q[:, :2], 0)).astype(int)
    S, w = np.zeros((3, H, W), np.float32), np.zeros((3, H, W), np.float32)
    for i, (dx, dy) in zip(ix, s):
        if abs(dx) >= W//2 or abs(dy) >= H//2: continue
        a = F(i).astype(np.float32); y, x = slice(max(dy, 0), H + min(dy, 0)), slice(max(dx, 0), W + min(dx, 0)); Y, X = slice(max(-dy, 0), H + min(-dy, 0)), slice(max(-dx, 0), W + min(-dx, 0)); S[:, Y, X] += a[y, x]*m[:, y, x]; w[:, Y, X] += m[:, y, x]
    o = np.stack([cv2.blur(S[k], (3, 3))/np.maximum(cv2.blur(w[k], (3, 3)), 1e-6) for k in range(3)], -1); o[w.sum(0) == 0] = np.median(o.reshape(-1, 3), 0); lo = np.percentile(o.reshape(-1, 3), 3, axis=0); g = o[..., 1] - lo[1]; on = g > .4*np.percentile(g, 99.9); o = o - lo; return (o*(o[on, 1].mean()/np.maximum(o[on].mean(0), 1e-9))).astype(np.float32)          # white target
def mean(path):
    p, A = opened(path); t = tag(p); r = os.path.join(ROOT, 'data', f'reg_{t}.npz'); c = rawio.pattern(p, '') or 'MMMM'
    for f in glob.glob(os.path.join(HERE, '*.json')) if not p.lower().endswith('.ser') else ():          # colour pattern found by newtarget.py
        try: c = next((q['bayer'] for q in json.load(open(f))['captures'] if q.get('bayer') and (q['tag'] == t or full(q.get('path', f'data/{q["tag"]}.npy')) == p)), c)
        except (OSError, ValueError, KeyError, TypeError): pass
    with ONE: return _mean(p, os.path.getmtime(p), r if os.path.exists(r) else None, c)
def picture(path, faint=False, lin=False): return jpeg(show(mean(path), faint, lin))
def about(path):          # -> size of the picture, centre of light of the target (px y, x), axis (degrees clockwise from up, either end), its half-width
    g = mean(path)[..., 1]; a = ndi.gaussian_filter(g, 2); m = a > .3*np.percentile(a[::2, ::2], 99.8); l, n = ndi.label(m); m = l == 1 + np.argmax(ndi.sum(m, l, range(1, n + 1))); y, x = np.nonzero(m); c = ndi.center_of_mass(m); return dict(height=g.shape[0], width=g.shape[1], y=float(c[0]), x=float(c[1]), axis=float(ls.axis(g)), reach=float(np.percentile(np.hypot(y - c[0], x - c[1]), 99.5)), edge=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()))
def geometry(name, when):
    import ephem; name = name.lower(); o = dict(planet=name, utc=when, views={})
    try: g = ephem.geometry(name, when)
    except (AssertionError, ValueError) as e: raise ValueError(f'Planet or time not understood: {e}')
    r = lambda L: [[None if v is None or not np.isfinite(v) else round(float(v), 4) for v in q] for q in L]; o.update(radius=g['ang_radius_arcsec'], pole_PA=float(g['pole_PA']), phase=float(g['phase']), latitude=float(g['B_earth']), rings=name == 'saturn')
    for mir in (1, -1):
        gl, _ = ls.globe_of(name, when, mirror=mir); t = np.radians(np.arange(0, 361, 3.)); P = float(gl.pol); C = [dict(kind='limb', p=r(np.stack([np.cos(t), P*np.sin(t)], 1)))]; q = t[:61] - np.pi/2; yy, xx = np.mgrid[-1:1:201j, -1:1:201j]; lit = [0., 0.]
        e = np.stack([np.sin(q), -np.cos(q)*np.sin(gl.B)], 1); C.append(dict(kind='equator', p=r(e)))
        if gl.phase() > .035: b = np.sin(q); a = -gl.cos*np.cos(q); C.append(dict(kind='night', p=r(np.stack([a*gl.to_sun[0] - b*gl.to_sun[1], (a*gl.to_sun[1] + b*gl.to_sun[0])*P], 1)))); d = ndi.center_of_mass((np.hypot(xx, yy/P) < 1) & (np.clip(gl.sun(xx, yy), 0, 1) > .3)); lit = [d[1]/100 - 1, d[0]/100 - 1]
        if gl.rings:
            t = np.radians(np.arange(0, 360.1, 1.)); at = lambda R, t: (R*np.sin(t), -R*np.cos(t)*np.sin(gl.B)); hid = lambda R, t: (np.cos(t) < 0) & (np.hypot(at(R, t)[0], at(R, t)[1]/P) < 1)
            for R in RINGS: u, v = at(R, t); C.append(dict(kind='ring', p=r(np.where(hid(R, t)[:, None], np.nan, np.stack([u, v], 1)))))
            t = np.radians(np.arange(0, 360, .25)); up, down = [], []
            for R in np.linspace(RINGS[0], RINGS[-1], 24):          # edges of the shadow of the globe on the rings
                u, v = at(R, t); dark = gl.plane(u, v)[2] if abs(gl.B) > .01 else np.zeros(len(t), bool); d = dark.astype(int) - np.roll(dark, 1).astype(int)
                for s, L in ((1, up), (-1, down)): i = np.nonzero(d == s)[0]; L.append([u[i[0]], v[i[0]]] if len(i) and not hid(R, t[i[:1]])[0] else [np.nan, np.nan])
            C += [dict(kind='shadow', p=r(L)) for L in (up, down)]
        o['views'][str(mir)] = dict(curves=C, lit=lit, pole=P)
    return o
def marks(L):          # tracks of transits.py -> places at the middle of the capture; without the small ones beside Jupiter, which no picture shows
    return [dict(name=q['name'], kind=q['kind'], size=q['size'], e=float(np.interp(0, q['t'], q['e'])), n=float(np.interp(0, q['t'], q['n']))) for q in L if q['size'] > .02 and q['name'] not in ('Metis', 'Adrastea', 'Thebe', 'Amalthea') and q['t'] and q['t'][0] <= 0 <= q['t'][-1]]
def satellites(name, when):
    import transits, ephem; when = str(when); geometry(name, when)
    try: return marks(transits.tracks(name.lower(), when, 120., 120., log=lambda *a: None))
    except (OSError, AssertionError, SystemExit) as e: raise ValueError(f'No answer from JPL Horizons ({e})')
def rings(img, gl, R=None, tilt=None):          # ringsize.scale from a known start and on a coarser grid (globe about 22 px): seconds.  -> radius px, direction, misfit %, half the difference of the two halves %
    import ringsize as rs; a = img - np.median(img[:12]); s = ndi.gaussian_filter(a, 2); top = np.percentile(s, 99.9); m = s > .12*top; l, n = ndi.label(m); m = l == 1 + np.argmax(ndi.sum(a, l, range(1, n + 1))); cy, cx = ndi.center_of_mass(s*m); y, x = np.nonzero(m); r = np.hypot(y - cy, x - cx).max(); R = r/2.35; q = max(1, int(R//22)); e = int(1.25*r); y0, x0 = max(int(cy) - e, 0), max(int(cx) - e, 0); c = a[y0:int(cy) + e, x0:int(cx) + e]; H, W = [v//q*q for v in c.shape]; c = c[:H, :W].reshape(H//q, q, W//q, q).mean((1, 3))/top; t = ls.axis(ndi.gaussian_filter(a, 1.5)*m); best = None
    if tilt is not None and abs((t - tilt + 180) % 360 - 180) > 90: t += 180
    for end in (0,) if tilt is not None else (0, 180):
        p, (v, _) = rs.fit(c, gl, [(cy - y0 - (q - 1)/2)/q, (cx - x0 - (q - 1)/2)/q, R/q, t + end, .06*r/q], n=15); best = (v @ v, p) if best is None or v @ v < best[0] else best
    v, p = best; y, x = np.mgrid[:c.shape[0], :c.shape[1]]; t = math.radians(p[3]); side = (x - p[1])*math.cos(t) + (y - p[0])*math.sin(t); h = [rs.fit(c, gl, p, (k*side > 0).astype(float), 5)[0][2] for k in (1, -1)]; return float(p[2]*q), float(p[3]), 100*math.sqrt(v/c.size)/max(c.max(), 1e-9), 100*abs(h[0] - h[1])/2/p[2]
def fit(path, name, when, mirror=1, pix=None, tilt=None):          # -> scale (arcsec per px) and direction, as far as the mean picture shows them
    import disksize, ringsize, ephem; g = ephem.geometry(name.lower(), when); img = mean(path)[..., 1].astype(float); gl, _ = ls.globe_of(name.lower(), when, mirror=mirror); wr = lambda a: (a + 180.) % 360. - 180.; o = dict(said=[]); b = max(1, int(about(path)['reach']//250)); H, W = [v//b*b for v in img.shape]; img = img[:H, :W].reshape(H//b, b, W//b, b).mean((1, 3)) if b > 1 else img
    with ONE:
        if gl.rings: q = rings(img, gl, g['ang_radius_arcsec']/pix/b if pix else None, tilt); ok = q and q[2] < 3 and q[3] < 3; axis = q[1] if ok else None
        else: q = disksize.scale(img, 1 - gl.pol, math.radians(g['phase'])) if g['phase'] < 15 else None; ok = q and q[1] < 1.5; axis = ls.axis(img) if ok and q[0]*b*(1 - gl.pol) > 2 else None
    if ok: o['pix'] = float(g['ang_radius_arcsec']/(q[0]*b)); o['said'].append(f'Scale measured on the {"rings" if gl.rings else "disk"}: {o["pix"]:.4g} arcsec per pixel.')
    else: o['said'].append('The size of the target is not clear in the mean picture: the scale is unchanged.')
    if axis is not None: o['tilt'] = float(wr(axis if tilt is None or abs(wr(axis - tilt)) < 90 else axis + 180)); o['said'].append('Direction of the axis measured on the rings; which end is north is as you had it.' if gl.rings else 'Direction of the axis measured on the flattening; which end is north is as you had it.')
    elif ok: o['said'].append('The disk is too round to show its axis.')
    return o
def load(name):          # settings file -> what the Orientation tab needs
    f = os.path.join(HERE, name); c = json.load(open(f)); d = c.get('derotate') or {}; q = c['captures'][0]; o = dict(file=name, path=full(q.get('path', f'data/{q["tag"]}.npy')), planet=str(d.get('planet', '')).lower(), utc=d.get('utc') or q.get('middle', ''), pix=c['telescope']['pix'], mirror=d.get('mirror'), tilt=d.get('tilt'), about=d.get('about'), source=d.get('source', ''), crop=c.get('crop'), satellites=marks(d.get('moons') or []))
    if q.get('path') and '_codes' in q['path']:          # numbers made by camera.py: the original is the better picture
        n = os.path.join(ROOT, 'data', q['tag'] + '.source.json'); s = json.load(open(n)).get('path') if os.path.exists(n) else None; o['path'] = s if s and os.path.exists(s) else o['path']
    if o['tilt'] is None and d.get('north') is not None and o['planet'] and o['utc']: import ephem; o['tilt'] = d['north'] - (d.get('mirror') or 1)*float(ephem.geometry(o['planet'], o['utc'])['pole_PA'])
    return o
def keep(f):          # copy of a settings file before it is changed
    d = os.path.join(ROOT, 'data', 'settings_old'); os.makedirs(d, exist_ok=True); shutil.copy2(f, os.path.join(d, os.path.basename(f)[:-5] + time.strftime('_%Y%m%d-%H%M%S.json')))
def save(name, pix, tilt, mirror):
    import ephem, newtarget; f = os.path.join(HERE, name); c = json.load(open(f)); d = c.get('derotate'); old = c['telescope']['pix']
    if not d or not d.get('planet'): raise ValueError('These settings do not name a planet: make them again in the Captures tab')
    try: pix, tilt, mirror = float(pix), (float(tilt) + 180) % 360 - 180, int(mirror); assert 1e-3 < pix < 10 and mirror in (1, -1) and np.isfinite(tilt)
    except (TypeError, ValueError, AssertionError): raise ValueError('Scale, direction or "mirrored" is missing')
    when = d.get('utc') or c['captures'][0].get('middle')
    if not when: raise ValueError('These settings have no date and time: make them again in the Captures tab')
    g = ephem.geometry(d['planet'], when); gl, _ = ls.globe_of(d['planet'], when); round_ = not gl.rings and g['ang_radius_arcsec']/pix*(1 - gl.pol) < 2; d.pop('north', None); d.update(utc=when, mirror=mirror, tilt=round(tilt, 1), about=20. if round_ else 5., source='set by hand on the picture'); c['telescope']['pix'] = float(f'{pix:.5g}') if abs(pix/old - 1) > 1e-4 else old
    if c.get('disk'): c['disk'] = {**c['disk'], **newtarget.planet_disk(d['planet'], when, c['telescope']['pix'], tilt + g['pole_PA'])}
    keep(f); t = f + '.new'; json.dump(c, open(t, 'w'), indent=1); os.replace(t, f); return dict(about=d['about'])
