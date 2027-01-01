"""results: finished pictures and satellites for the tabs Picture and Satellites of the application (app.py), without the graphics card.  Nothing is solved here; the pictures come from render.py, the satellites from beside.py and faint.py
  names()                      pictures with a noise series: name, planet, noise levels          info(name)        numbers of every level, sizes, contrast table (contrast.py)
  picture(name, level, view)   JPEG; view: all | even | odd | noise | average (plain mean of the frames, laid under the picture).  alike(name): pictures of the same size and scale.  One brightness scale for all levels, so that they can be compared
  moons(), names of the Moon begin with moon: or post:moon: (whole frame, moonchain.py and post.py)          report(run)  texts of physics.py and advise.py, pictures for a result folder (folder.py)
  satellites(run)              found, followed and too faint ones, their places on the sensor     switch(run, label, on)   a satellite with a window of its own in or out of the pictures"""
import os, sys, re, json, math, glob, csv, functools, datetime as dt, threading, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import look, show, onefile, saturnfinal as sf; from astropy.io import fits; from scipy import ndimage as ndi
ONE = threading.RLock(); GREY = .02; at = lambda *p: os.path.join(ROOT, *p); NAME = r'[A-Za-z0-9_-]{1,60}'          # difference of the halves: black at -GREY, white at +GREY of the brightest place
def fine(n, b): return at('out', 's15', f'{n}_n{b}_fine.fits')
def names():          # newest first
    P = {}
    for f in glob.glob(at('out', 'final_*_asinh.png')):
        m = re.fullmatch(rf'final_({"|".join(look.WORDS)})_({NAME})_n([\d.]+)_asinh\.png', os.path.basename(f))
        if m: P[m[2]] = m[1]
    o = {}
    for f in glob.glob(at('out', 's15', '*_fine.fits')):
        m = re.fullmatch(rf'({NAME})_n([\d.]+)_fine\.fits', os.path.basename(f))
        if not m or m[1] not in P: continue
        q = o.setdefault(m[1], dict(name=m[1], planet=P[m[1]], levels=[], time=0)); q['levels'].append(m[2]); q['time'] = max(q['time'], os.path.getmtime(f))
    for q in o.values(): q['levels'].sort(key=float)
    return sorted(o.values(), key=lambda q: -q['time'])
def one(n):
    q = next((q for q in names() if q['name'] == n), None)
    if not q: raise ValueError(f'There is no finished picture "{n}"')
    return q
def solution(n, b):          # the solution a picture was made from
    try: return next(os.path.basename(f['file'])[5:-4] for f in json.load(open(at('out', 's15', f'{n}_n{b}_inputs.json')))['files'] if 'statistics' in f['role'])
    except (OSError, StopIteration, KeyError): return n
@functools.lru_cache(1024)
def _head(f, stamp): return fits.getheader(f)
head = lambda n, b: _head(fine(n, b), os.path.getmtime(fine(n, b)))
def white(h, planet, mono=False): return (1., 1.) if mono else (h['WHITE_R'], h['WHITE_B']) if 'WHITE_R' in h else tuple(1/q for q in sf.TINT.get(planet, (1., 1.)))          # as saturnfinal.colour
def reference(q): return min(q['levels'], key=lambda b: abs(float(b) - .44))
@functools.lru_cache(4)
def _planes(f, stamp): a = fits.getdata(f).astype(np.float32); return a if a.ndim == 3 else np.stack([a]*3)
def planes(n, b): return _planes(fine(n, b), os.path.getmtime(fine(n, b)))
def scale(q):          # median and white point of the reference picture
    b = reference(q); a = planes(q['name'], b); w = white(head(q['name'], b), q['planet'], np.array_equal(a[0], a[1])); v = np.stack([a[0]/w[0], a[1], a[2]/w[1]], -1); top = 1.03*np.percentile(v, 99.95); return float(np.median(v[v[..., 1] > .3*top])), float(top)          # as saturnfinal.scale
def halves(n, b):          # (3, 3, y, x): red, green, blue; all, even, odd frames; camera pixels
    f = fine(n, b)
    with fits.open(f, memmap=False) as H:
        if 'HALVES' in H: C = H[0].header['PD_COLS']; a = H['HALVES'].data; return np.stack([a[C.index(c)] if c in C else a[C.index('G')] for c in 'RGB']).astype(np.float32)
    g = f.replace('_fine.fits', '_{}.fits')
    if not os.path.exists(g.format('G')): return None
    G = fits.getdata(g.format('G')); return np.stack([fits.getdata(g.format(c)) if os.path.exists(g.format(c)) else G for c in 'RGB']).astype(np.float32)
@functools.lru_cache(24)
def _picture(n, b, view, lin, stamp):
    q = one(n); m, top = scale(q); h = head(n, b); a = planes(n, b); mono = np.array_equal(a[0], a[1]); w = white(h, q['planet'], mono)
    if view in ('all', 'average'):
        S = onefile.sats(fine(n, b)); v = a/np.array([w[0], 1., w[1]], np.float32)[:, None, None]
        if S: import beside; v = beside.paste(v, [(d, p/np.array([w[0], 1., w[1]])[:, None, None]) for d, p in S])[0]
        P = show.curve(*(lambda q, t: (q, 0 if lin else m, t))(*show.fit(np.moveaxis(v, 0, -1), top)), soft=.5)
        return look.jpeg((255*(P if view == 'all' else mean_(n, b, np.moveaxis(v, 0, -1).astype(float), P)) + .5).astype(np.uint8), 94)
    H = halves(n, b)
    if H is None: raise ValueError('The two halves of this picture are not stored')
    v = H/np.array([w[0], 1., w[1]], np.float32)[:, None, None, None]
    if view == 'noise': return look.jpeg((255*np.clip(.5 + (v[:, 1] - v[:, 2]).transpose(1, 2, 0)/2/(2*GREY*top), 0, 1) + .5).astype(np.uint8), 94)
    v = v[:, 1 if view == 'even' else 2]; return look.jpeg((255*show.curve(*(lambda q, t: (q, 0 if lin else m, t))(*show.fit(np.moveaxis(v, 0, -1), top)), soft=.5) + .5).astype(np.uint8), 94)
def mean_(n, b, q, P):          # plain mean of the frames, moved and scaled to the picture P with linear data q, in the same brightness curve
    import folder; I = info(n); F = dict(facts(I['run']), run=I['run']); miss = 'the settings file of this run is gone'
    if not F['settings'] or not os.path.exists(at(F['settings'])): raise ValueError('No average of the frames: ' + miss)
    B, why = folder.beside(dict(kind='planet', source=n, level=b), q, P, json.load(open(at(F['settings']))), F)
    if not B: raise ValueError('No average of the frames: ' + why)
    return np.clip(B[0], 0, 1)
def alike(n):          # names of the pictures that can be laid over this one
    if 'moon:' in n: q = mooninfo(n); k = lambda i: (i['width'], i['height']); return [p['name'] for p in moons() if p['source'] == q['source'] and p['name'] != n and k(mooninfo(p['name'])) == k(q)]
    q = one(n); k = lambda p: (lambda h: (h['NAXIS1'], h['NAXIS2'], round(math.log(max(float(h.get('PIXSCALE') or 1), 1e-9))*100)))(head(p['name'], reference(p))); a = k(q); o = []
    for p in names():
        try: b = k(p) if p['planet'] == q['planet'] and p['name'] != n else None
        except (OSError, KeyError): b = None
        if b and b[:2] == a[:2] and abs(b[2] - a[2]) <= 1: o.append(p['name'])
    return o
def picture(n, b, view='all', lin=False):          # lin: linear brightness, no stretch
    if 'moon:' in n: return moonview(n, view, lin)
    q = one(n)
    if b not in q['levels'] or view not in ('all', 'even', 'odd', 'noise', 'average'): raise ValueError('There is no such picture')
    r = reference(q)
    with ONE: return _picture(n, b, view, lin, (os.path.getmtime(fine(n, b)), os.path.getmtime(fine(n, r))))
def contrast(n, b):          # table of contrast.py: size of the detail (arcsec), contrast kept, its error, plain stack, perfect telescope (%); green
    f = at('out', f'contrast_{n}_n{b}.csv' if b else f'contrast_{n}.csv'); num = lambda v: float(v) if v else None
    try: R = [r for r in csv.reader(open(f)) if len(r) > 6]
    except OSError: return []
    return [[num(r[1]), num(r[2]), num(r[3]), num(r[4]), num(r[6])] for r in R if r[0] == 'G' and r[1]]
def info(n):
    if 'moon:' in n: return mooninfo(n)
    q = one(n); L = []
    for b in q['levels']:
        h = head(n, b); s = (h['NAXIS2'], h['NAXIS1']); o = (0, 0); S = onefile.sats(fine(n, b)); F = 2.
        if S: import beside; v, o = beside.paste(np.zeros((3, *s), np.float32), S)
        m = re.fullmatch(r'G([\d.]+)w?', str(h.get('BEAM', ''))); num = lambda k: float(h[k]) if isinstance(h.get(k), (int, float)) else None; pix = num('CAMPIX'); L.append(dict(level=b, noise=num('NOISE'), beam=float(m[1])*pix if m and pix else None, ringing=num('RINGING'), beyond=num('BEYOND'), contrast=contrast(n, b), origin=[int(o[0]), int(o[1])], satellites=[d['name'] for d, _ in S], solution=solution(n, b)))
    q.update(items=L, height=s[0], width=s[1], pixscale=num('PIXSCALE'), D=num('TELDIAM')); r = L[0]['solution'].removesuffix('_c'); q.update(run=r, corrected=os.path.exists(at('data', f'fast_{r}_c.npz')) and os.path.exists(at('data', f'fast_{r}.npz'))); return q
# ---- whole-frame Moon (moonchain.py, post.py)
@functools.lru_cache(3)
def _moonjpeg(f, stamp): import cv2; a = cv2.imread(f, cv2.IMREAD_UNCHANGED); return cv2.imencode('.jpg', (a/257. + .5).astype(np.uint8) if a.dtype == np.uint16 else a, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
def moonjpeg(f): return _moonjpeg(f, os.path.getmtime(f))
@functools.lru_cache(3)
def _moonlinear(n, f, stamp):          # the finished Moon without the brightness curve: the curve (finish.py, post.py: median 1, soft .6) is taken back from the 16-bit picture
    import cv2; a = cv2.imread(f, cv2.IMREAD_UNCHANGED); V = fits.getdata(moonfile(n)); top = max(float(np.quantile(V[:, ::3, ::3], .9999)), 1.); v = np.sinh(a/float(np.iinfo(a.dtype).max)*math.asinh(top/.6)); return look.jpeg((255*show.curve(*(lambda q, t: (q, 0, t))(*show.fit(v, top))) + .5).astype(np.uint8)[..., ::-1], 93)
def moons():          # like names(): finished pictures of the whole-frame Moon and what was made from them; newest first
    o = []
    for f in glob.glob(at('out', 'final_moon_full_*_asinh.png')):
        n = os.path.basename(f)[16:-10]
        if os.path.exists(os.path.join(HERE, f'{n}_full.json')) and os.path.exists(moonfile(n)): o.append(dict(name=f'moon:{n}', planet='moon', levels=['0.44'], time=os.path.getmtime(f), source=n))
    have = {q['source'] for q in o}
    for f in glob.glob(at('out', 'post_*_recipe.json')):
        n = os.path.basename(f)[5:-12]
        try: s = json.load(open(f)).get('source')
        except (OSError, ValueError): continue
        if s in have and os.path.exists(at('out', f'post_{n}_asinh.png')): o.append(dict(name=f'post:moon:{n}', planet='moon', levels=['0.44'], time=os.path.getmtime(f), source=s))
    return sorted(o, key=lambda q: -q['time'])
def moonfile(n): return next((f for f in (at('out', 's15', f'final_moon_full_{n}_linear.fits'), at('out', f'final_moon_full_{n}_linear.fits')) if os.path.exists(f)), at('out', 's15', f'final_moon_full_{n}_linear.fits'))
def moonone(n):
    q = next((q for q in moons() if q['name'] == n), None)
    if not q: raise ValueError('This picture of the Moon is no longer there')
    return q
def moonsize(n, h, pix):          # a picture made from it can have a size of its own (step size of post.py)
    o = dict(height=h['NAXIS2'], width=h['NAXIS1'], pixscale=pix); f = at('out', f'post_{n.split(":")[-1]}_')
    if n.startswith('post:'):
        with open(f + 'asinh.png', 'rb') as g: b = g.read(24)
        o.update(width=int.from_bytes(b[16:20], 'big'), height=int.from_bytes(b[20:24], 'big'), pixscale=json.load(open(f + 'recipe.json')).get('pixscale') or pix)
    return o
def mooninfo(n):
    q = moonone(n); f = moonfile(q['source']); h = fits.getheader(f); t = json.load(open(os.path.join(HERE, f'{q["source"]}_full.json')))['telescope']; c = contrast(n.split(':')[-1], None); q.update(items=[dict(level='0.44', noise=None, beam=None, ringing=None, beyond=None, contrast=c, origin=[0, 0], satellites=[], solution=q['source'])], **moonsize(n, h, t['pix']), D=t['D'], run=q['source'], corrected=False, halves=onefile.ours(f) == 'moon' and n.startswith('moon:')); return q
def moonview(n, view, lin=False):
    q = moonone(n)
    if view == 'all':
        f = at('out', f'post_{n.split(":")[-1]}_asinh.png' if n.startswith('post:') else f'final_moon_full_{q["source"]}_asinh.png')
        if not lin: return moonjpeg(f)
        with ONE: return _moonlinear(q['source'], f, os.path.getmtime(f))
    f = moonfile(q['source'])
    if onefile.ours(f) != 'moon' or n.startswith('post:'): raise ValueError('The two halves of this picture are not stored')
    with ONE: return _moonhalf(f, view, lin, os.path.getmtime(f))
@functools.lru_cache(3)
def _moonhalf(f, view, lin, stamp):          # green light, all | even | odd
    with fits.open(f) as H: L = H['MOON_L'].data.astype(np.float32)
    top = float(np.percentile(L[0, ::4, ::4], 99.95)); return look.jpeg((255*np.clip(.5 + (L[1] - L[2])/2/(2*GREY*top), 0, 1) + .5).astype(np.uint8), 92) if view == 'noise' else look.jpeg((255*show.curve(*(lambda q, t: (q, 0 if lin else float(np.median(L[0, ::4, ::4])), t))(*show.fit(np.repeat(L[1 if view == 'even' else 2][..., None], 3, -1), top))) + .5).astype(np.uint8), 92)
# ---- report
def saved():          # pictures of planets made with the sliders: name, level, picture they were made from
    o = []
    for f in glob.glob(at('out', 'post_*_recipe.json')):
        m = re.fullmatch(rf'post_({NAME})_n([\d.]+)_recipe\.json', os.path.basename(f))
        try: s = json.load(open(f)).get('source') if m else None
        except (OSError, ValueError): s = None
        if s and (glob.glob(at('out', f'post_{glob.escape(m[1])}_n{m[2]}_asinh.*')) or glob.glob(at('out', f'post_{glob.escape(m[1])}_n{m[2]}_gamma*'))): o.append(dict(name=m[1], level=m[2], source=s, time=os.path.getmtime(f)))
    return o
def report(r):
    import folder, rawio
    if r.startswith('moon:'):
        n = r[5:]; moonone(r); P = [dict(id=q['name'], text=('saved: ' if q['name'].startswith('post:') else 'as finished: ') + q['name'].split(':')[-1], time=q['time'], post=q['name'].startswith('post:')) for q in moons() if q['source'] == n]; cfg = json.load(open(os.path.join(HERE, f'{n}_full.json'))); c = max(cfg.get('all') or cfg['captures'], key=lambda c: c.get('frames') or 0); p = folder.look_path(c); utc = c.get('middle') or (rawio.middle(p) if p else '') or ''; what = 'Moon'; o = dict(physics='', picture=False, advice='', moon=True)
    else:
        F = facts(r); mo = F['motion']; N = {q['name'] for q in names() if any(solution(q['name'], b).removesuffix('_c') == r for b in q['levels'])}; P = [dict(id=f'{q["name"]}:{b}', text=f'as finished: {q["name"]}, noise {b} %', time=os.path.getmtime(fine(q['name'], b)), post=False) for q in names() if q['name'] in N for b in q['levels']] + [dict(id=f'post:{q["name"]}:{q["level"]}', text=f'saved: {q["name"]}, noise {q["level"]} %', time=q['time'], post=True) for q in saved() if q['source'] in N]
        utc = folder.when(mo); what = str(mo.get('planet') or 'target').capitalize(); read = lambda f: open(f).read() if os.path.exists(f) else ''; f = at('out', f'physics_{r}'); p = look.full(F['capture']) if F['capture'] else ''; o = dict(physics=read(f + '.md'), picture=os.path.exists(f + '.png'), advice=read(at('out', f'advice_{r}.txt')), moon=False, settings=bool(F['settings']) and os.path.exists(at(F['settings'])))
    P.sort(key=lambda q: (not q['post'], -q['time'])); d = os.path.dirname(p) if p else ''; d = d if d.startswith(ROOT + os.sep) and d != at('data') else at('results'); n = f'{what}_{utc[:10]}_{utc[11:13]}{utc[14:16]}UT_result' if utc else f'{what}_{r.split(":")[-1]}_result'; k = 1; b = n
    while os.path.exists(os.path.join(d, n)): k += 1; n = b.replace('_result', f'_{k}_result')
    return dict(o, run=r, pictures=P, parent=d, folder=n)
# ---- satellites
def runs():          # solutions of planets whose captures and settings are known, newest first
    o = []; have = {q['name']: q for q in names()}
    for f in sorted(glob.glob(at('data', 'fast_*.npz')), key=os.path.getmtime, reverse=True):
        r = os.path.basename(f)[5:-4]
        if r.endswith('_c') or not (r in have or os.path.exists(at('data', f'faint_{r}.json')) or os.path.exists(at('data', f'beside_{r}.json')) or glob.glob(at('data', 'jobs', f'*_{r}'))): continue
        o.append(dict(run=r, planet=have[r]['planet'] if r in have else '', searched=os.path.exists(at('data', f'beside_{r}.json')) or os.path.exists(at('data', f'faint_{r}.json'))))
    return o
def facts(r):          # of a solution: motion, window, settings, captures
    if not re.fullmatch(NAME, r or '') or not os.path.exists(at('data', f'fast_{r}.npz')): raise ValueError(f'There is no solution "{r}"')
    with np.load(at('data', f'fast_{r}.npz'), allow_pickle=True) as z: g = lambda k: json.loads(str(z[k])) if k in z.files else {}; I = g('inputs') or {}; fs = I.get('files', []); s = next((f['file'] for f in fs if f['file'].endswith('.json') and 'fast' in f['file']), ''); cap = next((f['file'] for f in fs if f['file'].lower().endswith(('.ser', '.npy')) and 'reg_' not in f['file']), ''); return dict(motion=g('motion'), crop=[int(v) for v in z['crop']], pad=[int(v) for v in z['pad']], zoom=float(z['zoom']) if 'zoom' in z.files else 1., pix=float(z['pix']), settings=s, capture=cap)
def way(planet, utc):          # answer of JPL Horizons kept by faint.py for this time
    t = dt.datetime.fromisoformat(utc)
    for f in glob.glob(at('data', f'moons_{planet}_*.json')):
        d = json.load(open(f)); a = dt.datetime.fromisoformat(d['start']); n = max((len(m['way']) for m in d['moons']), default=0)
        if a <= t <= a + dt.timedelta(minutes=n): return d
    return None
def satellites(r):
    import faint, ephem; F = facts(r); mo = F['motion']; get = lambda k: json.load(open(at('data', f'{k}_{r}.json'))) if os.path.exists(at('data', f'{k}_{r}.json')) else None; B, A = get('beside'), get('faint'); planet = str(mo.get('planet', '')).lower(); path = look.full(F['capture']) if F['capture'] else ''
    if path.endswith('_codes.npy'): s = path[:-10] + '.source.json'; path = json.load(open(s)).get('path', path) if os.path.exists(s) else path
    if not planet: raise ValueError('This solution does not know its planet')
    pix = F['pix']*F['zoom']; y0, x0, H, W = [v/F['zoom'] for v in F['crop']]; S = json.load(open(at(F['settings']))) if F['settings'] and os.path.exists(at(F['settings'])) else {}; w = (B or {}).get('window') or S.get('crop') or [y0, x0, H, W]
    c = mo.get('centre'); C = [w[i] + (c[i] - F['pad'][i] + .5)/F['zoom'] - .5 for i in (0, 1)] if c else None; O = {}
    utc = (A or {}).get('utc') or (dt.datetime.fromisoformat(mo['utc']) + dt.timedelta(seconds=(mo.get('tref') or 0) - (mo.get('mid') or 0))).isoformat(); mir = mo.get('mirror') or 1; north = (A or {}).get('north'); north = north if north is not None else mo['tilt'] + mir*ephem.geometry(planet, utc)['pole_PA'] if mo.get('tilt') is not None else None
    D = way(planet, utc); t0 = dt.datetime.fromisoformat(utc); kinds = {}
    [kinds.setdefault(m['name'], set()).add(m['kind']) for m in mo.get('moons') or []]
    for m in (D or {}).get('moons', []):
        e = faint.Way(m, D['start'], t0, pix, north or 0., mir)(0.); q = O[m['name']] = dict(name=m['name'], mag=m['mag'], distance=float(math.hypot(*e)*pix), state='', own=None); q.update(sensor=[C[0] + float(e[0]), C[1] + float(e[1])]) if C and north is not None else None; k = kinds.get(m['name'], set())
        if m.get('dark') or 'eclipsed' in k: q['state'] = 'in the shadow of the planet'
        elif 'front' in k: q['state'] = 'in front of the planet'
        if 'shadow' in k: q['shadow'] = True
    for n, v in ((A or {}).get('moons') or {}).items(): q = O.setdefault(n, dict(name=n, mag=v['mag'], own=None)); q.update(z=v['z'], limit=v['limit'], measured=v.get('measured') if v['z'] > 2 else None, state='found' if v['found'] else 'should have been seen' if v['mag'] is not None and v['mag'] < v['limit'] - .7 else 'too faint here')
    for i, v in enumerate((B or {}).get('objects') or [], 1):
        n = v.get('name') or f'object {i}'; q = O.setdefault(n, dict(name=n, mag=v.get('mag'))); q.update(z=max(v['z'], q.get('z') or 0), state='found', sensor=v['sensor'], light=v['light'], inside=v['inside'], own=v.get('label'), off=bool(v.get('off')), distance=q.get('distance') or (math.hypot(v['sensor'][0] - C[0], v['sensor'][1] - C[1])*pix if C else None))
    sh = None
    if path and os.path.exists(path): _, a = look.opened(path); sh = [int(v) for v in a.shape[1:]]
    for q in O.values():
        s = q.get('sensor'); q['on'] = bool(s and sh and 0 <= s[0] < sh[0] and 0 <= s[1] < sh[1]); q['inside'] = bool(s and w[0] <= s[0] < w[0] + w[2] and w[1] <= s[1] < w[1] + w[3])
        if not q['state']: q['state'] = 'outside the frames' if s and sh and not q['on'] else 'behind or beside the edge of the planet' if q.get('distance') is not None and q['distance'] < 1.05*ephem.geometry(planet, utc)['ang_radius_arcsec'] else 'could not be judged here' if A and q['on'] else 'not looked for yet'
    return dict(run=r, planet=planet, utc=utc, path=path if sh else '', window=w, centre=C, pix=pix, north=north, mirror=mir, settings=os.path.basename(F['settings']) if S else '', searched=bool(B), followed=bool(A), slots=os.path.exists(at('data', f'slots_{r}.npz')), sheet=os.path.exists(at('out', f'faint_{r}.png')), list=sorted(O.values(), key=lambda q: (q['state'] != 'found', q['mag'] if q['mag'] is not None else 99)))
def switch(r, label, on):          # keeps the choice in data/beside_RUN.json and puts the satellites of all pictures of this solution together again
    import beside, cv2; f = at('data', f'beside_{r}.json')
    if not re.fullmatch(NAME, r or '') or not os.path.exists(f): raise ValueError('There is no list of satellites for this solution')
    with ONE:
        J = json.load(open(f)); o = next((o for o in J['objects'] if o.get('label') and o['label'] == label), None)
        if not o: raise ValueError('This satellite has no picture of its own')
        o.pop('off', None) if on else o.update(off=True); t = f + '.new'; json.dump(J, open(t, 'w'), indent=1); os.replace(t, f); done = []; was = os.getcwd(), os.environ.get('TARGET'); os.chdir(ROOT)
        try:
            for q in names():
                for b in q['levels']:
                    if solution(q['name'], b).removesuffix('_c') != r: continue
                    L = [o for o in J['objects'] if o.get('label') and not o.get('off') and os.path.exists(fine(f'{q["name"]}-{o["label"]}', b))]; beside.join(q['name'], float(b), L, J); p = at('out', f'final_{q["planet"]}_{q["name"]}_n{b}_asinh.png')
                    if os.path.exists(p): os.environ['TARGET'] = q['planet']; cv2.imwrite(p, (65535*sf.eye(f'{q["name"]}:{b}') + .5).astype(np.uint16)[..., ::-1])
                    done.append(f'{q["name"]} {b} %')
        finally: os.chdir(was[0]); os.environ.pop('TARGET', None); os.environ.update(TARGET=was[1]) if was[1] is not None else None
        return done
