"""folder: result folder to keep or to give away: finished picture (PNG, TIFF, JPEG), linear data, average of the frames beside the result, reports, steps, and a text that explains the files.
   folder.py PICTURE FOLDER [note=TEXT]          PICTURE: NAME:BUDGET (finished picture), post:NAME:BUDGET (saved with the sliders), moon:NAME, post:moon:NAME (whole-frame Moon).   FOLDER: new folder; its last part is the start of all file names
Nothing is calculated anew but the average of the frames, and the linear data after the post-processing if they were not saved (post.py repeats the steps of the recipe).  An existing folder is never touched.
The text is put together from the numbers of the run; note = own remarks, put in front.  No names of folders of this computer are written into the files"""
import os, sys, re, json, math, glob, shutil, subprocess, datetime as dt, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import cv2, rawio, results, onefile; from astropy.io import fits; from scipy import ndimage as ndi
at = results.at; FRAMES = 600          # for the average; more do not change it visibly
def choice(p):          # -> dict(kind, name, level, base: self-contained file before the post-processing, source: name of that picture, picture: PNG, linear or None, recipe or None)
    post = p.startswith('post:'); p = p[5:] if post else p; moon = p.startswith('moon:'); p = p[5:] if moon else p
    if moon:
        n = p; r = at('out', f'post_{n}_recipe.json') if post else None; s = json.load(open(r))['source'] if post else n; k = dict(kind='moon', name=n, level='0.44', source=s, base=os.path.join(ROOT, onefile.moonfile(s)), picture=at('out', f'post_{n}_asinh.png' if post else f'final_moon_full_{n}_asinh.png'), linear=at('out', f'post_{n}_linear.fits') if post else None, recipe=r, contrast=at('out', f'contrast_{s}'), settings=os.path.join(HERE, f'{s}_full.json'), start=at('out', f'post_{n}_'))
    else:
        n, b = p.split(':'); r = at('out', f'post_{n}_n{b}_recipe.json') if post else None; s = json.load(open(r))['source'] if post else n
        if post: g = sorted(glob.glob(at('out', f'post_{glob.escape(n)}_n{b}_asinh.*')) + glob.glob(at('out', f'post_{glob.escape(n)}_n{b}_gamma*.*')), key=lambda f: (not f.endswith(('.png', '.tif')), -os.path.getmtime(f))); assert g, f'the picture of "{n}" is gone'; pic = g[0]
        else: pic = at('out', f'final_{results.one(n)["planet"]}_{n}_n{b}_asinh.png')
        k = dict(kind='planet', name=n, level=b, source=s, base=results.fine(s, b), picture=pic, linear=at('out', f'post_{n}_n{b}_linear.fits') if post else None, recipe=r, contrast=at('out', f'contrast_{s}_n{b}'), settings='', start=at('out', f'post_{n}_n{b}_'))
    for f in (k['picture'], k['base']): assert os.path.exists(f), f'{os.path.relpath(f, ROOT)} is gone'
    return k
def clean(h):          # header without places on this computer
    for q in list(h):
        if q and q not in ('COMMENT', 'HISTORY') and (ROOT in str(h[q]) or os.path.expanduser('~') in str(h[q])): del h[q]
    for q in ('COMMENT', 'HISTORY'):
        if q in h and any(ROOT in str(v) or os.path.expanduser('~') in str(v) for v in h[q]): del h[q]
    return h
def average(cap, tag, crop=None):          # plain mean of the frames, moved onto each other by the shifts of the run; black level taken off; (y, x, RGB), camera pixels
    A = rawio.open_raw(cap); r = np.load(at('data', f'reg_{tag}.npz'))['shift']; r = r.mean(1) if r.ndim == 3 else r; r = r - r.mean(0); H, W = [v//2*2 for v in A.shape[1:]]; pat = rawio.pattern(cap).upper() if cap.lower().endswith('.ser') else json.load(open(cap[:-4] + '.source.json')).get('bayer', 'GRBG') if os.path.exists(cap[:-4] + '.source.json') else 'GRBG'; mono = 'M' in pat; S, N = np.zeros((3, H, W)), np.zeros((3, H, W)); C = {}
    for k, c in enumerate(pat[:4]): j = 1 if mono else 'RGB'.index(c); C.setdefault(j, np.zeros((H, W), bool))[k//2::2, k % 2::2] = True
    for i in range(0, min(len(r), len(A)), max(1, len(r)//FRAMES)):
        d = np.round(r[i]).astype(int)
        if abs(d).max() > min(H, W)//2: continue
        f = np.asarray(A[i])[:H, :W].astype(np.float32)
        for j, m in C.items(): S[j] += np.roll(np.where(m, f, 0), (-d[1], -d[0]), (0, 1)); N[j] += np.roll(m, (-d[1], -d[0]), (0, 1))
    k = np.ones((3, 3)); M = np.stack([ndi.convolve(S[j], k)/np.maximum(ndi.convolve(N[j], k), 1e-9) for j in ((1, 1, 1) if mono else (0, 1, 2))], -1); return M - np.percentile(M[::4, ::4], 2, axis=(0, 1))
def curve(q, P, M):          # the brightness curve that leads from the linear data q to the picture P, laid on M
    o = []
    for c in range(3):
        x, y = q[..., c].ravel(), P[..., c].ravel(); b = np.linspace(0, np.percentile(x, 99.9), 60); k = np.digitize(x, b); g = [i for i in range(1, 60) if (k == i).sum() > 30]; X = [x[k == i].mean() for i in g]; Y = np.maximum.accumulate([np.median(y[k == i]) for i in g]); o.append(np.interp(M[..., c], X, Y))
    return np.stack(o, -1)
def label(B, P, what):
    I = (np.clip(np.hstack([B, P]), 0, 1)*255).round().astype('u1')[..., ::-1].copy(); h = I.shape[0]; s = max(.45, min(1.6, P.shape[1]/900)); w = max(1, round(2*s))
    for x, t in ((round(18*s), 'Plain mean of the frames'), (P.shape[1] + round(18*s), 'Solved')): cv2.putText(I, t, (x, round(34*s)), 0, .85*s, (235, 235, 235), w, cv2.LINE_AA)
    cv2.putText(I, what, (round(18*s), h - round(16*s)), 0, .7*s, (200, 200, 200), max(1, w//2), cv2.LINE_AA); return I
def capture(cfg):          # longest capture of the run: path, tag
    c = max(cfg['captures'], key=lambda c: c.get('frames') or 0); p = look_path(c); return p, c['tag']
def look_path(c): p = os.path.join(ROOT, c.get('path') or f'data/{c["tag"]}.npy'); return p if os.path.isfile(p) else None
def beside(k, q, P, cfg, F):          # average | result; None and the reason if the frames are not there
    cap, tag = capture(cfg)
    if not cap or not os.path.exists(at('data', f'reg_{tag}.npz')): return None, 'the frames are no longer at their place'
    M = average(cap, tag); H, W = P.shape[:2]
    if k['kind'] == 'moon':          # part of the picture, found by comparing
        h, w = min(900, H//2), min(900, W//2); y, x = (H - h)//2, (W - w)//2; T = ndi.gaussian_filter(q[y:y + h, x:x + w, 1], 4).astype(np.float32); _, v, _, (X, Y) = cv2.minMaxLoc(cv2.matchTemplate(ndi.gaussian_filter(M[..., 1], 1).astype(np.float32), T, cv2.TM_CCOEFF_NORMED))
        if v < .8: return None, f'the average does not fit the picture ({v:.2f})'
        m = M[Y:Y + h, X:X + w]; u = q[y:y + h, x:x + w]; return (curve(q[::3, ::3], P[::3, ::3], np.clip(m*u.mean((0, 1))/m.mean((0, 1)), 0, None)), P[y:y + h, x:x + w]), ''
    I = results.info(k['source']); o = next(i['origin'] for i in I['items'] if i['level'] == k['level']); y0, x0, h, w = [v/F['zoom'] for v in F['crop']]; z = (h/I['height'], w/I['width'])
    if (H, W) == (I['height'], I['width']): o = [0, 0]
    G = lambda s: np.stack([cv2.warpAffine(M[..., c].astype(np.float32), np.float32([[z[1], 0, x0 + (.5 - o[1] - s[1])*z[1] - .5], [0, z[0], y0 + (.5 - o[0] - s[0])*z[0] - .5]]), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for c in range(3)], -1); cen = lambda a: np.array(ndi.center_of_mass(ndi.gaussian_filter(a[..., 1], 3) > .25*np.percentile(a[..., 1], 99.5)))
    s = cen(q) - cen(G((0, 0))); m = G(s); lum = lambda a: np.maximum(a[a[..., 1] > .3*np.percentile(a[..., 1], 99.5)].mean(0), 1e-9); print(f'   average moved by {s[0]:.1f}, {s[1]:.1f} px'); m = np.clip(m, 0, None)*lum(q)/lum(m); v = float(np.corrcoef(ndi.gaussian_filter(q[..., 1], 1.5/z[0])[::4, ::4].ravel(), m[::4, ::4, 1].ravel())[0, 1]); print(f'   average and result alike to {v:.3f}')
    if v < .93: return None, f'the average does not fit the picture ({v:.2f})'          # never show a wrong comparison
    return (curve(q, P, m), P), ''
def turn(a): a = (a + 180) % 360 - 180; return 'straight up' if abs(a) < .5 else 'straight down' if abs(a) > 179.5 else f'{abs(a):.0f} degrees {"clockwise" if a > 0 else "counter-clockwise"} from up'
def reach(k):          # size of the detail that keeps 80 % and 50 % of its contrast
    try: R = [r for r in __import__('csv').reader(open(k['contrast'] + '.csv')) if len(r) > 6]
    except OSError: return ''
    c = next((c for c in 'GRB' if any(r[0] == c for r in R)), None); p = sorted([(float(r[1]), float(r[2])) for r in R if r[0] == c and r[1] and r[2]], reverse=True); o = []
    for v in (80, 50):
        i = next((i for i, (_, y) in enumerate(p) if y < v), None)
        if i: (a, y0), (b, y1) = p[i - 1], p[i]; o.append(f'{v} % of the true contrast is reached at {a + (b - a)*(y0 - v)/(y0 - y1):.2f} arcsec')
    return ('In green ' if c == 'G' else '') + ', '.join(o) + ' (before the last processing steps).' if o else ''
def about(k, cfg, F):          # what the run knows, in sentences
    t = cfg['telescope']; mo = F.get('motion') or {}; caps = cfg.get('all') or cfg['captures']; n = sum(c.get('frames') or (len(rawio.open_raw(look_path(c))) if look_path(c) else 0) for c in caps); cap = next((p for p in map(look_path, caps) if p), ''); cam = next((c.get('camera') for c in caps if c.get('camera')), '') or (rawio.camera_name(cap) if cap.lower().endswith('.ser') else ''); T = sorted({f'{c["texp"]:.2g}' for c in caps if c.get('texp')}, key=float); L = [f'{(k["planet"] or "target").capitalize()}, {k["utc"].replace("T", " ")[:19]} UT ({"middle of the capture" if len(caps) == 1 else "time that the picture belongs to"})' if k['utc'] else (k['planet'] or 'target').capitalize()]
    L.append(f'Telescope {1000*t["D"]:.0f} mm' + (f' (central obstruction {100*t["eps"]:.3g} %)' if t.get('eps') else '') + (f', camera {cam}' if cam else '') + (f'; {n} frames' if n else '') + (f' of {", ".join(T)} ms' if T else '') + (f' in {len(caps)} captures' if len(caps) > 1 else '') + '.'); z = k.get('sized'); L.append(f'Picture size chosen by hand: {z["W"]} x {z["H"]} pixels, {z["pixel"]:.4f} arcsec per pixel{", " + format(z["percent"], ".4g") + " % of the scale of the raw frames" if z["percent"] else ""}; it was solved with {z["w"]} x {z["h"]} pixels, {z["old"]:.4f} arcsec per pixel.' if z else f'Image scale {results.info(k["source"])["pixscale"] or t["pix"]:.4f} arcsec per pixel of the picture; {t["pix"]:.4f} per pixel of the camera.' if k['kind'] == 'planet' else f'Image scale {t["pix"]:.4f} arcsec per pixel.')
    if mo.get('tilt') is not None: L.append(f'{k["planet"].capitalize()}\'s north pole is {turn(float(mo["tilt"]))}, {"not mirrored" if int(mo.get("mirror") or 1) == 1 else "mirrored"}.' + (' Rotation of the globe corrected.' if mo.get('rate') else ''))
    if k['kind'] == 'planet':
        try:
            S = results.satellites(F['run'])
            f = [q['name'] for q in S['list'] if q['state'] == 'found']; L += [f'Satellites found: {", ".join(f)}; not all of them stand inside this picture or are bright enough to see in it.'] if f else ['No satellite found in the frames.'] if S['followed'] or S['searched'] else []
        except Exception as e: print(f'   (satellites not named: {e})')
        L.append(f'Noise limit {k["level"]} % of the brightness.')
    else: L.append('Noise limit 0.44 % of the brightness. The detail comes from the green pixels; red and blue only give the colour.')
    r = reach(k); L += [r] if r else []
    if k['recipe']: NAMES = dict(color='colour', detail='contrast', contrast='contrast', saturation='saturation', ringing='ringing taken out', halo='false rings around satellites taken out', size='picture size', limb='fall-off of the brightness towards the limb rebuilt', edge='outline softened', satellites='brightness of the satellites evened out', gamma='gamma curve', dither='grain'); L.append('Post-processing: ' + ', '.join(dict.fromkeys(NAMES.get(s['step'], s['step']) for s in json.load(open(k['recipe']))['steps'])) + '.')
    return L
def native(a, p):          # picture of another size (step size of post.py) -> as it was solved
    s = p['scale']; M = np.float32([[s, 0, (.5 - p['w']/2)*s + p['W']/2 - .5], [0, s, (.5 - p['h']/2)*s + p['H']/2 - .5]]); a = a if s <= 1.5 else cv2.GaussianBlur(a, (0, 0), .4*s); return cv2.warpAffine(a, M, (p['w'], p['h']), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
def chosen(k, cfg):          # the size that the user chose, None: as solved
    d = json.load(open(k['recipe'])) if k['recipe'] else {}; q = next((s['parameters'] for s in d.get('steps', []) if s['step'] == 'size'), None)
    if not q: return None
    import outsize; i = results.info(('moon:' if k['kind'] == 'moon' else '') + k['source']) if os.path.basename(k['source']) == k['source'] else None; h, w, x = (i['height'], i['width'], i['pixscale']) if i else (lambda g: (g['NAXIS2'], g['NAXIS1'], g.get('PIXSCALE') or cfg['telescope']['pix']))(fits.getheader(k['base']))
    if k['kind'] == 'planet' and i:          # with satellites from windows of their own the picture is larger
        S = onefile.sats(k['base'])
        if S: import beside as b; h, w = b.paste(np.zeros((3, h, w), np.float32), S)[0].shape[1:]
    return dict(outsize.plan(h, w, x, 99., **outsize.args(q), raw=d.get('rawscale') or None), old=x)
def linear(k):          # linear data after the post-processing; repeated from the recipe if they were not saved
    if not k['recipe']: return None, None
    if os.path.exists(k['linear']) and os.path.getmtime(k['linear']) >= os.path.getmtime(k['recipe']) - 120: return k['linear'], None
    d = json.load(open(k['recipe'])); t = f'{k["name"][:40]}_folder{os.getpid()}'; a = (['moon', k['source']] + [k['settings']]*os.path.exists(k['settings']) if k['kind'] == 'moon' else [f'{d["source"]}:{k["level"]}']) + [s['step'] + ''.join(f'{":" if i == 0 else ","}{x}={y}' for i, (x, y) in enumerate((x, y) for x, y in s['parameters'].items() if x != 'rings' and not (s['step'] == 'detail' and x == 'at'))) for s in d['steps']]; print('   linear data were not saved: repeating the steps', flush=True); subprocess.run([sys.executable, '-W', 'ignore', os.path.join(HERE, 'post.py'), *a, f'name={t}', 'image=png16+fits', 'overwrite=1'], check=True, cwd=ROOT, env={**os.environ, 'CONTRAST': '0'}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL); s = at('out', f'post_{t}' + ('_' if k['kind'] == 'moon' else f'_n{k["level"]}_')); return s + 'linear.fits', glob.glob(glob.escape(s) + '*')
def make(p, out, note=''):
    k = choice(p); out = os.path.abspath(out); n = os.path.basename(out).removesuffix('_result'); assert re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', n), 'name of the folder: letters, digits, _ - and .'; assert not os.path.exists(out), f'{out} exists already: choose another name'
    if k['kind'] == 'moon': cfg = json.load(open(k['settings'])); c = max(cfg.get('all') or cfg['captures'], key=lambda c: c.get('frames') or 0); F = {}; k.update(planet='moon', utc=(c.get('middle') or (look_path(c) and rawio.middle(look_path(c))) or '')); run = k['source']
    else:
        run = results.info(k['source'])['run']; F = dict(results.facts(run), run=run); assert F['settings'] and os.path.exists(at(F['settings'])), 'the settings file of this run is gone'; cfg = json.load(open(at(F['settings']))); mo = F['motion']; k.update(planet=str(mo.get('planet') or ''), utc=when(mo))
    k['sized'] = chosen(k, cfg)
    tmp = out + '.part'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); w = lambda s: os.path.join(tmp, n + s); A_, F1 = [], []; lin, mine = linear(k)
    try:
        I = cv2.imread(k['picture'], cv2.IMREAD_UNCHANGED); deep = I.dtype == np.uint16; bits = 16 if deep else 8; cv2.imwrite(w('.png'), I); cv2.imwrite(w('.tif'), I); cv2.imwrite(w('.jpg'), (I/257.).round().astype('u1') if deep else I, [cv2.IMWRITE_JPEG_QUALITY, 95]); F1 += [('.png', f'finished picture, {bits} bit, full size'), ('.jpg', 'the same, small file for e-mail or the web'), ('.tif', f'the same as the .png, {bits} bit TIFF')]; print('   pictures', flush=True); name = n.replace('_', ' '); g = re.search(r'_gamma([\d.]+)\.\w+$', k['picture']); eye = 'linear brightness' if g and float(g[1]) == 1 else f'non-linear brightness (gamma {g[1]})' if g else 'non-linear brightness (asinh)'; own = w('_linear_before_post.fits' if k['recipe'] else '_linear.fits')
        shutil.copyfile(k['base'], own)
        with fits.open(own, mode='update') as X:
            h = clean(X[0].header); h['OBJECT'] = k['planet'].capitalize(); h['PD_NAME'] = n
            if k['utc']: h['DATE-OBS'] = k['utc']
        whole = 'This file is complete in itself: the Finish tab of the application (or post.py) opens it, from any folder'; whole = whole if onefile.ours(own) else 'only the picture'; D1 = []
        if lin:
            a = fits.getdata(lin).astype(np.float32); h = fits.Header(); h['OBJECT'] = k['planet'].capitalize(); h['CTYPE3'] = ('RGB', 'planes: red, green, blue'); h['CONTENT'] = ('after post-processing', 'linear brightness'); h['PD_POST'] = (True, 'post-processing done'); s = fits.getheader(lin).get('PIXSCALE') or cfg['telescope']['pix']; h['PIXSCALE'] = (float(s), 'arcsec per pixel')
            if k['utc']: h['DATE-OBS'] = k['utc']
            fits.writeto(w('_linear.fits'), a, h); D1 = [('_linear.fits', 'finished data with LINEAR brightness, 32 bit, planes red, green, blue. For measuring and for your own processing'), ('_linear_before_post.fits', 'the same before the post-processing\n      ' + whole)]
        else: a = fits.getdata(own).astype(np.float32); D1 = [('_linear.fits', 'finished data with LINEAR brightness, 32 bit, planes red, green, blue. For measuring and for your own processing\n      ' + whole)]
        print('   linear data', flush=True); big = np.float32 if k['sized'] else float; q = np.moveaxis(a.astype(big), 0, -1); P = (I[..., ::-1]/big(65535 if deep else 255)).astype(big); missing = []
        if k['sized'] and q.shape == P.shape: q, P = native(q.astype(np.float32), k['sized']).astype(float), np.clip(native(P.astype(np.float32), k['sized']), 0, 1).astype(float)          # compared in the size in which it was solved
        if q.shape == P.shape: B, why = beside(k, q, P, cfg, F)
        else: B, why = None, 'picture and data differ in size'
        if B: cv2.imwrite(w('_before_after.png'), label(*B, eye)); F1.append(('_before_after.png', 'average of the frames beside the result' + (' (part of the picture)' if k['kind'] == 'moon' else '')))
        else: missing.append(f'before/after picture: {why}')
        f = at('out', f'physics_{run}.md')
        if k['kind'] == 'planet' and os.path.exists(f):
            m = re.sub(r'\n## Contrast against.*', '', open(f).read().replace(f'"{run}"', name).replace(f'physics_{run}.png', n + '_physics.png'), flags=re.S).rstrip()
            if os.path.exists(k['contrast'] + '.png'): m += f'\n\n## Contrast against the size of the detail\n\n![measured contrast]({n}_contrast.png)\n\n- Numbers, for every colour: `{n}_contrast.csv`.'
            open(w('_physics.md'), 'w').write(m + '\n'); shutil.copyfile(f[:-3] + '.png', w('_physics.png')); A_.append(('_physics.md, .png', 'what the frames say about telescope, air, mount, refraction and camera'))
        f = at('out', f'advice_{run}.txt')
        if k['kind'] == 'planet' and os.path.exists(f): open(w('_advice_for_next_time.txt'), 'w').write(open(f).read().replace(f'"{run}"', name)); A_.append(('_advice_for_next_time.txt', 'what to change for the next recording, most rewarding first'))
        if os.path.exists(k['contrast'] + '.png') and os.path.exists(k['contrast'] + '.csv'): [shutil.copyfile(k['contrast'] + e, w('_contrast' + e)) for e in ('.png', '.csv')]; A_.append(('_contrast.png, .csv', 'measured contrast against the size of the detail, before the last processing steps'))
        if k['recipe']: d = json.load(open(k['recipe'])); d['source'] = f'{n}_linear_before_post.fits'; json.dump(d, open(w('_processing_steps.json'), 'w'), indent=1); A_.append(('_processing_steps.json', 'last processing steps and what each did'))
        f = at('out', f'faint_{run}.png')
        if k['kind'] == 'planet' and os.path.exists(f): shutil.copyfile(f, w('_satellites_searched.png')); A_.append(('_satellites_searched.png', 'places of the known satellites, in units of the noise'))
        L = lambda q: ''.join(f'  {n}{a}\n      {b}\n' for a, b in q); head = '\n'.join(about(k, cfg, F)); note = note.strip()
        open(os.path.join(tmp, 'README.txt'), 'w').write((note + '\n\n' if note else '') + head + '\n\nPictures\n' + L(F1) + f'Display: {eye}. Do not measure from the PNG, JPG and TIFF files; use the FITS files.\nMade from the raw frames alone: no other picture and no artificial detail was used.\n\nLinear data\n' + L(D1) + ('\nAccompanying information\n' + L(A_) if A_ else '') + ('\nThere is no physics report and no advice for the Moon: those programs work for planets only.\n' if k['kind'] == 'moon' else ''))
        for f in glob.glob(glob.escape(tmp) + '/*'):          # nothing of this computer in the texts
            if f.endswith(('.txt', '.md', '.json')) and (ROOT in open(f).read() or os.path.expanduser('~') in open(f).read()): s = open(f).read().replace(ROOT + '/', '').replace(os.path.expanduser('~'), '~'); open(f, 'w').write(s)
        os.rename(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True); [os.remove(f) for f in mine or []]
    for m in missing: print(f'   left out: {m}')
    print(f'wrote {out}: {len(os.listdir(out))} files, {sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))/1e6:.0f} MB'); return out
def when(mo): return (dt.datetime.fromisoformat(mo['utc']) + dt.timedelta(seconds=float(mo.get('tref') or 0) - float(mo.get('mid') or 0))).isoformat(timespec='seconds') if mo.get('utc') else ''
if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if not v.startswith('note=')]
    if len(a) != 2: sys.exit(__doc__)
    os.chdir(ROOT)
    try: make(*a, next((v[5:] for v in sys.argv[1:] if v.startswith('note=')), ''))
    except AssertionError as e: sys.exit(f'folder: {e}')
