"""onefile: a finished picture and everything that the post-processing (post.py, window) needs, in one FITS file.  It can be copied, renamed and opened anywhere; no other file of the run is needed.
  written by render.py (out/s15/NAME_nBUDGET_fine.fits) and moonchain.py (out/s15/final_moon_full_NAME_linear.fits).   For results made before:   onefile.py FILE_fine.fits [NEW.fits]      onefile.py moon NAME SETTINGS.json [NEW.fits]
Numbers and texts are header keywords (KEYS below).  A header can only hold numbers and texts; the arrays are further blocks of the same file, which every FITS program skips or shows as extra pictures:
  first block  the picture, planes red, green, blue, linear brightness (any FITS program shows it as before)
  HALVES       (colour, all | even | odd frames, y, x): the picture on the camera's pixels and the same from each half of the frames: their difference is the noise
  STAT_RE, STAT_IM, STAT_B    (colour, half, ky, kx): sums over all frames that the picture was made from: A = sum of conj(blur) x frame / variance, B = sum of |blur|^2 / variance.  A/B = the picture without any smoothing
  SATS         (satellite, colour, y, x): satellites outside the planet's window, each solved in a window of its own; keyword PD_SATS: name, size, place of the first pixel in the picture (beside.py)
  STACK        plain mean of the registered frames (only for the plot of the contrast)
  Moon: MOON_L (picture all | even | odd), WINDOWS (place of every window), STAT_* with the windows as first axis
Numbers are kept as exactly as in the working files: the results are the same to the last digit."""
import sys, os, json, numpy as np; from astropy.io import fits
VERSION = 1; NAME = {'G': '', 'R': '0', 'B': '2'}; DEF = {'R': ('0', (620., 45.)), 'G': ('1', (535., 45.)), 'B': ('2', (465., 40.))}
KEYS = dict(PD_FILE='file for post.py: version of its layout', PD_KIND='planet or moon', PD_NAME='name of the run', PD_NOISE='noise asked for, % of the brightness', PD_COLS='colours in HALVES and STAT_*', TELDIAM='m, aperture of the telescope', TELOBS='central obstruction / aperture', CAMPIX='arcsec per pixel of HALVES', RAWPIX='arcsec per pixel of the camera', PIXSCALE='arcsec per pixel of the picture', PD_GRIDY='rows of the grid of STAT_*', PD_GRIDX='columns of the grid of STAT_*', PD_PADY='first row of the picture on that grid', PD_PADX='first column of the picture on that grid', PD_MONO='camera without colour filters', PD_OPEN='target larger than the picture', PD_PLAN='planet', PD_TURN='rotation, orientation, satellites (JSON)')
def ours(f):          # -> 'planet', 'moon', 'done' (a result of post.py: nothing left to do), '' (FITS file without the additional blocks)
    try: h = fits.getheader(f)
    except (OSError, ValueError): return ''
    if h.get('PD_FILE') and int(h['PD_FILE']) > VERSION: raise ValueError(f'{os.path.basename(f)} was written by a newer version of the program')
    return str(h['PD_KIND']) if h.get('PD_FILE') else 'done' if h.get('PD_POST') else ''
def path(name, budget=.44): return os.path.abspath(name) if str(name).lower().endswith(('.fits', '.fit')) else f'out/s15/{name}_n{budget:g}_fine.fits'
def label(f):          # name for what is made from a file that was opened by its place
    import re; n = re.sub(r'\.fits?$', '', os.path.basename(f), flags=re.I); n = re.sub(r'(_linear_before_post|_linear|_fine)$', '', n); return re.sub(r'[^A-Za-z0-9_-]+', '-', n).strip('-')[:50] or 'picture'
def whole(q):          # statistics on the camera's grid as they are; several exposures: summed
    s = {v.shape for v in q}; assert len(s) == 1; return sum(q)
def working(name, budget=.44, run=None):          # planet: from the separate working files of render.py and solve.py
    pre = f'out/s15/{name}_n{budget:g}'; run = run or next(os.path.basename(f['file'])[5:-4] for f in json.load(open(pre + '_inputs.json'))['files'] if 'statistics' in f['role']); Z = np.load(f'data/fast_{run}.npz', allow_pickle=True); K = range(len(Z['tags'])); n = Z['n'].sum(0) if 'n' in Z.files else np.ones(len(K)); has = lambda k: k in Z.files; num = lambda k, d: float(Z[k]) if has(k) else d
    R, A, B = {}, {}, {}
    for c, q in NAME.items():
        if has(f'A{q}_0_0') and os.path.exists(f'{pre}_{c}.fits'): R[c] = fits.getdata(f'{pre}_{c}.fits'); A[c], B[c] = [np.stack([whole([Z[f'{v}{q}_{h}_{k}'] for k in K]) for h in (0, 1)]) for v in 'AB']
    st = [Z[f'{t}_{k}'].astype(float)*n[k] for t in ('stack', 'mean') for k in K if has(f'{t}_{k}')]; mo = json.loads(str(Z['motion'])) if has('motion') else {}; b = json.loads(str(Z['bands'])) if has('bands') else {}
    return dict(R=R, A=A, B=B, stack=sum(st)/n.sum() if len(st) == len(K) else None, grid=Z['x'].shape[1:], pad=[int(v) for v in Z['pad']], open=has('mean_0'), info=dict(D=num('D', .2), eps=num('eps', .465), pix=num('pix', .1054), raw=num('pix', .1054)*num('zoom', 1.), bands={c: b.get(i, d) for c, (i, d) in DEF.items()}, planet=mo.get('planet'), motion=mo, mono=bool(Z['mono']) if has('mono') else False))
def facts(h, q, I, pix):
    v = dict(PD_FILE=VERSION, TELDIAM=I['D'], TELOBS=I['eps'], CAMPIX=I['pix'], PIXSCALE=pix, **({'RAWPIX': I['raw']} if I.get('raw') else {}), **q)
    for k, x in v.items(): h[k] = (x, KEYS[k])
    for c in 'RGB': h[f'LAMBDA_{c}'], h[f'LAMSD_{c}'] = (float(I['bands'][c][0]), 'nm, middle of the colour band'), (float(I['bands'][c][1]), 'nm, width of the colour band (sd)')
    h['CTYPE3'] = ('RGB', 'planes: red, green, blue'); h['CONTENT'] = ('linear brightness', 'no curve, colours as the camera gave them')
def write(f, a, h, blocks): fits.HDUList([fits.PrimaryHDU(np.array(a), h)] + [fits.ImageHDU(v, name=n) for n, v in blocks]).writeto(f, overwrite=True); return f          # (no new name at the end: prov.guard forbids it)
def complete(name, budget=.44, run=None, out=None):          # makes the picture of render.py self-contained
    f = path(name, budget); q = working(name, budget, run)
    with fits.open(f, memmap=False) as H: a, h = H[0].data, H[0].header; S = np.array(H['SATS'].data, np.float32) if 'SATS' in H else None          # satellites that beside.py has put in already
    I = q['info']; C = [c for c in 'RGB' if c in q['R']]; A = np.stack([q['A'][c] for c in C]); (gy, gx), (py, px) = q['grid'], q['pad']
    facts(h, dict(PD_KIND='planet', PD_NAME=str(name), PD_NOISE=float(budget), PD_COLS=''.join(C), PD_GRIDY=int(gy), PD_GRIDX=int(gx), PD_PADY=py, PD_PADX=px, PD_MONO=I['mono'], PD_OPEN=q['open'], PD_PLAN=I['planet'] or ''), I, I['pix']*q['R']['G'].shape[1]/a.shape[1]); h.pop('INPUTS', None); h.add_comment('All additional blocks are explained in scripts/fast/onefile.py'); m = I['motion']
    if (m.get('utc') or '') and 'DATE-OBS' not in h: h['DATE-OBS'] = (str(m['utc']), 'UT, middle of the capture')
    h['PD_TURN'] = json.dumps(m); return write(out or f, a, h, [('HALVES', np.stack([q['R'][c] for c in C])), ('STAT_RE', A.real), ('STAT_IM', A.imag), ('STAT_B', np.stack([q['B'][c] for c in C]))] + ([('STACK', q['stack'])] if q['stack'] is not None else []) + ([('SATS', S)] if S is not None else []))
def rawscale(f, h=None):          # arcsec per pixel of the camera; None: not known.  Files from before RAWPIX: from the solution, or from the same picture in out/s15
    import glob; h = h or fits.getheader(f)
    if h.get('RAWPIX'): return float(h['RAWPIX'])
    if h.get('PD_KIND') == 'moon': return float(h['CAMPIX'])
    own = str(f).endswith('_fine.fits') and os.path.exists(str(f)[:-10] + '_inputs.json')
    for g in [str(f)] if own else glob.glob('out/s15/*_fine.fits') if h.get('CAMPIX') else []:          # elsewhere: a copy of one of these?  Same size, scale and time
        try:
            if not own and any(h[k] != fits.getheader(g)[k] for k in ('NAXIS1', 'NAXIS2')): continue
            r = next(q['file'] for q in json.load(open(g[:-10] + '_inputs.json'))['files'] if 'statistics' in q['role'])
            with np.load('data/' + os.path.basename(r), allow_pickle=True) as z:
                pix = float(z['pix'])
                if own or abs(pix/h['CAMPIX'] - 1) < 1e-6 and 'motion' in z.files and json.loads(str(z['motion'])).get('utc') == json.loads(h.get('PD_TURN') or '{}').get('utc'): return pix*(float(z['zoom']) if 'zoom' in z.files else 1.)
        except (OSError, KeyError, ValueError, StopIteration): pass
    return None
def info(h): return dict(D=h['TELDIAM'], eps=h['TELOBS'], pix=h['CAMPIX'], bands={c: (h[f'LAMBDA_{c}'], h[f'LAMSD_{c}']) for c in 'RGB'}, planet=h.get('PD_PLAN') or None, motion=json.loads(h.get('PD_TURN') or '{}'), mono=bool(h.get('PD_MONO', False)))
def read(name, budget=.44):          # planet: everything behind a finished picture, from the one file or, for older results, from the working files
    f = path(name, budget)
    if not os.path.exists(f) or ours(f) != 'planet':
        assert not str(name).lower().endswith(('.fits', '.fit')), f'{name}: this file does not hold the data for the post-processing'; return working(name, budget)
    with fits.open(f) as H:
        h = H[0].header; g = lambda n: np.array(H[n].data, dtype=H[n].data.dtype.newbyteorder('=')); C = h['PD_COLS']; R, A, B = g('HALVES'), g('STAT_RE') + 1j*g('STAT_IM'), g('STAT_B')
        return dict(R={c: R[C.index(c)] for c in NAME if c in C}, A={c: A[C.index(c)] for c in NAME if c in C}, B={c: B[C.index(c)] for c in NAME if c in C}, stack=g('STACK') if 'STACK' in H else None, grid=(h['PD_GRIDY'], h['PD_GRIDX']), pad=[h['PD_PADY'], h['PD_PADX']], open=bool(h['PD_OPEN']), info=info(h))
def sats(f):          # satellites that were solved in windows of their own (beside.py) -> [(place, picture (3, h, w))]
    with fits.open(f) as H:
        if 'SATS' not in H: return []
        D = json.loads(H[0].header['PD_SATS']); a = H['SATS'].data; return [(d, np.array(q[:, :d['size'][0], :d['size'][1]], np.float64)) for d, q in zip(D, a)]
def moonfile(name): return os.path.abspath(name) if str(name).lower().endswith(('.fits', '.fit')) else next((f for f in (f'{q}/final_moon_full_{name}_linear.fits' for q in ('out/s15', 'out')) if os.path.exists(f)), f'out/s15/final_moon_full_{name}_linear.fits')
def moonworking(name): import patches; r, V = patches.load(name); z = np.load(f'data/scratch_s16/moon_{name}.npz'); return r, V, {k: z[k] for k in z.files}
MZ = ('peak', 'pk', 'lam')
def moonread(name):          # Moon: windows (patches.load), their facts, picture of moonfinal.py
    f = moonfile(name)
    if ours(f) != 'moon': return moonworking(name)
    with fits.open(f) as H:
        h = H[0].header; g = lambda n: np.array(H[n].data, dtype=H[n].data.dtype.newbyteorder('=')); W, A, B = g('WINDOWS'), (g('STAT_RE') + 1j*g('STAT_IM')).astype(np.complex64), g('STAT_B'); pad = [h['PD_PADY'], h['PD_PADX']]; x = np.broadcast_to(np.float32(0), (2, h['PD_GRIDY'], h['PD_GRIDX'])); area = np.array(json.loads(h['PD_AREA']))
        return [dict(crop=W[i], pad=pad, x=x, stats={(j, 0): (A[i, j], B[i, j]) for j in (0, 1)}) for i in range(len(W))], dict(area=area, limit=h['PD_LIMIT']), dict({k: np.array(h['PD_' + k.upper()]) for k in MZ}, L=g('MOON_L'), f=np.array(json.loads(h['PD_POWER'])), area=area)
def mooninfo(name, cfg=None):          # telescope and colour band: from the file, else from the settings
    f = moonfile(name)
    if ours(f) == 'moon': I = info(fits.getheader(f)); return I['D'], I['eps'], I['pix'], tuple(I['bands']['G'])
    assert cfg, f'{f} holds only the picture: name the settings file of the run as well'; t = json.load(open(cfg))['telescope']; return t['D'], t['eps'], t['pix'], tuple(t.get('band', (535., 45.)))
def mooncomplete(name, cfg, out=None):
    f = moonfile(name); a, h = fits.getdata(f, header=True); r, V, z = moonworking(name); t = json.load(open(cfg))['telescope']; b = tuple(t.get('band', (535., 45.))); K = sorted({k for _, k in r[0]['stats']}); A, B = [np.stack([np.stack([whole([q['stats'][(j, k)][i] for k in K]) for j in (0, 1)]) for q in r]) for i in (0, 1)]; gy, gx = r[0]['x'].shape[-2:]; I = dict(D=t['D'], eps=t['eps'], pix=t['pix'], bands={c: b for c in 'RGB'}, raw=t['pix'])
    facts(h, dict(PD_KIND='moon', PD_NAME=str(name), PD_NOISE=.44, PD_COLS='G', PD_GRIDY=int(gy), PD_GRIDX=int(gx), PD_PADY=int(r[0]['pad'][0]), PD_PADX=int(r[0]['pad'][1]), PD_MONO=True, PD_OPEN=True), I, t['pix']); h['PD_LIMIT'] = (float(V['limit']) if 'limit' in V else 5.3, 'px, finest detail the telescope passes'); h['PD_AREA'] = (json.dumps([int(v) for v in V['area']]), 'part of the sensor'); h['PD_POWER'] = json.dumps([float(v) for v in z['f']])
    for k in MZ: h['PD_' + k.upper()] = float(z[k])
    h.add_comment('All additional blocks are explained in scripts/fast/onefile.py'); return write(out or f, a, h, [('MOON_L', z['L']), ('WINDOWS', np.stack([q['crop'] for q in r]).astype(np.int32)), ('STAT_RE', A.real), ('STAT_IM', A.imag), ('STAT_B', B)])
if __name__ == '__main__':
    import re; a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    if a[0] == 'moon': print('wrote', mooncomplete(a[1], a[2], *a[3:4]))
    else: m = re.fullmatch(r'(?:.*/)?(.+)_n(\d+(?:\.\d+)?)_fine\.fits', a[0]); assert m, 'expected: out/s15/NAME_nBUDGET_fine.fits'; print('wrote', complete(m[1], float(m[2]), None, *a[1:2]))
