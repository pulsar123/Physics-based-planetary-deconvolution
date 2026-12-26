"""newtarget: writes the settings file of solve.py for new captures; nothing in it depends on the object, it is all read from the captures.
  - gain setting, exposure, frame interval and start time come from the capture program's text file, the Bayer pattern from the SER header
  - the target's position in every frame is measured (rawio.register) if data/reg_{tag}.npz does not exist yet; single-frame folders are converted once to data/{tag}.npy
  - the window is put around everything brighter than 1.5 % of the target, with a margin for the light that seeing and optics spread; an object larger than the sensor (Moon) is marked as
    'extended' and needs --window y0,x0,H,W (one piece at a time; the engine takes care of the light that comes in from outside the piece)
  - slow exposures (much longer than the coherence time of the air, some 20-50 ms) of small targets say little about the telescope: --night data/fast_LABEL.npz takes the telescope's fixed
    aberrations, seeing, coherence times and the vibration of the mount from the result of a faster capture of the same night, as the start of the fit
  - such a target, if it is a small planet, can calibrate the blur itself, because its true size is known: --planet uranus (or uranus@2026-11-21T02:15:00; without a time: the middle of the capture)
    writes its apparent polar and equatorial radius (scripts/ephem.py, offline; two numbers, no picture) for outline.py; --north: direction of celestial north in the picture, degrees clockwise from
    up (for the flattening; without it the disk is taken as round)
  - --hotfilter off: the hot-pixel removal of the camera was switched off for these captures.  A bias (black level) that keeps the dark sky above 0 is noticed by solve.py on its own
usage: newtarget.py name [--hotfilter off] [--D 0.2 --eps 0.465 --pix 0.1054] [--window y0,x0,H,W] [--night data/fast_LABEL.npz] [--planet name[@time]] [--north deg] tag=capture [tag=capture ...]        capture: SER file, .npy, or folder of single raw frames"""
import sys, os, json, math, numpy as np
sys.path.insert(0, 'scripts/fast'); import rawio
from scipy import ndimage as ndi
def mean_green(A, reg, n=256):              # registered mean of the green pixels (GRBG), other pixels interpolated
    N, H, W = A.shape; ix = np.unique(np.linspace(0, N - 1, n).astype(int)); s = np.zeros((H, W)); w = np.zeros((H, W)); m = np.zeros((H, W), bool); m[::2, ::2] = m[1::2, 1::2] = True
    for i in ix: d = np.round(reg[i]).astype(int); s += np.roll(np.where(m, A[i], 0), (-d[1], -d[0]), (0, 1)); w += np.roll(m, (-d[1], -d[0]), (0, 1))
    k = np.ones((3, 3)); return ndi.convolve(s, k)/np.maximum(ndi.convolve(w, k), 1e-9)
def window(img, reach, margin=28, step=16):      # reach: how far the target moves on the sensor
    a = ndi.gaussian_filter(img, 2); sky = np.percentile(a, 5); top = np.percentile(a, 99.8); m = a - sky > 0.015*(top - sky); l, n = ndi.label(m); m = l == (1 + np.argmax(ndi.sum(a - sky, l, range(1, n + 1)))); ys, xs = np.where(m); H, W = img.shape; edge = [ys.min() < 4, ys.max() > H - 5, xs.min() < 4, xs.max() > W - 5]
    if sum(edge) >= 2: return None
    o = []
    for lo, hi, L, r in ((ys.min(), ys.max(), H, reach[1]), (xs.min(), xs.max(), W, reach[0])):
        n = min(int(np.ceil((hi - lo + 1 + 2*margin)/step))*step, int((L - 2*r)//step*step)); s = int(round((lo + hi)/2 - n/2)); s = 2*(min(max(s, int(r)), L - n - int(r))//2); o += [(s, n)]
    return [o[0][0], o[1][0], o[0][1], o[1][1]]
def same_night(result, settings='', tel=(0.2, 0.465, 0.1054)):              # what a result of solve.py says about telescope, air and mount; settings: its settings file (only for results that do not name their captures)
    z = np.load(result); n = len(z['tags']); st = sum(z[f'stat_{k}'] for k in range(n))/n; av = np.mean([float(np.mean(z[f'av_{k}'][2:]))**(-3/5) for k in range(n)]); caps = json.loads(str(z['caps'])) if 'caps' in z.files else json.load(open(settings))['captures'] if settings else []
    o = dict(night=dict(source=f'{os.path.basename(result)}: {", ".join(str(t) for t in z["tags"])}', static_nm={str(j + 2): round(float(v)*1e3, 1) for j, v in enumerate(st) if j >= 2 and abs(v) > 5e-4}, r0=round(float(np.mean([float(z[f"r0_{k}"]) for k in range(n)])), 4), layer_r0=round(float(av), 3)))
    if len(z['tau_ms']):              # coherence times: power law through the orders 2-6, the frames say little about the weak high orders
        q, v = z['tau_ms'].T; m = q <= 6; b, a = np.polyfit(np.log(q[m] + 1), np.log(v[m]), 1); o['coherence_ms'] = {str(int(k)): round(float(math.exp(a + b*math.log(k + 1))), 1) for k in q}
    if caps: import aniso; th, wind, _ = aniso.fit_wind(aniso.Layer(*tel, 5000.0), *tel, [c['texp']/1000 for c in caps], [float(np.mean(z[f'av_{k}'][2:])) for k in range(n)]); o['night'].update(layer_r0=round(float(th**-0.6), 3), wind=round(float(wind), 1)); q = min(caps, key=lambda c: c['dt']); o['seeing_capture'] = {k: q[k] for k in ('tag', 'dt', 'texp')}
    if 'white' in z.files: o['white'] = [round(float(v), 3) for v in z['white']]
    return o
def planet_disk(name, when, pix, north=None):          # apparent size of a planet: radius in px, along its axis and across, and the direction of the axis in the picture (north up = east to the left)
    sys.path.insert(0, 'scripts'); import ephem; g = ephem.geometry(name, when); f, b = 1 - g['flat'], math.radians(g['B_earth']); r = g['ang_radius_arcsec']/pix; p = r*math.hypot(f*math.cos(b), math.sin(b))
    o = dict(radius_px=[round(p, 3), round(r, 3)] if north is not None else round(math.sqrt(p*r), 3), source=f"{name} {when}: {g['ang_radius_arcsec']:.4f} arcsec equatorial radius, latitude of the Earth {g['B_earth']:+.2f}, phase {g['phase']:.2f} deg")
    if north is not None: o['axis_deg'] = round((north - g['pole_PA'] + 90) % 180 - 90, 1)
    return o
if __name__ == '__main__':
    a = sys.argv[2:]; opt = {'--planet': '', '--north': '', '--D': '0.2', '--eps': '0.465', '--pix': '0.1054', '--window': '', '--night': '', '--settings': '', '--hotfilter': 'on'}; caps = []; i = 0
    while i < len(a):
        if a[i] in opt: opt[a[i]] = a[i + 1]; i += 2
        else: caps.append(a[i].split('=', 1)); i += 1
    win = [int(v) for v in opt['--window'].split(',')] if opt['--window'] else None; out = []
    for tag, src in caps:
        c = dict(tag=tag, **rawio.settings(src)); path = src
        if os.path.isdir(src): path = f'data/{tag}.npy'; (print(f'{tag}: converted', rawio.convert(src, path)) if not os.path.exists(path) else None)
        if opt['--hotfilter'] == 'off': c['hotfilter'] = False
        c['path'] = path; c.setdefault('dt', 1.02*c.get('texp', 20.0)); c['bayer'] = rawio.pattern(path); rf = f'data/reg_{tag}.npz'
        if not os.path.exists(rf):
            w_ = win
            if win and out:          # the same piece of the target in a later capture: found in single frames, the window follows it
                A0 = rawio.open_raw(out[0][0]['path']); r0 = np.load(f'data/reg_{out[0][0]["tag"]}.npz')['shift'].mean(1); r0 = r0 - r0.mean(0); i0 = len(A0)//2; A1 = rawio.open_raw(path); ds = [rawio.displacement(np.array(A0[i0]), np.array(A1[i])) for i in np.linspace(0, len(A1) - 1, 24).astype(int)]; ds = np.array([d for d in ds if d[2] > .3]); assert len(ds) > 5, f'{tag} does not show the target of the first capture'
                m = np.median(ds[:, :2], 0) + r0[i0, ::-1]; w_ = [int(2*round((win[0] + m[0])/2)), int(2*round((win[1] + m[1])/2)), *win[2:]]; print(f'{tag}: the window lies at {w_[:2]} there (moved by {m[0]:+.0f} {m[1]:+.0f} px, correlation {np.median(ds[:, 2]):.2f})')
            rawio.register(path, rf, w_, c['bayer'])
        A = rawio.open_raw(path); reg = np.load(rf)['shift'].mean(1); reg = reg - reg.mean(0); c['frames'] = int(A.shape[0]); c.update(middle=rawio.middle(src)) if rawio.middle(src) else None; reach = np.quantile(np.abs(reg), 0.98, axis=0); w = window(mean_green(A, reg), reach); out.append((c, w)); print(f'{tag}: {A.shape[0]} frames of {A.shape[2]} x {A.shape[1]}, moves up to {reach[0]:.0f} x {reach[1]:.0f} px; window {w if w else "larger than the sensor"}')
    # captures are aligned to the first one by solve.py: its window counts
    w = win or out[0][1]; assert w is not None, 'the object is larger than the sensor: name a piece of it with --window y0,x0,H,W'
    night = same_night(opt['--night'], opt['--settings'], [float(opt[v]) for v in ('--D', '--eps', '--pix')]) if opt['--night'] else {}
    if opt['--planet']:
        name, _, when = opt['--planet'].partition('@'); assert when or 'middle' in out[0][0], 'no start time found next to the capture: name it, --planet uranus@2026-11-21T02:15:00'
        night['disk'] = planet_disk(name.lower(), when or out[0][0]['middle'], float(opt['--pix']), float(opt['--north']) if opt['--north'] else None); print('size of the planet:', night['disk'])
    cfg = dict(telescope=dict(D=float(opt['--D']), eps=float(opt['--eps']), pix=float(opt['--pix'])), crop=w, **({'extended': True} if out[0][1] is None else {}), J=55, r0=0.045, captures=[c for c, _ in out], **night); f = f'scripts/fast/{sys.argv[1]}.json'; json.dump(cfg, open(f, 'w'), indent=1); print(f'wrote {f}: ' + json.dumps({k: v for k, v in cfg.items() if k != 'captures'}))
