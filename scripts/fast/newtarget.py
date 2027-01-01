"""newtarget: writes the settings file of solve.py for new captures; nothing in it depends on the object, it is all read from the captures.
  - exposure, frame interval and start time come from the capture program's text file and the time stamps of the SER file, the colour pattern from the SER header (checked on the frames; --bayer RGGB ...,
    --bayer mono for a camera without colour filters: recognised by itself).  What cannot be found is asked for: --texp (ms), --dt (ms);
    without any note of the exposure, but with time stamps, the camera is taken as running without pauses (printed)
  - the camera needs no description: gain, read noise, zero level and the camera's own hot-pixel removal are measured on the frames (camera.py), any bit depth.  Only for the SV705C in 8-bit mode the
    known calibration of the gain setting is used (--camera measured: not even there).  A target too small to measure it (star, tiny disk): --gain (raw numbers per electron), --read (read noise, electrons)
  - telescope: --D aperture (m), --eps central obstruction / aperture, --pix arcsec per px of the camera.  --D and --eps are always needed.  --filter: name (L R G B IR685 IR742 IR807 IR850 CH4 UV Ha ...) or centre,width in nm; default: colour camera
    behind a UV/IR blocking filter, a camera without colour filters needs it.  With --planet the pixel scale is checked against the known size of the planet, or measured on it (--pix auto, or --D without --pix;
    Jupiter, Mars, Venus at gibbous phase: good to .3 %)
  - the target's position in every frame is measured (rawio.register) if data/reg_{tag}.npz does not exist yet; single-frame folders are converted once to data/{tag}.npy
  - the window is put around everything brighter than 1.5 % of the target, with a margin for the light that seeing and optics spread; an object larger than the sensor (Moon) is marked as
    'extended' and needs --window y0,x0,H,W (one piece at a time; the engine takes care of the light that comes in from outside the piece)
  - slow exposures (much longer than the coherence time of the air, some 20-50 ms) of small targets say little about the telescope: --night data/fast_LABEL.npz takes the telescope's fixed
    aberrations, seeing, coherence times and the vibration of the mount from the result of a faster capture of the same night, as the start of the fit
  - such a target, if it is a small planet, can calibrate the blur itself, because its true size is known: --planet uranus (or uranus@2026-11-21T02:15:00; without a time: the middle of the capture)
    writes its apparent polar and equatorial radius (scripts/ephem.py, offline; two numbers, no picture) for outline.py; --mirrored yes|no: always needed with --planet (an odd number of mirrors, or a flipped picture: yes); --north: rough direction of celestial north in the picture, degrees clockwise from
    up (only if the program asks for it: orient.py looks for it first; it is fine-tuned by solve.py)
  - --hotfilter off: the hot-pixel removal of the camera was switched off for these captures.  A bias (black level) that keeps the dark sky above 0 is noticed by solve.py on its own
  - --planet also switches derotation on (globe and satellites, derotate.py; FINDINGS 43); several captures need their start times (capture program's text file, or "start" in seconds in the settings)
usage: newtarget.py name [--hotfilter off] [--D 0.2 --eps 0.465 --pix 0.1054|auto] [--window y0,x0,H,W] [--filter NAME|centre,width] [--bayer PATTERN|mono] [--texp ms --dt ms] [--gain G --read E] [--night data/fast_LABEL.npz] [--planet name[@time]] [--mirrored yes|no] [--north deg] [--derotate off] tag=capture [tag=capture ...]        capture: SER file, .npy, or folder of single raw frames"""
import sys, os, re, json, math, numpy as np
sys.path.insert(0, 'scripts/fast'); import rawio
from scipy import ndimage as ndi
FILTERS = dict(l=(400, 700), r=(590, 690), g=(490, 580), b=(400, 510), ir685=(685, 950), ir742=(742, 970), ir807=(807, 980), ir850=(850, 990), ch4=(880, 898), uv=(320, 390), ha=(653, 659), rgb=None)          # nm, edges; long-pass filters: up to where silicon goes blind
def band(name):          # filter -> (centre, standard deviation) in nm
    n = str(name).strip().lower().replace(' ', '').replace('-', '').replace('_', '')
    if re.match(r'^\d+(\.\d+)?,\d+(\.\d+)?$', str(name).strip()): c, w = [float(v) for v in str(name).split(',')]; return [c, round(w/2.355, 1)]
    k = n if n in FILTERS else {'lum': 'l', 'luminance': 'l', 'clear': 'l', 'red': 'r', 'green': 'g', 'blue': 'b', 'methane': 'ch4', 'ch4889': 'ch4', 'ir': 'ir742', 'irpass': 'ir742', 'irpass685': 'ir685', 'irpass742': 'ir742', 'irpass850': 'ir850', 'halpha': 'ha', 'uvircut': 'rgb', 'uv/ircut': 'rgb', 'none': 'rgb', 'color': 'rgb', 'colour': 'rgb'}.get(n)
    assert k, f'filter "{name}" is not known: use one of {", ".join(FILTERS)}, or centre,width in nm (--filter 850,60)'; e = FILTERS[k]; return None if e is None else [round((e[0] + e[1])/2, 1), round((e[1] - e[0])/math.sqrt(12), 1)]
def mean_green(A, reg, bayer='GRBG', lut=None):              # registered mean of the green pixels (all pixels without colour filters), other pixels interpolated; lut: brightness of the 256 codes
    N, H, W = A.shape; n = int(np.clip(6e8/(H*W), 48, 256)); ix = np.unique(np.linspace(0, N - 1, n).astype(int)); s = np.zeros((H, W)); w = np.zeros((H, W)); m = np.zeros((H, W), bool)
    for k, c in enumerate(bayer): m[k//2::2, k % 2::2] = c in 'GM'
    for i in ix: d = np.round(reg[i]).astype(int); f = A[i] if lut is None else lut[A[i]]; s += np.roll(np.where(m, f, 0), (-d[1], -d[0]), (0, 1)); w += np.roll(m, (-d[1], -d[0]), (0, 1))
    k = np.ones((3, 3)); return ndi.convolve(s, k)/np.maximum(ndi.convolve(w, k), 1e-9)
def window(img, reg, pix=.1054, lod=5.24, step=16, keep=.8):      # reg (frames, 2: x, y): where the target goes on the sensor
    """window (y0, x0, H, W) around everything brighter than 1.5 % of the target, with room for the light spread by the air (3 arcsec) and the telescope (5.3 lambda/D); None: larger than the sensor"""
    a = ndi.gaussian_filter(img, 2); H, W = a.shape; fine = a - ndi.gaussian_filter(a, 8); nz = 1.4826*np.median(np.abs(fine - np.median(fine))); sky = np.percentile(a, 5) + 1.6*nz; top = float(np.partition(a.reshape(-1), -30)[-30:].mean()); m = a - sky > max(.015*(top - sky), 4*nz); l, n = ndi.label(m)
    if n == 0: return None
    m = l == (1 + np.argmax(ndi.sum(a - sky, l, range(1, n + 1)))); ys, xs = np.where(m); edge = [ys.min() < 4, ys.max() > H - 5, xs.min() < 4, xs.max() > W - 5]
    if (edge[0] and edge[1]) or (edge[2] and edge[3]) or sum(edge) >= 2 and m.sum() > .2*H*W: return None
    margin = int(np.ceil(max(28*.1054/pix, 5.35*lod) - .02)); best = None
    for mg in range(margin, max(int(.35*margin), 6) - 1, -max(2, margin//8)):          # full margins if the target stays on the sensor with them in most frames, smaller ones if not
        o = []; ok = np.ones(len(reg), bool)
        for lo, hi, L, d in ((ys.min(), ys.max(), H, reg[:, 1]), (xs.min(), xs.max(), W, reg[:, 0])):
            n = min(int(np.ceil((hi - lo + 1 + 2*mg)/step))*step, L//step*step); s0 = int(round((lo + hi)/2 - n/2)); c = 2*np.unique(np.clip(np.arange(s0 - n//2 + (hi - lo)//2 + 6, s0 + n//2 - (hi - lo)//2 - 5), 0, L - n)//2) if n - (hi - lo) > 14 else np.array([2*(min(max(s0, 0), L - n)//2)]); c = c if len(c) else np.array([2*(min(max(s0, 0), L - n)//2)]); e = 2*np.round(d/2); f = np.array([((q + e >= 0) & (q + e + n <= L)).mean() for q in c]); g = np.nonzero(f > f.max() - .005)[0]; s = int(c[g[np.argmin(np.abs(c[g] - s0))]]); ok &= (s + e >= 0) & (s + e + n <= L); o += [(s, n)]
        r = [o[0][0], o[1][0], o[0][1], o[1][1]]; best = (ok.mean(), r) if best is None or ok.mean() > best[0] + .03 else best
        if best[0] >= keep: break
    return best[1]
def modes(D, r0=.045): return int(np.clip(round((.2944*(D/r0)**(5/3)/.11)**(1/.866)), 55, 105))          # Zernike modes per frame: what they leave out is .11 rad^2 (55 for .2 m in average air)
def same_night(result, settings='', tel=(0.2, 0.465, 0.1054)):              # what a result of solve.py says about telescope, air and mount; settings: its settings file (only for results that do not name their captures)
    z = np.load(result); n = len(z['tags']); st = sum(z[f'stat_{k}'] for k in range(n))/n; av = np.mean([float(np.mean(z[f'av_{k}'][2:]))**(-3/5) for k in range(n)]); caps = json.loads(str(z['caps'])) if 'caps' in z.files else json.load(open(settings))['captures'] if settings else []
    o = dict(night=dict(source=f'{os.path.basename(result)}: {", ".join(str(t) for t in z["tags"])}', static_nm={str(j + 2): round(float(v)*1e3, 1) for j, v in enumerate(st) if j >= 2 and abs(v) > 5e-4}, r0=round(float(np.mean([float(z[f"r0_{k}"]) for k in range(n)])), 4), layer_r0=round(float(av), 3)))
    if len(z['tau_ms']):              # coherence times: power law through the orders 2-6, the frames say little about the weak high orders
        q, v = z['tau_ms'].T; m = q <= 6; b, a = np.polyfit(np.log(q[m] + 1), np.log(v[m]), 1); o['coherence_ms'] = {str(int(k)): round(float(math.exp(a + b*math.log(k + 1))), 1) for k in q}
    if caps: import aniso; th, wind, _ = aniso.fit_wind(aniso.Layer(*tel, 5000.0), *tel, [c['texp']/1000 for c in caps], [float(np.mean(z[f'av_{k}'][2:])) for k in range(n)]); o['night'].update(layer_r0=round(float(th**-0.6), 3), wind=round(float(wind), 1)); q = min(caps, key=lambda c: c['dt']); o['seeing_capture'] = {k: q[k] for k in ('tag', 'dt', 'texp')}
    if 'white' in z.files: o['white'] = [round(float(v), 3) for v in z['white']]
    return o
def planet_disk(name, when, pix, north=None):          # apparent size of a planet: radius in px, along its axis and across, and the direction of the axis in the picture (north up = east to the left)
    sys.path.append('scripts'); import ephem; g = ephem.geometry(name, when); f, b = 1 - g['flat'], math.radians(g['B_earth']); r = g['ang_radius_arcsec']/pix; p = r*math.hypot(f*math.cos(b), math.sin(b))
    o = dict(radius_px=[round(p, 3), round(r, 3)] if north is not None else round(math.sqrt(p*r), 3), source=f"{name} {when}: {g['ang_radius_arcsec']:.4f} arcsec equatorial radius, latitude of the Earth {g['B_earth']:+.2f}, phase {g['phase']:.2f} deg")
    if north is not None: o['axis_deg'] = round((north - g['pole_PA'] + 90) % 180 - 90, 1)
    return o
def measured(img, opt, middle):       # image scale from the size of the planet's disk -> True, written into opt
    import disksize; sys.path.append('scripts'); import ephem; name, _, when = opt['--planet'].partition('@'); name = name.lower(); when = when or middle; assert when, 'no start time found next to the capture: name it, --planet jupiter@2026-03-05T01:04:38'; g = ephem.geometry(name, when); lod = math.degrees(535e-9/float(opt['--D']))*3600
    if name == 'saturn':          # on the rings
        import edgering, ringsize; gl, _ = edgering.globe_of(name, when, mirror=-1 if opt['--mirrored'] == 'yes' else 1); q = ringsize.scale(img, gl, print); assert q and q[2] < 3 and q[3] < 3, f'the size of the rings is not clear {q}: give --pix (arcsec per px)'
        opt['--pix'] = f'{g["ang_radius_arcsec"]/q[0]:.4g}'; um = rawio.pixel_um(opt.get('path') or '') if opt.get('path') else None; opt['from'] = 'measured on the rings, 1-3 % error: step 2 measures it again on the sharp picture'
        print(f'image scale: the globe of saturn has a radius of {g["ang_radius_arcsec"]:.2f} arcsec at {when} and {q[0]:.2f} px here -> {opt["--pix"]} arcsec per px (misfit {q[2]:.2f} %, halves apart by {2*q[3]:.1f} %)' + (f', f/{um*1e-6/float(opt["--pix"])*206265/float(opt["--D"]):.1f}' if um else '')); return True
    assert g['ang_radius_arcsec'] > 7.6*lod and g['phase'] < 15, f'the image scale cannot be measured on {name} (small disk or broad night side): give --pix (arcsec per px), for example from a capture of Jupiter with the same set-up'
    f, b = 1 - g['flat'], math.radians(g['B_earth']); q = disksize.scale(img, 1 - math.hypot(f*math.cos(b), math.sin(b)), math.radians(g['phase'])); assert q and q[1] < 1.5, f'the size of the disk is not clear {q}: give --pix (arcsec per px)'
    opt['--pix'] = f'{g["ang_radius_arcsec"]/q[0]:.5g}'; opt['from'] = 'measured on the disk'; print(f'image scale: {name} has a radius of {g["ang_radius_arcsec"]:.2f} arcsec at {when} and {q[0]:.2f} px here -> {opt["--pix"]} arcsec per px (misfit {q[1]:.2f} %)' + (f', f/{(rawio.pixel_um(opt["path"]) or 0)*1e-6/float(opt["--pix"])*206265/float(opt["--D"]):.1f} with the pixels of the {rawio.camera_name(opt["path"])}' if opt.get('path') and rawio.pixel_um(opt['path']) else '')); return True
def checklist(caps, opt, src, mir, turn):          # the numbers that everything rests on, where they came from, and what looks odd: wrong notes beside a capture have cost more time than anything else
    D, pix = float(opt['--D']), float(opt['--pix']); lod = math.degrees(535e-9/D)*3600/pix; um = rawio.pixel_um(src); c = caps[0]; W = []; T = sum(q['dt']*q['frames'] for q in caps)/1000
    L = [('telescope', f'{1000*D:.0f} mm, obstruction {opt["--eps"]}', 'given'), ('image scale', f'{pix:.5g} arcsec per px, {lod:.1f} px per lambda/D in green' + (f', f/{um*1e-6/pix*206265/D:.1f} with {um} um pixels' if um else ''), opt.get('from', 'given')),
         ('exposure', ', '.join(sorted({f'{q["texp"]:.2f} ms every {q["dt"]:.2f} ms' for q in caps})), c.pop('from_', '')), ('captures', f'{sum(q["frames"] for q in caps)} frames, {T:.0f} s', ''), ('mirrored', {1: 'no', -1: 'yes', 0: 'not said'}[mir], 'given' if mir else '')]
    if turn: L.append(('north pole', f'{turn["tilt"]:+.0f} +- {turn["about"]:.0f} degrees clockwise from up', turn['source']))
    if um and not 6 < um*1e-6/pix*206265/D < 60: W.append(f'f/{um*1e-6/pix*206265/D:.1f} is unusual for planets: check --D, --pix and the camera ({rawio.camera_name(src)})')
    if lod < 2.6: W.append(f'only {lod:.1f} px per lambda/D: the camera saw less than the telescope can show (4 to 6 are good)')
    if lod > 9: W.append(f'{lod:.1f} px per lambda/D: far more pixels than needed; if --pix is right, everything works but slowly')
    if any(q['texp'] > 60 for q in caps): W.append('exposures longer than some 30 ms average over the air: less detail can be found')
    for q in caps:
        try: s = rawio.cut(q.get('path') or (src if len(caps) == 1 else f'data/{q["tag"]}.npy'))
        except Exception as e: s = ''; print(f'   (overexposure not checked: {type(e).__name__}: {e})')
        if s: W.append(f'{q["tag"]}: {s}')
    if sum(q['frames'] for q in caps) < 1500: W.append('few frames: the noise limit will cost detail')
    print('\nPLEASE CHECK: the result rests on these numbers'); [print(f'   {a:12s} {b}' + (f'   ({c_})' if c_ else '')) for a, b, c_ in L]; [print(f'   ODD: {w}') for w in W]; print()
if __name__ == '__main__':
    if len(sys.argv) < 3 or not any('=' in v and not v.startswith('-') for v in sys.argv[2:]) or {'-h', '--help'} & set(sys.argv): sys.exit(__doc__)
    a = sys.argv[2:]; opt = {'--bayer': '', '--texp': '', '--dt': '', '--filter': '', '--camera': '', '--planet': '', '--north': '', '--mirrored': '', '--D': '', '--eps': '', '--pix': '', '--window': '', '--night': '', '--settings': '', '--gain': '', '--read': '', '--hotfilter': 'on', '--derotate': 'on'}; caps = []; i = 0
    while i < len(a):
        if a[i] in opt: assert i + 1 < len(a), f'{a[i]} needs a value'; opt[a[i]] = a[i + 1]; i += 2
        else: assert '=' in a[i] and not a[i].startswith('--'), f'{a[i]}: neither an option ({" ".join(opt)}) nor tag=capture'; caps.append(a[i].split('=', 1)); i += 1
    mir = {'': 0, 'no': 1, 'n': 1, 'yes': -1, 'y': -1}.get(opt['--mirrored'].lower()); assert mir is not None, '--mirrored yes or no'
    if opt['--planet'] and opt['--derotate'] != 'off' and not mir: sys.exit('is the picture mirrored?  Give --mirrored no (straight through, or an even number of mirrors: Newton, or SCT/refractor without a diagonal) or --mirrored yes (an odd number: SCT or refractor with a star diagonal, or a picture that was flipped).  The frames cannot tell this safely')
    import torch, camera; torch.set_grad_enabled(False); miss = [k for k in ('--D', '--eps') if not opt[k]]; (sys.exit(f'telescope: give {" and ".join(miss)} (--D aperture in m, --eps central obstruction / aperture, 0 for a refractor)') if miss else None); opt['--pix'] = opt['--pix'] or 'auto'; auto = opt['--pix'] == 'auto'; (sys.exit('image scale: give --pix (arcsec per px), or --planet: then it is measured on the disk or on the rings of Saturn (not for Uranus, Neptune)') if auto and not opt['--planet'] else None); (sys.exit('image scale: it cannot be measured on ' + opt['--planet'].split('@')[0].capitalize() + ': give --pix (arcsec per px), for example measured on Jupiter with the same set-up, or 206265 x pixel size / focal length') if auto and opt['--planet'].lower().split('@')[0] in ('uranus', 'neptune') else None); print(f'telescope: {1000*float(opt["--D"]):.0f} mm, obstruction {opt["--eps"]}, ' + ('image scale measured on the planet' if auto else f'{opt["--pix"]} arcsec per px')); bands = {}
    win = [int(v) for v in opt['--window'].split(',')] if opt['--window'] else None; out = []; means = []; first = None
    for tag, src in caps:
        assert os.path.exists(src), f'{src} does not exist'; c = dict(tag=tag, **rawio.settings(src)); path = src; c.pop('pix', None)
        t_ = rawio.textfile(src).get('[file]'); print(f'{tag}: settings of the capture program from {t_}' if t_ else f'{tag}: no text file of the capture program found'); st = os.stat(src); seen = dict(path=os.path.abspath(src), size=st.st_size, time=int(st.st_mtime)); note = f'data/{tag}.source.json'
        if os.path.exists(note) and json.load(open(note)) != seen and any(os.path.exists(f'data/{q}') for q in (f'{tag}.npy', f'{tag}_codes.npy', f'reg_{tag}.npz')): sys.exit(f'{tag}: this tag was used for another capture ({json.load(open(note))["path"]}): choose another tag, or delete data/{tag}.npy, data/{tag}_codes.npy and data/reg_{tag}.npz')
        json.dump(seen, open(note, 'w'))
        if os.path.isdir(src) or src.lower().endswith(('.fit', '.fits')): path = f'data/{tag}.npy'; (print(f'{tag}: converted', rawio.convert(src, path)) if not os.path.exists(path) else None)
        c['from_'] = 'text file of the capture program or file header' if 'texp' in c else 'GUESSED from the time stamps, --texp if you know it'
        if opt['--texp']: c['texp'] = float(opt['--texp']); c['from_'] = 'given'
        if opt['--dt']: c['dt'] = float(opt['--dt'])
        if 'texp' not in c and 'dt' in c: c['texp'] = round(.99*c['dt'], 2); print(f'{tag}: exposure time not found (no text file of the capture program next to the capture): the frames came every {c["dt"]:.2f} ms, {c["texp"]:.2f} ms used; give --texp in ms if the camera waited between the frames')
        assert 'texp' in c, f'{tag}: exposure time not found (no text file of the capture program next to the capture, no time stamps): give --texp in ms'
        if 'dt' not in c: c['dt'] = 1.02*c['texp']; print(f'{tag}: time between frames not found, the camera is taken as running without pauses ({c["dt"]:.2f} ms); otherwise give --dt in ms')
        if c['dt'] < c['texp']: print(f'{tag}: {c["dt"]:.2f} ms between frames is less than the exposure of {c["texp"]:.2f} ms: {1.001*c["texp"]:.2f} ms used'); c['dt'] = 1.001*c['texp']
        if c.get('gaps'): print(f'{tag}: {100*c["gaps"]:.0f} % of the frames came late (dropped frames); usual interval {c["dt"]:.2f} ms')
        if opt['--hotfilter'] == 'off': c['hotfilter'] = False
        f = opt['--filter'] or c.pop('filter', ''); c.pop('filter', None); A = rawio.open_raw(path); named = opt['--bayer'].upper() or rawio.pattern(path, None); named = 'MMMM' if named and named.startswith('M') else named; known = 'SV705C' in c.get('camera', 'SV705C' if 'setting' in c and 'wbs' in c else '') and A.dtype == np.uint8 and 'setting' in c and opt['--camera'] != 'measured'
        if known: c['bayer'] = named or 'GRBG'; camera.pattern(A, c['bayer'])
        else:
            [c.pop(k, None) for k in ('setting', 'wb', 'wbs')]; print(f'{tag}: camera measured on the frames ({A.dtype}):'); path, c['bayer'], c['cam'] = camera.prepare(path, tag, named); q_ = c['cam']
            if opt['--gain']: g_ = float(opt['--gain'])*q_['unit']/q_['gain']['1']; [q_[k].update({a: v*g_ for a, v in q_[k].items()}) for k in ('gain', 'b')]; q_['refined'] = True          # known gain (raw numbers per electron, green or mono)
            if opt['--read']: q_['read_e'] = {a: float(opt['--read']) for a in q_['read_e']}
        assert set(c['bayer']) == {'M'} or sorted(c['bayer']) == list('BGGR'), f'colour pattern {c["bayer"]}: RGGB, BGGR, GRBG, GBRG or mono expected'; mono = c['bayer'] == 'MMMM'; b_ = band(f) if f else None; assert not mono or b_, f'{tag}: a camera without colour filters: name the filter, --filter (for example L, R, IR742 or centre,width in nm)'
        if b_: bands[tag] = b_
        c['path'] = path; rf = f'data/reg_{tag}.npz'
        if not os.path.exists(rf):
            w_ = win
            if win and out:          # the same piece of the target in a later capture: found in single frames, the window follows it
                A0 = rawio.open_raw(out[0][0]['path']); r0 = np.load(f'data/reg_{out[0][0]["tag"]}.npz')['shift'].mean(1); r0 = r0 - r0.mean(0); i0 = len(A0)//2; A1 = rawio.open_raw(path); ds = [rawio.displacement(np.array(A0[i0]), np.array(A1[i])) for i in np.linspace(0, len(A1) - 1, 24).astype(int)]; ds = np.array([d for d in ds if d[2] > .3]); assert len(ds) > 5, f'{tag} does not show the target of the first capture'
                m = np.median(ds[:, :2], 0) + r0[i0, ::-1]; w_ = [int(2*round((win[0] + m[0])/2)), int(2*round((win[1] + m[1])/2)), *win[2:]]; print(f'{tag}: the window lies at {w_[:2]} there (moved by {m[0]:+.0f} {m[1]:+.0f} px, correlation {np.median(ds[:, 2]):.2f})')
            rawio.register(path, rf, w_, c['bayer'])
        A = rawio.open_raw(path); reg = np.load(rf)['shift'].mean(1); assert len(reg) == len(A), f'{rf} belongs to another capture ({len(reg)} positions, {len(A)} frames): choose another name than {tag}, or delete it'; reg = reg - reg.mean(0); c['frames'] = int(A.shape[0]); c.update(middle=rawio.middle(src)) if rawio.middle(src) else None; reach = np.quantile(np.abs(reg), 0.98, axis=0); lut = None if 'cam' not in c else np.r_[0, (np.array(c['cam']['edges'])[1:-1] + np.array(c['cam']['edges'])[2:])/2]; img = mean_green(A, reg, c['bayer'], lut); opt['path'] = path; first = first or (path, reg, lut, c); auto = auto and not measured(img, opt, rawio.middle(src)); lc = bands.get(tag, [535])[0]; w = window(img, reg, float(opt['--pix']), lc*1e-9/float(opt['--D'])/math.radians(float(opt['--pix'])/3600)); c.update(cam=camera.refine(path, reg, w, c['bayer'], c['cam'])) if 'cam' in c and c['cam'].get('clipped') and w else None; means.append(img); out.append((c, w)); print(f'{tag}: {A.shape[0]} frames of {A.shape[2]} x {A.shape[1]}, moves up to {reach[0]:.0f} x {reach[1]:.0f} px; window {w if w else "larger than the sensor"}')
    # captures are aligned to the first one by solve.py: its window counts
    w = win or out[0][1]; assert w is not None, 'the object is larger than the sensor: name a piece of it with --window y0,x0,H,W'
    night = same_night(opt['--night'], opt['--settings'], [float(opt[v]) for v in ('--D', '--eps', '--pix')]) if opt['--night'] else {}
    faint_moons = lambda: __import__('faint').MOONS
    if opt['--planet']:
        name, _, when = opt['--planet'].partition('@'); assert when or 'middle' in out[0][0], 'no start time found next to the capture: name it, --planet uranus@2026-11-21T02:15:00'
        name = name.lower(); when = when or out[0][0]['middle']; nor = float(opt['--north']) if opt['--north'] else None; sys.path.append('scripts'); import ephem; geo = ephem.geometry(name, when); lod_ = math.degrees(535e-9/float(opt['--D']))*3600; small = geo['ang_radius_arcsec'] < 7.6*lod_ and geo['ang_radius_arcsec']*(1 - math.cos(math.radians(geo['phase']))) < .06*lod_          # small and fully lit
        if name != 'saturn' and geo['ang_radius_arcsec'] > 7.6*lod_ and geo['phase'] < 15 and out[0][1] and not opt['--window']:          # is the pixel scale right?
            import disksize; f_, b_ = 1 - geo['flat'], math.radians(geo['B_earth']); q = disksize.check(means[0], geo['ang_radius_arcsec']/float(opt['--pix']), 1 - math.hypot(f_*math.cos(b_), math.sin(b_)), math.radians(geo['phase']))
            if q: print(f'size of {name} on the sensor against its size in the sky: ' + (f'WARNING: {opt["--pix"]} arcsec per px does not fit (areas wrong by {q[0]:.1f} %), {float(opt["--pix"])/q[2]:.4f} fits better ({q[1]:.1f} %); check --pix' if abs(q[2] - 1) > .03 and q[0] > 3*q[1] + .5 else f'{opt["--pix"]} arcsec per px fits (areas to {q[0]:.1f} %)'))
        turn = {}; mir = mir or 1
        if opt['--derotate'] != 'off':          # which way is north?  Roughly here, exactly in solve.py
            import orient; p_, r_, l_, c_ = first; T_ = max(q['dt']*q['frames']/1000 for q, _ in out); T_ = max(T_, max(q.get('start', 0.) + q['dt']*q['frames']/1000 for q, _ in out) - min(q.get('start', 0.) for q, _ in out)); way, shows = orient.need(name, when, float(opt['--pix']), float(opt['--D']), T_)
            q = orient.find(rawio.open_raw(p_), r_, c_['bayer'], c_['dt'], name, when, float(opt['--pix']), float(opt['--D']), mir, None if nor is None else nor - mir*geo['pole_PA'], l_, ask_moons=way > shows or small)
            if q.get('tilt') is not None: turn = dict(tilt=round(q['tilt'], 1), about=round(q['error'], 1), source=q['source']); nor = q['tilt'] + geo['pole_PA'] if small else nor; print(f'north pole of {name}: about {q["tilt"]:+.0f} +- {q["error"]:.0f} degrees clockwise from up, celestial north {orient.wr(q["tilt"] + mir*geo["pole_PA"]):+.0f} (from: {q["source"]}); solve.py tunes it on the frames')
            elif 'why' not in q: print(f'north pole of {name}: {q["source"]}')
            elif way > shows: sys.exit(f'WHICH WAY IS NORTH?  The program could not find it: {q["why"]}.  {name.capitalize()} turns by {way:.0f} px during the capture, enough to blur the finest detail.  Give a rough direction of celestial north in the picture, degrees clockwise from up: --north 0 (up), 90 (right), 180 (down), 270 (left).  30 degrees are good enough, it is fine-tuned later.  Or --derotate off.  The steps done so far are kept')
            else: print(f'direction of north: not found ({q["why"]}), and not needed: {name} turns by {way:.1f} px during the capture, {shows:.1f} px would show')
        if small: night['disk'] = planet_disk(name, when, float(opt['--pix']), nor); print('size of the planet:', night['disk'])          # large planets show enough detail to find the blur themselves
        if opt['--derotate'] != 'off' and name: night['derotate'] = dict(planet=name, utc=when, mirror=mir, **turn)
        if opt['--derotate'] != 'off' and name and name in faint_moons():          # satellites and their shadows move differently from the clouds: their ways come from the ephemeris
            import transits; c_ = out[0][0]; lo_ = min(q.get('start', 0.) for q, _ in out); hi_ = max(q.get('start', 0.) + q['dt']*q['frames']/1000 for q, _ in out); m_ = c_.get('start', 0.) + c_['dt']*c_['frames']/2000
            try: night['derotate']['moons'] = [q for q in transits.tracks(name, when, m_ - lo_, hi_ - m_) if q['size'] > .02]; print('\n'.join(transits.say(night['derotate']['moons'], hi_ - lo_)) or f'no satellite or shadow in front of {name}')
            except (OSError, AssertionError) as e: print(f'WARNING: no answer from JPL Horizons ({e}): if a satellite or a shadow crosses {name}, it will be blurred.  Do this step again with the internet')
        if opt['--derotate'] != 'off' and name: print('the picture will be derotated:' if turn or name == 'saturn' else 'no derotation unless solve.py finds the direction:', {k: v for k, v in night['derotate'].items() if k != 'moons'})
    b_ = {tuple(v) for v in bands.values()}; assert len(b_) < 2, f'captures through different filters: one settings file per filter ({bands})'; assert len({c['bayer'] == 'MMMM' for c, _ in out}) == 1, 'cameras with and without colour filters: one settings file each'
    b_ = {} if not b_ else dict(band=list(next(iter(b_)))) if out[0][0]['bayer'] == 'MMMM' else dict(band=list(next(iter(b_))), bands={k: list(next(iter(b_))) for k in '012'})
    checklist([c for c, _ in out], opt, caps[0][1], mir, night.get('derotate', {}) if night.get('derotate', {}).get('tilt') is not None else None); [c.pop('from_', None) for c, _ in out]
    cfg = dict(telescope=dict(D=float(opt['--D']), eps=float(opt['--eps']), pix=float(opt['--pix']), **b_), crop=w, **({'extended': True} if out[0][1] is None else {}), J=modes(float(opt['--D'])), r0=0.045, captures=[c for c, _ in out], **night); f = f'scripts/fast/{sys.argv[1]}.json'; old = [c['tag'] for c in json.load(open(f)).get('captures', [])] if os.path.exists(f) else None; (sys.exit(f'{f} exists already, for other captures ({", ".join(old)}): choose another name than {sys.argv[1]}') if old is not None and old != [c['tag'] for c, _ in out] else None); json.dump(cfg, open(f, 'w'), indent=1); print(f'wrote {f}: ' + json.dumps({k: v for k, v in cfg.items() if k != 'captures'}))
