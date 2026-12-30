"""beside: satellites anywhere on the sensor, also far outside the window in which the planet is solved.  Started by solve.py itself after every planet (SATS=0: not), so nothing has to be known in advance.
  1. search   the whole frames are added in stretches of time, the planet's glow is taken off, and the stretches are added along every possible straight way ("synthetic tracking"): all speeds up to VMAX in every
              direction.  Counts: signal/noise SURE, both halves of the frames alike, sharper than nothing the sensor itself has (a hot pixel stays on the sensor, a satellite moves with the sky)
  2. names    from JPL Horizons, if there is internet and north is known (faint.py; sent: the numbers of the satellites and the time).  A satellite without a name is kept as well.  faint.py then looks along the known ways for fainter ones
  3. picture  a satellite outside the planet's window with at least LIGHT electrons per frame gets a small window of its own, cut from the raw frames and registered on itself: that removes its way beside the planet
              and the wobble of the air at its place, which is not that of the planet.  It is solved with the telescope's errors as the planet has shown them ("same": same frames, same telescope); the wavefront
              of every frame is its own, because the air differs over such a distance.  Fainter ones are only listed: a single frame does not show where they are
render.py draws them with the same noise budget and puts them into the file of the planet's picture (block SATS); post.py shows them at their place for the middle of the capture.  Between the windows nothing was solved: the level of the sky at the edge of the planet's window
A planet that wanders over the sensor (no or poor tracking): the canvas grows with it, every place counts with the frames that saw it, and the window of a satellite goes along with it (faint.Wide)
usage: beside.py RUN SETTINGS.json [--search]      writes data/beside_RUN.json, data/fast_RUN-1.npz ..      --search: only look
Chosen by hand: VMAX, SURE (1.5 more below 50 electrons per frame), CLEAR, LIGHT, FEW (frames without a break), room for the blur around a satellite (ROOM)"""
import sys, os, json, math, time, subprocess, numpy as np
CLEAR = 4.; FEW = 1000; VMAX, SURE, LIGHT, ROOM = .4, 8., 500., 3.5          # arcsec per minute (fastest: Io .3, Phobos .35 near opposition); signal/noise; electrons per frame; arcsec
def search(run, cfg, log=print):
    import torch, faint; from scipy import ndimage as ndi; torch.set_grad_enabled(False); dev = 'cuda'; import memory, rawio; memory.limit(); caps = [dict(c) for c in cfg['captures']]; T_ = cfg['telescope']; pix = T_['pix']
    for c in caps: c['N'] = c.get('N') or c.get('frames') or len(rawio.open_raw(c.get('path') or f'data/{c["tag"]}.npy'))
    ends = [(c.get('start', 0.), c.get('start', 0.) + c['N']*c['dt']/1000) for c in caps]; lo, hi = min(e[0] for e in ends), max(e[1] for e in ends); Z = np.load(f'data/fast_{run}.npz', allow_pickle=True) if os.path.exists(f'data/fast_{run}.npz') else {}; mo = json.loads(str(Z['motion'])) if 'motion' in Z else {}; tref = mo.get('tref', (lo + hi)/2)
    s = faint.Wide(caps, tref, 1., log=log); H, W = s.H, s.W; far = ndi.distance_transform_edt(~s.on); sig = [max(q/pix, 1.) for q in (.2, .4, .7)]; Hf, Wf = [int(ndi_len(n + 64)) for n in (H, W)]
    ky = torch.fft.fftfreq(Hf, device=dev)[:, None]; kx = torch.fft.rfftfreq(Wf, device=dev)[None]; D = [np.array(c) - s.c0 for _, _, _, _, c, _ in s.L]; t = np.array([q[1] for q in s.L])/60; tm = float(np.median(t)); hh = np.array([q[0] for q in s.L]); kk = torch.as_tensor(np.array([q[3] for q in s.L]), device=dev); k0 = (kk.float().mean(0) >= (faint.SEEN if s.wander else 1.)).cpu().numpy(); ok = torch.as_tensor(ndi.binary_erosion(k0, iterations=int(3*sig[-1])) & (far > 1.5/pix), device=dev)
    A_ = [torch.as_tensor(np.where(k0 & q[3], q[2], 0).astype(np.float32), device=dev) for q in s.L]; spec = lambda a, d: torch.fft.rfft2(a, s=(Hf, Wf))*torch.exp(2j*math.pi*(ky*d[0] + kx*d[1])); F = torch.stack([spec(a, d) for a, d in zip(A_, D)]); G = [torch.exp(-2*math.pi**2*g*g*(ky**2 + kx**2)) - torch.exp(-2*math.pi**2*9*g*g*(ky**2 + kx**2)) for g in sig]          # light minus its wider surroundings
    span = float(t.max() - t.min()); step = max(1.*sig[0]/max(span, 1e-3), 2*VMAX/pix/60); n = int(math.ceil(1.25*VMAX/pix/step)); way = [(a*step, b*step) for a in range(-n, n + 1) for b in range(-n, n + 1) if math.hypot(a, b) <= n + .01] if span > 0 else [(0., 0.)]; B = max(int(4./pix), 24); best = torch.zeros(len(sig), H, W, device=dev); arg = torch.zeros(len(sig), H, W, dtype=torch.long, device=dev); t0 = time.time()
    ring = torch.as_tensor(np.clip(far*pix/.4, 0, 400).astype(np.int64), device=dev)          # distance from the planet's outline in steps of .4 arcsec
    def level(I):          # noise beside a place: the larger of the spread at the same distance from the planet and of that in the block around it (a satellite fills little of either)
        mad = lambda q: 1.4826*(q - q.nanmedian(-1, keepdim=True)[0]).abs().nanmedian(-1)[0]; cut = lambda a: a[:H//B*B, :W//B*B].reshape(H//B, B, W//B, B).permute(0, 2, 1, 3).reshape(H//B, W//B, -1); m = cut(ok); v = mad(torch.where(m, cut(I), torch.nan)); g = v[torch.isfinite(v)].median(); v = torch.where(torch.isfinite(v) & (m.float().mean(-1) > .3), v, 0.); v = torch.nn.functional.interpolate(v[None, None], size=(H, W), mode='bilinear')[0, 0]
        o = torch.zeros(401, device=dev); u = ring[ok]; p = I[ok]
        for k in u.unique().tolist(): q = p[(u - k).abs() <= 1]; o[k] = mad(q[None])[0] if len(q) > 200 else 0.
        return torch.maximum(torch.maximum(v, o[ring]), .5*g)
    def add(v, use, j): p = torch.as_tensor((t - tm)[use], device=dev, dtype=torch.float32)[:, None, None]; return torch.fft.irfft2((F[torch.as_tensor(use, device=dev)]*torch.exp(2j*math.pi*p*(ky*v[0] + kx*v[1]))).sum(0)*G[j], s=(Hf, Wf))[:H, :W]/(kk[torch.as_tensor(use, device=dev)].sum(0).clamp(min=1) if s.wander else int(use.sum()))
    every = np.ones(len(t), bool); N0 = [level(add((0., 0.), every, j)) for j in range(len(sig))]
    for i, v in enumerate(way):
        for j in range(len(sig)): z = torch.where(ok, add(v, every, j)/N0[j], 0.); m = z > best[j]; best[j] = torch.where(m, z, best[j]); arg[j] = torch.where(m, i, arg[j])
    z, jj = best.max(0); z = z.cpu().numpy(); out = []; peak = (z == ndi.maximum_filter(z, int(2/pix) | 1)) & (z > SURE); raw = ndi.gaussian_filter(sum(np.where(q[3], q[2], 0.) for q in s.L)/len(s.L), 1.); own = sensor(caps[0], H, W)
    amp = (torch.stack(N0).gather(0, jj[None])[0]*best.max(0)[0]).cpu().numpy(); peak = (amp == ndi.maximum_filter(np.where(z > SURE, amp, 0), int(2/pix) | 1)) & (z > SURE)          # brightest first: in a clipped black sky the noise is almost 0, and a ghost can have the higher signal/noise
    for y, x in sorted(zip(*np.nonzero(peak)), key=lambda p: -amp[p])[:200]:
        j = int(jj[y, x]); v = way[int(arg[j, y, x])]; Q = [add(v, hh == h, j)[y, x].item() for h in (0, 1)]; m = sum(Q)/2
        if m <= 0 or min(Q) < .7*m or m < .7*SURE*N0[j][y, x].item(): continue          # one half only: a passing object, a cosmic ray; or what a brighter one that is taken out by now had left here
        I = add(v, every, j); zz = float(I[y, x]/level(I)[y, x]); I = I.cpu().numpy()          # against the noise at its own speed
        if zz < SURE or math.hypot(*v)*pix > VMAX: continue          # strongest at the end of the range of speeds: a remainder of the planet's glow, not a body
        a = I[y - 1:y + 2, x - 1:x + 2]; dy, dx = [float(np.clip((p - q)/(2*(2*a[1, 1] - p - q)), -.5, .5)) for q, p in ((a[0, 1], a[2, 1]), (a[1, 0], a[1, 2]))]
        yy, xx = np.indices((H, W)); r = np.hypot(yy - y, xx - x)*pix; M = torch.fft.irfft2((F*torch.exp(2j*math.pi*torch.as_tensor(t - tm, device=dev, dtype=torch.float32)[:, None, None]*(ky*v[0] + kx*v[1]))).sum(0), s=(Hf, Wf))[:H, :W].div(kk.sum(0).clamp(min=1)).cpu().numpy(); ap = min(2.3, (min(y, x, H - 1 - y, W - 1 - x) - 2)*pix); share = float((M[r < ap] - np.median(M[(r > ap) & (r < ap + .7)])).sum())
        sharp = lambda A, p: float(A[p] - np.median(A[max(p[0] - 3, 0):p[0] + 4, max(p[1] - 3, 0):p[1] + 4]))
        if own is not None and not s.wander and min(y - s.P[0], x - s.P[1]) > 4:          # (if the planet wandered, what stays on the sensor is smeared out along its way by itself)
                     # the plain mean of the sensor, without following the sky: sharper there, and it belongs to the sensor
            b, a_ = own[y - s.P[0] - 4:y - s.P[0] + 5, x - s.P[1] - 4:x - s.P[1] + 5], M[y - 4:y + 5, x - 4:x + 5]
            if b.shape == a_.shape and b.max() - np.median(b) > 1.5*s.tot_e*s.g*(a_.max() - np.median(a_)): continue
        cy, cx = [y + 3.2*ap/pix*np.sin(np.arange(12)*math.pi/6), x + 3.2*ap/pix*np.cos(np.arange(12)*math.pi/6)]; E_ = [float((M[q < ap] - np.median(M[(q > ap) & (q < ap + .7)])).sum()) for u, v_ in zip(cy, cx) if ap/pix + 3 < u < H - ap/pix - 3 and ap/pix + 3 < v_ < W - ap/pix - 3 for q in [np.hypot(yy - u, xx - v_)*pix]]
        if share*s.tot_e < min(50., CLEAR*faint.clean(np.array(E_))*s.tot_e if len(E_) > 5 else 50.) or share*s.tot_e < 50 and zz < SURE + 1.5: continue          # no light of its own, measured against the same sum at places around it; a very faint one must stand out more (a false one at 8.6 beside Neptune, sky clipped at black)
        q = dict(at=[y + dy, x + dx], v=[float(v[0]), float(v[1])], z=zz, halves=Q, light=share*s.tot_e, share=share); q['y'], q['x'] = y + dy + v[0]*(0 - tm), x + dx + v[1]*(0 - tm); out.append(q)          # place at the middle of the capture, on the sensor with its border
        if len(out) >= 12: break
        gy, gx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')          # taken out of every stretch: along its way it leaves ghosts at other speeds
        for i, (a, d) in enumerate(zip(A_, D)): rr = torch.hypot(gy - (y + dy + v[0]*(t[i] - tm) + d[0]), gx - (x + dx + v[1]*(t[i] - tm) + d[1]))*pix; a[rr < 2.] = a[(rr >= 2.) & (rr < 2.6)].median() if ((rr >= 2.) & (rr < 2.6)).any() else 0.; F[i] = spec(a, d)
    log(f'whole sensor, {len(way)} ways of up to {VMAX} arcsec/min tried: {len(out)} bright object(s) beside the planet [{time.time() - t0:.0f}s]'); c0 = np.array(s.c0); return out, s, dict(tref=tref, pix=pix, centre=[float(v) for v in c0 - s.P], border=list(s.P), motion=mo, span=[lo, hi], caps=caps)
def ndi_len(n):
    from scipy.fft import next_fast_len; return next_fast_len(n, True)
def sensor(c, H, W):
    try: import rawio; A = rawio.open_raw(c.get('path') or f'data/{c["tag"]}.npy'); return np.mean([np.asarray(A[i], np.float32) for i in np.linspace(0, len(A) - 1, min(300, len(A))).astype(int)], 0)
    except (OSError, MemoryError): return None
def names(out, I, cfg, log=print):          # known satellites at the places found
    import faint, datetime as dt; sys.path.append('scripts'); fits_ = lambda o, m: m['mag'] is None or abs(E['planet']['mag'] - 2.5*math.log10(max(o['share'], 1e-12)) - m['mag']) < 2.          # as bright as it should be
    q = dict(cfg.get('derotate') or {}, **I['motion']); c = I['caps'][0]; planet = q.get('planet')
    if not planet or not (q.get('utc') or c.get('middle')): return log('   no names: planet or time not given')
    try:
        import ephem; mid = c.get('start', 0.) + c['N']*c['dt']/2000; t0 = dt.datetime.fromisoformat(q.get('utc') or c['middle']) + dt.timedelta(seconds=I['tref'] - mid); mir = q.get('mirror') or 1; north = q['north'] if q.get('north') is not None else q['tilt'] + mir*ephem.geometry(planet, t0.isoformat())['pole_PA'] if q.get('tilt') is not None else None
        if north is None: return log('   no names: the direction of north is not known')
        E = faint.ephemeris(planet, t0 + dt.timedelta(seconds=I['span'][0] - I['tref']), t0 + dt.timedelta(seconds=I['span'][1] - I['tref']), log)
    except (SystemExit, Exception) as e: return log(f'   no names: {str(e)[:150]}')
    for m in sorted([m for m in E['moons'] if not m.get('dark')], key=lambda q: 99. if q['mag'] is None else q['mag']):          # bright ones first; every object gets one name
        w = faint.Way(m, E['start'], t0, I['pix'], north, mir); p = np.array(w(0.)) + np.array(I['centre']) + I['border']; d = [99. if o.get('name') or not fits_(o, m) else math.hypot(o['y'] - p[0], o['x'] - p[1])*I['pix'] for o in out]
        if d and min(d) < (5. if m['mag'] is not None and m['mag'] < 9 else 2.):          # a slow clock of the computer moves a bright one
            o = out[int(np.argmin(d))]; o.update(name=m['name'], mag=m['mag'], beside=min(d), sky=[float(v)*I['pix'] for v in w(0.)])
    k = [(a, b) for i, a in enumerate(out) for b in out[:i] if a.get('sky') and b.get('sky') and min(a['z'], b['z']) > 20 and math.dist((a['y'], a['x']), (b['y'], b['x'])) > 100]          # two known satellites are the best ruler there is: their distance does not depend on limb, rings, north or the planet's place
    if k: a, b = max(k, key=lambda v: math.dist(v[0]['sky'], v[1]['sky'])); px = math.dist((a['y'], a['x']), (b['y'], b['x'])); s = math.dist(a['sky'], b['sky'])/px; now = I['pix']/float((I.get('motion') or {}).get('size') or q.get('size') or 1.); log(f'   image scale from the distance of {a["name"]} and {b["name"]}: {s:.5g} arcsec per px (+-{50/px:.2f} %); the solution used {now:.5g}, {100*(now/s - 1):+.2f} %' + ('  -> step 1 again with --pix {:.5g} would be more exact'.format(s) if abs(now/s - 1) > max(.01, 1.5/px) else ''))
def cut(run, k, o, cfg, I, s, log=print):          # own frames of a satellite -> settings of its solution
    import rawio; pix = I['pix']; S = int(math.ceil((2*ROOM + 1.)/pix/16))*16; caps = []; made = []
    for c in I['caps']:
        path = c.get('path') or f'data/{c["tag"]}.npy'; A = rawio.open_raw(path); N, H, W = A.shape; r = np.load(f'data/reg_{c["tag"]}.npz')['shift'].mean(1)[:N]; ce = r.mean(0); d = (r - ce)[:, ::-1]; t = ((c.get('start', 0.) + np.arange(N)*c['dt']/1000) - I['tref'])/60
        near = [q for q in s.L if c.get('start', 0.) - I['tref'] <= q[1] <= c.get('start', 0.) - I['tref'] + N*c['dt']/1000] or s.L; off = np.mean([np.array(q[4]) for q in near], 0) - s.c0; p = np.array([o['y'], o['x']]) - s.P + off + t[:, None]*np.array(o['v']) + d; lo, hi = np.percentile(p, .5, 0), np.percentile(p, 99.5, 0); m = 8; a = [int(max(v - S/2 - m, 0))//2*2 for v in lo]; b = [int(min(v + S/2 + m, n))//2*2 for v, n in zip(hi, (H, W))]; f = f'data/{run}-{k}_{c["tag"]}.npy'; i0, i1, at = 0, N, None
        if s.wander:          # the window goes along with the satellite (by whole color cells), through the longest time without a break in which it lies on the sensor
            z = S//2 + 2*m; at = np.round((p - z)/2).astype(int)*2; on = ((at >= 0) & (at + 2*z <= (H, W))).all(1); e = np.flatnonzero(np.diff(np.r_[0, on, 0])); i0, i1 = map(int, max(zip(e[::2], e[1::2]), key=lambda q: q[1] - q[0], default=(0, 0))); a, b = (0, 0), (2*z, 2*z)
            if i1 - i0 < FEW: log(f'   on the sensor in only {i1 - i0} frames without a break'); return None, made
        if min(b[0] - a[0], b[1] - a[1]) < 48: return None, made
        M = np.lib.format.open_memmap(f, 'w+', A.dtype, (i1 - i0, b[0] - a[0], b[1] - a[1])); made.append(f); n_ = max(1, int(2e8/(H*W)))
        if at is None:
            for i in range(0, N, n_): M[i:i + n_] = A[i:i + n_, a[0]:b[0], a[1]:b[1]]
        else:
            for i in range(i0, i1): M[i - i0] = A[i, at[i][0]:at[i][0] + b[0], at[i][1]:at[i][1] + b[1]]
        M.flush(); del M; g = f'{run}-{k}_{c["tag"]}'; rawio.register(f, f'data/reg_{g}.npz', None, c.get('bayer', 'GRBG'), log=log); made.append(f'data/reg_{g}.npz'); caps.append(dict({q: v for q, v in c.items() if q not in ('crop', 'N')}, tag=g, path=f, **(dict(start=c.get('start', 0.) + i0*c['dt']/1000, frames=int(i1 - i0)) if s.wander else {}))); size = [b[i] - a[i] for i in (0, 1)] if not caps[1:] else [min(size[i], b[i] - a[i]) for i in (0, 1)]
    w = [min(S, v - 2*m)//16*16 for v in size]; new = {q: v for q, v in cfg.items() if q not in ('derotate', 'disk', 'night', 'seeing_capture', 'given')}; import newtarget; T_ = cfg['telescope']; n = newtarget.same_night(f'data/fast_{run}.npz', '', (T_['D'], T_['eps'], pix)); n.pop('seeing_capture', None); new.update(n, crop=[(size[0] - w[0])//4*2, (size[1] - w[1])//4*2, *w], captures=caps, given=True, same=True); return new, made
def solved(run, k, cfg, log=print):          # own process: the guard of solve.py sees that only the frames of this satellite are read
    f = f'data/{run}-{k}.json'; json.dump(cfg, open(f, 'w'), indent=1); L = f'{run}-{k}'; t0 = time.time(); r = subprocess.run([sys.executable, '-u', 'scripts/fast/solve.py', f, L], env=dict(os.environ, SATS='0', ADVICE='0', CONTRAST='0'), stdout=open(f'data/{L}.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode or not os.path.exists(f'data/fast_{L}.npz'): log(f'   WARNING: the solution of this satellite failed, see data/{L}.log'); return False
    log(f'   solved in {time.time() - t0:.0f}s (data/{L}.log)'); return True
def main(a):
    import gc; run, f = a[0], a[1]; cfg = json.load(open(f)); log = lambda *v: print(*v, flush=True); out, s, I = search(run, cfg, log); names(out, I, cfg, log); y0, x0, H, W = cfg['crop']; pix = I['pix']; res = []; done = f'data/beside_{run}.json'
    for k, o in enumerate(out, 1):
        o['sensor'] = [o['y'] - s.P[0], o['x'] - s.P[1]]; y, x = o['sensor']; o['inside'] = bool(y0 + 1/pix < y < y0 + H - 1/pix and x0 + 1/pix < x < x0 + W - 1/pix); n = o.get('name') or f'object {k}'; o['label'] = None; log(f'   {n}' + (f' (magnitude {o["mag"]:.1f})' if o.get('mag') else '') + f': row {y:.0f}, column {x:.0f} of the sensor, {math.hypot(y - I["centre"][0], x - I["centre"][1])*pix:.1f} arcsec from the planet, moves {o["v"][1]*pix:+.2f} right {o["v"][0]*pix:+.2f} down arcsec/min, signal/noise {o["z"]:.0f}, {o["light"]:.0f} electrons per frame  -> ' + ('inside the window of the planet' if o['inside'] else 'own window' if o['light'] >= LIGHT else 'too faint for a window of its own: listed only'))
        if o['inside'] or o['light'] < LIGHT or '--search' in a: continue
        c, made = cut(run, k, o, cfg, I, s, log)
        if c is None: log('   too close to the edge of the sensor'); continue
        res.append((k, o, c, made))
    del s; gc.collect(); import torch; torch.cuda.empty_cache()
    for k, o, c, made in res:
        if solved(run, k, c, log): o['label'] = f'{run}-{k}'
        for q in made: os.remove(q)          # copies of parts of the capture and their positions
    json.dump(dict(run=run, tref=I['tref'], pix=pix, window=[y0, x0, H, W], objects=out), open(done, 'w'), indent=1); log(f'wrote {done}')
    if '--search' not in a and I['motion'].get('planet') and os.path.exists(f'data/slots_{run}.npz'):          # fainter ones, along their known ways
        sys.stdout.flush(); os.execv(sys.executable, [sys.executable, '-u', 'scripts/fast/faint.py', run, '--wide'])          # in place of this process: its memory is free
def of(run):          # satellites with a picture of their own that belong to a run (or to its version corrected by aberr.py)
    f = next((f'data/beside_{r}.json' for r in (run, run.removesuffix('_c')) if os.path.exists(f'data/beside_{r}.json')), None); return [o for o in json.load(open(f))['objects'] if o['label'] and not o.get('off') and os.path.exists(f'data/fast_{o["label"]}.npz')] if f else [], (json.load(open(f)) if f else None)
def join(name, budget, L, J):          # the satellites' pictures into the file of the planet's picture
    from astropy.io import fits; from scipy import ndimage as ndi; f = f'out/s15/{name}_n{budget:g}_fine.fits'; T = []; y0, x0, H, W = J['window']
    with fits.open(f, mode='readonly', memmap=False) as h: B = [q.copy() for q in h if q.name != 'SATS']
    F = B[0].data.shape[1]/H
    for o in L:
        a = fits.getdata(f'out/s15/{name}-{o["label"]}_n{budget:g}_fine.fits').astype(np.float64); g = ndi.gaussian_filter(a[1], F/2); m = g > .3*np.sort(g.ravel())[-int(F*F*4)]; l, n = ndi.label(m); m = l == l[np.unravel_index(np.argmax(g*m), g.shape)]; cy, cx = ndi.center_of_mass(np.where(m, g, 0)); yy, xx = np.indices(g.shape); r = np.hypot(yy - cy, xx - cx); edge = r > .4*min(a.shape[1:]); sky = np.array([np.median(q[edge]) for q in a])          # what is left of the sky in the small window is no light of the satellite
        T.append((a - sky[:, None, None], dict(name=o.get('name') or 'satellite', y=float((o['sensor'][0] - y0 + .5)*F - .5 - cy), x=float((o['sensor'][1] - x0 + .5)*F - .5 - cx), cy=float(cy), cx=float(cx), r=float(math.sqrt(m.sum()/math.pi)), arcsec=float(F/J['pix']))))
    if not T: B[0].header.remove('PD_SATS', ignore_missing=True); fits.HDUList(B).writeto(f, overwrite=True); return f          # all switched off (results.py)
    n = max(max(q.shape[1:]) for q, _ in T); C = np.zeros((len(T), 3, n, n), np.float32)
    for i, (q, d) in enumerate(T): C[i, :, :q.shape[1], :q.shape[2]] = q; d['size'] = list(q.shape[1:])
    B[0].header['PD_SATS'] = (json.dumps([d for _, d in T]), 'satellites (JSON)'); B.append(fits.ImageHDU(C, name='SATS')); fits.HDUList(B).writeto(f, overwrite=True); return f
def paste(V, sats, F_=None):          # V: planet's picture (3, H, W), linear -> larger picture with the satellites at their places, (top, left) added
    H, W = V.shape[1:]; box = [(int(round(d['y'])), int(round(d['x'])), *d['size'], d, q) for d, q in sats]; lo = [min(0, *[int(b[i] + b[4][c] - .5*min(b[2:4])) for b in box]) for i, c in ((0, 'cy'), (1, 'cx'))]; hi = [max(n, *[int(b[i] + b[4][c] + .5*min(b[2:4])) for b in box]) for i, c, n in ((0, 'cy', H), (1, 'cx', W))]; e = 8; rim = np.concatenate([V[:, :e].reshape(len(V), -1), V[:, -e:].reshape(len(V), -1), V[:, :, :e].reshape(len(V), -1), V[:, :, -e:].reshape(len(V), -1)], 1); sky = np.median(rim, 1)[:, None, None].astype(V.dtype); o = np.broadcast_to(sky, (V.shape[0], hi[0] - lo[0], hi[1] - lo[1])).copy(); o[:, -lo[0]:-lo[0] + H, -lo[1]:-lo[1] + W] = V
    for y, x, h, w, d, q in box:
        yy, xx = np.indices((h, w)); r = np.hypot(yy - d['cy'], xx - d['cx']); t = np.clip((d['r'] + .9*d['arcsec'] - r)/(.6*d['arcsec']), 0, 1)*(np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) > 0); t = t*t*(3 - 2*t);          # the faint glow left further out is not real
        a = [max(lo[0] - y, 0), max(lo[1] - x, 0)]; b = [min(h, hi[0] - y), min(w, hi[1] - x)]; c = (slice(a[0], b[0]), slice(a[1], b[1])); g = (slice(None), slice(y - lo[0] + a[0], y - lo[0] + b[0]), slice(x - lo[1] + a[1], x - lo[1] + b[1])); o[g] = o[g]*(1 - t[c]) + ((q[:V.shape[0], :h, :w] + sky)*t)[(slice(None), *c)]
    return o, (-lo[0], -lo[1])
if __name__ == '__main__': main(sys.argv[1:]) if len(sys.argv) > 2 else print(__doc__)
