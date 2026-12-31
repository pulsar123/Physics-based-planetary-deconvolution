"""moonchain: full-frame Moon (or any target that fills the sensor), raw captures -> finished picture out/final_moon_full_NAME_asinh.png.  One step after another, time of every step in data/chain_NAME.txt; started again after a
stop, finished steps are skipped (delete the list to start afresh).  Nothing about the captures has to be typed in: main capture = the one with most frames; place of the pictures on each other and usable area from the shifts that
stack.py measured; reference patch = the piece with most detail; telescope's aberrations, seeing, blur of the stack from that patch, solved from the same frames.
A list that belongs to other captures or another telescope is not continued (message); fresh=1 begins again.
usage: moonchain.py NAME --D 0.2 --eps 0.465 --pix 0.105 [ref=data/fast_X.npz r0=cm,cm..] [patch=y,x,H,W] [mosaic options, e.g. share=.4 rounds=2] [newtarget options: --filter --texp ...] tag=capture [tag=capture ...]
  ref: earlier solution of the same telescope and night: its aberrations are taken over and the start stage (15 min) is saved; r0: seeing of the captures in the order given, default: from ref
       Better: the telescope as a planet of the same night showed it, turned by the angle of the camera (turned.py makes the file); the Moon alone can give a wrong telescope
  patch: reference patch (px of the main capture's mean frame), default: chosen from the stack
Limits (said with a message, not found out by a bad picture): colour camera with a Bayer pattern and 8 bits; lambda/D between 4.4 and 8.3 px of the sensor"""
import sys, os, json, math, time, subprocess, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); os.chdir(ROOT); sys.path[:0] = ['scripts/fast', 'scripts']
import rawio, report
BAND = 535e-9
def rectangle(m):          # largest rectangle of ones: y, x, h, w
    best = (0, 0, 0, 0, 0); H = np.zeros(m.shape[1] + 1, int)
    for y in range(m.shape[0]):
        H[:-1] = np.where(m[y], H[:-1] + 1, 0); st = []
        for x in range(len(H)):
            x0 = x
            while st and st[-1][1] >= H[x]: x0, h = st.pop(); best = max(best, (h*(x - x0), y - h + 1, x0, h, x - x0))
            st.append((x0, H[x]))
    return best[1:]
def place(Z, reg=None):          # stack = target's grid (mean frame) + (y, x)
    sh = Z['shift'].astype(float)
    if reg is None: return -sh.mean(0)
    r = np.load(reg)['shift'].mean(1); r = r - r.mean(0); return np.median(r[Z['idx']][:, ::-1] - sh, 0)
def usable(Z, ld):          # part of the stack that nearly all frames saw
    w = Z['w_plain'].min(0); s = 8; v = w[:w.shape[0]//s*s, :w.shape[1]//s*s].reshape(w.shape[0]//s, s, w.shape[1]//s, s).mean((1, 3)); v = v/np.median(v[len(v)//4:-(len(v)//4), v.shape[1]//4:-(v.shape[1]//4)]); y, x, h, q = [int(k)*s for k in rectangle(v > .8)]; b = int(math.ceil(2*ld)); return y + b, x + b, h - 2*b, q - 2*b
def patch(Z, ld, size):          # piece with most detail between 3 and 1.6 lambda/D that the stack shows
    P = int(Z['patch']); n = P//2; k = np.hypot(np.fft.fftfreq(n)[:, None]/2, np.fft.rfftfreq(n)[None]/2); b = (k > 1/(3.6*ld)) & (k < 1/(1.7*ld)); q = np.where(Z['good'], (Z['meanpow']*b).sum((-1, -2)), 0); from scipy import ndimage as ndi; st = int(Z['py'][1] - Z['py'][0]); f = [max(1, round((s - P)/st) + 1) for s in size]; q = np.stack([ndi.uniform_filter(q, f, mode='constant'), ndi.minimum_filter(Z['good'], f, mode='constant', cval=0)]); q = q[0]*q[1]; assert q.max() > 0, 'no piece of the target stays on the sensor and shows detail'; i, j = np.unravel_index(q.argmax(), q.shape); c = Z['py'][i] + P/2, Z['px'][j] + P/2; return [int((c[0] - size[0]/2)//2*2), int((c[1] - size[1]/2)//2*2), *size]
def main(argv):
    N, opt, new, caps = argv[0], {}, [], []; i = 1
    while i < len(argv):
        if argv[i].startswith('--'): new += argv[i:i + 2]; i += 2; continue
        k, v = argv[i].split('=', 1); (caps.append((k, v)) if os.path.exists(v) and k not in ('ref', 'pic') else opt.__setitem__(k, v)); i += 1
    assert caps, 'no capture named: tag=file'; o = dict(zip(new[::2], new[1::2])); miss = [k for k in ('--D', '--eps', '--pix') if k not in o]; assert not miss, f'telescope: give {" and ".join(miss)} (aperture in m, central obstruction / aperture, arcsec per px)'; assert all(os.path.isfile(f) for _, f in caps), 'the full-frame chain needs SER or .npy files, not folders'; D, pix = float(o['--D']), float(o['--pix']); ld = BAND/D/math.radians(pix/3600); assert 4.4 <= ld <= 8.3, f'lambda/D is {ld:.1f} px here; the full-frame chain works between 4.4 and 8.3 px (use newtarget.py with --window and solve.py for a piece of the target)'
    for t, f in caps:
        A = rawio.open_raw(f); b = o.get('--bayer') or rawio.pattern(f); assert A.dtype == np.uint8 and 'M' not in b.upper(), f'{f}: the full-frame chain needs 8-bit frames of a colour camera ({A.dtype}, {b})'; assert min(A.shape[1:]) >= 512 and len(A) >= 150, f'{f}: at least 512 rows and 150 frames'
    r0 = dict(zip([t for t, _ in caps], opt.pop('r0').split(','))) if 'r0' in opt else {}; ref = opt.pop('ref', None); pt = [int(v) for v in opt.pop('patch').split(',')] if 'patch' in opt else None; caps = sorted(caps, key=lambda q: -len(rawio.open_raw(q[1]))); T = f'data/chain_{N}.txt'; os.makedirs(f'data/chain_{N}', exist_ok=True); told = f'data/chain_{N}/asked.json'; ask = dict(captures=sorted([os.path.realpath(f), t] for t, f in caps), options=o, more=dict(opt, ref=ref or '', patch=pt or ''))
    if opt.pop('fresh', '') == '1' and os.path.exists(T): os.remove(T)
    ask['more'].pop('fresh', None); was = json.load(open(told)) if os.path.exists(told) else None; assert was is None or was == ask or not os.path.exists(T) or not open(T).read().strip(), f'"{N}" was begun with other captures or options: choose another name, or add fresh=1 to begin again'; json.dump(ask, open(told, 'w'), indent=1); open(T, 'a').close(); env = dict(os.environ, PATH=os.environ['PATH'] + ':/usr/local/cuda/bin', PYTHONPATH='scripts/fast', PYTHONUNBUFFERED='1'); py = sys.executable; tags = [f'{N}{t}' for t, _ in caps]; say = lambda s: print(s, flush=True)
    def step(name, *a, **e):
        if any(l.startswith(name + ' ') for l in open(T)): say(f'{name}: done before'); return report.emit('chain', step=name, state='done')
        t0 = time.time(); report.emit('chain', step=name, state='now')
        with open(f'data/chain_{N}/{name}.log', 'w') as f: r = subprocess.run([py, *map(str, a)], stdout=f, stderr=subprocess.STDOUT, env=dict(env, **e)).returncode
        if r: say(''.join(open(f'data/chain_{N}/{name}.log', errors='replace').readlines()[-15:])); say(f'STOPPED at {name}, see data/chain_{N}/{name}.log'); sys.exit(1)
        l = f'{name} {time.time() - t0:.0f} s'; say(l); open(T, 'a').write(l + '\n'); report.emit('chain', step=name, state='done')
    L = open(T).read().splitlines(); k = next((i for i, l in enumerate(L) if l.startswith('reference ')), None)
    if k is not None and not os.path.exists(f'data/state_{N}.pt'): say('the state of the solver that the pieces of the frame start from is missing: repeated from the step reference on'); open(T, 'w').write(''.join(l + '\n' for l in L[:k]))
    pat = o.get('--bayer', '')
    step('stack', '-c', f"""
import torch, stack; ref = None
for f, t in {[(f, t) for (_, f), t in zip(caps, tags)]!r}:
    s = stack.Stack(f, pat={pat!r}); s.build(ref=ref); s.save(f'data/stack_moon{{t}}.npz')
    if ref is None: ref = (s.acc[:, 0, 1].sum(0)/s.acc[:, 0, 4].sum(0).clamp(min=1e-3)).cpu().numpy()
    del s; torch.cuda.empty_cache()""")
    Z = np.load(f'data/stack_moon{tags[0]}.npz'); size = (240, 464); s = Z['shift'].mean(0); pt = pt or (lambda w: [int((w[0] + s[0])//2*2), int((w[1] + s[1])//2*2), *w[2:]])(patch(Z, ld, size)); say(f'reference patch (mean frame of {caps[0][0]}): {pt}')
    step('register', 'scripts/fast/newtarget.py', f'{N}_ref', *[f'{N}{t}={f}' for t, f in caps], '--window', ','.join(map(str, pt)), *(() if '--pix' in o else ('--pix', pix)), *new); R = f'scripts/fast/{N}_ref.json'; cfg = json.load(open(R))
    if ref:
        q = np.load(ref, allow_pickle=True); known = {str(t): 100*float(q[f'r0_{k}']) for k, t in enumerate(q['tags'])}; v = [str(r0.get(t) or known.get(t) or np.mean(list(known.values()))) for t, _ in caps]; say(f'aberrations from {ref}; seeing {", ".join(v)} cm'); step('reference', 'scripts/fast/refrun.py', R, N, ','.join(v), 4096, ref, ','.join(str(list(known).index(t) if t in known else min(k, len(known) - 1)) for k, (t, _) in enumerate(caps)))
    else: step('reference', 'scripts/fast/solve.py', R, N, DUMP=f'data/state_{N}.pt', NMAX='4096', COLOUR='1')
    for k, t in enumerate(tags): step(f'blurfit{k}', 'scripts/fast/fitall.py', t, 0, 'sharp', *([tags[0]] if k else ['-']), f'data/fast_{N}.npz', R)
    step('whole', 'scripts/fast/whole.py', N, ','.join(tags))
    at = [int(round(v)) for v in place(Z, f'data/reg_{tags[0]}.npz')]; u = usable(Z, ld); A = [(u[0] - at[0])//2*2, (u[1] - at[1])//2*2, u[2]//4*4, u[3]//4*4]; say(f'stack against the mean frame: {at} px; usable area {A[2]} x {A[3]} px at {A[:2]}'); full = dict(cfg, captures=[c for c in cfg['captures'] if c['tag'] == tags[0]], all=cfg['captures']); F = f'scripts/fast/{N}_full.json'; json.dump(full, open(F, 'w'), indent=1); W = f'data/scratch_s15/whole_{N}.npz'; j = lambda v: ','.join(map(str, v))
    step('windows', 'scripts/fast/mosaic.py', F, f'data/state_{N}.pt', N, f'pic={W}', f'at={j(at)}', f'area={j(A)}', 'size=192,192', 'extra=1', *[f'{k}={v}' for k, v in {**dict(share=.4, rounds=2), **opt}.items()])
    step('join', 'scripts/fast/moonfinal.py', N, N, f'base={W}', f'at={j(at)}')
    step('finish', 'scripts/fast/finish.py', f'data/scratch_s16/moon_{N}.npz', f'final_moon_full_{N}', 'budget=9', f'crop=0,0,{A[2]},{A[3]}')
    step('onefile', 'scripts/fast/onefile.py', 'moon', N, F); step('contrast', 'scripts/fast/contrast.py', 'moon', N, F); say(open(f'data/chain_{N}/contrast.log').read().rstrip()); t = sum(float(l.split()[1]) for l in open(T)); say(f'all steps: {t:.0f} s = {t/60:.1f} min -> out/final_moon_full_{N}_asinh.png')
if __name__ == '__main__':
    if len(sys.argv) < 3: sys.exit(__doc__)
    try: main(sys.argv[1:])
    except AssertionError as e: sys.exit(f'moonchain: {e}')
