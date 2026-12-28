"""mosaic: frame-by-frame solution of a target that fills the sensor, in small overlapping windows.
Every window has one wavefront per frame, because the air high above the telescope shows every direction a wavefront of its own.
  start picture    the picture made from the stack of the same frames (whole.py), half by half; a window that starts from a blurred picture can end with a flat picture and too sharp blurs (blind deconvolution's trap),
                   one with the right shapes, even much too weak, does not
  knowledge        from its picture alone: how well a window can measure the wavefronts (information share by radial order); smooth ground knows little
  start wavefronts from the best informed neighbour, which also gives the expected values: correlation of neighbours (measured on the way, only between windows that both know their wavefronts) x what the neighbour
                   knows.  Where no neighbour knows them, the wavefront of every frame is searched from random starts
The telescope's aberrations, the seeing and the camera are known from one patch solved before (solve.py).  Frames are read strip by strip, the next strip while the present one is solved.
    python mosaic.py CONFIG STATE NAME pic=PICTURE.npz [at=dy,dx] [area=y,x,H,W] [size=192,192] [cover=40] [share=.4] [rounds=3] [burn=0] [nprop=3] [search=8] [sits=10] [trust=.4] [rows=n] [cols=n] [colours=0,2]
colours: other colours (0 red, 2 blue) that take part in the wavefront fit and, because the fine detail of the target has no colour of its own, in the picture
at: place of the target's origin in the picture.  Halves of the frames: blocks of 32 frames in turn, as in stack.py.
writes data/patches_NAME.npz (statistics A, B of every window; moonfinal.py makes the picture)"""
import sys, os, gc, json, math, time, numpy as np, torch; sys.path[:0] = [p for p in ('scripts/fast', 'scripts') if p not in sys.path]
import fmfbd as fm, solve, patches; from concurrent.futures import ThreadPoolExecutor
dev = 'cuda'; f32 = torch.float32; MEM = float(os.environ.get('GPUMEM', .85))
class Known:
    """per capture and half: wavefront, flux, motion and displacement of every chosen frame in every solved window"""
    def __init__(s, idx, nw, J1, nL=4): s.idx = idx; s.pos = [[{int(i): j for j, i in enumerate(a)} for a in hs] for hs in idx]; s.d = [[dict(c=torch.zeros(nw, len(a), J1, device=dev), lf=torch.zeros(nw, len(a), device=dev), L=torch.zeros(nw, len(a), nL, device=dev), sh=torch.zeros(nw, len(a), 2, device=dev), ok=torch.zeros(nw, len(a), dtype=torch.bool, device=dev)) for a in hs] for hs in idx]
    def put(s, w, k, h, fr):
        j = torch.as_tensor([s.pos[k][h][int(i)] for i in fr['idx']], device=dev); q = s.d[k][h]
        for n in ('c', 'lf', 'L', 'sh'): q[n][w, j] = fr[n].float()
        q['ok'][w, j] = True
    def near(s, k, h, ws, wt):          # ws: solved neighbours, best first; every frame from the first one that saw it
        q = s.d[k][h]; ok = q['ok'][ws].float(); u = torch.nonzero(ok.sum(0) > 0).ravel(); i = (ok[:, u] > 0).float().argmax(0); W = ok[:, u]*torch.as_tensor(wt, device=dev, dtype=f32)[:, None]; g = lambda v: (v[ws][:, u]*W[..., None]).sum(0)/W.sum(0)[:, None]
        return dict(idx=np.asarray(s.idx[k][h])[u.cpu().numpy()], c=q['c'][ws[i], u], lf=q['lf'][ws[i], u], L=q['L'][ws[i], u], sh=g(q['sh']))
class Pictures:
    """start picture of every window on its own grid, one per half of the frames"""
    def __init__(s, path, at, g):
        z = np.load(path); s.g = g
        if 'L' in z: s.a = z['L'][1:3].astype(np.float32); s.o = at
        else: py, px = (int(v) for v in z['pad']); y, x, H, W = (int(v) for v in z['crop']); s.a = z['x'][:, py:py + H, px:px + W].astype(np.float32); s.o = (-y, -x)
        s.crops = []
    def __call__(s, crop): g = s.g; iy = np.clip(np.arange(g.Hf) - g.py + int(crop[0]) + s.o[0], 0, s.a.shape[1] - 1); ix = np.clip(np.arange(g.Wf) - g.px + int(crop[1]) + s.o[1], 0, s.a.shape[2] - 1); return [torch.as_tensor(s.a[h][np.ix_(iy, ix)], device=dev) for h in (0, 1)]
    @property
    def each(s): return ((a + b)/2 for a, b in (s(c) for c in s.crops))
def select(caps, share, log):
    sel = []
    for c in caps:
        f = f'data/quality_{c["tag"]}.npy'
        if not os.path.exists(f): np.save(f, patches.quality(c['path'], c['reg'], c['ref'])); log(f'   {c["tag"]}: sharpness of {c["N"]} frames measured')
        q = np.load(f); r = q[:, 0]/np.maximum(q[:, 1], 1e-9); r[q[:, 1] < .5*np.median(q[:, 1])] = 0; sel.append(r)
    m = np.median(sel[0]); al = np.concatenate([r/m for r in sel]); cut = np.sort(al)[::-1][max(int(round(share*len(al))) - 1, 0)]; idx = [np.where(r/m >= cut)[0] for r in sel]; log('   frames used: ' + ' '.join(f'{c["tag"]} {len(i)} of {c["N"]}' for c, i in zip(caps, idx))); return idx
def main(cfg, state, name, area, pic, at=(0, 0), size=(192, 192), cover=40, share=.4, search=8, sits=10, trust=.4, rounds=3, burn=0, nprop=3, extra=1, first=0, up=0, colours='', block=2.4e9, centre=1, rows=None, cols=None, frames=None, log=lambda *a: print(*a, flush=True), save=True, kmax=.19, simple=1, **kw):
    torch.cuda.set_per_process_memory_fraction(MEM)          # blocks kept for reuse must not push the GPU over its memory: the driver would move data to the computer's memory (5 x slower)
    t0 = time.time(); fm.Solver.timing = False; say = lambda *a: log(*a, f'[{time.time() - t0:.0f}s]'); P = patches.Patches(cfg, state, log=lambda *a: None).P; P.crop = tuple(cfg['crop']); caps = P.caps; nk = len(caps); pad = 16 if frames is None else 0; Y, X = patches.layout(area[2] + 2*pad, area[3] + 2*pad, *size, cover=cover); Y = [(area[0] - pad)//2*2 + y for y in Y]; X = [(area[1] - pad)//2*2 + x for x in X]
    patches.Fine.kmax = kmax; block = float(block); F = patches.Fine(P, cfg, size, simple=bool(simple), colours=tuple(int(v) for v in str(colours).split(',') if v != '')); F.likeness(); ny, nx = len(Y), len(X); say(f'{ny} x {nx} windows of {size[0]} x {size[1]} px'); al = select(caps, share, log) if frames is None else frames; idx = [[np.sort(np.asarray(v)) for v in i] if isinstance(i, (list, tuple)) else [i[(i//32) % 2 == h] for h in (0, 1)] for i in al]; nw = ny*nx; K = Known(idx, nw, P.o.J1); done = np.zeros((ny, nx), bool); eff = np.zeros((ny, nx, 6)); out = []; tm = {}
    st = lambda y, h, js: [patches.Strip(c['path'], c['reg'], c['ref'], np.sort(np.concatenate(i)), y, h, chs=(1, *F.colours), cols=(X[js[0]], X[js[-1]] + size[1]), wait=True) for c, i in zip(caps, idx)]; use = list(range(nx))[:cols]; nb_ = max(1, math.ceil(sum(len(np.concatenate(i)) for i in idx)*size[0]*(X[use[-1]] + size[1] - X[0])*(2 + len(F.colours))/4/block)); parts = [list(q) for q in np.array_split(use, nb_)]; order = sorted(range(ny), key=lambda i: (abs(i - ny//2), i))[:rows]; todo = [(i, js) for i in order for js in (parts if order.index(i) % 2 == 0 else parts[::-1])]; pool = ThreadPoolExecutor(1); wait = 0.0; oi = (torch.as_tensor(P.ord0, device=dev) - 2).clamp(0, 5); FC = F.P.caps          # a strip that does not fit into the memory is read in blocks of windows
    pics = Pictures(pic, at, F.g); pics.crops = [(y, x, *size) for y in Y for x in X]; strips = [q.up() for q in st(Y[todo[0][0]], size[0], todo[0][1])]; own = F.knowledge((Y[todo[0][0]], X[todo[0][1][len(todo[0][1])//2]], *size), idx, strips, pics).reshape(ny, nx, 6); I = own[..., :3].mean(-1); say(f'knowledge of the windows (orders 2-4): quarter below {np.quantile(I, .25):.2f}, median {np.median(I):.2f}, quarter above {np.quantile(I, .75):.2f}; {100*(I >= trust).mean():.0f} % know enough by themselves')
    js0 = todo[0][1]; js0 = [js0[int(v)] for v in np.unique(np.linspace(0, len(js0) - 1, 8).astype(int))]; pl = F.place([(Y[todo[0][0]], X[j], *size) for j in js0], idx, strips, pics) if centre else None; say('frames against the start picture, px (y, x): ' + '; '.join('%+.2f +-%.2f, %+.2f +-%.2f' % (a[0], b[0], a[1], b[1]) for a, b in pl)) if centre else None; pl = [v[0] for v in pl] if centre else None
    ahead = None; gc.collect(); gc.freeze(); byord = lambda v: np.array([float(v[oi == q].mean()) for q in range(6)]); full = lambda a: torch.as_tensor(a, device=dev, dtype=f32)[oi]
    for n_, (i, left) in enumerate(todo):
        t1 = time.time(); strips = strips if n_ == 0 else [q.up() for q in ahead.result()]; torch.cuda.synchronize(); wait += time.time() - t1; ahead = pool.submit(st, Y[todo[n_ + 1][0]], size[0], todo[n_ + 1][1]) if n_ + 1 < len(todo) else None; left = list(left); m0 = len(out); ns = 0; r_ = byord(FC[0]['rho'])
        def best(j): return sorted(((float((r_*eff[a, b])[:3].mean())/(1.0 if a == i or b == j else 1.25), a, b) for a in range(max(i - 1, 0), min(i + 2, ny)) for b in range(max(j - 1, 0), min(j + 2, nx)) if done[a, b]), reverse=True)
        while left:
            B = {j: best(j) for j in left}; sc = {j: (B[j][0][0] if B[j] else 0.0) for j in left}; j = max(left, key=lambda j: sc[j]); j = j if sc[j] >= trust else max(left, key=lambda j: I[i, j]); left.remove(j); nb = B[j]; crop = (Y[i], X[j], *size); good = sc[j] >= trust; new = not good and (I[i, j] >= trust or not nb); x0 = pics(crop)
            if new: S = [[dict(idx=np.asarray(K.idx[k][h])) for k in range(nk)] for h in (0, 1)]; rh = None; ns += 1
            else: ws = torch.as_tensor([a*nx + b for _, a, b in nb], device=dev); S = [[K.near(k, h, ws, [max(v[0], .01) for v in nb]) for k in range(nk)] for h in (0, 1)]; rh = r_*eff[nb[0][1], nb[0][2]]
            r = F.window(crop, S, None if first and not new else x0, strips=strips, search=search if new else 0, sits=sits, own=new, rho=None if new else [full(rh)]*nk, burn=burn, rounds=rounds + (extra if new else 0), nprop=nprop, learn=False, tm=tm, check=I[i, j] >= trust, lift=tuple(range(up)), centre=pl, **kw); [K.put(i*nx + j, k, h, r['frames'][h][k]) for h in (0, 1) for k in range(nk)]; done[i, j] = True; mine = np.clip(r['info'].mean(0), 0, 1); eff[i, j] = mine + (1 - mine)*(0 if new else rh**2); ag = r['agree']
            if not new and mine.min() > .8 and own[i, j].min() > .8 and own[nb[0][1], nb[0][2]].min() > .8:          # correlation of neighbours: slope of this window's wavefronts on the neighbour's, freed of what the expected value itself has put in
                e_ = eff[nb[0][1], nb[0][2]]
                for k in range(nk): a = byord(r['pair'][k][0]); FC[k]['rho'] = FC[k]['rho'] + .12*(full(np.clip((a - (1 - mine)*rh)/np.maximum(mine*e_, .2), 0, .97)) - FC[k]['rho'])
                r_ = byord(FC[0]['rho'])
            out.append(dict(info=mine, new=new, crop=r['crop'], x=np.stack([v.cpu().numpy() for v in r['x']]), sig2=r['sig2'], n=np.array(r['n']), nll=np.array(r['nll']), pad=r['pad'], stats={q: (v[0].to(torch.complex64).cpu().numpy(), v[1].float().cpu().numpy()) for q, v in r['stats'].items()}, power=np.stack([ag['period'], ag['frames'], ag['model']]) if ag is not None else None, cols=r['cols'])); del r, S, ag, x0; gc.collect()          # sessions and solver refer to each other: without this every window leaves .1 GB on the GPU
        del strips; torch.cuda.empty_cache(); pw = np.array([o['power'][1:] for o in out[m0:] if o['power'] is not None]); f = lambda v, d=2: ' '.join(f'{q:.{d}f}' for q in v)
        say(f'block {n_ + 1} of {len(todo)} (row {i + 1}): {len(out) - m0} windows ({ns} searched), {(time.time() - t1)/(len(out) - m0):.2f} s each; misfit {np.mean([o["nll"].mean() for o in out[m0:]]):.0f}; model/frames power at 19 ... 7 px ' + (f(pw[:, 1].sum(0)[2:10]/pw[:, 0].sum(0)[2:10]) if len(pw) else '-') + f'; likeness of neighbours (orders 2-7) {f(r_)}' + ''.join(f'; {"rgb"[c_]}: brightness {np.mean([o["cols"][0][c_][0] for o in out[m0:]]):.3f} shift ' + ' '.join(f'{np.mean([o["cols"][0][c_][i_] for o in out[m0:]]):+.2f}+-{np.std([o["cols"][0][c_][i_] for o in out[m0:]]):.2f}' for i_ in (1, 2)) for c_ in F.colours) + f'; waited {wait:.0f}s; GPU memory {torch.cuda.memory_allocated()/1e9:.1f} held, {torch.cuda.max_memory_allocated()/1e9:.1f} GB at most')
    say('time by step: ' + ' '.join(f'{q} {v:.0f}' for q, v in tm.items()))
    if save: np.savez(f'data/patches_{name}.npz', crops=np.array([r['crop'] for r in out]), pad=out[0]['pad'], x=np.stack([r['x'] for r in out]), sig2=np.array([r['sig2'] for r in out]), n=np.array([r['n'] for r in out]), nll=np.array([r['nll'] for r in out]), area=np.array(area), limit=min((cfg['telescope'].get('bands', {}).get(str(q), P.BANDS[q]))[0] for q in (1, *F.colours))*1e-9/cfg['telescope']['D']*206264.8/cfg['telescope']['pix'], info=np.stack([r['info'] for r in out]), new=np.array([r['new'] for r in out]), haspower=np.array([r['power'] is not None for r in out]), power=np.stack([r['power'] for r in out if r['power'] is not None]), **{f'{q}_{h}_{k}': np.stack([r['stats'][h, k][i] for r in out]) for i, q in enumerate('AB') for h in (0, 1) for k in range(nk*(1 + len(F.colours)))}); say(f'saved data/patches_{name}.npz')
    return out, P
if __name__ == '__main__':
    torch.set_grad_enabled(False); a = dict(v.split('=', 1) for v in sys.argv[4:]); num = lambda v: float(v) if '.' in v else int(v); kw = {k: (v if k in ('pic', 'colours') else tuple(int(q) for q in v.split(',')) if k in ('area', 'size', 'at') else num(v)) for k, v in a.items()}; cfg = json.load(open(sys.argv[1])); main(cfg, sys.argv[2], sys.argv[3], **{**dict(area=tuple(cfg['crop'])), **kw})
