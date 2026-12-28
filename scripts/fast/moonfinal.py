"""moonfinal: windows of mosaic.py -> finished picture of the whole frame.   python moonfinal.py NAME OUT [budget=.44] [base=data/scratch_s15/whole_w3.npz] [at=68,-257] [lam=..] [finish=1: with bigfinish.py, 0: smoothing rule only]
  1. one picture from the statistics of all windows (joint.py) with the contrast that the power of the frames proves;   2. smoothing as weak as the noise budget allows (noise: half the difference of the two
  independent halves of the frames, details below 14 px, quiet three quarters of the picture, % of the peak);   3. brightness of large areas (> ~100 px) and colour differences from the stack of the same frames"""
import sys, time, numpy as np, torch; sys.path[:0] = [p for p in ('scripts/fast', 'scripts') if p not in sys.path]; import joint, patches; from scipy import ndimage as ndi
def quiet(m): g = np.hypot(*np.gradient(ndi.gaussian_filter(m, 2))); q = (g < np.quantile(g[::4, ::4], .75)) & (m > .3*np.median(m)); q[:20] = q[-20:] = False; q[:, :20] = q[:, -20:] = False; return q
def grain(d, m, pk): return 100*float((d - ndi.gaussian_filter(d, 14/2.3548))[m].std())/pk
def match(fun, x0, bud, tol=.03, n=8, log=print):          # value of x where fun(x) = bud (log-log secant)
    T = []; x = x0
    for _ in range(n):
        v = fun(x); T.append((x, v)); log(f'   smoothing {x:.3g}: noise {v:.3f} %')
        if abs(np.log(v/bud)) < tol: break
        s = np.log(T[-1][0]/T[-2][0])/np.log(T[-1][1]/T[-2][1]) if len(T) > 1 and abs(np.log(T[-1][1]/T[-2][1])) > 1e-3 else -2.5
        x = x*float(np.exp(np.clip(s*np.log(bud/v), -2, 2)))
    return x
def main(name, out, budget=.44, base='data/scratch_s15/whole_w3.npz', at=None, lam=None, its=400, edge=(14, 54), finish=1):
    t0 = time.time(); log = lambda *a: print(*a, '[%.0fs]' % (time.time() - t0), flush=True); res, V = patches.load(name); a = [int(v) for v in V['area']]
    for r in res: r['crop'] = np.array([r['crop'][0] - a[0], r['crop'][1] - a[1], *r['crop'][2:]])
    z = np.load(base); e = (slice(a[0] + at[0], a[0] + at[0] + a[2]), slice(a[1] + at[1], a[1] + at[1] + a[3])); L = z['L'][(slice(None),) + e].astype(np.float32); C = z['C'][(slice(None),) + e].astype(np.float32); peak = float(z['peak'])
    d = lambda n: np.minimum(np.arange(n), np.arange(n)[::-1]); m = np.clip((np.minimum(d(a[2])[:, None], d(a[3])[None]) - edge[0])/(edge[1] - edge[0]), 0, 1).astype(np.float32); m = m*m*(3 - 2*m)          # outermost windows have no neighbours: near the border the picture from the stack takes over
    fun = joint.missing(res, V['power'], log=log); G = joint.strengthen(joint.gather(res, a[2], a[3], pad=48, inner=6, rise=26), fun); pk = float(np.quantile(np.stack([r['x'].mean(0)[::4, ::4] for r in res]), .999)); del res; low = lambda v: ndi.gaussian_filter(v*m, 45, mode='nearest')/np.maximum(ndi.gaussian_filter(m, 45, mode='nearest'), 1e-3)
    q = None
    def solve(l, n, which): return [v.cpu().numpy().astype(np.float32) for v in joint.picture(G, l, eps=.0088*pk, its=n, which=which)]
    x = solve(lam or .1, 250, (0,))[0]; md = float(np.median(x[::3, ::3])); q = quiet(x) & (m > .99)
    lim = float(V['limit']) if 'limit' in V else 5.3          # finest scale that the telescope passes in the colours used, px
    if finish:          # bigfinish.py: what the smoothing rule took away comes back from the frames; no edges drawn by the rule alone
        import bigfinish; GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1); F = dict(G, py=0, px=0, H=GH, W=GW); cut = lambda v: v[G['py']:G['py'] + a[2], G['px']:G['px'] + a[3]].cpu().numpy().astype(np.float32)
        I, info = bigfinish.finish(G, lambda l: joint.picture(F, l, eps=.0088*pk, its=250), lambda u, v: grain((cut(u) - cut(v))/2/md, q, peak), budget, lim, lam=lam or .05, log=log); lam = info['lam']; I = [cut(v)/md for v in I]
    elif lam is None: lam = match(lambda l: (lambda I: grain((I[0] - I[1])/2/md, q, peak))(solve(l, 200, (1, 2))), .08, budget, log=log)          # smoothing as weak as the noise budget allows, on the whole frame
    if not finish: I = [v/md for v in solve(lam, its, (0, 1, 2))]
    log(f'picture of the whole frame, smoothing {lam:.3g}, peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB; noise %.2f %%' % grain((I[1] - I[2])/2, q, peak)); dl = low(L[0]) - low(I[0]); log('brightness of large areas: rms difference from the stack %.3f of the median' % dl[m > .99].std()); I = [m*(v + dl) + (1 - m)*l for v, l in zip(I, L)]
    np.savez(f'data/scratch_s16/moon_{out}.npz', L=np.stack(I), C=C, peak=z['peak'], pk=pk/md, lam=lam, area=np.array(a), f=fun(1/np.array([40, 28, 19.2, 15, 12.9, 11, 9.9, 8.8, 7.9, 7.2]))); log('saved'); return I
if __name__ == '__main__':
    torch.set_grad_enabled(False); a = dict(v.split('=') for v in sys.argv[3:]); main(sys.argv[1], sys.argv[2], float(a.get('budget', .44)), a.get('base', 'data/scratch_s15/whole_w3.npz'), tuple(int(v) for v in a['at'].split(',')), float(a['lam']) if 'lam' in a else None, finish=int(a.get('finish', 1)))
