"""whole: the full-size picture from the stacks of one or more captures (stack.py) and the blur learnt on one tile (tilefit.py).  One program, one picture, no tiles.
  1. every colour of every capture is put on the grid of the first capture's green (smooth offsets measured over the frame);   2. colour differences are measured at the scales where two independent halves agree;
  3. ONE brightness picture explains all colours of all captures, each with its own blur, seeing, area and noise; it cannot be darker than the deepest true shadow (floor.py);   4. the colour is added back.
usage: whole.py NAME CAPTURE[,CAPTURE] lam=.16 gain=.25 region=y,x,h,w halves=1 adapt=1 (0: same smoothing everywhere) sweep=1 (test smoothing on the unseen half)"""
import sys, os, json, math, time, numpy as np, torch, fullframe as ff; from scipy import ndimage as ndi; from concurrent.futures import ThreadPoolExecutor
dev = 'cuda'; torch.set_grad_enabled(False); t0 = time.time(); say = lambda *a: print(*a, ' [%.0fs]' % (time.time() - t0), flush=True)
def good(n):          # next size with small factors, multiple of 16
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0: m //= p
        if n % 16 == 0 and m == 1: return n
        n += 1
def qmap(z, H, W):       # local strength of the turbulence relative to the frame's average (spectral ratio), smooth
    a, b = z['meanpow'], z['power']; P = a.shape[2]; k = np.hypot(np.fft.fftfreq(P)[:, None], np.fft.rfftfreq(P)[None])/2; G = z['plain'][:, 1].mean(0); br = np.array([[np.median(np.nan_to_num(G[y:y+2*P, x:x+2*P][::4, ::4])) if G[y:y+2*P, x:x+2*P].size else 0 for x in z['px']] for y in z['py']]); R, kk, med = [], [], []
    for lo, hi in ((1/40, 1/30), (1/30, 1/24), (1/24, 1/19)): m = (k > lo) & (k < hi); A, B = a[..., m].sum(-1), b[..., m].sum(-1); ok = (br > 8) & z['good'] & (B > np.percentile(B[B > 0], 15)); r = np.where(ok, A/np.where(ok, B, 1), np.nan); R.append(r); med.append(np.nanmedian(r)); kk.append((lo + hi)/2)
    lnE = 5/3*np.log(kk)*.85; sl = np.gradient(np.array(med), lnE); V = np.array([(r - m)/s for r, m, s in zip(R, med, sl)]); ok = np.isfinite(V).any(0); q = np.where(ok, np.nansum(V, 0)/np.maximum(np.isfinite(V).sum(0), 1), 0); q = np.clip(q, -.5, .5); w = ok.astype(float); g = lambda v: ndi.gaussian_filter(v, 2.5, mode='nearest'); sm = g(q*w)/np.maximum(g(w), .05)*np.clip(g(w)/.3, 0, 1)
    yy = (np.arange(H) - z['py'][0] - P)/(z['py'][1] - z['py'][0]); xx = (np.arange(W) - z['px'][0] - P)/(z['px'][1] - z['px'][0]); return ndi.gaussian_filter(ndi.map_coordinates(sm, np.meshgrid(np.clip(yy, 0, sm.shape[0] - 1), np.clip(xx, 0, sm.shape[1] - 1), indexing='ij'), order=1), 40)
def offsets(ref, Tr, sets, area, P=384, st=192):          # ref (H, W) + its blur on P; sets: [(picture, blur on P, area)] -> smooth offset (quadratic over the frame) of every picture against ref
    w = np.outer(np.hanning(P), np.hanning(P)); ky, kx = np.meshgrid(np.fft.fftfreq(P), np.fft.rfftfreq(P), indexing='ij'); k = np.hypot(ky, kx); u = (k > 1/45) & (k < 1/11); K = -2*np.pi*np.stack([ky[u], kx[u]], 1); H, W = ref.shape; sp = lambda v, y, x: np.fft.rfft2((lambda q: (q - (q*w).sum()/w.sum())*w)(v[y:y+P, x:x+P].astype(float)))[u]; yx = [(y, x) for y in range(8, H - P - 7, st) for x in range(8, W - P - 7, st) if area[y:y+P:16, x:x+P:16].min() > .6]
    def one(q):
        G = sp(ref, *q)*Tr[u].conj(); o = []
        for v, T, a in sets:
            if a[q[0]:q[0]+P:16, q[1]:q[1]+P:16].min() < .6: o.append((0, 0, 0)); continue
            C = sp(v, *q)*G.conj()*T[u].conj()/abs(T[u]); s = np.zeros(2)
            for _ in range(5): r = C*np.exp(-1j*(K@s)); b = (K*(abs(r)**.5)[:, None]).T; s = s + np.linalg.solve(b@K, b@np.angle(r))
            o.append((*s, abs((C*np.exp(-1j*(K@s))).sum())/abs(C).sum()))
        return o
    with ThreadPoolExecutor(12) as ex: O = np.array(list(ex.map(one, yx)))
    p = (np.array(yx) + P/2 - [H/2, W/2])/1000; F = lambda y, x: np.stack([np.ones_like(y), y, x, y*y, y*x, x*x], -1); f = F(p[:, 0], p[:, 1]); out = []
    for i in range(len(sets)):
        g = O[:, i, 2] > .8
        for _ in range(3): c, *_ = np.linalg.lstsq(f[g], O[g, i, :2], rcond=None); r = abs(O[:, i, :2] - f@c).max(1); g = (O[:, i, 2] > .8) & (r < max(4*np.median(r[g]), .15))
        out.append((c, abs(f[g]@c).max(), r[g].std() if g.any() else np.nan))
    return out, F
def warp(v, c, F):          # v (n, H, W) moved by the smooth offset
    H, W = v.shape[-2:]; y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij'); s = F(((y - H/2)/1000).astype(np.float32), ((x - W/2)/1000).astype(np.float32))@c.astype(np.float32); co = [y + s[..., 0], x + s[..., 1]]
    with ThreadPoolExecutor(2) as ex: return np.stack(list(ex.map(lambda a: ndi.map_coordinates(a, co, order=5, mode='nearest', output=np.float32), v)))
def main(name, caps, lam=.45, gain=.25, region=None, halves=1, ref=None, out='data/scratch_s15', adapt=1., sweep=False, check=False, calib=2, law=True):
    fits = {c: np.load(f'data/tf_{c}.npy', allow_pickle=True).item() for c in caps}; Eref = fits[ref or caps[0]]['sharp', 1];
    for f in fits.values():          # the correction by scale and direction reaches down to 7 px
        for sp in f.values():
            if 1/math.exp(sp['lk'][-1]) > 8: st = sp['lk'][1] - sp['lk'][0]; add = np.arange(sp['lk'][-1] + st, math.log(1/7.) + st/2, st); sp['R2'] = np.concatenate([sp['R2']] + [sp['R2'][-1:]]*len(add)); sp['lk'] = np.r_[sp['lk'], add]
    if law: fits = ff.continued(fits, gain, Eref, say=say)
    tel = {c: json.load(open(f'data/tf_{c}.json')) for c in caps}; ld = tel[caps[0]]['lam'][1]/tel[caps[0]]['D']/math.radians(tel[caps[0]]['pix']/3600)          # telescope and camera, written by fitall.py
    Z = {c: np.load(f'data/stack_moon{c}.npz') for c in caps}; data, area = {}, {}
    def load(c): z = Z[c]; w = z['w_plain']; m = np.array([max(np.median(w[i][w.shape[1]//4:-(w.shape[1]//4):16, w.shape[2]//4:-(w.shape[2]//4):16]), 1e-6) for i in range(3)]); a = np.min(w/m[:, None, None], 0); a = ndi.uniform_filter(a, 9); a = np.minimum(a/np.median(a[a.shape[0]//4:-(a.shape[0]//4):16, a.shape[1]//4:-(a.shape[1]//4):16]), 1).astype(np.float32); data[c] = np.nan_to_num(z['sharp'] + np.array(tel[c]['zero'])[None, :, None, None]).astype(np.float32); area[c] = ndi.uniform_filter(np.pad(a, 40), 41)[40:-40, 40:-40]
    with ThreadPoolExecutor(len(caps)) as ex: list(ex.map(load, caps))
    c0 = caps[0]; H, W = area[c0].shape; ff.dev = 'cpu'; TP = {(c, i): ff.Blur(384, 384, fits[c]['sharp', i]).T.numpy() for c in caps for i in range(3)}; ff.dev = dev; keys = [(c, i) for c in caps for i in range(3) if (c, i) != (c0, 1)]; say('stacks read')
    o, F = offsets(data[c0][:, 1].mean(0), TP[c0, 1], [(data[c][:, i].mean(0), TP[c, i], area[c]) for c, i in keys], area[c0])
    with ThreadPoolExecutor(len(keys)) as ex: V = dict(zip(keys, ex.map(lambda a: warp(data[a[0][0]][:, a[0][1]], a[1][0], F), zip(keys, o))))
    V[c0, 1] = data[c0][:, 1]; say('aligned: ' + ', '.join('%s %s up to %.2f px (left %.2f)' % (c, 'RGB'[i], a, r) for (c, i), (_, a, r) in zip(keys, o))); del data
    y0, x0, h, w = region or (0, 0, H, W); cut = (slice(y0, y0 + h), slice(x0, x0 + w)); GH, GW = good(h + 96), good(w + 96); py, px = (GH - h)//2, (GW - w)//2; pad = lambda v, mode='replicate': torch.nn.functional.pad(torch.as_tensor(np.ascontiguousarray(v), device=dev).float()[None, None], (px, GW - w - px, py, GH - h - py), mode=mode, **({'value': 0.} if mode == 'constant' else {}))[0, 0]
    # brightness scale: every set in units of the reference green
    both = np.min([area[c] for c in caps], 0) > .8; med = {i: float(np.median(V[c0, i].mean(0)[area[c0] > .8][::16])) for i in range(3)}; lp = lambda v: ndi.uniform_filter(v, 33)[::8, ::8]; sc_ = {}
    for c in caps:
        for i in range(3):
            if c == c0: sc_[c, i] = (med[1]/med[i], 0.); continue
            a, b = lp(V[c, i].mean(0))[both[::8, ::8]], lp(V[c0, i].mean(0))[both[::8, ::8]]; g, q = np.polyfit(a, b, 1); sc_[c, i] = (g*med[1]/med[i], q*med[1]/med[i])
    from floor import level
    core = ndi.binary_erosion(area[c0][::4, ::4] > .8, iterations=6).repeat(4, 0).repeat(4, 1); ok = np.zeros((H, W), bool); ok[:min(H, core.shape[0]), :min(W, core.shape[1])] = core[:H, :W]; L = level(V[c0, 1].mean(0), ok, max(8, int(round(3.8*ld)))); say('median R G B %.1f %.1f %.1f DN, deepest shadow %.2f of the median' % (*[med[i] for i in range(3)], L/med[1]))
    # blurs
    B, q = {}, {}
    for c in caps:
        a = fits[c]['sharp', 1]['at']; m = qmap(Z[c], H, W); m = m - m[max(a[0] + 40, 0):max(a[0] + 280, 1), max(a[1] + 56, 0):max(a[1] + 520, 1)].mean(); q[c] = pad(m[cut])
        for i in range(3): b = ff.Blur(GH, GW, fits[c]['sharp', i], q=q[c]); B[c, i] = b; b.w = B[c, 0].w
    G_ = 1. if law else torch.exp(gain*ff.Blur(GH, GW, Eref).E)
    for b in B.values(): b.T = b.T*G_
    # colour differences of the first capture: seen through one common soft blur, kept where the halves agree
    ky, kx = torch.meshgrid(torch.fft.fftfreq(GH, device=dev), torch.fft.rfftfreq(GW, device=dev), indexing='ij'); k = torch.hypot(ky, kx); soft = torch.exp(-2*math.pi**2*(12/2.3548)**2*k**2); eq = lambda c, i, n: torch.fft.rfft2(pad(V[c, i][n][cut])*sc_[c, i][0] + sc_[c, i][1])*soft*B[c, i].T.conj()/(B[c, i].T.abs()**2 + 1e-5); C = {1: torch.zeros(GH, GW, device=dev)}; ring = (torch.log(k.clamp(min=1e-4))*8).round().long(); ring = ring - ring.min(); nr = int(ring.max()) + 1; S = lambda v: torch.zeros(nr, device=dev, dtype=torch.float64).index_add_(0, ring.reshape(-1), v.double().reshape(-1))
    def colour():
        for i in (0, 2):
            d = [eq(c0, i, n) - eq(c0, 1, n) for n in (0, 1)]; g = (S((d[0]*d[1].conj()).real)/((S(d[0].abs()**2) + S(d[1].abs()**2))/2).clamp(min=1e-30)).clamp(0, 1); g = 2*g/(1 + g); lim = torch.cummin(torch.where(torch.arange(nr, device=dev) < nr - 40, torch.ones_like(g), g), 0).values; C[i] = torch.fft.irfft2((d[0] + d[1])/2*lim[ring].float(), s=(GH, GW)); kr = (S(k)/S(torch.ones_like(k))).cpu().numpy(); hf = np.where(lim.cpu().numpy() < .5)[0]; say('colour %s: kept for detail larger than %.0f px' % ('RGB'[i], 1/kr[hf[0]] if len(hf) else 0))
    colour()
    # one brightness picture
    e = (slice(h//6, -(h//6)), slice(w//6, -(w//6))); sets = [[], [], []]
    for c in caps:
        M = pad(np.clip((area[c][cut] - .6)/.35, 0, 1), 'constant')
        for i in range(3):
            v = V[c, i]; nv = ff.noisevar(torch.as_tensor(np.ascontiguousarray((v[0] - v[1])[cut][e]/2), device=dev))*sc_[c, i][0]**2; off = B[c, i](C[i][None])[0] + L
            for n, u in enumerate((v.mean(0), v[0], v[1])): sets[n].append(((pad(u[cut])*sc_[c, i][0] + sc_[c, i][1] - off)[None].cpu(), M, [B[c, i]], [nv*(1 if n == 0 else 2)]))
    say('noise per px, %% of the median: ' + ' '.join('%s%s %.3f' % (c[0], 'RGB'[i], 100*math.sqrt(sets[0][3*a + i][3][0])/med[1]) for a, c in enumerate(caps) for i in range(3))); G = V[c0, 1].mean(0)[ok]; peak = float(np.quantile(G[::7], .999)); torch.cuda.empty_cache(); X = []; eps = .0088*peak
    run = lambda n, l, m=None, outer=7, x0=None: ff.solve(sets[n], l, 4., eps, [1.], outer=outer, its=80, pos=True, lmap=m, x0=x0)
    def local(p, l):          # smoothing strength from the structure that both halves show (7-20 px): weaker where there is detail, stronger on plains
        gs = lambda v, f: torch.fft.irfft2(torch.fft.rfft2(v)*torch.exp(-2*math.pi**2*f**2*k**2), s=(GH, GW)); b = [(lambda v: gs(v, 1.5) - gs(v, 6.))(run(n, l*.5, outer=4)[0]) for n in (1, 2)]; A = gs(b[0]*b[1], 10.).clamp(min=0) + .1*gs((b[0] - b[1])**2/4, 10.); A = A.clamp(min=0).sqrt(); m = (A[py:py+h:4, px:px+w:4].median()/A.clamp(min=1e-6))**p; assert bool(torch.isfinite(m).all()), 'smoothing map is not finite'; return m.clamp(.2, 5.), A
    def unseen(x, n):          # misfit of a half's picture with the data of the other half
        return float(np.mean([float((((y[0].to(dev) - b[0](x)[0])**2)*M)[py+40:py+h-40, px+40:px+w-40].mean())/v[0] for y, M, b, v in sets[3 - n]]))
    if sweep:
        for p in (0., 1.):
            m, _ = local(p, lam) if p else (None, None)
            for l in (.12, .3, .7, 1.6, 3.5):
                x = [run(n, l*.5, m, outer=5) for n in (1, 2)]; d = (x[0] - x[1])[0, py+40:py+h-40, px+40:px+w-40]/2; say('adapt %.1f smoothing %.2f: unseen half %.5f | halves differ by %.2f %% of the peak' % (p, l, (unseen(x[0], 1) + unseen(x[1], 2))/2, 100*float(d.std())/peak))
        return
    names = [(c, i) for c in caps for i in range(3)]; SC = {q_: 1. for q_ in names}
    def calibrate():          # the data sets calibrate each other over the whole frame: picture of one half against the data of the other; their mean is kept (absolute sharpness: tile + shadow ruler)
        P = 384; win = torch.hann_window(P, device=dev)[:, None]*torch.hann_window(P, device=dev)[None]; kyp, kxp = np.meshgrid(np.fft.fftfreq(P), np.fft.rfftfreq(P), indexing='ij'); kp = np.hypot(kyp, kxp).ravel(); th = np.arctan2(kyp, kxp).ravel(); neg = th < 0; th = np.where(neg, th + np.pi, th); ll = np.log(np.maximum(kp, 1e-6)); lk = fits[caps[0]]['sharp', 1]['lk']; nt = fits[caps[0]]['sharp', 1]['R2'].shape[1]
        num = np.zeros((len(names), P*(P//2 + 1)), complex); den = np.zeros(num.shape); wt = []
        for n in (1, 2):
            x = run(n, lam*.5, None, outer=5)
            for j, (y, M, b, v) in enumerate(sets[3 - n]):
                m = b[0](x)[0]; z = y[0].to(dev); pos = [(yy, xx) for yy in range(py + 8, py + h - P - 7, 256) for xx in range(px + 8, px + w - P - 7, 256) if float(M[yy:yy+P:32, xx:xx+P:32].min()) > .9]
                for q_ in range(0, len(pos), 32): f_ = lambda v_: torch.fft.rfft2(torch.stack([(lambda t: (t - (t*win).sum()/win.sum())*win)(v_[a_:a_+P, b_:b_+P]) for a_, b_ in pos[q_:q_+32]])); A_, B_ = f_(z), f_(m); num[j] += (A_*B_.conj()).sum(0).cpu().numpy().ravel(); den[j] += (B_.abs()**2).sum(0).cpu().numpy().ravel()
        num = np.where(neg, num.conj(), num); R = np.zeros((len(names), len(lk), nt), complex); wg = np.zeros((len(names), len(lk))); er = np.zeros(R.shape)
        for a_, l0 in enumerate(lk):
            for b_ in range(nt): d = (th - np.pi*b_/nt + np.pi/2) % np.pi - np.pi/2; wrap = abs(th - np.pi*b_/nt - d) > 1; g = np.exp(-(ll - l0)**2/(2*.11**2) - d**2/(2*max(.2, .5/(math.exp(l0)*P))**2)); u = g > 1e-3; R[:, a_, b_] = (g[u]*np.where(wrap[u], num[:, u].conj(), num[:, u])).sum(1)/(g[u]*den[:, u]).sum(1)
            wg[:, a_] = [float((den[j]*(abs(ll - l0) < .15)).sum())/sets[0][j][3][0] for j in range(len(names))]
        for a_, l0 in enumerate(lk):          # where a set has almost no signal at this scale it keeps its blur
            for b_ in range(nt): d = (th - np.pi*b_/nt + np.pi/2) % np.pi - np.pi/2; g = np.exp(-(ll - l0)**2/(2*.11**2) - d**2/(2*max(.2, .5/(math.exp(l0)*P))**2)); u = g > 1e-3; er[:, a_, b_] = [((g[u]**2*den[j, u]).sum()*sets[1][j][3][0]*float((win**2).sum()))**.5/(g[u]*den[j, u]).sum() for j in range(len(names))]
        co = (kp > 1/60) & (kp < 1/28); s_ = np.array([num[j][co].sum().real/den[j][co].sum() for j in range(len(names))]); s_ = s_/s_[1]; R = R/s_[:, None, None]; g0 = np.exp((np.log(R)*(wg/wg.sum(0))[:, :, None]).sum(0)); R = 1 + (R/g0[None] - 1)/(1 + (er/.05)**2)
        say('calibration: contrast scale ' + ' '.join('%.3f' % v for v in s_) + ' | strength of the blur changed by % at ' + ' '.join('%.0f' % (1/math.exp(v)) for v in lk[::2]) + ' px: ' + ' / '.join('%s%s ' % (c[0], 'RGB'[i]) + ' '.join('%+.0f' % (100*(abs(R[j, a_]).mean() - 1)) for a_ in range(0, len(lk), 2)) for j, (c, i) in enumerate(names)))
        off0 = {q_: B[q_](C[q_[1]][None])[0] + L for q_ in names}
        for j, (c, i) in enumerate(names): sp = fits[c]['sharp', i]; sp['R2'] = sp['R2']*R[j]; b = ff.Blur(GH, GW, sp, q=q[c]); b.w = B[c, i].w; b.T = b.T*G_; B[c, i] = b; sc_[c, i] = (sc_[c, i][0]/float(s_[j]), sc_[c, i][1]/float(s_[j]))
        colour()
        for j, (c, i) in enumerate(names):
            off1 = B[c, i](C[i][None])[0] + L
            for n in range(3): y, M, _, v = sets[n][j]; sets[n][j] = (((y.to(dev) + off0[c, i])/float(s_[j]) - off1).cpu(), M, [B[c, i]], [v[0]/float(s_[j])**2])
        x = run(0, lam, None, outer=5)          # the coarsest scales (flat field, scattered light) of the other sets follow the reference
        lo = torch.exp(-2*math.pi**2*22.**2*k**2)
        for j in range(len(names)):
            if j == 1: continue
            y, M, b, v = sets[0][j]; r = (y[0].to(dev) - b[0](x)[0])*M; r = torch.fft.irfft2(torch.fft.rfft2(r)*lo, s=(GH, GW))/torch.fft.irfft2(torch.fft.rfft2(M)*lo, s=(GH, GW)).clamp(min=.05)
            for n in range(3): y, M, b, v = sets[n][j]; sets[n][j] = ((y.to(dev) - r).cpu(), M, b, v)
    for _ in range(calib): calibrate()
    if calib and not region: [np.save(f'{out}/tfcal_{c}.npy', fits[c], allow_pickle=True) for c in caps]
    if check:          # what does one picture not explain?  residual of every set by scale, in units of its noise, and how much of it fits the picture itself (a wrong blur) or the other colours
        xs = [run(n, lam*.5, None) for n in (1, 2)]; sc = (60, 40, 28, 20, 15, 11, 9, 7)
        say('picture of one half against the data of the other: residual / noise at (px) ' + ' '.join('%5d' % v for v in sc)); W2 = float((sets[0][0][1]**2).sum())
        for j, (c, i) in enumerate(names):
            P = 384; win = torch.hann_window(P, device=dev)[:, None]*torch.hann_window(P, device=dev)[None]; kp = torch.hypot(torch.fft.fftfreq(P, device=dev)[:, None], torch.fft.rfftfreq(P, device=dev)[None]); E = np.zeros(len(sc)); N1 = np.zeros(len(sc)); D1 = np.zeros(len(sc)); ms = 0; cnt = 0
            for n in (1, 2):
                y, M, b, v = sets[3 - n][j]; m = b[0](xs[n - 1])[0]; r = y[0].to(dev) - m; ms += float(((r*M)**2).mean()/v[0])/2
                for yy in range(py + 8, py + h - P - 7, 256):
                    for xx in range(px + 8, px + w - P - 7, 256):
                        if float(M[yy:yy+P:32, xx:xx+P:32].min()) < .9: continue
                        f_ = lambda t: torch.fft.rfft2((t - (t*win).sum()/win.sum())*win); R, Mf = f_(r[yy:yy+P, xx:xx+P]), f_(m[yy:yy+P, xx:xx+P]); cnt += 1
                        for a_, t in enumerate(sc): u = (kp > .85/t) & (kp < 1.15/t); E[a_] += float((R[u].abs()**2).mean())/(v[0]*float((win**2).sum())); N1[a_] += float((R[u]*Mf[u].conj()).real.sum()); D1[a_] += float((Mf[u].abs()**2).sum())
            E = E/max(cnt, 1)
            print('   %s %s mean %.2f          ' % (c, 'RGB'[i], ms), ' '.join('%5.1f' % q_ for q_ in E**.5), ' | blur off by %:', ' '.join('%+5.1f' % (100*q_) for q_ in N1/D1))
        return
    lmap, act = local(adapt, lam) if adapt else (None, torch.zeros(GH, GW, device=dev)); 
    for n in range(3 if halves else 1): X.append((run(n, lam*(1 if n == 0 else .5), lmap) + L)[0, py:py+h, px:px+w].cpu().numpy()/med[1]); say('picture %d, GPU peak %.1f GB' % (n, torch.cuda.max_memory_allocated()/2**30))
    chroma = np.stack([C[i][py:py+h, px:px+w].cpu().numpy() for i in range(3)])/med[1]; np.savez(f'{out}/whole_{name}.npz', L=np.stack(X), C=chroma.astype(np.float32), med=[med[i] for i in range(3)], peak=peak/med[1], floor=L/med[1], lam=lam, gain=gain, act=(act[py:py+h, px:px+w]/med[1]).cpu().numpy(), region=[y0, x0, h, w], area=area[c0][cut]); say('saved'); return X, chroma
if __name__ == '__main__':
    a = dict(v.split('=') for v in sys.argv[3:]); main(sys.argv[1], sys.argv[2].split(','), float(a.get('lam', .45)), float(a.get('gain', .25)), [int(v) for v in a['region'].split(',')] if 'region' in a else None, int(a.get('halves', 1)), adapt=float(a.get('adapt', 1)), sweep=int(a.get('sweep', 0)), check=int(a.get('check', 0)), calib=int(a.get('calib', 2)), law=int(a.get('law', 1)))
