"""patches: frame-by-frame solution of a target that fills the sensor.  The telescope's aberrations, the strength of the turbulence, the camera and the mount are known from one solved patch (state of
solve.py); what is left is one wavefront, flux and displacement field per frame and patch.  The sensor is read in horizontal strips (all chosen frames of a strip at once in GPU memory) and solved patch by
patch; the light statistics A, B of every patch are kept, the picture is made from all of them in one step afterwards (joint.py).
  Strip       the rows of the chosen frames that belong to one strip of the target, on the GPU
  Patches     solver: known physics + patch() -> statistics of both halves"""
import os, sys, json, math, time, types, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import fmfbd as fm, solve, mfbd, zero, rawio, motion, refraction
dev = 'cuda'; f32, f64, c64 = torch.float32, torch.float64, torch.complex64
class Strip:
    """raw sites (green, or all colours chs) of frames idx in the rows y0 .. y0+H of the target (H even), columns cols of the target (default: whole width); every frame shifted by its own even number of rows.
    Read by threads into the computer's memory; up() moves it to the GPU (so the next strip can wait outside the GPU's memory)"""
    def __init__(s, path, reg, ref, idx, y0, H, ch=1, threads=8, chunk=256, chs=None, cols=None, wait=False):
        A = rawio.open_raw(path); N, FH, FW = A.shape; off = A.offset; s.FH, s.FW, s.y0, s.H, s.ref, s.ch, s.chunk = FH, FW, y0, H, ref, ch, chunk; sh = reg[idx] - ref; ey = 2*np.round(sh[:, 1]/2).astype(int); ok = (y0 + ey >= 0) & (y0 + ey + H <= FH); s.idx = np.asarray(idx)[ok]; ey = ey[ok]; s.n = len(s.idx); s.pos = {int(i): j for j, i in enumerate(s.idx)}
        ex = 2*np.round(sh[ok, 0]/2).astype(int); s.xa, xb = (0, FW) if cols is None else (max(cols[0] + int(ex.min()), 0)//2*2, min(cols[1] + int(ex.max()) + 2, FW)//2*2); s.W = w = xb - s.xa
        s.chs = tuple(chs or (ch,)); s.lats = {}; s.lat = []; [(s.lats.__setitem__(c, list(range(len(s.lat), len(s.lat) + len(fm.lattices(c))))), s.lat.extend(fm.lattices(c))) for c in s.chs]; s.D = None; fd = os.open(path, os.O_RDONLY); s.raw = np.empty((s.n, H, w), np.uint8)
        def rd(j0, j1):
            b = np.empty((H, FW), np.uint8)
            for j in range(j0, j1):
                rawio.fill(fd, s.raw[j] if w == FW else b, off + (int(s.idx[j])*FH + y0 + int(ey[j]))*FW)
                if w < FW: s.raw[j] = b[:, s.xa:xb]
        with ThreadPoolExecutor(threads) as ex_: [f.result() for f in [ex_.submit(rd, k, min(k + 64, s.n)) for k in range(0, s.n, 64)]]
        os.close(fd)
        if not wait: s.up()
    def up(s):
        if s.D is not None: return s
        s.D = torch.empty(s.n, len(s.lat), s.H//2, s.W//2, dtype=torch.uint8, device=dev); buf = torch.empty(s.chunk, s.H, s.W, dtype=torch.uint8, pin_memory=True)
        for a in range(0, s.n, s.chunk):
            m = min(s.chunk, s.n - a); buf[:m].numpy()[...] = s.raw[a:a + m]; G = buf[:m].to(dev)
            for k, (r, c) in enumerate(s.lat): s.D[a:a + m, k] = G[:, (r - s.y0) % 2::2, c::2]
        s.raw = None; return s
class View:
    """frames of one patch cut out of a Strip: same interface as fmfbd.Frames (working grid = pixels of the sensor)"""
    at = fm.Frames.at
    def __init__(s, strip, reg, idx, crop, ch=None):
        assert fm.ZOOM == 1, 'the full-frame chain works on the pixels of the sensor: lambda/D must be 4.4 to 8.3 px'; ch = strip.ch if ch is None else ch; lat = strip.lats[ch]; y0, x0, H, W = crop; sh = reg[idx] - strip.ref; ex = 2*np.round(sh[:, 0]/2).astype(int); ey = 2*np.round(sh[:, 1]/2).astype(int); ok = (x0 + ex >= strip.xa) & (x0 + ex + W <= strip.xa + strip.W) & np.array([int(i) in strip.pos for i in idx]); s.idx = np.asarray(idx)[ok]; ex, ey, sh = ex[ok], ey[ok], sh[ok]; s.n = len(s.idx); s.H, s.W, s.ref, s.ch = H, W, strip.ref, ch
        s.r = torch.as_tensor(np.stack([sh[:, 1] - ey, sh[:, 0] - ex], 1), device=dev, dtype=f32); s.sub = [((strip.lat[k][0] - y0) % 2, (strip.lat[k][1] - x0) % 2) for k in lat]; s.nsub = s.dens = len(s.sub); s.P, s.Hs, s.Ws = 2, H//2, W//2; s.sbits = sum(((sy << 1) | sx) << (2*k) for k, (sy, sx) in enumerate(s.sub)); j = torch.as_tensor([strip.pos[int(i)] for i in s.idx], device=dev); r0 = (y0 - strip.y0)//2; assert (y0 - strip.y0) % 2 == 0 and r0 >= 0 and r0 + H//2 <= strip.H//2
        cols = [torch.as_tensor((x0 + sx + ex - strip.xa - strip.lat[k][1])//2, device=dev)[:, None] + torch.arange(W//2, device=dev)[None] for k, (sy, sx) in zip(lat, s.sub)]; s.D = torch.stack([torch.gather(strip.D[j, k, r0:r0 + H//2], 2, c[:, None].expand(-1, H//2, -1)) for k, c in zip(lat, cols)], 1)
class Patches:
    def __init__(s, cfg, state, log=print):
        s.log = log; s.K = {}
        if isinstance(state, solve.Solve):          # physics just found in this process
            s.P = P = state; s.g = P.g; s.inputs = None; s.lamo = getattr(P, 'lamo', None); P.log = lambda *a: None
            for c in P.caps: c['tr'] = c['tr'].to(dev); c['exposed'] = True
            P.S = P.sols = None; torch.cuda.empty_cache(); return
        s.P = P = solve.Solve(cfg, log=lambda *a: None); z = torch.load(state, weights_only=False); P.MOMENTS = z.get('moments', 0); s.inputs = z.get('inputs'); s.g = g = P.g; P.o.B = z.get('basis') if P.o.B is None else P.o.B; P.stat, P.r0 = z['stat'], z['r0']; P.part, P.small, P.tau = z.get('part'), z.get('small', False), z.get('tau'); P.set_turb(); P.tt0 = P.tt
        keep = {c['tag']: i for i, c in enumerate(P.cfg0)}
        for c in P.caps: [c.__setitem__(a, b) for a, b in z['caps'][keep[c['tag']]].items()]; c['oe'] = c['o'].exposed(P.vary(c)) if c.get('exposed') else c['o']; c['tr'] = c['tr'].to(dev)
        s.lamo = z.get('lamo', None); s.x = z.get('x')
    def session(s, c, idx, crop, strip, maps=None):
        P = s.P; keep = fm.Frames; fm.Frames = (lambda path, reg, ix, cr, ch=1, ref=None, **k: View(strip, reg, ix, cr, ch)) if strip is not None else keep
        try: q = fm.Session(c['tag'], idx, crop, c['det'], c['oe'], s.g, c['reg'], c['path'], [54, 232, 409], ref=c['ref'], stats=maps)
        finally: fm.Frames = keep
        q.set_gp(P.gp, c['av']); q.U0 = torch.zeros(P.gp.Cy, P.gp.Cx, 2, device=dev); q.set_smear(c['motion']['L'], c['motion']['var'], c['motion'].get('vib')); q.known = True; return q
    def colsession(s, c, q, ch, crop, strip, maps=None):          # the red or blue sites of the exposures of session q
        col = c['cols'][ch]; keep = fm.Frames; fm.Frames = (lambda path, reg, ix, cr, ch=1, ref=None, **k: View(strip, reg, ix, cr, ch)) if strip is not None else keep
        try: v = fm.Session(c['tag'], q.fr.idx, crop, col['det'], col['o'], s.g, c['reg'], c['path'], [54, 232, 409], ref=c['ref'], stats=maps)
        finally: fm.Frames = keep
        assert np.array_equal(v.fr.idx, q.fr.idx); v.gp = s.P.gp; v.tr = col['tr']*col['ratio']; v.ratio = col['ratio']; v.phase = col['phase']; v.U0 = q.U0 + torch.as_tensor(col['shift'], device=dev, dtype=f32); return v
    def meanK(s, k, q):          # transfer of the mean frame of capture k (random wavefronts of the known strength), once for all patches
        if k not in s.K: s.K[k] = s.P.mean_transfer(k, q)
        return s.K[k]
    def patch(s, crop, idx, strips=None, start=None, x0=None, T=1, its=20, K0=16, burn=2, rounds=2, nprop=4, L=6, lam=None, nstack=1024, keep_state=False, timing=None):
        """crop: y, x, H, W; idx: per capture two arrays of frames (halves); start: wavefronts of a neighbouring patch, per capture and half {frame: row} (c, lf, L, shift), else a search with K0 random
        starts; burn: rounds with the first picture; rounds: rounds that also renew the picture, the statistics of the last ones are averaged"""
        P, g = s.P, s.g; t0 = time.time(); tm = {}; caps = P.caps; P.crop = tuple(crop)
        def tick(n): nonlocal t0; torch.cuda.synchronize(); t = time.time(); tm[n] = tm.get(n, 0) + t - t0; t0 = t
        S = [[None]*len(caps) for _ in (0, 1)]; fm_stack = fm.Session.stack
        for k, c in enumerate(caps):
            c['crop'] = P.crop; allf = np.sort(np.concatenate(idx[k])); m = allf[np.unique(np.linspace(0, len(allf) - 1, nstack).astype(int))]
            q = s.session(c, m, P.crop, strips[k] if strips else None); c['maps'] = q.maps(); q.tr = c['tr']; Kb = s.meanK(k, q)
            if k == 0 or len(allf) > best: best = len(allf); base = (q.stack_q.clone(), Kb, q.sig2, q.mean_full.clone())
            for h in (0, 1): S[h][k] = s.session(c, idx[k][h], P.crop, strips[k] if strips else None, c['maps'])
            del q
        tick('load'); P.S = S; P.sols = [fm.Solver(S[h], P.sd, ostat=P.ost, static=P.stat) for h in (0, 1)]; sig2 = S[0][0].sig2; lam = lam or s.lamo or .05
        for h in (0, 1):
            sol = P.sols[h]
            for k, c in enumerate(caps):
                v = S[h][k]; v.T = T; sol.init_turb(v, T, c['dt'], sd=c.get('sd')); l = c['lamt']; v.lamt = l.clone() if l.shape[0] == T else l.mean(0, keepdim=True).expand(T, -1).clone(); sol.upd_rho(v); v.stat = c.get('stat', P.stat).clone(); v.tr = c['tr']; v.lfm = 0.0; v.eps = c.get('eps', .3); v.sd0 = c.get('sd0'); v.holdl = True; v.r0l = None; v.c = v.stat[None].expand(v.n, -1).clone(); v.c[:, :2] = 0
                v.new = torch.arange(v.n, device=dev)          # frames whose wavefront has to be searched
                if start is not None:
                    j = start[k][h]; r = np.array([j['pos'].get(int(i), -1) for i in v.fr.idx]); u = torch.as_tensor(np.where(r >= 0)[0], device=dev); pick = torch.as_tensor(r[r >= 0], device=dev); v.new = torch.as_tensor(np.where(r < 0)[0], device=dev)
                    for q in ('c', 'lf', 'L'): getattr(v, q)[u] = j[q][pick]
                    v.a[u, :2] = j['a'][pick]
        if x0 is None: Y, Kb, s2, mf = base; ob = types.SimpleNamespace(Hg=g.Hf, Wg=g.Wf, _admm=None, sig2=None); n = sum(q.n for q in S[0]); x0 = mfbd.solve_object_admm(ob, g.fromq(4*Y*torch.conj(Kb)).to(torch.complex128)*n, g.fromq(Kb.abs()**2).double()*n, mf, lam*n/480, iters=400, tol=0, sig2=sig2)
        X = [v.float().clone().to(dev) for v in x0] if isinstance(x0, (list, tuple)) else [x0.float().clone(), x0.float().clone()]; P.x = [v.double() for v in X]; tick('first picture'); P.ob = [types.SimpleNamespace(Hg=g.Hf, Wg=g.Wf, _admm=None, sig2=None) for _ in (0, 1)]; acc = {}; stat = {}; seg = lambda h: [torch.arange(v.n - v.n % T, device=dev).view(-1, T) for v in S[h]]; G = P.gen; nll = [0, 0]
        for h in (0, 1):
            sol = P.sols[h]; kw = dict(gen=G, learn=False, gsb=2048//T, accum=False, stats=False)
            sg = seg(h) if start is None else [v.new.view(-1, 1) for v in S[h]]
            if start is None or (T == 1 and any(len(q) for q in sg)): sol.round_seg(X[h], sg, search=1, B=min(4, K0), K0=K0, wits=3, its=its, **kw)
            tick('search')
            for v in S[h]: (sol.model_error(v, X[h], relax=1.) if P.MERR else None)
            for r in range(burn): sol.round_post(X[h], seg(h), nprop, L, gsb=2048//T, gen=G, learn=False, lwarp=False, accum=False, stats=False, wits=2 if r == 0 else 1)
            tick('burn')
        for r in range(rounds):
            w = 1/(r + 1) if r else 1.0
            for h in (0, 1):
                sol = P.sols[h]; [sol.model_error(v, X[h]) for v in S[h]] if P.MERR else None; sol.round_post(X[h], seg(h), nprop, L, gsb=2048//T, gen=G, learn=False, lwarp=False); fb = float(torch.exp(S[h][0].lf).mean()); nll[h] = sol.nll; acc = sol.acc
                w = 1.0 if r < 1 else 1/r
                for k, v in enumerate(S[h]): v.lf -= math.log(fb); q = (v.w*v.AB[0]/fb, v.w*v.AB[1]/fb**2, v.n); p = stat.get((h, k), q); stat[h, k] = (p[0]*(1 - w) + w*q[0], p[1]*(1 - w) + w*q[1], v.n)
                tick('rounds'); A = g.fromq(sum(stat[h, k][0] for k in range(len(caps)))); B = g.fromq(sum(stat[h, k][1] for k in range(len(caps)))); P.x[h] = mfbd.solve_object_admm(P.ob[h], A.to(torch.complex128), B.double(), P.x[h]*(fb if r == 0 else 1), lam, iters=200, tol=0, sig2=sig2); X[h] = P.x[h].float(); tick('picture')
        out = dict(crop=np.array(crop), x=[v.clone() for v in X], stats=stat, n=[[v.n for v in S[h]] for h in (0, 1)], sig2=sig2, nll=nll, acc=acc, tm=tm, tms={k: sum(q.tm.get(k, 0) for q in P.sols) for k in P.sols[0].tm})
        out['state'] = [[dict(pos={int(i): j for j, i in enumerate(v.fr.idx)}, c=v.c.clone(), lf=v.lf.clone(), L=v.L.clone(), a=v.a[:, :2].clone()) for v in (S[0][k], S[1][k])] for k in range(len(caps))]; out['afull'] = [[v.a.clone() for v in (S[0][k], S[1][k])] for k in range(len(caps))]; P.S = P.sols = None; return out
class Fine:
    """second level.  Air layers far above the telescope show every direction a wavefront of its own (a layer at 3 km shifts by the telescope's diameter within 14 arcsec): over a large window one wavefront per
    frame describes only a third to a half of the fine light, and the picture loses contrast.  Small windows cannot find a wavefront alone; but they need only the difference from the wavefront of the large
    window around them: expected value = that wavefront, strength = the part of the turbulence that differs from place to place, learned by order from the frames.
      Fine(P, size): solver for small windows with the physics of P (solve.Solve);   window(...) -> statistics A, B like Patches.patch"""
    def __init__(s, P, cfg, size, img=None, simple=False, colours=()):
        s.colours = tuple(colours); s.big = P; cf = json.loads(P.settings); cf['crop'] = [*P.crop[:2], *size]; known = {c['tag']: c['spread'] for c in P.caps}; keep = refraction.measure, zero.level          # refraction and camera as measured for P: no need to read the frames again
        refraction.measure = lambda c, *a, **k: dict(vec=known[c['tag']], red=(0, 0), blue=(0, 0), rest=0.0, ok=True, blur=(0, 0, 0)); zero.level = lambda *a, **k: (0.0, 0.0); lev = dict(zero.LEVEL)
        try: s.P = Q = solve.Solve(cf, log=lambda *a: None)
        finally: refraction.measure, zero.level = keep
        zero.LEVEL = lev; s.g = Q.g; Q.MOMENTS = P.MOMENTS; Q.tau = P.tau if P.MOMENTS else Q.tau; Q.o.B = P.o.B; Q.stat, Q.r0 = P.stat.clone(), P.r0; Q.set_turb(); Q.tt0 = Q.tt; s.size = size
        if hasattr(Q.gp, 'layer'): Q.apart(torch.rand(Q.g.Hf, Q.g.Wf, device=dev, generator=Q.gen) if img is None else img)
        for k, (c, b) in enumerate(zip(Q.caps, P.caps)):
            [c.__setitem__(v, b[v]) for v in ('lamt', 'lfm', 'stat', 'r0', 'blur', 'fast', 'slow', 'r0h', 'eps', 'sd', 'motion') if b.get(v) is not None]; c['av'] = Q.gp.av0(P.gp.r0(b['av'])) if hasattr(Q.gp, 'layer') else b['av']; c['oe'] = c['o'].exposed(Q.vary(c)); c['tr'] = Q.transfer(Q.o, k)
            pb = P.part[0] if P.part is not None else 1.0; v = Q.tt.sd.double()**2*((b.get('r0h') or .2)/Q.tt.r0)**(-5/3)*pb; v[:2] = 1e-6; c['diff'] = v.float()          # start value of the local part
        s.paint(P)
        if simple: s.simplify()
    def paint(s, P):          # optics, common transfer, camera and first guess of the shift (refraction) of the other colours
        Q = s.P; T_ = Q.cfg['telescope']; bd = lambda ch: tuple(T_.get('bands', {}).get(str(ch), Q.BANDS[ch]))
        for k, c in enumerate(Q.caps):
            c['cols'] = {}
            for ch in s.colours:
                o0 = fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=bd(ch), lams=Q.cfg.get('lams', 3), J=Q.J, basis=Q.cfg.get('basis', 'turbulence')); o0.B = P.o.B if o0.B is not None else None; o0.ch = ch; sp = np.asarray(c['spread'], float); o = (o0.disperse(sp) if np.any(sp) else o0).exposed(Q.vary(c)); o.ch = ch
                c['cols'][ch] = dict(o=o, tr=Q.transfer(o0, k), det=Q.detector(c, ch), ratio=1.0, shift=(refraction.centre(bd(ch)) - refraction.centre(bd(1)))*sp, phase=bd(1)[0]/bd(ch)[0], band=bd(ch))
    def session(s, c, idx, crop, strip, maps=None): return Patches.session(s, c, idx, crop, strip, maps)
    def colsession(s, *a, **k): return Patches.colsession(s, *a, **k)
    def meanK(s, k, q):            # transfer of the mean frame, once for all windows
        s.K = getattr(s, 'K', {})
        if k not in s.K: s.K[k] = s.P.mean_transfer(k, q)
        return s.K[k]
    def likeness(s, rho=.7):       # start values: correlation of the wavefronts of neighbouring windows and the spread that is left
        s.od = torch.as_tensor(s.P.ord0, device=dev)
        for c in s.P.caps: l = c['lamt'].mean(0); c['rho'] = torch.full_like(l, rho); c['cond'] = l*(1 - rho**2); c['full'] = l.clone()
    def pairs(s, c, vs):           # what one window says about them, by radial order: rho, spread
        d = torch.cat([v.c - v.stat for v in vs]); m = torch.cat([v.near for v in vs]); w = 1/c['full'].clamp(min=1e-12); r, q = torch.zeros_like(w), torch.zeros_like(w)
        for n in range(2, int(s.od.max()) + 1): j = s.od == n; a = float(((d*m)[:, j]*w[j]).sum()/((m**2)[:, j]*w[j]).sum().clamp(min=1e-9)); a = min(max(a, 0.0), .98); r[j] = a; q[j] = float((((d - a*m)**2)[:, j]*w[j]).mean())*c['full'][j]
        return r, q
    def learn_pairs(s, k, pair, w=.12): c = s.P.caps[k]; c['rho'] = (1 - w)*c['rho'] + w*pair[0]; c['cond'] = torch.exp((1 - w)*torch.log(c['cond'].clamp(min=1e-12)) + w*torch.log(pair[1].clamp(min=1e-12)))
    kmax = .165          # finest scale (cycles/px) that the wavefronts are fitted to; the frames show nothing beyond
    def inform(s, H, c):           # share of the wavefront's variance that the frames decide, by radial order 2 ... 7 (1: measured, 0: only the expected value is known).  H: mean curvature of the misfit
        H = H.double(); l = c['lamt'].mean(0).double().clamp(min=1e-12); pr = torch.full((len(H),), 1e-6, device=dev, dtype=f64); m = min(len(l), len(H)); pr[2:m] = 1/l[2:m]; V = torch.diagonal(torch.linalg.inv(H + torch.diag(pr)))[:m]/l[:m]; o = torch.as_tensor(s.P.ord0, device=dev)[:m]; return np.array([1 - float(V[o == n].mean()) for n in range(2, 8)])
    def knowledge(s, crop, idx, strips, pics):
        """how well every window can measure the wavefronts, from its picture alone: curvature of the misfit for random wavefronts of the known strength (frames only lend their noise level)"""
        P, g = s.P, s.g; P.crop = tuple(crop); c = P.caps[0]; c['crop'] = P.crop; ix = np.sort(np.concatenate(idx[0])); v = s.session(c, ix[np.linspace(0, len(ix) - 1, 128).astype(int)], P.crop, strips[0]); sol = fm.Solver([v], P.sd, ostat=P.ost, static=P.stat); sol.init_turb(v, 1, c['dt'], sd=c.get('sd')); v.tr = c['tr']; v.stat = c.get('stat', P.stat).clone(); v.eps = .35; out = []
        v.c = v.stat + torch.randn(v.n, len(v.stat), device=dev, generator=P.gen)*c['lamt'].mean(0).sqrt(); v.c[:, :2] = 0; cut = (slice(g.py, g.py + g.H), slice(g.px, g.px + g.W)); f = float(v.mean_full.float()[cut].mean()); f0 = None; ref = float(pics(crop)[0][cut].mean())
        for x in pics.each: x = x*f/ref; v.kept = None; v.Hd_ = None; out.append(s.inform(sol.keep(v, x, torch.arange(min(96, v.n), device=dev))[2], c))
        return np.array(out)
    def place(s, crops, idx, strips, pics, n=128):          # shift of the frames against the start picture: the registration follows the light, which the fixed aberrations displace.  The same for the whole field: median over windows; -> per capture (y, x) px
        P, g = s.P, s.g; cut = (slice(g.py, g.py + g.H), slice(g.px, g.px + g.W)); out = []
        for k, c in enumerate(P.caps):
            D = []
            for crop in crops:
                P.crop = c['crop'] = tuple(crop); ix = np.sort(np.concatenate(idx[k])); v = s.session(c, ix[np.linspace(0, len(ix) - 1, n).astype(int)], P.crop, strips[k]); sol = fm.Solver([v], P.sd, ostat=P.ost, static=P.stat); sol.init_turb(v, 1, c['dt'], sd=c.get('sd')); v.tr = c['tr']; v.stat = c.get('stat', P.stat).clone()
                v.c = v.stat + torch.randn(v.n, len(v.stat), device=dev, generator=P.gen)*c['lamt'].mean(0).sqrt(); v.c[:, :2] = 0; x = sum(pics(crop))/2; x = x.float()*(v.mean_full.float()[cut].mean()/x[cut].mean()); D.append(sol.displaced(v, g.toq(torch.fft.rfft2(x))/4*v.tr, torch.arange(v.n, device=dev), its=4).cpu().numpy()); del v, sol
            out.append((np.median(np.array(D), 0), np.array(D).std(0)))
        return out
    def quick(s, A, B, x, sig2):
        """picture for the next round: Wiener filter with the target's own spectrum (one step; the slope rule is applied once, to the joined picture)"""
        g = s.g
        if getattr(s, 'rg_', None) is None: k = s.kfull(); e = np.geomspace(1/300., .5, 26); i = np.clip(np.digitize(k, e), 1, 25); s.rg_ = torch.as_tensor(i, device=dev); s.rc_ = np.log(np.sqrt(e[:-1]*e[1:])); s.lk_ = np.log(np.maximum(k, 1/300.))
        ok = B > 1e-5*B.max(); vn = 2*sig2*g.Hf*g.Wf/B.clamp(min=1e-12*B.max()); add = lambda v: torch.zeros(26, device=dev, dtype=f64).index_add_(0, s.rg_.reshape(-1), v.reshape(-1).double())[1:].cpu().numpy()          # spectrum of the target: power of the unsmoothed picture minus its noise
        w = B*ok; p = add((A.abs()**2/B.clamp(min=1e-12*B.max())**2 - vn)*w)/np.maximum(add(w), 1e-30); k = np.exp(s.rc_); f = (k > 1/60.) & (k < 1/9.) & (p > 0); q = np.log(np.maximum(p, 1e-12)); sl, c = np.polyfit(s.rc_[f], q[f], 1); q = np.where((k < 1/9.) & (p > 0), q, c + sl*s.rc_); P = torch.as_tensor(np.exp(np.interp(s.lk_, s.rc_, q)), device=dev)          # beyond 9 px the power law of the coarser scales
        mu = 2*sig2*g.Hf*g.Wf/P; mu[0, 0] = 0; return torch.fft.irfft2(A/(B + mu + 1e-12*B.max()), s=(g.Hf, g.Wf)).clamp(min=0)
    PER = (90, 60, 40, 28, 19.2, 14, 11, 9, 7.6)
    def strengthen(s, sol, v, x, n=192, lim=2.0):
        """contrast of a first picture, scale by scale, from the power of the frames: wavefronts that are only roughly right put detail in its place but too weak; the model must have the power of the frames"""
        g = s.g; q = sol.agreement(v, x, n=n, periods=s.PER); f = np.clip(np.nan_to_num(q['share'], nan=1.0), 1/lim**2, lim**2)**-.5; k = np.log(1/np.array(s.PER)); G = torch.as_tensor(np.interp(np.log(np.maximum(s.kfull(), 1e-4)), k, f), device=dev, dtype=f32); G[0, 0] = 1.0; return torch.fft.irfft2(torch.fft.rfft2(x)*G, s=(g.Hf, g.Wf)).clamp(min=0)
    def kfull(s):
        if getattr(s, 'kf_', None) is None: s.kf_ = np.hypot(np.fft.fftfreq(s.g.Hf)[:, None], np.fft.rfftfreq(s.g.Wf)[None])
        return s.kf_
    def simplify(s, n=1024):
        """one wavelength and a constant wavefront per frame instead of 3 wavelengths and up to 4 patterns: 6 times less to calculate.  The average effect (colour band, refraction, change during the exposure)
        goes into the common transfer: factor <conj(H1) H>/<|H1|^2> over random wavefronts of the known strength"""
        Q, g = s.P, s.g; T_ = Q.cfg['telescope']; o0 = Q.o; keep = fm.KMAX; fm.KMAX = min(keep, s.kmax); o1 = fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=tuple(T_.get('bands', {}).get('1', Q.BANDS[1])), lams=1, J=Q.J, basis=Q.cfg.get('basis', 'turbulence')); fm.KMAX = keep; o1.ch = getattr(o0, 'ch', 1)
        for c in Q.caps:
            sd = c['sd'].clone(); sd[:2] = 0; st = c.get('stat', Q.stat); a = b = 0
            for _ in range(0, n, 128): w = st + torch.randn(128, len(sd), device=dev, generator=Q.gen)*sd; h, h1 = g.otf(c['oe'].psf(w)), g.otf(o1.psf(w)); a = a + (h1.conj()*h).sum(0); b = b + (h1.abs()**2).sum(0)
            r = a/b.clamp(min=1e-9*float(b.max())); c['tr'] = c['tr']*torch.where(b > 1e-6*b.max(), r, 0*r); c['oe'] = o1; s.fr_ = r
            for ch, q in c['cols'].items():
                fm.KMAX = min(keep, s.kmax); o2 = fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=q['band'], lams=1, J=Q.J, basis=Q.cfg.get('basis', 'turbulence')); fm.KMAX = keep; o2.ch = ch; a = b = 0
                for _ in range(0, n, 128): w = st + torch.randn(128, len(sd), device=dev, generator=Q.gen)*sd; h, h1 = g.otf(q['o'].psf(w)), g.otf(o2.psf(w)); a = a + (h1.conj()*h).sum(0); b = b + (h1.abs()**2).sum(0)
                r = a/b.clamp(min=1e-9*float(b.max())); q['tr'] = q['tr']*torch.where(b > 1e-6*b.max(), r, 0*r); q['o'] = o2
    def window(s, crop, S0, x0, strips=None, burn=2, rounds=2, nprop=4, L=6, lam=.02, gsb=2048, learn=True, use=None, own=False, tm=None, its=0, check=True, search=0, sits=15, settle=0, again=(), merr=1, lift=(), rho=None, relax=1.0, probe=None, part=1, wlast=1, colfit=1, centre=None):
        """crop: y, x, h, w inside the large window; S0: per half and capture the solved large window (c, lf, L, a, U0, crop, fr.idx); x0: per half its picture on its own grid.  own: ignore the large window's
        wavefront as expected value (only as start).  part: all rounds but the last take only every part-th frame (the picture settles early; more frames in the last round are worth more than more rounds).  colfit: 0: the other colours only help the picture, not the wavefronts.  centre: shift of the frames of every capture against the picture (place), the same in all windows, otherwise they end apart from each other"""
        P, g = s.P, s.g; P.crop = tuple(crop); b0 = S0[0][0]; B = s.big; bg = B.g; dy, dx = crop[0] - B.crop[0], crop[1] - B.crop[1]; S = [[None]*len(P.caps) for _ in (0, 1)]; tm = {} if tm is None else tm; t0 = time.time()
        def tick(n): nonlocal t0; torch.cuda.synchronize(); t = time.time(); tm[n] = tm.get(n, 0) + t - t0; t0 = t
        for k, c in enumerate(P.caps):
            c['crop'] = P.crop; al = np.sort(np.concatenate([S0[h][k]['idx'] for h in (0, 1)])); q = s.session(c, al[np.unique(np.linspace(0, len(al) - 1, 512).astype(int))], P.crop, strips[k] if strips else None); mp = q.maps()
            if search and (k == 0 or len(al) > base[3]): q.tr = c['tr']; base = (q.stack_q.clone(), s.meanK(k, q), q.mean_full.clone(), len(al), q.n)          # mean of the registered frames and its transfer
            del q
            for h in (0, 1):
                z = S0[h][k]; v = S[h][k] = s.session(c, z['idx'], P.crop, strips[k] if strips else None, mp); v.C_ = None; pos = {int(i): j for j, i in enumerate(z['idx'])}; j = torch.as_tensor([pos[int(i)] for i in v.fr.idx], device=dev); m = 0.0
                if 'c' in z: v.c[:] = z['c'][j]; v.lf[:] = z['lf'][j]; v.L[:] = z['L'][j]          # without: flux and motion as measured by the registration
                if 'c' not in z: pass
                elif 'sh' in z: m = z['sh'][j]
                else: cl = B.gp.cell; f = (z['a'][j] @ B.gp.B).view(-1, 2, B.gp.Cy, B.gp.Cx) + (z['U0'].permute(2, 0, 1)[None] if torch.is_tensor(z['U0']) else 0.0); u = torch.linspace(.15, .85, 5, device=dev); yy, xx = (dy + u*g.H)/cl/(B.gp.Cy - 1)*2 - 1, (dx + u*g.W)/cl/(B.gp.Cx - 1)*2 - 1; G = torch.stack(torch.broadcast_tensors(xx[None, :], yy[:, None]), -1)[None].expand(len(f), -1, -1, -1); m = torch.nn.functional.grid_sample(f, G, align_corners=True).mean((2, 3))
                v.a[:, :2] = 0 if search else m/P.gp.sg
                if search: v.c[:] = c.get('stat', P.stat); v.c[:, :2] = 0          # flux and motion are the same everywhere in the field, the wavefront is not
        tick('load'); P.S = S; P.sols = [fm.Solver(S[h], P.sd, ostat=P.ost, static=P.stat) for h in (0, 1)]; iy = (torch.arange(g.Hf, device=dev) - g.py + dy + bg.py).clamp(0, bg.Hf - 1); ix = (torch.arange(g.Wf, device=dev) - g.px + dx + bg.px).clamp(0, bg.Wf - 1); sig2 = S[0][0].sig2; cut = (slice(g.py, g.py + g.H), slice(g.px, g.px + g.W)); X = [x0[h].float()*(S[h][0].mean_full.float()[cut].mean()/x0[h].float()[cut].mean()) for h in (0, 1)] if x0 is not None and x0[0].shape == (g.Hf, g.Wf) else [x0[h][iy][:, ix].float() for h in (0, 1)] if x0 is not None else [S[h][0].mean_full.float().clone() for h in (0, 1)]
        for h in (0, 1):
            for k, c in enumerate(P.caps):
                v = S[h][k]; v.T = 1; P.sols[h].init_turb(v, 1, c['dt'], sd=c.get('sd')); v.stat = c.get('stat', P.stat).clone(); v.lamt = c['lamt'].mean(0, keepdim=True).clone() if own else c['diff'][None].clone(); v.lamt[:, :2] = fm.TILT2 if hasattr(v.gp, 'sg') else v.lamt[:, :2]; v.tr = c['tr']; v.lfm = 0.0; v.eps = .35; v.sd0 = None; v.holdl = True; v.known = True
                if not own:          # expected value rho x (neighbours' wavefront), spread 'diff': as for two directions through the same turbulence
                    m_ = S0[h][k]; pos = {int(i): j for j, i in enumerate(m_['idx'])}; m_ = (m_['mu'] if 'mu' in m_ else m_['c'])[torch.as_tensor([pos[int(i)] for i in v.fr.idx], device=dev)] - v.stat; m_[:, :2] = 0; rh = c['rho'] if rho is None else rho[k]; v.near = m_; v.mu = m_*rh; v.lamt = (c['cond'] if rho is None else c['full']*(1 - rh**2))[None].clone(); v.lamt[:, :2] = fm.TILT2 if hasattr(v.gp, 'sg') else v.lamt[:, :2]
        P.x = [v.double() for v in X]; ob = [types.SimpleNamespace(Hg=g.Hf, Wg=g.Wf, _admm=None, sig2=None) for _ in (0, 1)]; stat = {}; nll = [0, 0]; acc = {}
        if centre is not None: [setattr(S[h][k], 'U0', S[h][k].U0 + torch.as_tensor(centre[k], device=dev, dtype=f32)) for h in (0, 1) for k in range(len(P.caps))]
        if search:              # nothing known from the neighbours: wavefront of every frame searched from K0 = search random starts, with the picture x0 or, without one, the picture from the mean frame
            if x0 is None: Y, Kb, mf, _, m = base; x = s.quick(g.fromq(4*Y*torch.conj(Kb)).to(torch.complex128)*m, g.fromq(Kb.abs()**2).double()*m, mf.double(), sig2).float(); X = [x.clone(), x.clone()]
            for h in (0, 1): P.sols[h].round_seg(X[h], [torch.arange(v.n, device=dev)[:, None] for v in S[h]], search=1, B=min(4, search), K0=search, wits=3, its=sits, gen=P.gen, learn=False, gsb=gsb, accum=False, stats=False)
            if probe: probe('search', X, P.sols[1].nll)
            tick('search')
        if x0 is None:          # first picture: the frames undone with the expected wavefronts as they are
            for h in (0, 1):
                sol = P.sols[h]; seg = [torch.arange(v.n, device=dev)[:, None] for v in S[h]]; sol.round_post(X[h], seg, 0, 0, gsb=gsb, gen=None, learn=False, lwarp=False, wits=3, accum=True)
                P.x[h] = s.quick(g.fromq(sum(v.w*v.AB[0] for v in S[h])).to(torch.complex128), g.fromq(sum(v.w*v.AB[1] for v in S[h])).double(), P.x[h], sig2); X[h] = P.x[h].float()
                for _ in range(2): X[h] = s.strengthen(sol, S[h][0], X[h])
                P.x[h] = X[h].double()
            if probe: probe('first picture', X, sol.nll)
            tick('first picture')
        if s.colours:
            for k, c in enumerate(P.caps):
                mp = {}
                for h in (0, 1):
                    v = S[h][k]; v.cols = []
                    for ch in s.colours: q = s.colsession(c, v, ch, P.crop, strips[k] if strips else None, mp.get(ch)); mp[ch] = q.maps(); q.fit = bool(colfit); v.cols.append(q)
            tick('colours')
        def tune(h, its):          # brightness and shift of the colours in this window; the next window starts from them
            for k, c in enumerate(P.caps):
                v = S[h][k]; P.sols[h].calibrate(v, X[h], its=its)
                for q in v.cols: d = c['cols'][q.fr.ch]; d['ratio'] = q.ratio; d['shift'] = (q.U0 - v.U0).mean((0, 1)).cpu().numpy()
        few = lambda v, r: torch.arange((r % part) if r < burn + settle + rounds - 1 else 0, v.n, part if r < burn + settle + rounds - 1 else 1, device=dev)
        for r in range(burn + settle + rounds):          # burn: picture fixed; settle: picture renewed, statistics not kept
            for h in (0, 1):
                sol = P.sols[h]; seg = [few(v, r)[:, None] for v in S[h]]; keep = r >= burn
                if s.colours: tune(h, 3 if r == 0 else 1)
                if r in again: sol.round_seg(X[h], seg, search=1, B=2, K0=max(search//2, 4), wits=1, its=sits, gen=P.gen, learn=False, gsb=gsb, accum=False, stats=False)
                if P.MERR and r >= merr: [sol.model_error(v, X[h], n=128, relax=1. if r == merr else .5, among=few(v, r - 1)) for v in S[h]]          # first round without: the local part has to be found before what is left can be called noise
                sol.round_post(X[h], seg, nprop, L, gsb=gsb, gen=P.gen, learn=learn and r >= burn - 1, lwarp=False, accum=keep, stats=keep, wits=2 if r == 0 else wlast if r == burn + settle + rounds - 1 else 1); acc = sol.acc
                if r == 0: [setattr(S[q][k], 'Hd_', v.kept[4]) for q in (0, 1) for k, v in enumerate(S[h])] if h == 0 else None
                if probe: probe(f'round {r} half {h}', X, sol.nll)
                if not keep: continue
                nll[h] = sol.nll; fb = float(torch.exp(S[h][0].lf).mean()); w = 1/(max(r - burn - settle, 0) + 1) if part == 1 else 1.0
                for k, v in enumerate(S[h]): v.lf -= math.log(fb); [stat.__setitem__((h, k + len(P.caps)*i), (lambda q, p: (p[0]*(1 - w) + w*q[0], p[1]*(1 - w) + w*q[1], v.n))((v.w*a/fb, v.w*b/fb**2), stat.get((h, k + len(P.caps)*i), (v.w*a/fb, v.w*b/fb**2)))) for i, (a, b) in enumerate([v.AB, *v.ABc])]          # captures of the other colours follow those of the first
                AA, BB = g.fromq(sum(v[0] for (a, _), v in stat.items() if a == h)).to(torch.complex128), g.fromq(sum(v[1] for (a, _), v in stat.items() if a == h)).double()
                xo = P.x[h]*(fb if r == burn else 1); xn = s.quick(AA, BB, P.x[h], sig2) if its == 0 else mfbd.solve_object_admm(ob[h], AA, BB, xo, lam, iters=its, tol=0, sig2=sig2); P.x[h] = xn if relax == 1 or r == burn + settle + rounds - 1 else (xo + relax*(xn - xo)).clamp(min=0); X[h] = P.x[h].float()          # relax > 1: further than the step, because the wavefronts have adapted to the errors of the old picture
                if r in lift: X[h] = s.strengthen(sol, S[h][0], X[h]); P.x[h] = X[h].double()          # picture brought to the power of the frames
        tick('rounds'); [tm.__setitem__('  ' + a, tm.get('  ' + a, 0) + b) for q in P.sols for a, b in q.tm.items()]; out = dict(crop=np.array(crop), pad=np.array([g.py, g.px]), x=[v.clone() for v in X], stats=stat, n=[[v.n for v in S[h]] for h in (0, 1)], sig2=sig2, nll=nll, acc=acc, tm=tm, local=S[0][0].lamt.mean(0).sqrt().clone(), agree=P.sols[0].agreement(S[0][0], X[0]) if check else None)
        out['cols'] = [{q.fr.ch: (q.ratio, *((q.U0 - S[0][k].U0).mean((0, 1)).tolist())) for q in S[0][k].cols} for k in range(len(P.caps))]
        inf = [s.inform(S[0][k].kept[4], c) for k, c in enumerate(P.caps)]
        out['info'] = np.array(inf)
        if not own: out['pair'] = [s.pairs(P.caps[k], [S[h][k] for h in (0, 1)]) for k in range(len(P.caps))]
        out['frames'] = [[dict(idx=v.fr.idx, c=v.c, lf=v.lf, L=v.L, sh=v.gp.field(v.a, 0*v.fr.r).mean((1, 2))) for v in S[h]] for h in (0, 1)]; return out
def save(path, g, P, r):         # same layout as solve.Solve.save (what the picture step and the checks read)
    d = dict(x=torch.stack(r['x']).cpu().numpy(), sig2=r['sig2'], crop=np.array(r['crop']), pad=np.array([g.py, g.px]), n=np.array(r['n'])); d.update({f'{q}_{h}_{k}': v[i].cpu().numpy() for (h, k), v in r['stats'].items() for i, q in enumerate('AB')}); np.savez(path, **d)
def quality(path, reg, ref, rows=512, y0=None, taper=.1, band=(1/16, 1/8.5), bs=64, idx=None):
    """sharpness of every frame, the target cancels: power of the frame at fine scales (8.5-16 px) relative to its power at coarse ones, noise-free because the two green lattices of the sensor are
    independent.  Uses `rows` lines of the target around the middle (or y0)"""
    from stack import Reader
    A = rawio.open_raw(path); N, FH, FW = A.shape; off = A.offset; sh = reg - ref; ey = 2*np.round(sh[:, 1]/2).astype(int); ex = 2*np.round(sh[:, 0]/2).astype(int); y0 = (FH - rows)//4*2 if y0 is None else y0; idx = np.arange(N) if idx is None else np.asarray(idx); m = int(max(abs(ex).max(), 0)) + 2; W = (FW - 2*m)//32*32; x0 = m//2*2; Y = np.clip(y0 + ey, 0, FH - rows)//2*2
    fd = os.open(path, os.O_RDONLY); buf = [torch.empty(bs, rows, FW, dtype=torch.uint8, pin_memory=True) for _ in range(3)]; nb = [b.numpy() for b in buf]; ky = torch.fft.fftfreq(rows//2, device=dev)[:, None]/2; kx = torch.fft.rfftfreq(W//2, device=dev)[None]/2; k = torch.hypot(ky, kx); hi, lo = (k > band[0]) & (k < band[1]), (k > 1/60) & (k < 1/30); w = torch.hann_window(rows//2, device=dev)[:, None]*torch.hann_window(W//2, device=dev)[None]; lat = fm.lattices(1); ph = torch.exp(-2j*math.pi*(ky*(lat[1][0] - lat[0][0]) + kx*(lat[1][1] - lat[0][1]))); Q = np.zeros((N, 2))
    def rd(b, j, i): rawio.fill(fd, nb[b][j], off + (int(i)*FH + int(Y[i]))*FW)
    with ThreadPoolExecutor(8) as ex_:
        sub = lambda n: [ex_.submit(rd, n % 3, j, i) for j, i in enumerate(idx[n*bs:(n + 1)*bs])]; nb_ = math.ceil(len(idx)/bs); q = {0: sub(0), 1: sub(1) if nb_ > 1 else []}
        for n in range(nb_):
            [f.result() for f in q.pop(n)]; ix = idx[n*bs:(n + 1)*bs]; G = buf[n % 3][:len(ix)].to(dev)
            if n + 2 < nb_: q[n + 2] = sub(n + 2)
            c = torch.as_tensor(x0 + ex[ix], device=dev)[:, None] + torch.arange(W, device=dev)[None]; G = torch.gather(G, 2, c[:, None].expand(-1, rows, -1)); F = []
            for r, s in lat: v = G[:, r::2, s::2].float(); v = (v - (v*w).sum((1, 2), keepdim=True)/w.sum())*w; F.append(torch.fft.rfft2(v))
            P = (F[0]*(F[1]*ph).conj()).real; Q[ix] = torch.stack([P[:, hi].sum(1), P[:, lo].sum(1)], 1).cpu().numpy()
    os.close(fd); return Q
def layout(H, W, h, w, cover=54):          # places of the patches: every point at least cover/2 px inside one patch, even positions, equal steps
    ny, nx = math.ceil((H - cover)/(h - cover)), math.ceil((W - cover)/(w - cover)); f = lambda n, L, l: [int(2*round(i*(L - l)/max(n - 1, 1)/2)) for i in range(n)]; return f(ny, H, h), f(nx, W, w)

def main(cfg, state, name, area=None, size=(240, 464), share=.35, chain=True, rowsel=None, log=lambda *a: print(*a, flush=True), **kw):
    """all patches of the area (y, x, H, W of the target) -> data/patches_NAME.npz"""
    area = area or tuple(cfg['crop']); t0 = time.time(); fm.Solver.timing = False; Q = Patches(cfg, state, log); P, g = Q.P, Q.g; caps = P.caps; pad = 20; Y, X = layout(area[2] + 2*pad, area[3] + 2*pad, *size); Y = [(area[0] - pad)//2*2 + y for y in Y]; X = [(area[1] - pad)//2*2 + x for x in X]; log(f'{len(Y)} x {len(X)} patches of {size[0]} x {size[1]} px [{time.time() - t0:.0f}s]'); sel = []
    for c in caps:
        f = f'data/quality_{c["tag"]}.npy'
        if not os.path.exists(f): np.save(f, quality(c['path'], c['reg'], c['ref'])); log(f'   {c["tag"]}: sharpness of {c["N"]} frames measured [{time.time() - t0:.0f}s]')
        q = np.load(f); r = q[:, 0]/np.maximum(q[:, 1], 1e-9); r[q[:, 1] < .5*np.median(q[:, 1])] = 0; sel.append(r)
    al = np.concatenate([r/np.median(sel[0]) for r in sel]); cut = np.sort(al)[::-1][int(round(share*len(al))) - 1]; idx = [np.where(r/np.median(sel[0]) >= cut)[0] for r in sel]; idx = [[i[0::2], i[1::2]] for i in idx]; log('   frames used: ' + ' '.join(f'{c["tag"]} {len(a) + len(b)} of {c["N"]}' for c, (a, b) in zip(caps, idx))); out = []; tm = {}
    todo = [iy for iy in range(len(Y)) if rowsel is None or iy in rowsel]; rd = ThreadPoolExecutor(1); read = lambda iy: rd.submit(lambda: [Strip(c['path'], c['reg'], c['ref'], np.sort(np.concatenate(i)), Y[iy], size[0]) for c, i in zip(caps, idx)]); ahead = read(todo[0])          # the next strip is read while this one is solved
    for n_, iy in enumerate(todo):
        y = Y[iy]; t1 = time.time(); st = ahead.result(); torch.cuda.synchronize(); tr = time.time() - t1; prev = None; ahead = read(todo[n_ + 1]) if n_ + 1 < len(todo) else None
        for x in (X if iy % 2 == 0 else X[::-1]):
            r = Q.patch((y, x, *size), idx, strips=st, start=prev if chain else None, **kw); prev = r.pop('state'); r['stats'] = {q: [w.cpu().numpy() for w in v] for q, v in r['stats'].items()}; r['x'] = [v.float().cpu().numpy() for v in r['x']]; out.append(r); [tm.__setitem__(q, tm.get(q, 0) + v) for q, v in r['tm'].items()]
        del st, prev; torch.cuda.empty_cache(); log(f'row {iy + 1} of {len(Y)}: waited {tr:.0f}s for the frames, solved {time.time() - t1 - tr:.0f}s, misfit per frame {np.mean([np.mean(r["nll"]) for r in out[-len(X):]]):.0f}, acceptance {np.mean([list(r["acc"].values()) for r in out[-len(X):]]):.2f} [{time.time() - t0:.0f}s]')
    log('time by step: ' + ' '.join(f'{q} {v:.0f}' for q, v in tm.items())); np.savez(f'data/patches_{name}.npz', crops=np.array([r['crop'] for r in out]), pad=np.array([g.py, g.px]), x=np.stack([np.stack(r['x']) for r in out]), sig2=np.array([r['sig2'] for r in out]), n=np.array([r['n'] for r in out]), nll=np.array([r['nll'] for r in out]), area=np.array(area), **{f'{q}_{h}_{k}': np.stack([r['stats'][h, k][i] for r in out]) for i, q in enumerate('AB') for h in (0, 1) for k in range(len(caps))}); log(f'saved data/patches_{name}.npz [{time.time() - t0:.0f}s]'); return out
def load(name):          # -> list of patch results for joint.gather
    z = np.load(f'data/patches_{name}.npz'); K = [k for k in range(8) if f'A_0_{k}' in z.files]; V = {k: z[k] for k in z.files}; return [dict(crop=V['crops'][i], pad=V['pad'], x=V['x'][i], sig2=float(V['sig2'][i]), n=V['n'][i], stats={(h, k): (V[f'A_{h}_{k}'][i], V[f'B_{h}_{k}'][i]) for h in (0, 1) for k in K}) for i in range(len(V['crops']))], V
if __name__ == '__main__':
    torch.set_grad_enabled(False); a = dict(v.split('=') for v in sys.argv[4:]); num = lambda v: float(v) if '.' in v else int(v); kw = {k: num(a[k]) for k in ('T', 'its', 'K0', 'burn', 'rounds', 'nprop', 'L', 'lam', 'share') if k in a}; [kw.__setitem__(k, tuple(int(v) for v in a[k].split(','))) for k in ('area', 'size') if k in a]
    if 'rows' in a: kw['rowsel'] = [int(v) for v in a['rows'].split(',')]
    cfg = json.load(open(sys.argv[1])); cfg['crop'] = [cfg['crop'][0], cfg['crop'][1], *kw.get('size', (240, 464))]; main(cfg, sys.argv[2], sys.argv[3], chain=bool(int(a.get('chain', 1))), **kw)
