"""solve: multi-frame blind deconvolution of raw captures of one object, one process, everything on the GPU (engine: fmfbd.py, own method).
Model of a raw frame:  censored noise( mosaic( warp_i( object * PSF_i * pixel ) ) )
  PSF_i   polychromatic |FFT|^2 of the real pupil (central obstruction, fixed telescope aberration s) with an OPD wavefront of J - 1 Zernike modes that evolves
          smoothly in time (consecutive frames share information), times a static halo computed for the telescope and the seeing (turb.py)
  warp_i  smooth 2-D displacement field (differential seeing tilt, Gaussian process) + a static map per capture (scale, rotation, distortion)
Everything except the telescope (D, obstruction, pixel scale, band) and the capture's noise numbers is estimated from the frames.
Only the raw captures named in the configuration can be read (provenance.py stops the program otherwise); the list of files read is stored in the result.
usage: solve.py config.json label      env SUB (frames per half and capture in the learning stage, 1024), ROUNDS (8), FULL=0 (skip the full pass), NMAX (max frames per capture)
config: {"telescope": {"D": 0.2, "eps": 0.465, "pix": 0.1054}, "crop": [y0, x0, H, W], "captures": [{"tag", "gain", "read", "black", "dt"}, ...], "J": 36, "r0": 0.045, "warp": [sdy, sdx, ll, lt]}
Writes data/fast_{label}.npz: per half object, statistics A, B on the working grid, learned parameters."""
import sys, os, json, time, types, math, numpy as np, torch
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/fast')
import rawio, detector, zero, mfbd, image, fmfbd as fm, turb, aniso, motion, refraction, exchange, moons, speckle, provenance as prov; from fmfbd import dev; from detector import Detector
f32 = torch.float32; E = os.environ; GSB = int(E.get('GSB', 128))          # rows of consecutive frames that are worked on together (512: no faster, the GPU is busy already)
def picture(ob, A, B, x0, lam, iters, sig2):         # best picture of one colour for the statistics A, B (image.solve: CUDA kernels); goes on from the state of the previous call of the same half
    if int(E.get('OLDPIC', 0)): return mfbd.solve_object_admm(ob, A.to(torch.complex128), B.double(), x0, lam, iters=iters, tol=0, sig2=sig2)
    x = image.solve(A[None, None], B[None, None], [sig2], [lam], x0[None, None].float(), iters=iters, warm=ob._admm, keep=True); ob._admm = image.solve.state; return x[0, 0]
class Anderson:
    """fixed-point accelerator for a vector p = G(p)"""
    def __init__(self, m=5, reg=1e-3, lim=0.02): self.m, self.reg, self.lim, self.X, self.G = m, reg, lim, [], []
    def __call__(self, x, gx):
        self.X.append(x.double()); self.G.append(gx.double()); self.X, self.G = self.X[-self.m:], self.G[-self.m:]; n = len(self.X); st = 1.5*(gx - x)
        if n > 1: F = torch.stack([b - a for a, b in zip(self.X, self.G)]); M = F @ F.T; M = M + self.reg*torch.trace(M)/n*torch.eye(n, device=dev, dtype=torch.float64); a = torch.linalg.solve(M, torch.ones(n, device=dev, dtype=torch.float64)); a = a/a.sum(); st = (sum(q*g_ for q, g_ in zip(a, self.G)) - self.X[-1]).float()
        return x + st*min(1.0, self.lim/max(float(st.abs().max()), 1e-9))
class Solve:
    def __init__(self, cfg, log=print):
        self.settings = json.dumps(cfg)          # as given, before the captures are filled in
        self.cfg, self.log, self.before, self.resumed = cfg, log, None, False; T_ = cfg['telescope']; self.crop = tuple(cfg['crop']); fm.BAYER = cfg['captures'][0].get('bayer', 'GRBG'); self.g = g = fm.Grid(self.crop[2], self.crop[3], margin=36 if cfg.get('extended') else 8); self.J = cfg.get('J', 36); self.o = o = fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=tuple(T_.get('band', (535., 45.))), lams=cfg.get('lams', 3), J=self.J, basis=cfg.get('basis', 'turbulence')); o.ch = cfg.get('ch', 1)
        self.r0 = cfg.get('r0', 0.045); self.stat = torch.zeros(o.np_, device=dev); [self.stat.__setitem__(int(k) - 2, v/1000) for k, v in cfg.get('static', {}).items()]; self.stat = o.enc(self.stat); self.set_turb(); self.gen = torch.Generator(device=dev); self.gen.manual_seed(int(E.get('SEED', 7))); self.lam = cfg.get('lam', 0.1); self.caps = cfg['captures']; self.cfg0 = cfg.get('all', self.caps); self.gp = fm.Warp(g, sd=cfg['warp'][:2], ll=cfg['warp'][2], lt=cfg['warp'][3]) if 'warp' in cfg else aniso.LayerWarp(g, T_['D'], T_['eps'], T_['pix'], h=cfg.get('layer', 5000.0)); self.hyper = {}; self.ob = [types.SimpleNamespace(Hg=g.Hf, Wg=g.Wf, _admm=None, sig2=None) for _ in range(2)]; self.x = [None, None]; self.places(); self.camera(); self.tau = None; self.wind = None; self.tt0 = self.tt
        for c in self.caps: c['crop'] = self.crop; c['texp'] = c.get('texp', 0.99*c['dt']); c['regfile'] = f'data/reg_{c["tag"]}.npz'
        for c, v in zip(self.caps, motion.captures(self.caps, cfg.get('seeing_capture'))): c['motion'] = v
        bd = {ch: tuple(T_.get('bands', {}).get(str(ch), self.BANDS[ch])) for ch in (0, 1, 2)}; bd[1] = tuple(T_.get('band', bd[1]))
        for c in self.caps:              # atmospheric refraction: offsets between the colours of the mean frame -> spread inside every band
            c['o'] = o; c['spread'] = np.zeros(2)
            if cfg.get('refraction', True) and o.ch == 1: q = refraction.measure(c, self.crop, bd, c.get('wbs', {0: 158, 1: 128, 2: 243}), taper=0.15 if self.g.open else 0.0); c['spread'] = q['vec']; c['o'] = o.disperse(q['vec']); log(f'   {c["tag"]}: refraction: red {q["red"][0]:+.2f} {q["red"][1]:+.2f} px, blue {q["blue"][0]:+.2f} {q["blue"][1]:+.2f} px from green (y, x), {q["rest"]:.2f} px unexplained -> ' + ('blur inside the red, green, blue band ' + ' '.join(f'{v:.2f}' for v in q['blur']) + ' px' if q['ok'] else 'not like refraction, ignored'))
    @property
    def ord0(self): return [fm.noll_nm(j)[0] for j in range(2, self.J + 1)]
    def set_turb(self): self.tt = turb.Turbulence(self.o, self.r0, 10.0, self.stat, n=1024); self.sd = fm.tilt_free(self.tt.sd); self.ost = self.tt.ostat(self.g)
    def places(self):                # window position and segment length of every capture; captures are aligned to the first by their quick stacks
        ref = None
        for c in self.caps:
            c['det'] = Detector.sv705c(c['setting'], c.get('wb', 128), rule=c.get('hotfilter', True)) if 'setting' in c else Detector(c['gain'], c.get('read_e', c.get('read', 0)/c['gain']), c.get('b', c.get('black', 0)), c.get('thr', -1.0), c.get('wb', 128)/128)
            c['path'] = c.get('path', f'data/{c["tag"]}.npy'); a = rawio.open_raw(c['path']); c['N'], self.FH, self.FW = a.shape; c['reg'] = np.load(f'data/reg_{c["tag"]}.npz')['shift'].astype(np.float64).mean(1)[:, ::1]; c['T'] = c.get('T', 32 if c['dt'] < 12 else 16 if c['dt'] < 60 else 1); r = c['reg']; c['ref'] = r.mean(0)
            if len(self.caps) == 1: self.log(f'capture {c["tag"]}: {c["N"]} frames, segments of {c["T"]}; {c["det"]}'); return
            q = np.linspace(0, c['N'] - 1, 192).astype(int); st = 0
            for i in q: s = r[i] - c['ref']; st = st + np.roll(np.roll(a[i].astype(np.float32), -int(2*round(s[1]/2)), 0), -int(2*round(s[0]/2)), 1)
            st = torch.as_tensor(st/len(q), device=dev)
            if not self.g.open:      # target in front of a black sky: its whole light
                ky = torch.fft.fftfreq(self.FH, device=dev)[:, None]; kx = torch.fft.rfftfreq(self.FW, device=dev)[None]; st = torch.fft.rfft2(st - st.median())*torch.exp(-(ky**2 + kx**2)/(2*0.04**2))
            if ref is None: ref = st; off = (0, 0)
            elif not self.g.open: cc = torch.fft.irfft2(st*torch.conj(ref), s=(self.FH, self.FW)); i = int(cc.argmax()); dy, dx = i//self.FW, i % self.FW; off = (dy - self.FH if dy > self.FH//2 else dy, dx - self.FW if dx > self.FW//2 else dx)
            else: *off, cc = rawio.displacement(ref, st); off = tuple(off); assert cc > 0.3, f'{c["tag"]}: does not show the same target as the first capture (correlation {cc:.2f})'
            c['ref'] = c['ref'] - np.array([off[1], off[0]], float); self.log(f'capture {c["tag"]}: {c["N"]} frames, segments of {c["T"]}, offset to the first capture (y, x) {off} px; {c["det"]}')
    def camera(self, n=1024):         # the camera's zero level, measured on the capture itself: offset below which it clips (one number per capture) and the share of noisier reads (per colour)
        for c in self.caps:
            wbs = {1: c.get('wb', 128), **{int(k): v for k, v in c.get('wbs', {0: 158, 2: 243}).items()}}; c['share'] = {ch: 0.0 for ch in wbs}
            if 'setting' not in c or not self.cfg.get('camera', True): continue
            if self.g.open:          # the target fills the frame: usual camera values
                c['share'] = {ch: detector.SHARE for ch in wbs}; c['det'] = self.detector(c, 1)
                lv = {ch: zero.level(c['path'], fm.lattices(ch), self.detector(c, ch)) for ch in wbs}; zero.LEVEL = {ch: min(v[0], zero.LEVEL.get(ch, 1e9)) for ch, v in lv.items()} if int(E.get('ZERO', 0)) else {}; self.log(f'   {c["tag"]}: flat dark area {100*lv[1][1]:.1f} % of the frame; brightness of "no light" there: green {lv[1][0]:.2f} red {lv[0][0]:.2f} blue {lv[2][0]:.2f}'); continue
            t0 = time.time(); a = Detector.corner(rawio.open_raw(c['path'])); ds = {ch: Detector.sv705c(c['setting'], wb, rule=c.get('hotfilter', True)).dark(a, fm.lattices(ch)[0]) for ch, wb in wbs.items()}
            if max(d.zeros for d in ds.values()) < 0.2:          # bias of the camera raised: the dark sky is above 0 and gives its level directly
                c['bes'] = {ch: -d.level/d.g for ch, d in ds.items()}; c['share'] = {ch: detector.SHARE for ch in ds}; c['det'] = self.detector(c, 1); self.log(f'   {c["tag"]}: the dark sky is not clipped: level green {ds[1].level:.1f}, red {ds[0].level:.1f}, blue {ds[2].level:.1f} DN'); continue
            if min(d.zeros for d in ds.values()) < 0.9: c['share'] = {ch: d.share for ch, d in ds.items()}; c['det'] = ds[1]; self.log(f'   {c["tag"]}: no dark corner in the frames, usual camera values'); continue
            b = {}; ix = np.unique(np.linspace(0, c['N'] - 1, n).astype(int))
            for ch, d in ds.items(): fr = fm.Frames(c['path'], c['reg'], ix, self.crop, ch, ref=c['ref']); b[ch] = d.offset(fr.D[:, 0].contiguous()); del fr
            c['be'] = float(np.mean(list(b.values())))
            for ch, d in ds.items(): d.b = c['be']*d.g; d.tail(); c['share'][ch] = d.share
            c['det'] = ds[1]; torch.cuda.empty_cache(); self.log(f'   {c["tag"]}: camera from its own dark and dim pixels: offset {c["be"]:.2f} e (green {b[1]:.2f}, red {b[0]:.2f}, blue {b[2]:.2f}), noisier reads ' + ' '.join(f'{100*c["share"][ch]:.0f}' for ch in (1, 0, 2)) + f' %   [{time.time() - t0:.1f}s]')
    def detector(self, c, ch): wbs = {1: c.get('wb', 128), **{int(k): v for k, v in c.get('wbs', {0: 158, 2: 243}).items()}}; return Detector.sv705c(c['setting'], wbs[ch], b_e=c.get('bes', {}).get(ch, c.get('be', detector.B_E)), share=c.get('share', {}).get(ch, 0.0), rule=c.get('hotfilter', True)) if 'setting' in c else c['det']
    def segments(self, c, half, nfr=None, usable=None):   # rows of consecutive frames; halves = alternate segments
        T = c['T']; k = np.arange(half, c['N']//T, 2)
        if nfr is not None and nfr//T < len(k): k = k[np.unique(np.linspace(0, len(k) - 1, nfr//T).astype(int))]
        return (k[:, None]*T + np.arange(T)[None]).astype(int)
    def session(self, c, segs, h=0):      # load frames; a segment with a frame whose window leaves the sensor is dropped
        y0, x0, H, W = self.crop; s = c['reg'][segs] - c['ref']; ey, ex = 2*np.round(s[..., 1]/2), 2*np.round(s[..., 0]/2); ok = ((y0 + ey >= 0) & (x0 + ex >= 0) & (y0 + ey + H <= self.FH) & (x0 + ex + W <= self.FW)).all(1); segs = segs[ok]
        s = fm.Session(c['tag'], segs.reshape(-1), self.crop, c['det'], c.get('oe', c['o']), self.g, c['reg'], c['path'], [54, 232, 409], ref=c['ref'], stats=c.get('maps')); s.set_gp(self.gp, c.get('av', self.gp.av0(0.22) if hasattr(self.gp, 'av0') else None)); u = c.get('U0', torch.zeros(self.gp.Cy, self.gp.Cx, 2, device=dev)); s.U0 = (u[h] if isinstance(u, list) else u).clone(); s.nseg = len(segs); s.set_smear(c['motion']['L'], c['motion']['var'], c['motion'].get('vib')); s.known = bool(c.get('known')); return s
    def start(self, s, sol, c):      # start values of a new session: wavefronts near the static one, turbulence spectrum from the capture's learned values
        n = s.n; s.c = self.stat + torch.randn(n, self.o.np_, device=dev, generator=self.gen)*0.5*c.get('sd', self.sd); s.c[:, :2] = 0; sol.init_turb(s, c['T'], c['dt'], sd=c.get('sd'))
        if 'lamt' in c: s.lamt = c['lamt'].clone(); sol.upd_rho(s)
    def bend(self, sol, h):          # size of the mean displacement field that the last round took out (fmfbd.Solver.centre), px rms where the picture has edges
        m = getattr(sol, 'bent', None); g = self.g
        if m is None or not hasattr(self.gp, 'cell'): return 0.0
        F = self.gp.field(m[None], torch.zeros(1, 2, device=dev))[0].permute(2, 0, 1)[None]; u = torch.nn.functional.interpolate(F, size=(g.Hf, g.Wf), mode='bilinear', align_corners=True)[0].double(); x = self.x[h].double(); e = sum((torch.roll(x, -1, k) - x)**2 for k in (0, 1)); return float(((u**2).sum(0)*e).sum().div(2*e.sum()).sqrt())
    def osolve(self, h, A, B, x0, it, nfr, sig2): return picture(self.ob[h], A, B, x0, self.lam*nfr/480, it, sig2)
    def startup(self, n=8192, starts=8, brute=24, ncand=3):
        """telescope aberrations, turbulence strength per radial order and strength of the distant layer of every capture, measured from the frame-to-frame fluctuations alone (speckle.py: the
        object cancels), global search.  A satellite or star found near the target (moons.py) joins the fit: its image shows the PSF directly.  Without one: many more random starts.
        Different solutions that fit about equally well are tried on the raw frames themselves (trial).  Nothing has to be known about the telescope beyond D, obstruction and pixel scale"""
        self.typical()
        if self.cfg.get('night') and (self.cfg.get('given') or all(self.slow(c) for c in self.caps)): return self.given(self.cfg['night'])
        if self.cfg.get('disk') and all(self.slow(c) for c in self.caps): return self.given(dict(static_nm={}, r0=self.cfg.get('r0', 0.045), layer_r0=0.18, source='nothing known: perfect telescope, average air'))
        t0 = time.time(); od = self.ord0; o = self.o; gp = self.gp if hasattr(self.gp, 'layer') else None; fa0 = lambda c: self.tt.sd*torch.sqrt((1 - torch.tensor([self.tavg(c['texp'], q) if q > 1 else 1.0 for q in od], device=dev)).clamp(min=0)); os_ = [c['o'].exposed(self.vary(dict(fast=fa0(c), r0h=0.20 if gp else None)), 1) for c in self.caps]; t = torch.randn(512, o.J1, device=dev, generator=self.gen)*self.tt.sd; t[:, :2] = 0; src = moons.find(self.caps, o.psf(t).mean(0), log=self.log) if not self.g.open else [[] for _ in self.caps]; have = any(len(q) for q in src); ns = starts if have else brute; self.log(('   satellite or star found: its image joins the start' if have else f'   no satellite or star: {ns} random starts') + f' [{time.time() - t0:.0f}s]'); even = torch.tensor([v % 2 == 0 for v in od], device=dev); fits = []
        while True:
            rest = []
            for k, c in enumerate(self.caps):
                D = speckle.measure(c, c['o'], self.g, self.crop, gp, n=n, log=lambda *a: None)
                if src[k]: speckle.with_source(D, c, src[k][0], os_[k], self.g, gp, self.ost)
                m = speckle.Model(os_[k], [D], self.tt.sd, M=1024); b, _ = speckle.multistart(m, ns, seed=k, its=40); fits.append((c, D, m, b, D['n']*D['p'])); self.log(f'   {c["tag"]}: {D["n"]} frames, {D["p"]} combinations, misfit after {ns} random starts ' + ' '.join(f'{q[0]:.2f}' for q in b[:4]) + f' .. {b[-1][0]:.2f} nats/frame')
                if src[k]:              # does the source agree with the fluctuations of the target?  best fit with it against the fit without it, started at the same point
                    float(m.obj(b[0][1])); m0 = speckle.Model(os_[k], [{a: v for a, v in D.items() if a != 'src'}], self.tt.sd, M=1024); f0 = speckle.polish(m0, b[0][1][:m0.nth].clone(), 40)[1]; rest.append((D['src'][0].rest, b[0][0] - f0))
            if not rest: break
            u_ = np.nan_to_num(np.array([r[0] for r in rest], float), nan=1e9, posinf=1e9); c_ = np.nan_to_num(np.array([r[1] for r in rest], float), nan=9.0, posinf=9.0); q_ = u_[:, 0].sum()/max(u_[:, 1].sum(), 1e-9); ok = q_ < 0.4 and np.median(c_) < 0.5; self.log(f'   source: {100*q_:.0f} % of its light is not explained by a point seen through the PSF; contradiction to the fluctuations of the target ' + ' '.join(f'{v:.2f}' for v in c_) + ' nats/frame' + (' -> used' if ok else f' -> not a point source, ignored; {brute} random starts instead'))
            if ok: break
            src = [[] for _ in self.caps]; have = False; ns = brute; fits = []; torch.cuda.empty_cache()
        up = lambda s: torch.where(even & (float(s[2]) < 0), -s, s); W = sum(q[4] for q in fits); cand = []          # sign of the even modes: free, convention Z4 > 0
        for c, D, m, b, w in fits:
            for f, th in b[:3]: cand.append(up(m.split(th)[0]))
        def total(s):                    # misfit of all captures for one common set of aberrations, seeing free
            v = 0.0
            for c, D, m, b, w in fits: th = b[0][1].clone(); th[:len(m.js)] = s[m.js]/0.02; f, g_ = min(((float(m.obj(torch.cat([th[:len(m.js)]*q, th[len(m.js):]]))), q) for q in (torch.where(even[m.js], -1.0, 1.0), torch.ones(len(m.js), device=dev))), key=lambda z: z[0]); v += w/W*f
            return v
        with torch.no_grad(): cand = sorted([(total(s), i, s) for i, s in enumerate(cand)], key=lambda z: z[0])
        keep = [cand[0]]
        for q in cand[1:]:
            if len(keep) < (1 if have else ncand) and q[0] < cand[0][0] + 0.5 and min(float((q[2] - r[2]).norm()) for r in keep) > 0.030: keep.append(q)
        z_ = lambda s: ' '.join(f'Z{j} {float(s[j - 2])*1e3:+.0f}' for j in range(4, 12)); self.log(f'   {len(keep)} different solution(s) within 0.5 nats/frame of the best: ' + ' | '.join(f'{q[0]:.2f}: {z_(q[2])}' for q in keep)); out = []
        fine = []
        for (c, D, m, b, w), oe in zip(fits, os_):          # refined per capture, with more random wavefronts; all candidates together
            m2 = speckle.Model(oe, [D], self.tt.sd, M=3072, seed=4); TH = []
            for q in keep: th = b[0][1].clone(); sg = min((-1.0, 1.0), key=lambda v: float((torch.where(even, v*q[2], q[2])[m.js]/0.02 - th[:len(m.js)]).norm())); th[:len(m.js)] = torch.where(even, sg*q[2], q[2])[m.js]/0.02; TH.append(th)
            fine.append((m2, speckle.polish_all(m2, TH, 30)))
        for iq, q in enumerate(keep):
            st = []; cs = []; ft = 0.0
            for (c, D, m, b, w), (m2, R_) in zip(fits, fine):
                f, th = R_[iq]; ft += w/W*float(f); s_, e, r = m2.split(th); s_ = up(s_); sd = self.sd*(e @ m2.sel); sd[:2] = self.sd[:2]; st.append(s_*w/W); rr = float(torch.stack([e[m2.ns.index(v)] for v in (3, 4, 5)]).log().mean().exp()); cs.append(dict(sd=sd, av=self.gp.av0(float(r)**(-6/5)) if hasattr(self.gp, 'av0') else None, r0=self.r0*rr**(-6/5))); self.log(f'   {c["tag"]}: misfit {f:.2f} nats/frame; ' + m2.show(th) + f'; r0 {cs[-1]["r0"]*100:.1f} cm')
            out.append((sum(st), cs, ft))
        out.sort(key=lambda q: q[2]); one = [out[0]]; [one.append(q) for q in out[1:] if min(float((q[0] - r[0]).norm()) for r in one) > 0.030]          # starts that led to the same solution (closer than 30 nm rms) count once
        if len(one) < len(out): self.log(f'   refined: {len(one)} different solution(s) left')
        out = one
        self.own = []
        if self.g.open:                  # best fit of every capture on its own: candidates of contest()
            for (c, D, m, b, w), oe in zip(fits, os_): m2 = speckle.Model(oe, [D], self.tt.sd, M=3072, seed=4); f, th = speckle.polish_all(m2, [b[0][1]], 30)[0]; self.own.append((f'{c["tag"]} alone', up(m2.split(th)[0])))
        del fits, fine, m2; torch.cuda.empty_cache(); use = lambda q: (setattr(self, 'stat', o.enc(q[0])), [c.update(v) for c, v in zip(self.caps, q[1])])
        if len(out) > 1: v = [self.trial(q, use) for q in out]; i = int(np.argmin(v)); self.log('   raw frames, -log evidence per frame relative to the best: ' + ' '.join(f'{x - v[i]:.1f}' for x in v)); out = [out[i]]
        use(out[0]); self.log(f'start [{time.time() - t0:.0f}s]: ' + z_(o.dec(self.stat))); return self
    def contest(self, sub=256, rounds=15):
        """targets that fill the window: aberrations and seeing found from the fluctuations can be wrong, and nothing dark around the target exposes them.  Every candidate (mean of the captures, best fit of each
        capture on its own, a perfect telescope) solves a part of the raw frames of all captures; the best fit wins, then milder seeing is tried on it.  A wrong one looks as good at first and falls behind
        after ~10 rounds, therefore not the short trial of startup.  Strength of the turbulence: Kolmogorov's law with one Fried parameter per capture; the strengths of the single orders are too uncertain
        here, and one outlier among them made the seeing (their mean square) much too bad"""
        import gc
        o = self.o; mean = o.dec(self.stat); cand = [('mean of the captures', mean)]; v = []; t0 = time.time(); r0 = [c['r0'] for c in self.caps]
        for name, x in self.own + [('perfect telescope', mean*0)]:
            if min(float((x - y).norm()) for _, y in cand) > 0.02: cand.append((name, x))
        def put(P, f):
            for c, a, r in zip(P.caps, self.caps, r0): g_ = torch.tensor([P.tavg(c['texp'], q) if q > 1 else 1.0 for q in P.ord0], device=dev); sd = P.tt.sd*(r*f/P.tt.r0)**(-5/6)*g_.sqrt(); sd[:2] = P.sd[:2]; c.update(sd=sd, r0=r*f, av=a['av'].clone() if a.get('av') is not None else None)
        def test(name, x, f):
            q = Solve(json.loads(self.settings), log=lambda *a: None); q.stat = q.o.enc(x.clone()); q.typical(); put(q, f); q.learn(sub, 3, hold=True); q.sample(rounds); m = q.fit; del q; gc.collect(); torch.cuda.empty_cache()
            self.log(f'   start "{name}", r0 ' + ' '.join(f'{100*r*f:.2f}' for r in r0) + f' cm: misfit {m:.1f} nats/frame after {rounds} rounds; ' + ' '.join(f'Z{j} {float(x[j - 2])*1e3:+.0f}' for j in range(4, 12)) + f'   [{time.time() - t0:.0f}s]'); return m
        v = [test(*q, 1.0) for q in cand]; i = int(np.nanargmin(v)); best = v[i]; f = 1.0
        for k in (1.2, 1.44, 1.73):
            m = test(*cand[i], k)
            if not m < best: break
            best, f = m, k
        self.stat = o.enc(cand[i][1].clone()); put(self, f); self.log(f'start chosen on the raw frames: {cand[i][0]}, r0 ' + ' '.join(f'{100*r*f:.2f}' for r in r0) + ' cm'); return self
    def slow(self, c): return np.mean([self.tavg(c['texp'], q) for q in (3, 4, 5)]) < 0.6          # exposure much longer than the coherence time of the air
    def given(self, q):
        """start of slow captures (air averaged within every frame, small faint targets): fixed aberrations of the telescope and typical strength of the turbulence as measured on a faster capture of the
        same night (settings "night", written by newtarget.py --night from that capture's result).  A start, not a result: seeing, layer and all wavefronts are fitted to the frames of this target"""
        od = self.ord0; st = torch.zeros_like(self.stat); [st.__setitem__(int(j) - 2, float(v)/1000) for j, v in q['static_nm'].items() if int(j) <= self.J]; self.stat = self.o.enc(st)
        for c in self.caps:
            g_ = torch.tensor([self.tavg(c['texp'], v) if v > 1 else 1.0 for v in od], device=dev); sd = self.tt.sd*(q['r0']/self.tt.r0)**(-5/6)*g_.sqrt(); sd[:2] = self.sd[:2]; c.update(sd=sd, r0=q['r0'], av=self.gp.av0(q['layer_r0']*aniso.averaging(self.gp.layer, *[self.cfg['telescope'][v] for v in ('D', 'eps', 'pix')], q.get('wind', 12.0)*c['texp']/1000, 30.0)**(-3/5)) if hasattr(self.gp, 'layer') else None)
        self.log(f'start: telescope and air ({q.get("source", "settings")}): ' + ' '.join(f'Z{j} {float(st[j - 2])*1e3:+.0f}' for j in range(4, 12)) + f'; r0 {q["r0"]*100:.1f} cm, distant layer {q["layer_r0"]*100:.1f} cm'); return self
    part = None                      # share of the distant layer's aberrations that differs over the target: (by mode, mean of the orders 3-5)
    def apart(self, img):
        g = self.g; a = img[g.py:g.py + g.H, g.px:g.px + g.W]; self.gp.weigh(a); q = self.gp.apart(a, sorted(set(self.ord0)), self.cfg['telescope']['D']); self.part = (torch.tensor([q[v] for v in self.ord0], device=dev, dtype=f32), float(np.mean([q[v] for v in (3, 4, 5)]))); self.small = self.part[1] < 0.5
        self.log('   share of the distant layer that differs over the target, by order: ' + ' '.join(f'{k}:{v:.2f}' for k, v in q.items() if k > 1) + ('  -> small target, strength of the layer held' if self.small else ''))
    small = False
    @property
    def ssee(self): return 0.3 if self.cfg.get('night') else 0.45          # how well ln(r0) of a long exposure is known before the image is looked at
    def nightair(self): q = self.cfg.get('night') or {}; return dict(v0=q['wind'], sv=0.3, r00=q['layer_r0'], s0=0.35) if q.get('wind') else {}
    def anchor(self):
        """strength of every radial order in the mean wavefronts of the frames: orders 2-5 as measured by the start stage, higher ones from the common Kolmogorov strength of these and the
        time averaging of the exposure (the fluctuations of a small or faint target say little about them).  Start value and, where the frames decide little, a hold for the sampler"""
        od = self.ord0; self.typical()
        for c in self.caps:
            if c.get('sd') is None or c.get('sd0') is not None: continue
            g_ = torch.tensor([self.tavg(c['texp'], q) if q > 1 else 1.0 for q in od], device=dev); lo = [j for j, q in enumerate(od) if 2 <= q <= 5]; v = float((c['sd'][lo]**2/self.tt.sd[lo]**2/g_[lo]).mean()); hi = torch.tensor([q > 5 for q in od], device=dev); c['sd'] = torch.where(hi, self.tt.sd*torch.sqrt(v*g_), c['sd']); c['sd0'] = c['sd'].clone(); c['r0l'] = self.gp.r0(c['av']) if hasattr(self.gp, 'layer') and c.get('av') is not None else None
    def typical(self):               # coherence times (ms) of the radial orders before any wavefront has been seen: measured on a faster capture of the same night (settings), else typical ones
        if self.tau is None: t_ = self.cfg.get('coherence_ms'); self.tau = {int(q): float(v) for q, v in t_.items()} if t_ else {q: 160*self.cfg['telescope']['D']/0.2/(q + 1) for q in sorted(set(self.ord0)) if q > 1}; self.log('   coherence times of the turbulence at the start: ' + ('given (measured on another capture)' if t_ else 'typical values'))
    def tavg(self, texp, q):         # share of the variance of radial order q that survives in the mean wavefront of an exposure of texp ms
        t = (np.arange(200) + 0.5)/200; return float(2*((1 - t)*np.exp(-(t*texp/self.tau[q])**(5/3))).mean())
    def budget(self, c, sd):
        """seeing of a capture from the strength sd of every mode in the mean wavefronts of its frames: Fried parameter (instantaneous), and for every mode the part that changes within the exposure
        and blurs all frames alike.  Short exposures: what the frames show, divided by the share that survives the averaging.  The longer the exposure, the more a common Kolmogorov strength
        takes over: a mode that has almost been averaged away says little about its strength"""
        od = self.ord0; tt = self.tt0; g_ = np.array([self.tavg(c['texp'], q) if q > 1 else 1.0 for q in od]); s2 = (sd.double()**2).cpu().numpy(); k2 = (tt.sd.double()**2).cpu().numpy(); js = [j for j, q in enumerate(od) if q in (3, 4, 5)]
        v = float(np.mean(s2[js]/k2[js]/g_[js])); long = float(g_[js].mean()) < 0.6
        if long: v = (c.setdefault('r0x', tt.r0*v**(-3/5))/tt.r0)**(-5/3)          # long exposure: seeing fitted to the frames (halo), the strengths of the averaged wavefronts give the start value only
        elif c.get('r0x') is not None: v = (c['r0x']/tt.r0)**(-5/3)          # target that fills the window: blur common to all frames fitted to them, too
        tot = k2*v if long else (s2/g_)**g_*(k2*v)**(1 - g_); fa = np.sqrt(np.maximum(tot - s2, 0)); fa[:2] = 0; return tt.r0*v**(-3/5), torch.as_tensor(fa, device=dev, dtype=f32)
    def smoothing(self, AB=None, keep=1/6, verbose=True):
        """strength of the edge-preserving smoothness rule, found from the frames themselves: the image made from one half of the frames must predict the other half best.  It belongs to the target
        (how much neighbours resemble each other, compared with the noise of a frame), not to the number of frames.  The solver works with the fraction `keep` of it: what the rule flattens in
        the image would otherwise be taken over by the PSFs"""
        import image; g = self.g; AB = self.AB if AB is None else AB; s2 = self.sig2; A = torch.stack([a for a, _ in AB])[:, None].to(torch.complex128); B = torch.stack([b for _, b in AB])[:, None].double(); ky = torch.fft.fftfreq(g.Hf, device=dev, dtype=torch.float64)[:, None]; kx = torch.fft.rfftfreq(g.Wf, device=dev, dtype=torch.float64)[None]; w = torch.full((g.Wf//2 + 1,), 2.0, device=dev, dtype=torch.float64); w[0] = w[-1] = 1
        q = torch.conj(torch.fft.rfft2(self.x[0].double()))*A[1, 0]*w*(ky**2 + kx**2 < 0.08**2); d = torch.zeros(2, dtype=torch.float64, device=dev)          # position of the second half relative to the first
        for _ in range(8):
            p = q*torch.exp(2j*math.pi*(ky*d[0] + kx*d[1])); u, v = p.imag, p.real; gr = -torch.stack([(u*ky).sum(), (u*kx).sum()]); a, b, c = -(v*ky**2).sum(), -(v*ky*kx).sum(), -(v*kx**2).sum(); det = a*c - b*b
            if not (float(det) > 0 and float(a) < 0): break
            d = d + torch.stack([-(c*gr[0] - b*gr[1])/det, -(a*gr[1] - b*gr[0])/det])/(2*math.pi)
        A[1, 0] = A[1, 0]*torch.exp(2j*math.pi*(ky*d[0] + kx*d[1])) if float(d.abs().max()) < 3 else A[1, 0]; LG = [0.003*2.5**i for i in range(11)]; x0 = torch.stack([v.float() for v in self.x])[:, None]
        def score(js, its, warm=None):          # how well the picture of one half, made with these strengths, predicts the other half
            n = len(js); X = image.solve(A.repeat(n, 1, 1, 1), B.repeat(n, 1, 1, 1), [s2], [LG[i] for i in js for _ in (0, 1)], x0.repeat(n, 1, 1, 1), iters=its, warm=warm, keep=True); F = torch.fft.rfft2(X[:, 0].double()).view(n, 2, g.Hf, -1)
            return ((0.5*B[[1, 0], 0]*F.abs()**2 - (F.conj()*A[[1, 0], 0]).real)*w).sum((1, 2, 3)).div(g.Hf*g.Wf*2*s2).cpu().numpy(), image.solve.state
        o = getattr(self, 'near', None); v = np.full(len(LG), np.inf)          # later calls: only the strengths around the last best one, going on from their pictures
        if o is not None: js = o[0]; v[js], st = score(js, 1500 if o[1] is None else 400, o[1]); k = int(np.argmin(v)); ok = js[0] < k < js[-1] or k in (0, len(LG) - 1)
        if o is None or not ok: js = list(range(len(LG))); v[js], st = score(js, 1500); k = int(np.argmin(v))
        nj = list(range(max(min(k - 1, len(LG) - 3), 0), min(max(k + 1, 2), len(LG) - 1) + 1)); m = [js.index(q) for q in nj] if set(nj) <= set(js) else None; r_ = None if m is None else torch.tensor([2*q + h for q in m for h in (0, 1)], device=dev); self.near = (nj, None if m is None else tuple(q[r_].contiguous() for q in st)); image.solve.state = None; n = len(LG)
        j = int(np.argmin(v)); u = math.log(LG[j]) + (math.log(2.5)*0.5*(v[j - 1] - v[j + 1])/max(v[j - 1] - 2*v[j] + v[j + 1], 1e-9) if 0 < j < n - 1 else 0.0); self.lamo = keep*math.exp(u)
        if verbose: self.log(f'      smoothness strength that predicts the other half best: {math.exp(u):.3f} (used in the solver: {self.lamo:.3f}); halves apart by {float(d[0]):+.2f} {float(d[1]):+.2f} px')
        return self.lamo
    def trial(self, q, use, nsub=128, rounds=2):         # how well does a start explain a few raw frames?
        use(q); lg = self.log; self.log = lambda *a: None; g_ = self.gen.get_state(); self.learn(nsub, rounds, hold=True); v = sum(s.nll + s.prior + s.logd for s in self.sols)/2; self.log = lg; self.gen.set_state(g_); self.S = self.sols = self.x = None; self.AB = [None, None]; [c.pop(k, None) for c in self.caps for k in ('maps', 'lamt', 'U0', 'tr', 'sd0', 'r0x', 'r0x0', 'oe', 'fast', 'slow', 'r0h')]; self.ob[0]._admm = self.ob[1]._admm = None; torch.cuda.empty_cache(); return v
    def learn(self, nsub=1024, rounds=8, hold=False):
        """learning stage on a subset: per half its own object; shared: static aberration, turbulence spectra, r0, halo, static map of every capture"""
        g = self.g; t0 = time.time(); S = [[self.session(c, self.segments(c, h, nsub), h) for c in self.caps] for h in (0, 1)]
        for k, c in enumerate(self.caps): c['maps'] = S[0][k].maps(); S[1][k].set_maps(c['maps'])
        if hasattr(self.gp, 'weigh'): self.apart(S[0][0].mean_full)
        self.anchor(); self.seeing(first=True); [self.outline(k, S) for k, c in enumerate(self.caps) if self.cfg.get('disk') and self.held(c) and not c.get('known')]
        for k, c in enumerate(self.caps):
            for h in (0, 1): S[h][k].tr, S[h][k].sd0, S[h][k].r0l, S[h][k].holdl = c['tr'], c.get('sd0'), c.get('r0l'), self.small or self.held(c)
        sols = [fm.Solver(S[h], self.sd, ostat=self.ost, static=self.stat) for h in (0, 1)]; [self.start(S[h][k], sols[h], c) for h in (0, 1) for k, c in enumerate(self.caps)]; AA = Anderson(); hist = []; free = torch.tensor([j > 3 and fm.noll_nm(j)[0] <= 7 for j in range(2, self.J + 1)], device=dev)
        dr = torch.randn(1024, self.o.np_, device=dev, generator=self.gen)*self.caps[0].get('sd', self.sd); dr[:, :2] = 0; self.halo_mean(S[0], [S[1]]); s0 = S[0][0]; Kb = self.mean_transfer(0, s0); x0 = self.osolve(0, g.fromq(4*s0.stack_q*torch.conj(Kb))*s0.n, g.fromq(Kb.abs()**2)*s0.n, s0.mean_full, 800, s0.n, s0.sig2); self.x = [x0.clone(), x0.clone()]; self.log(f'learning stage: {[s.n for s in S[0]]} + {[s.n for s in S[1]]} frames, set-up {time.time() - t0:.1f}s')
        for rd in range(rounds):
            t1 = time.time(); mc = 0; nt = 0; o_ = []; GH = 0; hs = 0.01; pj = [7, 8, 9, 10, 16, 17]; pr = [torch.zeros(self.o.np_, device=dev) for _ in pj]; [v.__setitem__(j - 2, hs) for v, j in zip(pr, pj)]
            for h in (0, 1):
                sol = sols[h]; ss = S[h]; use = ss if rd > 1 or hold else ss[:1]            # the first two rounds use the first capture only; the others then join a settled object
                sol.S = use; segs = [torch.arange(s.n, device=dev).view(-1, s.T) for s in use]; A, B = sol.round_seg(self.x[h], segs, search=(1 if rd in (0, 1) else 0) if hold else 2 if rd in (1, 2, 4) else 0, wits=3 if rd in (0, 2) else 1, gen=self.gen, learn=rd > 0 and not hold, gsb=256, its=30 if rd < 5 else 20, probe=pr if rd >= 2 and float(E.get('NEWT', 0.0)) else None)
                if rd >= 2 and float(E.get('NEWT', 0.0)): e0 = sol.eliminated(g.toq(A), g.toq(B)); ep = sol.eliminated(sol.pA, sol.pB); GH = GH + torch.stack([(ep[:, 0] - ep[:, 1])/(2*hs), (ep[:, 0] + ep[:, 1] - 2*e0)/hs**2], 1)
                nf = sum(s.n for s in use); fb = float(torch.exp(use[0].lf).mean()); A, B = A/fb, B/fb**2
                for s in use: s.lf -= math.log(fb)
                self.x[h] = self.osolve(h, A, B, self.x[h]*fb, 400, nf, use[0].sig2); self.AB = getattr(self, 'AB', [None, None]); self.AB[h] = (A, B)
                for s in use: mc = mc + s.c.sum(0); nt += s.n
                o_.append(sol.nll + sol.prior); per = getattr(self, 'per', {}); per[h] = [(s.tag, s.nl_, float(torch.exp(s.lf).mean()), s.n) for s in use]; self.per = per
            for k, c in enumerate(self.caps):
                if rd <= 1 and k and not hold: continue
                l = (S[0][k].lamt + S[1][k].lamt)/2; c['lamt'] = l
                for h in (0, 1): S[h][k].lamt = l.clone(); sols[h].upd_rho(S[h][k])
            if rd >= 2 and not hold:                                          # static aberration: fixed point s = mean(c), accelerated
                m = mc/nt; new = self.o.enc(torch.where(free, self.o.dec(m), self.o.dec(self.stat)))                # EM step, plus for the odd modes a Newton step of the misfit with the object eliminated (object and shared aberration move together)
                if float(E.get('NEWT', 0.0)):
                    nw = (-GH[:, 0]/GH[:, 1].clamp(min=1e-3)).clamp(-0.02, 0.02).float()*(GH[:, 1] > 0); self.log('      shared Newton steps (nm): ' + ' '.join(f'Z{j} {float(v)*1e3:+.1f}' for j, v in zip(pj, nw)) + '   EM steps: ' + ' '.join(f'Z{j} {float((m - self.stat)[j - 2])*1e3:+.1f}' for j in pj))
                    for j, v in zip(pj, nw): new[j - 2] = new[j - 2] + v*float(E.get('NEWT', 0.0))
                d = new - self.stat; self.stat = new
                for h in (0, 1): sols[h].stat = new.clone(); [s.c.__iadd__(d) for s in S[h]]
            if rd in (3, 5) and not hold:                                                  # seeing from the learned spectra (orders 3-5) -> prior shape and halo
                js = [j for j, q in enumerate(sols[0].ord) if q in (3, 4, 5)]; v = torch.stack([(c['lamt'].mean(0)[js]/self.tt.sd[js]**2).mean() for c in self.caps[:1]]).mean(); self.r0 = float(self.r0*v**(-3/5)); self.set_turb()
                for h in (0, 1): sols[h].T = g.box*self.ost*g.band; sols[h].sd = self.sd
            self.log(f'round {rd}: objective/frame ' + ' '.join(f'{v:.1f}' for v in o_) + '  s (nm): ' + ' '.join(f'Z{j} {float(self.o.dec(self.stat)[j - 2])*1e3:+.1f}' for j in (4, 5, 6, 7, 8, 9, 10, 11)) + f'  r0 {self.r0*100:.2f} cm   [{time.time() - t1:.1f}s: ' + ' '.join(f'{k} {(sols[0].tm.get(k, 0) + sols[1].tm.get(k, 0)):.1f}' for k in sols[0].tm) + ']'); self.log('      ' + '  '.join(f'{t}: nll {a:.0f} flux {b:.3f}' for t, a, b, _ in self.per[0])); [q.tm.clear() for q in sols]
        self.S, self.sols = S, sols; return self
    def held(self, c): return bool(self.cfg.get('night') or self.cfg.get('disk')) and (self.cfg.get('night') or {}).get('hold', True) and self.slow(c)          # exposures much longer than the coherence time, telescope and air known from a faster capture of the same night
    def outline(self, k, S):       # small planet of known apparent size, slow exposures: telescope and air from the mean of all frames (outline.py)
        import outline; c = self.caps[k]; keep = c.pop('maps'); mf = [4*self.session(c, self.segments(c, h), h).stack_q for h in (0, 1)]; m = self.session(c, np.concatenate([self.segments(c, h) for h in (0, 1)]), 0); c['maps'] = keep; c['Ymean'] = mf; cal = outline.Outline(self, k, m, self.cfg['disk']['radius_px'], self.cfg['disk'].get('axis_deg', 0.0)).run(start=self.cfg['disk'].get('start'), log=self.log, noise=((mf[0] - mf[1])/2).abs()**2); c['known'] = True; c['err'] = cal.err; c['sd0'] = c['sd'].clone(); c['Kmean'] = cal.Kmean.to(torch.complex64); c['C'] = cal.C.to(torch.complex64); c['tr'] = (c['tr']*c['C']).to(torch.complex64)          # what the computed transfer has wrong is in every frame, too
        for h in (0, 1):
            S[h][k].known = True
            if m.vib is not None: S[h][k].vib = (m.vib[0].clone(), m.vib[1].clone())
        if m.vib is not None: a, b = [q.double().cpu().numpy() for q in m.vib]; c['motion'] = dict(c['motion'], vib=(a, b), curv=np.exp(a + b**2/2))
        del m; torch.cuda.empty_cache()
    PIN, KPIN, WPIN = float(E.get('PIN', 100.0)), float(E.get('KPIN', 0.30)), float(E.get('WPIN', 0.004))          # weight of the mean frame relative to the frames themselves, spatial frequency (cycles/px) up to which it counts
    def pinned(self, h, A, B, n, K=None, Y=None, q=False):
        """captures whose mean transfer is known (outline): their mean frame joins the statistics as one more measurement with a known blur.  One wavefront per exposure describes a long exposure
        only roughly, and the image would take over what is missing (a faint wing along the telescope's coma, a halo).  The mean frame leads at all scales where it has a signal (PIN, KPIN); led by the
        single frames Uranus came out squeezed, with a false stripe"""
        c = self.caps[0]
        if c.get('Kmean') is None: return A, B
        assert len(self.caps) == 1; g = self.g; K = c['Kmean'] if K is None else K; Y = c['Ymean'][h] if Y is None else Y; w = self.PIN*n*torch.sigmoid((self.KPIN - g.kr)/self.WPIN); a, b = w*K.conj()*Y, w*K.abs()**2; return (A + a, B + b) if q else (A + g.fromq(a).to(A.dtype), B + g.fromq(b).to(B.dtype))
    def freed(self, m, old, c=None):
        """fixed aberrations of the telescope: Zernike orders up to 7 follow the frames, the higher ones stay.  In exposures much longer than the coherence time the frames cannot tell an aberration
        of the telescope from a feature of the target (a comatic telescope and a target with a faint wing give almost the same frames): there everything but the focus stays as measured on the faster capture"""
        o = self.o
        if self.g.open and self.HOLD > 1: return old
        free = self.free if c is None or not self.held(c) else self.free & (torch.arange(2, self.J + 1, device=dev) == 4); return o.enc(torch.where(free, o.dec(m), o.dec(old)))
    def share(self, first=True):    # what belongs to a capture (both halves): turbulence and warp statistics, static aberration, mean flux, geometry
        for k, c in enumerate(self.caps):
            P = [self.S[h][k] for h in (0, 1)]; n = sum(s.n for s in P); mean = lambda f: sum(f(s)*s.n for s in P)/n
            c['lamt'], c['av'], c['lfm'] = mean(lambda s: s.lamt), mean(lambda s: s.av), float(mean(lambda s: s.lf.mean())) if k else 0.0; m = mean(lambda s: s.c.mean(0)); c['stat'] = self.freed(m, c.get('stat', self.stat), c); c['eps'] = float(np.exp(np.mean([math.log(s.eps) for s in P])))
            if P[0].vib is not None: v = [mean(lambda s: q(s)) for q in (lambda s: s.vib[0], lambda s: s.vib[1], lambda s: s.Lsd)]; [(setattr(s, 'vib', (v[0].clone(), v[1].clone())), setattr(s, 'Lsd', v[2].clone())) for s in P]; m_ = [q.double().cpu().numpy() for q in v]; c['motion'] = dict(c['motion'], vib=(m_[0], m_[1]), curv=np.exp(m_[0] + m_[1]**2/2), var=m_[2]**2)
            if self.g.open and self.HOLD > 2: c['lamt'], c['av'] = [c.setdefault(q + '_first', c[q].clone()).clone() for q in ('lamt', 'av')]          # strength of the wavefronts and of the layer as the start stage found them
            for h, s in enumerate(P): s.lamt, s.av, s.lfm, s.stat = c['lamt'].clone(), c['av'].clone(), c['lfm'], c['stat'].clone(); self.sols[h].upd_rho(s)
    HOLD = int(E.get('HOLD', 3))     # a target that fills the window has no dark sky around it, and nothing in the picture says how much of its softness is blur.  Seeing taken from the drawn wavefronts and put back as common
                                     # blur then feeds itself (Moon: r0 3.2 -> 1.6 cm, the frames fit worse and worse).  1: the seeing of the start stage stays (frame-to-frame changes only, the target cancels); 2: the fixed aberrations, too;
                                     # 3: also the strengths of the wavefronts and of the distant layer; only the common blur is then fitted to the frames (halo), held near its predicted value
    def seeing(self, n=768, verbose=False, first=False):
        """what blurs every frame of a capture by the same known amount -> transfer c['tr']: pixel, high orders and field-dependent orders of the turbulence, evolution of the wavefront
        within the exposure, displacement averaged over the exposure, unresolved vibration.  All strengths come from what the frames showed so far (first: from the start stage)."""
        fit = self.g.open and self.HOLD > 2 and int(E.get('BFIT', 0))
        if self.g.open and self.HOLD and not first and not fit: return          # no dark sky around the target: see HOLD
        o = self.o; od = self.ord0; T_ = self.cfg['telescope']; tel = (T_['D'], T_['eps'], T_['pix']); fast = min(self.caps, key=lambda c: c['dt']); sf = None if first else self.S[0][self.caps.index(fast)]; layer = hasattr(self.gp, 'layer'); ns = sorted(set(od)); sds = [c['sd'] if first else self.S[0][k].sdm for k, c in enumerate(self.caps)]
        if first: self.typical()
        elif fast['dt'] < 40: self.tau = {q: fast['dt']/max(-math.log(min(max(float(sf.rho[[j for j, k in enumerate(od) if k == q]].mean()), 1e-3), 0.995)), 5e-3)**0.6 for q in ns if q > 1}      # coherence time (ms) of every radial order
        bu = [self.budget(c, sd) for c, sd in zip(self.caps, sds)]; bu = [(r*float(E.get('R0F', 1)), f) for r, f in bu]
        if first and fit:
            for c, b in zip(self.caps, bu): c.setdefault('r0x', b[0])
        if layer:                    # the distant layer is part of the whole turbulence; its aberrations differ from point to point only over a target that is large compared with the telescope, seen from the layer
            th, self.wind, gm = aniso.fit_wind(self.gp.layer, *tel, [c['texp']/1000 for c in self.caps], [self.gp.r0(c['av'])**(-5/3) for c in self.caps], self.gp.sep, **self.nightair()); th = min(th, 0.5*min(b[0] for b in bu)**(-5/3))*float(E.get('RHF', 1))**(-5/3); self.r0h = th**-0.6
        for k, c in enumerate(self.caps):
            c['r0'], fa = bu[k]; m = c['motion']['curv']*(0 if c['motion'].get('vib') else 1); vb = float((self.gp.sum2.sum()*(th - self.gp.r0(c['av'])**(-5/3))).clamp(min=0)) if layer else 0.0; c['blur'] = (float(m[0] + vb), float(m[1] + vb)); c['fast'] = fa; c['slow'] = sds[k].clone(); c['r0h'] = th**-0.6 if layer else None; c['oe'] = c['o'].exposed(self.vary(c)); c['tr'] = self.transfer(o, k, n); C = self.C
            if not first: [setattr(self.S[h][k], a, c[b]) for h in (0, 1) for a, b in (('tr', 'tr'), ('o', 'oe'))]
            if verbose: q = lambda f: float(C[(self.g.kr - f).abs() < .003].real.mean()); self.log(f'   {c["tag"]}: r0 {c["r0"]*100:.2f} cm; static loss at k .05 .1 .15: {q(.05):.2f} {q(.1):.2f} {q(.15):.2f}; {c['oe'].nm} pupil pattern(s) for {getattr(c['oe'], 'var', 0.0):.2f} rad^2 of change; blur (px^2): vibration y {c["motion"]["curv"][0]:.2f} x {c["motion"]["curv"][1]:.2f}' + (' on average (frames: ' + ' '.join(f'{v:.2f}' for v in self.S[0][k].L[:, 2:].mean(0)) + ')' if c['motion'].get('vib') and not first else '') + f', layer motion {vb:.2f}; layer r0 {self.gp.r0(c["av"])*100 if layer else 0:.1f} cm')
        if verbose and layer: self.log(f'   distant layer: r0 {self.r0h*100:.1f} cm, wind {self.wind:.1f} m/s' + ('; coherence time (ms) by order ' + ' '.join(f'{q}:{v:.0f}' for q, v in self.tau.items()) if self.tau else ''))
    def mean_transfer(self, k, s, n=1024, also=()):
        """transfer of the mean frame of capture k: random wavefronts of the measured strength, motion drawn from its statistics, common blur, and every frame moved to the position that the
        registration gave it.  This last step matters: a registered frame is not at its mean wavefront slope but where it agrees best with the others, which makes the coarse details of the mean
        frame up to a third stronger"""
        g = self.g; c = self.caps[k]; gen = torch.Generator(device=dev); gen.manual_seed(7); r = lambda *q: torch.randn(*q, device=dev, generator=gen); d = r(n//2, self.o.np_)*c.get('sd', self.sd); d[:, :2] = 0; d = torch.cat([d, -d]); ix = torch.linspace(0, s.n - 1, n).long().to(dev) if s.n > 1 else torch.zeros(n, dtype=torch.long, device=dev)
        if s.L0 is not None: L = s.L0[ix] + r(n, 2)*s.Lsd; L = torch.cat([L, torch.exp((s.vib[0] + r(n, 2)*s.vib[1]).clamp(max=6.0))], 1) if s.vib is not None else L; mt = fm.motion_tr(g.ky[None], g.kx[None], L)
        else: mt = 1.0
        through = lambda o, tr: torch.cat([g.otf(o.psf(d[a:a + 256] + self.stat)) for a in range(0, n, 256)])*mt*tr
        H = through(s.o, s.tr); W = (s.stack_q.abs()**2*(g.kr < 0.10)).to(f32); W = W/W.max(); ky, kx = 2*math.pi*g.ky.expand_as(g.kr), 2*math.pi*g.kx.expand_as(g.kr); p = torch.zeros(n, 2, device=dev)
        for it in range(5):
            F = H*torch.exp(1j*(p[:, 0, None, None]*ky + p[:, 1, None, None]*kx)); K = F.mean(0); C = W*K.conj()/(K.abs()**2 + 0.01**2)
            if it == 4: return K if not also else [K] + [(through(o, tr)*torch.exp(1j*(p[:, 0, None, None]*ky + p[:, 1, None, None]*kx))).mean(0) for o, tr in also]
            for _ in range(4):
                q = F*C; u, v = q.imag, q.real; g1 = torch.stack([-(u*ky).sum((1, 2)), -(u*kx).sum((1, 2))], 1); a, b, e = -(v*ky**2).sum((1, 2)), -(v*ky*kx).sum((1, 2)), -(v*kx**2).sum((1, 2)); t = a*e - b*b; ok = (a < 0) & (t > 0)
                st = -torch.stack([(e*g1[:, 0] - b*g1[:, 1])/t, (a*g1[:, 1] - b*g1[:, 0])/t], 1); st = torch.where(ok[:, None], st, 0.3*g1/(g1.norm(dim=1, keepdim=True) + 1e-12)).clamp(-1.5, 1.5); p = p + st; F = F*torch.exp(1j*(st[:, 0, None, None]*ky + st[:, 1, None, None]*kx))
    def halo_mean(self, S, others=()):
        """the same for the start, from the mean frame alone, for a range of seeing values (moved along if the best one is at its end)"""
        import image; g = self.g; w = torch.full((g.Wf//2 + 1,), 2.0, device=dev, dtype=torch.float64); w[0] = w[-1] = 1; F = (0.64, 0.72, 0.8, 0.9, 1.0, 1.12, 1.26, 1.42, 1.6, 1.8, 2.05); l = np.log(F)
        for k, c in enumerate(self.caps):
            if c.get('r0x') is None or c.get('known'): continue
            s = S[k]; c['r0x0'] = c['r0x']; keep = s.o, s.tr
            def put(r): c['r0x'] = r; c['r0'], c['fast'] = self.budget(c, c['sd']); c['slow'] = c['sd'].clone(); c['oe'] = s.o = c['o'].exposed(self.vary(c)); c['tr'] = s.tr = self.transfer(self.o, k)
            for _ in range(4):
                r = c['r0x']; A = []; B = []
                for f in F: put(r*f); K = self.mean_transfer(k, s, 512); A.append(g.fromq(4*s.stack_q*torch.conj(K))); B.append(g.fromq(K.abs()**2))
                A, B = torch.stack(A)[:, None].to(torch.complex128)*s.n, torch.stack(B)[:, None].double()*s.n; X = image.solve(A, B, [s.sig2], [0.003]*len(F), s.mean_full[None, None].float().repeat(len(F), 1, 1, 1), iters=2000); G_ = torch.fft.rfft2(X[:, 0].double()); J = (((0.5*B[:, 0]*G_.abs()**2 - (G_.conj()*A[:, 0]).real)*w).sum((1, 2))/(g.Hf*g.Wf)/(2*s.sig2)).cpu().numpy()/s.n; mis = J - J.min(); J = mis + 0.5*((l + math.log(r/c['r0x0']))/self.ssee)**2; i = int(np.argmin(J)); x = l[i]; inside = 0 < i < len(F) - 1
                if inside: p = np.polyfit(l[i - 1:i + 2] - l[i], J[i - 1:i + 2], 2); x = l[i] + float(np.clip(-p[1]/(2*p[0]), l[i - 1] - l[i], l[i + 1] - l[i])) if p[0] > 0 else l[i]
                c['r0x'] = r*math.exp(x); self.log(f'   {c["tag"]}: seeing that explains the mean frame: r0 {r*100:.2f} -> {c["r0x"]*100:.2f} cm; misfit (nats/frame) for ' + ' '.join(f'{r*f*100:.2f}:{v:.2f}' for f, v in zip(F, mis)))
                if inside: break
            put(c['r0x'])
            for q in [S] + list(others): q[k].tr, q[k].o = c['tr'], c['oe']
    def halo(self, AB, lam, verbose=False):
        """long exposures: the air changes several times within a frame, and the blur that all frames share is an extrapolation from the little that survives the averaging.  But it can be fitted:
        with too much of it the image, solved again for every trial, would have to be negative next to the target, and the misfit of the frames jumps.  Too little of it only leaves the image
        softer, the misfit hardly changes: on that side the extrapolation decides (known to exp(+-ssee)).  The computed transfer is only right to a few percent, and that
        error is the same in every frame: the misfit counts per frame, not summed over all of them"""
        import image; g = self.g; w = torch.full((g.Wf//2 + 1,), 2.0, device=dev, dtype=torch.float64); w[0] = w[-1] = 1; F = (0.80, 0.90, 1.0, 1.12, 1.26, 1.42, 1.6)
        for k, c in enumerate(self.caps):
            if c.get('r0x') is None or c.get('known'): continue
            r = c['r0x']; s0 = self.S[0][k]; ix = torch.linspace(0, s0.n - 1, min(512, s0.n)).long().to(dev); tr = self.totals()[k]; q = []; R = []
            for f in F: c['r0x'] = r*f; c['r0'], c['fast'] = self.budget(c, self.S[0][k].sdm); c['slow'] = self.S[0][k].sdm; t = g.otf(c['o'].exposed(self.vary(c)).psf(s0.c[ix])).mean(0)*self.transfer(self.o, k); R.append(g.fromq(self.ratio(t, tr, 20).to(torch.complex128)))
            A = []; B = []; X0 = []
            for h in (0, 1):
                a, b = self.S[h][k].ABr; u = AB[h][1].sum()/sum(s.ABr[1] for s in self.S[h]).sum(); ua = u.sqrt()          # the running statistics carry the flux scale of the object
                for t in R: A.append(AB[h][0] + (t.conj() - 1)*a*ua); B.append(AB[h][1] + (t.abs()**2 - 1)*b*u); X0.append(self.x[h].float()/1.0)
            A, B = torch.stack(A)[:, None].to(torch.complex128), torch.stack(B)[:, None].double(); X = image.solve(A, B, [self.sig2], [lam]*len(A), torch.stack(X0)[:, None], iters=1500); G_ = torch.fft.rfft2(X[:, 0].double()); J = (((0.5*B[:, 0]*G_.abs()**2 - (G_.conj()*A[:, 0]).real)*w).sum((1, 2))/(g.Hf*g.Wf)/(2*self.sig2)).view(2, len(F)).sum(0).cpu().numpy(); J = (J - J.min())/sum(self.S[h][k].n for h in (0, 1)); mis = J; J = J + 0.5*(np.log(r*np.array(F)/c.setdefault('r0x0', r))/self.ssee)**2
            i = int(np.argmin(J)); l = np.log(F); x = l[i]
            if 0 < i < len(F) - 1: p = np.polyfit(l[i - 1:i + 2] - l[i], J[i - 1:i + 2], 2); x = l[i] + float(np.clip(-p[1]/(2*p[0]), l[i - 1] - l[i], l[i + 1] - l[i])) if p[0] > 0 else l[i]
            c['r0x'] = float(np.clip(r*math.exp(x), 0.01, 0.4))
            if verbose: self.log(f'      {c["tag"]}: seeing fitted to the halo: r0 {r*100:.2f} -> {c["r0x"]*100:.2f} cm; misfit (nats/frame) for ' + ' '.join(f'{r*f*100:.2f}:{v:.2f}' for f, v in zip(F, mis)))
    def vary(self, c):               # sd of every mode's change within the exposure and over the target (distant layer): the part of the wavefront that all frames average over
        v = c['fast'].double()**2 if c.get('fast') is not None else torch.zeros(self.o.J1, device=dev, dtype=torch.float64)
        if c.get('r0h'): v = v + self.tt.sd.double()**2*(c['r0h']/self.tt.r0)**(-5/3)*(self.part[0] if self.part is not None else 1.0)
        v[:2] = 0; return v.sqrt()
    def totals(self, h=0, n=512):    # mean transfer of the frames of every capture (wavefronts as they are now, optics of the exposure, static part)
        return [self.g.otf(s.o.psf(s.c[torch.linspace(0, s.n - 1, min(n, s.n)).long().to(dev)])).mean(0)*s.tr for s in self.S[h]]
    @staticmethod
    def ratio(a, b, lim=4.0, eps=1e-3): q = a*b.conj()/(b.abs()**2 + eps**2*(b.abs() <= eps)); m = q.abs(); return q*(m.clamp(1/lim, lim)/m.clamp(min=1e-9))          # a/b for two transfers, change limited to a factor lim
    def transfer(self, o, k, n=768):      # static transfer of capture k for the optics (colour) o: two-dimensional and complex
        c = self.caps[k]; g = self.g; by, bx = c.get('blur', (0.0, 0.0)); r0 = c.get('r0', self.r0); rt = None
        if c.get('slow') is not None: rt = (c['slow']/(self.tt0.sd*(r0/self.tt0.r0)**(-5/6))).clamp(0, 3); rt[:2] = 0          # strength of the frames' wavefronts relative to the instantaneous turbulence
        self.C = turb.Turbulence(o.exposed(self.vary(c)), r0, 10.0, c.get('stat', self.stat), n=n, r0h=c.get('r0h'), fast=c.get('fast'), ratio=rt, part=self.part).cstat(g); return g.box*self.C*g.band*torch.exp(-2*math.pi**2*(by*g.ky**2 + bx*g.kx**2))
    def sample(self, rounds=40, burn=20, lam=None, nprop=6, L=6, probe=None, joint=True):
        """stage 2: stochastic EM.  Wavefronts, warps and fluxes are drawn from their probability given the frames instead of set to one best value: removes the softness of stage 1"""
        auto = lam is None; self.tt0 = self.tt; self.free = torch.tensor([j > 3 and fm.noll_nm(j)[0] <= 7 for j in range(2, self.J + 1)], device=dev); AB = [None, None]; t0 = time.time(); acc = [exchange.Exchange(self.g, self.o) if joint else None for _ in (0, 1)]
        for h in (0, 1):
            self.sols[h].S = self.S[h]; self.ob[h]._admm = None
            for k, s in enumerate(self.S[h]):
                if not self.resumed: s.lfm = float(s.lf.mean()) if k else 0.0; s.stat = self.sols[h].stat.clone()
        lam = self.smoothing() if auto else lam; long = any(c.get('r0x') is not None for c in self.caps)
        for rd in range(rounds):
            t1 = time.time(); o_ = []; lam = self.smoothing(AB, verbose=rd in (1, 9)) if auto and rd in (1, 2, 4, 6, 9, 12, 15, 18) else lam
            for h in (0, 1):
                sol, S = self.sols[h], self.S[h]; self.misfit(h, rd in (5, rounds - 1))
                ex = acc[h] if joint and 1 < rd < burn else None
                A, B = sol.round_post(self.x[h].float(), [torch.arange(s.n, device=dev).view(-1, s.T) for s in S], nprop=nprop, L=L, gsb=128, gen=self.gen, lwarp=rd > 1, acc=ex); fb = float(torch.exp(S[0].lf).mean()); A, B = A/fb, B/fb**2
                for s in S: s.lf -= math.log(fb)
                A, B = self.pinned(h, A, B, S[0].n)
                g_ = 1.0 if rd < burn else 1/(rd - burn + 1); AB[h] = (A, B) if AB[h] is None else (AB[h][0] + g_*(A - AB[h][0]), AB[h][1] + g_*(B - AB[h][1])); n = sum(s.n for s in S); xo = self.x[h]*fb; self.x[h] = picture(self.ob[h], *AB[h], self.x[h]*fb if rd < 2 else self.x[h], lam, 200, S[0].sig2); o_.append(sol.nll)
                if ex is not None: self.x[h] = ex.advance(xo, self.x[h], AB[h][1], lam, S, [s.kept[3] for s in S]).clamp(min=zero.get()[0]); (self.log(f'      {rd}: ' + ex.show()) if h == 0 and (rd < 8 or rd % 5 == 4) else None)
            self.share()
            if not all(c.get('known') for c in self.caps) and (rd in (1, 3, 5, 8) or rd % 6 == 5 or (long and rd > 1 and rd % 2)): old = [self.totals(h) for h in (0, 1)]; (self.halo(AB, lam, verbose=True) if long and rd > 1 else None); self.seeing(768 if rd + 6 < rounds else 4096, verbose=rd in (4, rounds - 1) or rd % 18 == 17); self.carry(old, AB)          # the last one stays for all frames: averaged over more wavefronts
            if probe and (rd % 5 == 4 or rd == rounds - 1): probe(self, rd, AB)
            self.fit = float(o_[0] + o_[1])/2
            if rd % 5 == 4 or rd == rounds - 1: self.log(f'sampling round {rd}: nll {o_[0]:.1f} {o_[1]:.1f}  acceptance ' + ' '.join(f'{v:.2f}' for v in self.sols[0].acc.values()) + '  ' + '  '.join(f'{c["tag"]}: r0 {c.get("r0", 0)*100:.2f} Z4 {float(self.o.dec(c["stat"])[2])*1e3:+.0f} Z7 {float(self.o.dec(c["stat"])[5])*1e3:+.0f} Z8 {float(self.o.dec(c["stat"])[6])*1e3:+.0f} warp {float(self.gp_rms(c)):.2f}' for c in self.caps) + f'  geometry {self.bend(self.sols[0], 0):.2f} px   [{time.time() - t1:.1f}s]')
        self.AB = AB; [self.log(f'sampling stage {time.time() - t0:.0f}s: ' + ' '.join(f'{k} {v:.1f}' for k, v in q.tm.items())) for q in self.sols[:1]]; return self
    MERR = int(E.get('MODELERR', 1))
    def noise(self, s, c):          # model error known from an earlier stage
        if self.MERR and c.get('errp') is not None: g = self.g; lo, hi, nb = math.log(1/80), math.log(.2), len(c['errp']); q = c['errp'].to(dev); v = ((torch.log(g.kr.clamp(min=1e-4)) - lo)/(hi - lo)*(nb - 1)).clamp(0, nb - 1.001); i = v.floor().long(); f = v - i; s.errp = q.clone(); s.ge = (1/torch.sqrt(1 + q[i]*(1 - f) + q[i + 1]*f)).to(f32)
    def misfit(self, h, show=False):          # power of what the frames show and one wavefront per frame cannot describe (fmfbd.Solver.model_error): one curve per capture, halves together
        if not self.MERR: return
        for k, s in enumerate(self.S[h]):
            self.sols[h].model_error(s, self.x[h].float())
            if getattr(s, 'errp', None) is None: continue
            self.caps[k]['errp'] = s.errp.clone()
            if show and h == 0: i = [int((s.errk - 1/p).abs().argmin()) for p in (60, 40, 28, 19, 13, 10, 8)]; self.log(f'      {self.caps[k]["tag"]}: model error / camera noise at 60 40 28 19 13 10 8 px: ' + ' '.join(f'{float(s.errp[j]):.2f}' for j in i))
    def carry(self, old, AB=None):
        """after a change of the static transfer (blur common to all frames of a capture, old -> s.tr): the image changes by the inverse ratio, so that the expected frames stay the same"""
        g = self.g; eps = 1e-3
        for h in (0, 1):
            num = den = 0
            for s, o, t in zip(self.S[h], old[h], self.totals(h)): w = s.w*s.AB[1]; m = t.abs() > eps; num = num + w*self.ratio(o, t)*m; den = den + w*m
            r = torch.where(den > 0, num/den.clamp(min=1e-30), torch.ones_like(den)); F = torch.fft.rfft2(self.x[h].double()); self.x[h] = torch.fft.irfft2(F + g.fromq(((r - 1)*g.band).to(torch.complex128)*g.toq(F)), s=(g.Hf, g.Wf)).to(self.x[h].dtype)          # no clipping here: it would change the expected frames; the next image step restores x >= 0
            if AB is not None and AB[h] is not None: AB[h] = (self.scaleq(AB[h][0], (1/r).conj()), self.scaleq(AB[h][1], 1/r.abs()**2))
    def scaleq(self, A, r): g = self.g; q = g.toq(A); return A + g.fromq((q*(r - 1)*g.band).to(q.dtype))          # statistics times a function of the spatial frequency inside the band
    def gp_rms(self, c): return self.gp.rms(c['av'])
    def whole(self, burn=3, rounds=5, nprop=6, L=6, lam=None, nmax=None, learn=True, fast=None, probe=None):
        """all frames of every capture, green light, all of them in GPU memory: the sampler starts every frame from the shared parameters of the learning stage (burn rounds with
        the object fixed), then EM rounds of the object with all frames, the first ones (fast) with the accelerator of exchange.py: the object of the learning stage carries the noise of its
        few frames, and plain rounds remove it only slowly in the directions that the wavefronts can absorb.  Statistics per half and capture are kept for the final restoration"""
        g = self.g; t0 = time.time(); self.S = self.sols = None; self.near = (self.near[0], None) if getattr(self, 'near', None) else None; torch.cuda.empty_cache(); S = [[None]*len(self.caps) for _ in (0, 1)]; self.tt0 = getattr(self, 'tt0', self.tt); self.free = torch.tensor([j > 3 and fm.noll_nm(j)[0] <= 7 for j in range(2, self.J + 1)], device=dev)
        for k, c in enumerate(self.caps):
            for h in (0, 1): S[h][k] = self.session(c, self.segments(c, h, nmax), h); S[h][k].sd0, S[h][k].r0l, S[h][k].holdl = c.get('sd0'), c.get('r0l'), self.small or self.held(c)
        self.S = S; self.sols = [fm.Solver(S[h], self.sd, ostat=self.ost, static=self.stat) for h in (0, 1)]; nt = sum(s.n for q in S for s in q)
        for h in (0, 1):
            for k, c in enumerate(self.caps): s = S[h][k]; self.start(s, self.sols[h], c); s.stat = c.get('stat', self.stat).clone(); s.c += s.stat - self.stat; s.lfm = c.get('lfm', 0.0); s.lf += s.lfm; s.eps = c.get('eps', 0.3); s.tr = c.get('tr', self.sols[h].T); self.noise(s, c)
        torch.cuda.synchronize(); self.log(f'all frames on the GPU: {nt} in {time.time() - t0:.0f}s, GPU memory {torch.cuda.memory_allocated()/1e9:.2f} GB'); seg = lambda h: [torch.arange(s.n, device=dev).view(-1, s.T) for s in S[h]]; t1 = time.time(); X = [self.x[h].float() for h in (0, 1)]
        for h in (0, 1):
            sol = self.sols[h]; kw = dict(gen=self.gen, learn=False, gsb=GSB, accum=False, stats=False); sol.round_seg(X[h], seg(h), search=1, B=4, K0=16, wits=3, its=20, **kw)      # global search, twice: before and after the frames are registered
            for r in range(burn):
                if r == 1: sol.round_seg(X[h], seg(h), search=1, B=2, K0=8, wits=1, its=20, **kw)
                sol.round_post(X[h], seg(h), nprop, L, gsb=GSB, gen=self.gen, learn=False, lwarp=False, accum=False, stats=r == burn - 1, wits=2 if r < 2 else 1)
            self.log(f'half {h}: nll {sol.nll:.1f} (' + ' '.join(f'{s.nl_:.0f}' for s in S[h]) + ') acceptance ' + ' '.join(f'{v:.2f}' for v in sol.acc.values()) + f'   [{time.time() - t1:.0f}s]')
        self.em(rounds, nprop, L, lam, learn, fast, probe); torch.cuda.synchronize(); self.log(f'all-frame stage {time.time() - t0:.0f}s ({(time.time() - t0)/nt*1e3:.2f} ms per frame), GPU memory peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB' + ('  ' + ' '.join(f'{q} {sum(z.tm.get(q, 0) for z in self.sols):.0f}' for q in self.sols[0].tm) if fm.Solver.timing else '')); return self
    def em(self, rounds=5, nprop=6, L=6, lam=None, learn=True, fast=None, probe=None):       # EM rounds with the frames that are on the GPU
        g = self.g; S = self.S; auto = lam is None; lam = (self.lamo if getattr(self, 'lamo', None) else self.smoothing()) if auto else lam; t1 = time.time(); X = [self.x[h].float() for h in (0, 1)]; seg = lambda h: [torch.arange(s.n, device=dev).view(-1, s.T) for s in S[h]]; self.stats = {}; fast = max(rounds - 3, 0) if fast is None else fast; acc = [exchange.Exchange(g, self.o) for _ in (0, 1)]
        for r in range(rounds):
            o_ = []; lam = self.smoothing() if auto and r in (1, 3) else lam; w = 1.0 if r <= max(fast, 1) else 1/(r - fast + 1)          # the statistics of the plain rounds at the end are averaged
            for h in (0, 1):
                sol = self.sols[h]; self.misfit(h, r == rounds - 1); ex = acc[h] if r < fast else None; A, B = sol.round_post(X[h], seg(h), nprop, L, gsb=GSB, gen=self.gen, learn=learn, lwarp=learn, acc=ex); fb = float(torch.exp(S[h][0].lf).mean()); A, B = A/fb, B/fb**2; o_.append(sol.nll); n = sum(s.n for s in S[h])
                for k, s in enumerate(S[h]): s.lf -= math.log(fb); q = (*self.pinned(h, s.w*s.AB[0]/fb, s.w*s.AB[1]/fb**2, s.n, q=True), s.n); p = self.stats.get((h, k), q); self.stats[(h, k)] = (p[0]*(1 - w) + w*q[0], p[1]*(1 - w) + w*q[1], s.n)
                A = g.fromq(sum(self.stats[(h, k)][0] for k in range(len(S[h])))); B = g.fromq(sum(self.stats[(h, k)][1] for k in range(len(S[h])))); self.AB = getattr(self, 'AB', [None, None]); self.AB[h] = (A, B); xo = self.x[h]*fb; self.x[h] = picture(self.ob[h], A, B, self.x[h], lam, 300, self.sig2)
                if ex is not None: self.x[h] = ex.advance(xo, self.x[h], B, lam, S[h], [s.kept[3] for s in S[h]]).clamp(min=zero.get()[0]); (self.log(f'      {r}: ' + ex.show()) if h == 0 else None)
                X[h] = self.x[h].float()
            if r >= fast:                # the draws of the plain rounds are kept for the other colours
                for q in S:
                    for s in q: s.draws = getattr(s, 'draws', []) + [dict(c=s.c.clone(), lf=s.lf.clone(), a=s.a.clone(), L=s.L.clone())]
            if learn: self.share()
            if probe: probe(self, r)
            self.log(f'all-frame round {r}: nll {o_[0]:.1f} {o_[1]:.1f}  ' + '  '.join(f'{c["tag"]}: Z4 {float(self.o.dec(c["stat"])[2])*1e3:+.0f} Z8 {float(self.o.dec(c["stat"])[6])*1e3:+.0f} layer r0 {self.gp.r0(c["av"])*100:.1f}' for c in self.caps if 'stat' in c and hasattr(self.gp, 'r0')) + f'  geometry {self.bend(self.sols[0], 0):.2f} px' + f'   [{time.time() - t1:.0f}s]')
        return self
    def memory(self, nf=1024, rounds=10, far=6):       # how far the draws of consecutive rounds are from independent ones, measured on a few segments of every capture (half 0)
        """the red and blue images need the product of independent draws, <conj(H_a) H_b>, but consecutive draws of the chain still remember each other a little.  A longer chain on nf frames
        per capture gives, for every colour, the ratio  <distance >= far> / <pairs used by mean_H>  and the spread of the differential displacements between independent draws"""
        g = self.g; gp = self.gp; t0 = time.time(); S = self.S[0]; sol = self.sols[0]; x = self.x[0].float(); T_ = self.cfg['telescope']; seg = []; ids = []; nd = len(S[0].draws)
        for s in S: n = max(1, min(nf, s.n)//s.T); q = torch.linspace(0, s.n//s.T - 1, n).long().to(dev); seg.append(torch.arange(s.n, device=dev).view(-1, s.T)[q]); ids.append(seg[-1].reshape(-1))
        back = [{k: getattr(s, k).clone() for k in ('c', 'lf', 'a', 'L')} for s in S]; ch = [[] for _ in S]
        for r in range(rounds + 1):
            if r: sol.round_post(x, seg, 6, 6, gsb=GSB, gen=self.gen, learn=False, lwarp=False, accum=False, stats=False)
            for k, s in enumerate(S): b = ids[k]; ch[k].append((s.c[b].clone(), s.lf[b].clone(), s.a[b].clone(), s.L[b].clone()))
        opt = {c_: fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=tuple(T_.get('bands', {}).get(str(c_), self.BANDS[c_])), lams=self.cfg.get('lams', 3), J=self.J, basis=self.cfg.get('basis', 'turbulence')) for c_ in (0, 2)}; use = [abs(i - j) for i in range(nd) for j in range(i + 1, nd)]; out = []
        for k, s in enumerate(S):
            D = ch[k]; R = len(D); am = sum(d[2] for d in D)/R; q = {}
            for c_, o in opt.items():
                o = (o.disperse(self.caps[k]['spread']) if np.any(self.caps[k]['spread']) else o).exposed(self.vary(self.caps[k])); acc = {}; cnt = {}; n = len(ids[k])
                for i in range(0, n, 128):
                    H = []
                    for c, lf, a, L in D: c1 = c[i:i + 128].clone(); t = (a[i:i + 128, :2] - am[i:i + 128, :2])*gp.sg/o.tiltpx; c1[:, 0] += t[:, 1]; c1[:, 1] += t[:, 0]; H.append((g.otf(o.psf(c1))*fm.motion_tr(g.ky[None], g.kx[None], L[i:i + 128])*torch.exp(lf[i:i + 128])[:, None, None]))
                    for l in range(1, R):
                        for j in range(R - l): acc[l] = acc.get(l, 0) + (H[j].real*H[j + l].real + H[j].imag*H[j + l].imag).sum(0); cnt[l] = cnt.get(l, 0) + len(H[j])
                C = {l: acc[l]/cnt[l] for l in acc}; num = sum(acc[l] for l in acc if l >= far)/sum(cnt[l] for l in acc if l >= far); den = sum(C[l] for l in use)/len(use)
                # smooth ratio: weighted quadratic form in k over the band (the raw ratio of two noisy numbers is not needed at single frequencies)
                w = den.clamp(min=0).reshape(-1); y = -(num/den.clamp(min=1e-12)).clamp(.2, 5).log().reshape(-1); ky, kx, kr = g.ky.expand_as(g.kr).reshape(-1), g.kx.expand_as(g.kr).reshape(-1), g.kr.reshape(-1); m = (kr > .008) & (kr < .17); F = torch.stack([ky**2, kx**2, ky*kx, ky**4, kx**4, ky**2*kx**2, ky**3*kx, ky*kx**3], 1)*300; Fw = F[m]*w[m, None]; co = torch.linalg.solve((Fw.T @ F[m]).double() + 1e-9*torch.eye(8, device=dev, dtype=torch.float64)*float((Fw*F[m]).sum()), (Fw.T @ y[m]).double()).float(); q[c_] = torch.exp(-(F @ co).view_as(g.kr)).clamp(.5, 1.05)
            dif = lambda l: sum((D[j][2] - D[j + l][2])[:, gp.nc:].T @ (D[j][2] - D[j + l][2])[:, gp.nc:] for j in range(R - l))/(2*(R - l)*len(ids[k])); Di = sum(dif(l) for l in range(far, R))/(R - far); left = Di*(1 + 1/nd) + (nd - 1)/nd*Di - 2/nd**2*sum(dif(l) for l in use) if nd > 1 else 2*Di; out.append((q, left))
        for s, b in zip(S, back): [setattr(s, k, v) for k, v in b.items()]
        f = lambda v: ' '.join(f'{float(v[0, int(round(q_*2*g.Wh))]):.3f}' for q_ in (.05, .1, .15)); self.log(f'memory of the draws ({rounds} more rounds, {time.time() - t0:.0f}s): contrast of independent draws relative to the ones used, along x at 0.05 0.10 0.15 cycles/px: ' + '; '.join(f'{s.tag} red {f(q[0])} blue {f(q[2])}' for s, (q, _) in zip(S, out))); return out
    BANDS = {0: (620., 45.), 1: (535., 45.), 2: (465., 40.)}
    def colours(self, rounds=5, chs=(0, 2), lam=None):
        """red and blue: same wavefronts (OPD), distortion, smear and flux as the green light of the same exposure, with the pupil at the colour's wavelengths.  The draws of the last
        green rounds are averaged (Solver.mean_H): the red and blue pixels did not take part in the fit, for them a single draw would be a wrong wavefront and cost sharpness"""
        g = self.g; t0 = time.time(); lg = self.lamo if lam is None else lam; T_ = self.cfg['telescope']; self.col = {}; mem = self.memory() if len(getattr(self.S[0][0], 'draws', None) or []) > 1 else None
        for q in self.S:
            for s in q: s.fr.D = None; s.kept = None
        torch.cuda.empty_cache()
        for ch in chs:
            zero.now = [ch]
            o0 = fm.Optics(D=T_['D'], eps=T_['eps'], pix=T_['pix'], band=tuple(T_.get('bands', {}).get(str(ch), self.BANDS[ch])), lams=self.cfg.get('lams', 3), J=self.J, basis=self.cfg.get('basis', 'turbulence')); o0.ch = ch; SC = [[None]*len(self.caps) for _ in (0, 1)]; ob = [types.SimpleNamespace(Hg=g.Hf, Wg=g.Wf, _admm=None, sig2=None) for _ in (0, 1)]
            for k, c in enumerate(self.caps):
                det = self.detector(c, ch); mp = None; tr = self.transfer(o0, k, 2048)*c.get('C', 1.0); o = (o0.disperse(c['spread']) if np.any(c['spread']) else o0).exposed(self.vary(c)); Kc = self.mean_transfer(k, self.S[0][k], 8192, [(o, tr)])[1] if c.get('Kmean') is not None else None
                for h in (0, 1):
                    q = self.S[h][k]; s = fm.Session(c['tag'], q.fr.idx, self.crop, det, o, g, c['reg'], c['path'], [54, 232, 409], ref=c['ref'], stats=mp if Kc is None else None); mp = s.maps(); s.Km, s.Ym = Kc, 4*s.stack_q; assert np.array_equal(s.fr.idx, q.fr.idx); s.gp = self.gp; s.c, s.a, s.L, s.lf, s.av, s.stat, s.tr = q.c, q.a, q.L, q.lf.clone(), q.av, q.stat, tr; s.draws = getattr(q, 'draws', None); s.dlf = 0.0
                    if s.draws and len(s.draws) > 1:       # mean displacement field; what it still misses blurs the colour a little: spread of the draws, weighted by the image's gradients
                        s.a = sum(d['a'] for d in s.draws)/len(s.draws); v = mem[k][1]; s.bq = mem[k][0][ch]; B_ = self.gp.B[self.gp.nc:].view(self.gp.K - self.gp.nc, 2, -1); va = torch.einsum('kcp,kl,lcp->cp', B_, v, B_); X_ = self.x[h].float()[g.py:g.py + g.H, g.px:g.px + g.W]; ed = [torch.nn.functional.adaptive_avg_pool2d((X_.roll(-1, a_) - X_.roll(1, a_))[None, None]**2, (self.gp.Cy, self.gp.Cx)).view(-1) for a_ in (0, 1)]; vy, vx = [float((va[a_]*ed[a_]).sum()/ed[a_].sum()) for a_ in (0, 1)]; s.tr = tr*torch.exp(-2*math.pi**2*(vy*g.ky**2 + vx*g.kx**2)); s.vw_ = (vy, vx)
                    s.U0 = (q.U0 + 0.0).clone() if torch.is_tensor(q.U0) else torch.zeros(self.gp.Cy, self.gp.Cx, 2, device=dev); SC[h][k] = s
            t1 = time.time(); X = []; st = {}; sn = lambda m: float(torch.quantile(m['mean_full'].reshape(-1)[::3].float(), 0.995))/math.sqrt(m['sig2']); lam = lg*sn(self.caps[0]['maps'])/sn(SC[0][0].maps())          # same rule for every colour, in units of its own noise
            for h in (0, 1):
                sol = fm.Solver(SC[h], self.sd, static=self.stat); s0 = SC[h][0]; b = torch.linspace(0, s0.n - 1, 512).long().to(dev); Kb = (g.otf(s0.o.psf(s0.c[b])).mean(0)*s0.tr)[None][0]; x = picture(ob[h], g.fromq(4*s0.stack_q*torch.conj(Kb))*s0.n, g.fromq(Kb.abs()**2)*s0.n, s0.mean_full, lam, 300, s0.sig2)
                for r in range(rounds):
                    At = Bt = 0; msg = []; use = SC[h][:1] if r == 0 else SC[h]; part = 8 if r < rounds - 2 else 1; nu = 0          # registration and flux on every 8th frame, the last two rounds on all frames
                    for k, s in enumerate(use): ix = torch.arange(0, s.n, part, device=dev); nu += len(ix); A, B, nl, d, df = sol.stats_only(s, x.float(), first=r < 3, shift=k > 0 or r > 1, idx=ix); A, B = (A, B) if s.Km is None else self.pinned(h, A, B, len(ix), s.Km, s.Ym, q=True); st[(h, k)] = (s.w*A, s.w*B, s.n); At = At + s.w*A; Bt = Bt + s.w*B; msg.append(f'{nl:.0f} ({d[0]:+.2f} {d[1]:+.2f} {df:+.3f})')
                    xo = x; x = picture(ob[h], g.fromq(At), g.fromq(Bt), x, lam, 300, s0.sig2); chg = 100*float((x - xo).pow(2).mean().sqrt()/x.pow(2).mean().sqrt())
                X.append(x); self.log(f'channel {ch} half {h}: ' + (f'{len(s0.draws)} draws per frame, distortion left (px^2, y x) ' + ' '.join(f'{s.vw_[0]:.2f},{s.vw_[1]:.2f}' for s in SC[h]) + '; ' if getattr(s0, 'vw_', None) else '') + 'nll (last shift y x, log flux) ' + '  '.join(msg) + f'   last change of the image {chg:.2f} %   [{time.time() - t1:.0f}s]')
            self.col[ch] = dict(x=X, stats=st, sig2=SC[0][0].sig2); del SC; torch.cuda.empty_cache()
        zero.now = [1]; self.log(f'colour stage {time.time() - t0:.0f}s'); return self
    def dump(self, path):           # full solver state (per-frame parameters included), to restart experiments without the search
        torch.save(dict(lamo=getattr(self, 'lamo', None), basis=self.o.B, x=self.x, stat=self.stat, r0=self.r0, caps=[{k: v for k, v in dict(c, exposed=True).items() if k in ('lamt', 'av', 'lfm', 'stat', 'U0', 'r0', 'tr', 'blur', 'fast', 'slow', 'r0h', 'eps', 'r0x', 'r0x0', 'exposed', 'known', 'sd', 'sd0', 'motion', 'Kmean', 'Ymean', 'C', 'err', 'errp')} for c in self.caps], part=self.part, small=self.small, tau=self.tau, S=[[dict(idx=s.fr.idx, c=s.c, lf=s.lf, a=s.a, L=s.L, eps=getattr(s, 'eps', 0.3)) for s in S] for S in self.S], inputs=prov.record(self.before)), path); self.log(f'state -> {path}')
    def restore(self, path):
        z = torch.load(path, weights_only=False); q = z.get('inputs'); self.before = [q] if q else None; self.log(f'state {path}: ' + (q['kind'] if q else 'NO RECORD of its origin: experiments only, not for a result')); self.x = z['x']; self.resumed = True; self.lamo = z.get('lamo'); ob, nb = z.get('basis'), self.o.B; q = lambda c: self.o.enc(c if ob is None else c @ ob.to(dev).T) if (ob is None) != (nb is None) else c; z['stat'] = q(z['stat']); [c.__setitem__('stat', q(c['stat'])) for c in z['caps'] if 'stat' in c]; [p.__setitem__('c', q(p['c'])) for h in z['S'] for p in h]; self.stat = z['stat']; self.r0 = z['r0']; self.part, self.small, self.tau = z.get('part', self.part), z.get('small', self.small), z.get('tau', self.tau); self.set_turb(); self.tt0 = self.tt; self.free = torch.tensor([j > 3 and fm.noll_nm(j)[0] <= 7 for j in range(2, self.J + 1)], device=dev); keep = {c['tag']: i for i, c in enumerate(self.cfg0)}; self.S = [[], []]
        for h in (0, 1):
            for c in self.caps:
                k = keep[c['tag']]; q = z['S'][h][k]; [c.__setitem__(a, b) for a, b in z['caps'][k].items()]; c['oe'] = c['o'].exposed(self.vary(c)) if c.get('exposed') else c['o']; s = self.session(c, q['idx'].reshape(-1, c['T']), h); assert np.array_equal(s.fr.idx, q['idx'])
                if h == 0: c['maps'] = s.maps()
                s.set_maps(c['maps']); s.c, s.lf, s.a, s.eps = q['c'].clone(), q['lf'].clone(), q['a'].clone(), q['eps']; setattr(s, 'L', torch.cat([q['L'].clone(), s.L[:, q['L'].shape[1]:]], 1)) if 'L' in q else None; self.S[h].append(s)
        self.sols = [fm.Solver(self.S[h], self.sd, ostat=self.ost, static=self.stat) for h in (0, 1)]
        for h in (0, 1):
            for k, (c, s) in enumerate(zip(self.caps, self.S[h])): self.sols[h].init_turb(s, c['T'], c['dt']); s.lamt, s.av, s.lfm, s.stat = c['lamt'].clone(), c['av'].clone(), c['lfm'], c['stat'].clone(); s.tr = c.get('tr', self.sols[h].T); self.sols[h].upd_rho(s)
        return self
    def save(self, label):
        d = dict(x=torch.stack(self.x).cpu().numpy(), A=torch.stack([a for a, _ in self.AB]).cpu().numpy(), B=torch.stack([b for _, b in self.AB]).cpu().numpy(), stat=self.o.dec(self.stat).cpu().numpy(), r0=self.r0, sig2=self.sig2, crop=np.array(self.crop), pad=np.array([self.g.py, self.g.px]), tags=np.array([c['tag'] for c in self.caps]), caps=json.dumps([{k: c[k] for k in ('tag', 'dt', 'texp')} for c in self.caps]))
        if hasattr(self, 'stats'): d.update({f'A_{h}_{k}': v[0].cpu().numpy() for (h, k), v in self.stats.items()}, **{f'B_{h}_{k}': v[1].cpu().numpy() for (h, k), v in self.stats.items()}, n=np.array([[self.stats[(h, k)][2] for k in range(len(self.caps))] for h in (0, 1)]))
        for ch, q in getattr(self, 'col', {}).items(): d.update({f'x{ch}': torch.stack(q['x']).cpu().numpy(), f'sig2_{ch}': q['sig2']}, **{f'A{ch}_{h}_{k}': v[0].cpu().numpy() for (h, k), v in q['stats'].items()}, **{f'B{ch}_{h}_{k}': v[1].cpu().numpy() for (h, k), v in q['stats'].items()})
        for k, c in enumerate(self.caps): d[f'stat_{k}'] = self.o.dec(c.get('stat', self.stat)).cpu().numpy(); d[f'r0_{k}'] = c.get('r0', self.r0); d[f'av_{k}'] = c['av'].cpu().numpy() if 'av' in c else np.zeros(1); d[f'lamt_{k}'] = c['lamt'].cpu().numpy(); d[f'U0_{k}'] = torch.stack(c['U0']).cpu().numpy() if 'U0' in c else np.zeros(1)
        d.update({f'mean_{k}': c['maps']['mean_full'].float().cpu().numpy() for k, c in enumerate(self.caps) if self.g.open and 'maps' in c}); d['tau_ms'] = np.array([[q, v] for q, v in (self.tau or {}).items()]); d['wind'] = self.wind or 0.0; T_ = self.cfg['telescope']; d.update(D=T_['D'], eps=T_['eps'], lam=1e-9*float(T_.get('bands', {}).get('1', self.BANDS[1])[0])); d['blurerr'] = max(c.get('err', 0.0) for c in self.caps); d['pix'] = self.cfg['telescope']['pix']; d['dark'] = np.array([zero.LEVEL.get(ch, 0.0) for ch in (1, 0, 2)]); d.update({'white': np.array(self.cfg['white'], float)} if self.cfg.get('white') else {})
        np.savez(f'data/fast_{label}.npz', inputs=json.dumps(prov.record(self.before)), **d); self.log(f'wrote data/fast_{label}.npz')
    @property
    def sig2(self): return self.caps[0]['maps']['sig2']
if __name__ == '__main__':
    if int(E.get('ZERO', 0)): zero.install()          # ZERO=0: 0 is the darkest brightness allowed, as before
    t0 = time.time(); cf = sys.argv[1]; cfg = json.load(open(cf)); files, syn = prov.captures(cfg['captures'], cf, cfg.get('seeing_capture')); prov.guard(files, cfg, syn); cfg = json.load(open(cf)); label = ('twin_' if syn and not sys.argv[2].startswith('tw') else '') + sys.argv[2]; print('inputs: ' + prov.S['kind']); P = Solve(cfg, log=lambda *a: print(*a, flush=True)); P.startup(); (P.contest() if P.g.open and getattr(P, 'own', None) and int(E.get('CONTEST', 1)) else None); P.learn(int(E.get('SUB', 512)), int(E.get('ROUNDS', 3)), hold=True)
    if int(E.get('POST', 20)): P.sample(int(E.get('POST', 20)), int(E.get('BURN', 1000)), float(E['LAMS']) if E.get('LAMS') else None)
    if int(E.get('FULL', 1)):
        fm.Solver.timing = bool(int(E.get('TIMING', 0))); P.whole(lam=float(E['LAMS']) if E.get('LAMS') else None, nmax=int(E['NMAX']) if E.get('NMAX') else None)
        if int(E.get('COLOUR', 1)): P.colours(lam=float(E['LAMS']) if E.get('LAMS') else None)
    if E.get('DUMP'): P.dump(E['DUMP'])
    P.save(label); print('\n'.join(prov.lines(prov.record()))); print(f'total {time.time() - t0:.0f}s, GPU memory peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
