"""advise: what cost how much sharpness in this recording, and what to change next time.  Written after every solve of a planet (ADVICE=0: not).      advise.py LABEL SETTINGS.json
Price of a cause = factor by which the mean squared transfer of the frames would rise without it.  Information ~ frames x |H|^2 / noise, so this is the factor in recording time that the cause costs.
It is computed with simulated frames that have the measured properties of the real ones, everything from the target's own frames:
  telescope       mean wavefront of every capture (focus, coma, astigmatism, spherical, rest)          stat_k
  air             strength and coherence times of the turbulence                                       r0_k, tau_ms
  image motion    spectrum of the positions of the frames; narrow lines in it = vibration of the mount  reg_TAG.npz
  refraction      offsets of the red and blue from the green mean frame                                 measure()
  camera          light, read noise, zero level, hot-pixel filter, clipping: information of one pixel   measure()
  exposure        light x transfer x (what can be known about the wavefront of a frame with that light) per second
Result: out/advice_LABEL.txt (plain words) and data/advice_LABEL.json (all numbers).  What cannot be measured is listed as such, never as "no effect".
Chosen by hand: APART, SEEING (when the two estimates of telescope and air count as different), TINY 15 nm, LOW 5 % (cheaper causes are not worth a change), sizes of detail .55 and .75 of the telescope's limit frequency, lines: 4 x the spectrum around them and at least .02 arcsec."""
import sys, os, json, math, time, numpy as np, torch
import turb, motion, refraction, rawio, fmfbd as fm; from fmfbd import zernike, noll_nm; from detector import Detector
dev = 'cuda'; AS = 206265.; LOW = 1.05; ALIGN = (.55, .75); ein = torch.einsum
TINY = 15.          # nm: a smaller aberration is nothing to act on, whatever its price beside a large one
APART, SEEING = 35., 1.35          # the two estimates of the telescope (nm, Z4-Z8 together) and of the air (ratio) disagree beyond this
GROUP = {'focus': [4], 'coma': [7, 8], 'astigmatism': [5, 6], 'spherical aberration': [11], 'other aberrations': None}

def measure(P):          # P: Solve (solve.py).  Refraction and camera values of every capture, saved with the solution
    out = {}
    for c in P.caps:
        q = c.get('refr'); d = dict(held=bool(P.held(c)), refraction=None if q is None else dict(vec=[float(v)/fm.ZOOM for v in q['vec']], red=[float(v)/fm.ZOOM for v in q['red']], blue=[float(v)/fm.ZOOM for v in q['blue']], ok=q['ok'])); ix = np.unique(np.linspace(0, c['N'] - 1, 256).astype(int)); det = P.detector(c, 1); clip = {}
        for ch in ((1,) if P.mono else (1, 0, 2)):
            fr = fm.Frames(c['path'], c['reg'], ix, P.crop, ch, ref=c['ref']); D = fr.D[:, 0].contiguous(); lin = P.detector(c, ch).lin; m = lin(D).mean(0); on = m > .5*torch.quantile(m.reshape(-1), .995); clip[ch] = float((D[:, on] == 255).float().mean())
            if ch == 1: mu = det.light(m); top = float(torch.quantile(lin(D[:, on]).reshape(-1)[::7], .999)); L = mu.double()/det.g; e = float(L[on].mean()); peak = float(torch.quantile(L[on], .99))          # electrons per pixel and exposure
            del fr, D
        def info(**k): a = dict(r=det.r, b_e=det.b/det.g, share=det.share, rule=det.thr >= 0); a.update(k); t = Detector(det.g, a['r'], a['b_e']*det.g, 4.0 if a['rule'] else -1.0, det.wb, a['share']); return float((t.info(mu)*det.g**2)[on].mean())          # per electron^2, mean over the target
        i0 = info(); d.update(light=e, peak=peak, level=top, clip=clip, gain=det.g, read=math.sqrt(sum(w*r*r for w, r in det.parts)), offset=det.b/det.g, filter=det.thr >= 0, setting=c.get('setting'), price=dict(zero=info(b_e=-4.)/i0 if det.b > 0 else 1., filter=info(rule=False)/i0 if det.thr >= 0 else 1.)); out[c['tag']] = d
    torch.cuda.empty_cache(); return out

class Frames:          # simulated frames with the measured properties
    def __init__(s, tel, J, tau, band=(535., 45.), NF=192, seed=1):
        lam = band[0]*1e-9; s.D, s.eps, s.pix, s.lam, s.J, s.tau, s.NF, s.seed = tel['D'], tel['eps'], tel['pix'], lam, J, tau, NF, seed; s.w3 = [1/6, 2/3, 1/6]; s.l3 = [(band[0] + a*band[1])*1e-9 for a in (-math.sqrt(3), 0, math.sqrt(3))]; s.sb = refraction.spread(band); s.N = N = 128; s.Q = .38*lam/s.D*AS; s.FC = s.D/lam/AS; B, _ = turb.modes(s.D, s.eps, J); B = np.asarray(torch.as_tensor(B).cpu(), float); s.var1 = np.einsum('jk,jl,lk->k', B, turb.covariance(s.D, s.eps, J), B); s.B = torch.as_tensor(B, device=dev).float(); s.order = np.array([noll_nm(j)[0] for j in range(2, J + 1)]); s.A, s.Z = s.pupil(s.Q); s.P3 = [s.pupil(s.Q, l) + (l,) for l in s.l3]          # the band by three wavelengths: coma moves the image by an amount that depends on the colour
        s.ky, s.kx = torch.fft.fftfreq(N, device=dev)[:, None]/s.Q, torch.fft.rfftfreq(N, device=dev)[None]/s.Q; kr = torch.hypot(s.ky, s.kx); s.NB = 41; s.kb = np.linspace(0, 1, s.NB); s.ring = (kr/s.FC*(s.NB - 1) + .5).long().clamp(max=s.NB); s.cnt = torch.zeros(s.NB + 1, device=dev).index_add_(0, s.ring.view(-1), torch.ones(s.ring.numel(), device=dev)); s.cache = {}
    def pupil(s, Q, lam=None, ss=6):
        du = (lam or s.lam)/(s.N*Q/AS); n = 2*int(math.ceil(.55*s.D/du)) + 2; u = (torch.arange(n, device=dev).double() - n/2)*du; f = ((torch.arange(ss, device=dev).double() + .5)/ss - .5)*du; uf = (u[:, None] + f[None]).reshape(-1); r = torch.hypot(uf[:, None], uf[None])/(s.D/2); A = ((r <= 1) & (r >= s.eps)).double().view(n, ss, n, ss).mean((1, 3)).float(); Y, X = torch.meshgrid(u, u, indexing='ij'); rho = (torch.hypot(X, Y)/(s.D/2)).clamp(max=1.05); th = torch.atan2(Y, X)
        return A, ein('jk,jyx->kyx', s.B, torch.stack([zernike(j, rho, th) for j in range(2, s.J + 1)]).float())
    def corr(s, q, a, b): return np.exp(-(abs(a[:, None] - b[None])/s.tau.get(q, s.tau[max(s.tau)]))**(5/3))          # of the turbulence of radial order q between the times a and b (ms)
    def otf(s, c, A=None, Z=None, lam=None): A, Z = (s.A, s.Z) if A is None else (A, Z); E = torch.polar(A.expand(len(c), -1, -1), 2*math.pi/((lam or s.lam)*1e6)*ein('nk,kyx->nyx', c, Z)); return torch.fft.rfft2(torch.fft.fft2(E, s=(s.N, s.N)).abs()**2)/((A**2).sum()*s.N**2)
    def transfer(s, st, r0, t, spec, vec=(0, 0), pixel=1., boil=True):          # mean |H|^2 of the frames at the frequencies kb x limit.  st: um (Zernikes 2..J), t: ms, spec: spectrum of the motion (Hz, px^2/Hz), vec: refraction, px per unit refractivity x 1e6 (y, x); pixel: size of the pixels against now
        NS = int(np.clip(math.ceil(t/6), 3, 24)); NM = 12 if t < 40 else 6; ts = (np.arange(NS) + .5)/NS*t; tm = (np.arange(NS*NM) + .5)/(NS*NM)*t; key = (np.asarray(st).round(6).tobytes(), round(r0, 6), t, boil); rng = np.random.default_rng(s.seed)
        if key not in s.cache:
            g = torch.Generator(device=dev).manual_seed(s.seed); sd = np.sqrt(s.var1*r0**(-5/3)); c = torch.zeros(s.NF, NS, s.J - 1, device=dev)
            for q in np.unique(s.order[2:]): k = torch.as_tensor(np.flatnonzero(s.order == q), device=dev); k = k[k > 1]; L = torch.as_tensor(np.linalg.cholesky(s.corr(q, ts, ts) + 1e-5*np.eye(NS)), device=dev).float(); c[:, :, k] = ein('ab,nbk->nak', L, torch.randn(s.NF, NS, len(k), device=dev, generator=g))*torch.as_tensor(sd, device=dev).float()[k]
            m = torch.as_tensor(st, device=dev).float() @ s.B; m[:2] = 0; c = c if boil else c.mean(1, keepdim=True); s.cache = {k: v for k, v in list(s.cache.items())[-1:] if t < 40}; s.cache[key] = torch.stack([torch.stack([s.otf(c[:, i] + m, *p) for i in range(c.shape[1])]) for p in s.P3])
        I = sum(w*i for w, i in zip(s.w3, s.cache[key]))*torch.exp(-.5*(2*math.pi*s.pix*s.sb*(s.ky*vec[0] + s.kx*vec[1]))**2); fr, q = spec; ph = rng.uniform(0, 2*np.pi, (s.NF, 2, len(fr))); amp = np.sqrt(2*q.T*fr[1]); arg = 2*np.pi*fr[:, None]*tm[None]/1e3; co, si = np.cos(arg), np.sin(arg); mo = np.stack([(amp[a]*np.cos(ph[:, a])) @ co - (amp[a]*np.sin(ph[:, a])) @ si for a in (0, 1)], 2)*s.pix; mo = torch.as_tensor(mo - mo.mean(1, keepdims=True), device=dev).float().view(s.NF, NS, NM, 2); H = 0
        for i in range(NS): H = H + I[min(i, len(I) - 1)]*sum(torch.exp(-2j*math.pi*(s.ky*mo[:, i, j, 0, None, None] + s.kx*mo[:, i, j, 1, None, None])) for j in range(NM))/(NM*NS)
        p = H.abs()**2*(torch.sinc(s.ky*s.pix*pixel)*torch.sinc(s.kx*s.pix*pixel))**2; p = p.view(4, s.NF//4, -1).mean(1); return (torch.zeros(4, s.NB + 1, device=dev).index_add_(1, s.ring.view(-1), p)/s.cnt)[:, :s.NB].cpu().numpy()
    def at(s, v): return np.stack([np.interp(a, s.kb, v) if v.ndim == 1 else [np.interp(a, s.kb, w) for w in v] for a in ALIGN], -1)
    def known(s, X, st, r0, t, dt, light, noise, S=3, T=8, M=8):          # |expected transfer|^2 / |transfer|^2 when the wavefront has to be found from the frame itself: X: target (px of 2 x pix), light: electrons per camera pixel and exposure on the bright part of the blurred, registered target (as measured), noise: electrons
        Q = 2*s.pix; N = s.N; h, w = [max(N, v) for v in X.shape]; F = torch.fft.rfft2(torch.as_tensor(X, device=dev).float(), s=(h, w)); A, Z = getattr(s, 'half', None) or s.pupil(Q); s.half = (A, Z); np_ = s.J - 1; act = list(range(2, np_)); g = torch.Generator(device=dev).manual_seed(3); n = S*T; ns = max(2, min(8, int(t/6) + 1)); ts = (np.arange(T)[:, None]*dt + (np.arange(ns) + .5)/ns*t).reshape(-1); sd = np.sqrt(s.var1*r0**(-5/3)); K = np.zeros((np_, T, T)); m = torch.zeros(S, T, np_, device=dev)
        for q in np.unique(s.order[2:]):
            C = s.corr(q, ts, ts).reshape(T, ns, T, ns).mean((1, 3)) + 1e-6*np.eye(T); L = torch.as_tensor(np.linalg.cholesky(C), device=dev).float()
            for k in np.flatnonzero(s.order == q):
                if k > 1: K[k] = np.linalg.inv(C*sd[k]**2); m[:, :, k] = torch.randn(S, T, device=dev, generator=g) @ L.T*float(sd[k])
        c = m.reshape(n, np_) + (torch.as_tensor(st, device=dev).float() @ s.B)*torch.as_tensor(np.arange(np_) > 1, device=dev); ky, kx = torch.fft.fftfreq(N, device=dev)[:, None], torch.fft.rfftfreq(N, device=dev)[None]; box = torch.sinc(ky/2)*torch.sinc(kx/2)
        def seen(H): p = torch.fft.fftshift(torch.fft.irfft2(H*box, s=(N, N)), dim=(-2, -1)); o = torch.zeros(len(H), h, w, device=dev); y, x = (h - N)//2, (w - N)//2; o[:, y:y + N, x:x + N] = p; return torch.fft.irfft2(F*torch.fft.rfft2(torch.fft.ifftshift(o, dim=(-2, -1))), s=(h, w))
        H0 = s.otf(c, A, Z); m0 = seen(H0).mean(0); m0 = m0[m0 > .5*torch.quantile(m0.reshape(-1), .995)].mean(); light = light/float(m0)          # the measured brightness is that of the blurred target; a small planet is several times brighter without the blur
        p1 = len(act) + 3; E = torch.zeros(n, p1, p1, device=dev, dtype=torch.float64); e = .004; dl = torch.zeros(len(act), np_, device=dev); dl[torch.arange(len(act)), torch.tensor(act)] = e
        for f in range(n): d = torch.cat([(s.otf(c[f] + dl, A, Z) - s.otf(c[f] - dl, A, Z))/(2*e), H0[f:f + 1], H0[f:f + 1]*(-2j*math.pi*ky), H0[f:f + 1]*(-2j*math.pi*kx)]); mu = seen(H0[f:f + 1])[0].clamp(min=0)*light; W = 2*light**2/(mu + noise**2); G = (seen(d)*W.sqrt()).reshape(p1, -1); E[f] = (G @ G.T).double()          # two green pixels in every 2 x 2 cell
        P = torch.zeros(S, T, p1, T, p1, device=dev, dtype=torch.float64); it = torch.arange(T, device=dev)
        for a, k in enumerate(act): P[:, :, a, :, a] = torch.as_tensor(K[k], device=dev)
        for a, v in ((len(act), 1/.05**2), (len(act) + 1, .25), (len(act) + 2, .25)): P[:, it, a, it, a] = v
        P[:, it, :, it, :] += E.view(S, T, p1, p1).transpose(0, 1); L = torch.linalg.cholesky(P.view(S, T*p1, T*p1)); xi = torch.linalg.solve_triangular(L.transpose(1, 2), torch.randn(S, T*p1, M, device=dev, dtype=torch.float64, generator=g), upper=True).reshape(n, p1, M).float(); H = 0
        for j in range(M): u = c.clone(); u[:, act] += xi[:, :len(act), j]; H = H + s.otf(u, A, Z)*torch.exp(-2j*math.pi*(ky*xi[:, len(act) + 1, j, None, None] + kx*xi[:, len(act) + 2, j, None, None]))/M
        kr = torch.hypot(ky, kx)/Q; r = []
        for a in ALIGN: w_ = (kr/s.FC - a).abs() < .05; a_, b_ = float((H.abs()**2)[:, w_].mean()), float((H0.abs()**2)[:, w_].mean()); r.append(float(np.clip((a_ - b_/M)/(1 - 1/M)/b_, 1e-3, 1)))          # the mean of M draws keeps 1/M of what is unknown
        return np.array(r)

def lines(reg, dt, texp, pix):          # spectrum of the image motion, and the narrow lines in it: vibration
    x, nz = motion.series(reg); fs = 1e3/dt; n0 = min(1024, 2**int(np.log2(max(len(x)//4, 16)))); fr, q = motion.spectrum(x, nz, fs, texp/1e3, n0); m = fr < fs/2; med = np.array([[np.median(q[(fr > f/1.5 - .3) & (fr < f*1.5 + .3) & m, a]) for a in (0, 1)] for f in fr[m]]); base = q.copy(); up = (q[m] > 4*med) & (fr[m] > 3)[:, None]; up = up | np.roll(up, 1, 0) | np.roll(up, -1, 0); base[:len(med)][up] = med[up]; e = (q - base).sum(1)*fr[1]; L = []; X = np.fft.rfft(x - x.mean(0), axis=0); fx = np.fft.rfftfreq(len(x), dt/1e3)
    for _ in range(8):
        if e.max() <= 0: break
        i = int(e.argmax()); w = abs(fr - fr[i]) < max(1., 2.5*fr[1]); w &= e > 0; v = (q - base)[w].sum(0)*fr[1]; rms = math.sqrt(v.sum())*pix; b = abs(fx - fr[i]) < 1; C = (X[b].conj().T @ X[b]).real; d = np.linalg.eigh(C)[1][:, -1]; e[w] = 0
        old = [l for l in L if abs(l['hz']/fr[i] - 1) < .2]          # the foot of a line already found
        if old: old[0]['rms'] = math.hypot(old[0]['rms'], rms)
        elif rms > max(.02, .25*(L[0]['rms'] if L else 0)): L.append(dict(hz=float((fr[w]*(q - base)[w].sum(1)).sum()/(q - base)[w].sum()), rms=rms, y=float(d[0]), x=float(d[1])))
    return (fr, q), (fr, base), L, fs/2

SIDE = ['right', 'lower right', 'bottom', 'lower left', 'left', 'upper left', 'top', 'upper right']
def way(y, x): return SIDE[int(round(math.degrees(math.atan2(y, x))/45)) % 8]
def axis(y, x): a = math.degrees(math.atan2(-y, x)) % 180; a = a - 180 if a > 90 else a; return 'horizontal' if abs(a) < 12 else 'vertical' if abs(a) > 78 else f'{abs(a):.0f} degrees off horizontal, {"rising" if a > 0 else "falling"} to the right'

def prices(Z, cfg, ms):          # all numbers of the report
    tel = dict(cfg['telescope']); pix = tel['pix']; tau = {int(a): float(b) for a, b in np.atleast_2d(Z['tau_ms'])} if Z['tau_ms'].size else {2: 54.7, 3: 46.7, 4: 40., 5: 31.}; J = cfg.get('J', 55); bands = {ch: tuple(tel.get('bands', {}).get(str(ch), b)) for ch, b in {0: (620., 45.), 1: (535., 45.), 2: (465., 40.)}.items()}; s = Frames(tel, J, tau, bands[1]); caps = [dict(q, reg=f"data/reg_{q['tag']}.npz") for q in json.loads(str(Z['caps']))]; fast = min(caps, key=lambda c: c['dt']); seen = cfg.get('seeing_capture'); fast = dict(seen, reg=f"data/reg_{seen['tag']}.npz") if seen and seen['dt'] < fast['dt'] else fast          # a faster capture of the same night, if the settings name one, shows the motion of the image
    spec, calm, L, ny = lines(fast['reg'], fast['dt'], fast['texp'], pix); js = np.arange(2, J + 1); info = [sum(float(Z[f'B_{h}_{k}'].sum()) for h in (0, 1)) for k in range(len(caps))] if 'B_0_0' in Z else [1.]*len(caps); share = np.array(info)/sum(info)
    sb = refraction.spread(bands[1]); O = dict(lines=L, nyquist=ny, captures=[], limit=1/s.FC, sizes=[1/(a*s.FC) for a in ALIGN], tau=tau); noise = lambda t, S, r, p=1.: S*t*p*p/(S*t*p*p + r*r)
    begin = json.loads(str(Z['begin'])) if 'begin' in Z else None; ST = []
    for k, c in enumerate(caps):
        st = Z[f'stat_{k}'].astype(float); st[:2] = 0; r0 = float(Z[f'r0_{k}']); m = ms[c['tag']]; other = None
        if begin:                # second estimate, from the fluctuations of the frames alone.  Where the two disagree the solution has drifted (small targets with little light); in the tests this one was then nearer to the truth
            s1 = np.array(begin['stat'], float)/1e3; s1[:2] = 0; r1 = begin['r0'][c['tag']]; far = 1e3*float(np.sqrt(((s1 - st)[2:7]**2).sum())); other = dict(focus=[1e3*s1[2], 1e3*st[2]], coma=[1e3*math.hypot(s1[5], s1[6]), 1e3*math.hypot(st[5], st[6])], r0=[r1, r0], apart=far, optics=bool(far > APART), used=bool(far > APART or max(r0/r1, r1/r0) > SEEING)); alt = (st.copy(), r0); mix = st.copy(); mix[2:7] = s1[2:7]; st, r0 = (mix, r1) if other['used'] else (st, r0)          # fine terms (from Z9 on) always from the solution
        ST.append(st); rf = m['refraction']; vec = np.array(rf['vec']) if rf and rf['ok'] else np.zeros(2); a = dict(st=st, r0=r0, t=c['texp'], spec=spec, vec=vec); ref = s.transfer(**a); no = lambda j: np.where(np.isin(js, j), 0, st); known = sum((v for v in GROUP.values() if v), []); V = {'optics together': dict(st=0*st)}
        V.update({n: dict(st=no(j) if j else np.where(np.isin(js, known), st, 0)) for n, j in GROUP.items()}); V.update({'vibration': dict(spec=calm), 'image motion': dict(spec=(spec[0], spec[1]*0)), 'air changing': dict(boil=False), 'refraction': dict(vec=(0, 0))}); p = {}
        for n, d in V.items(): w = s.transfer(**{**a, **d}); r = s.at(w.mean(0))/s.at(ref.mean(0)); e = (s.at(w)/s.at(ref)).std(0)/2; p[n] = dict(at=r.tolist(), all=float(np.exp(np.log(r).mean())), error=float(e.mean()))
        if other and other['used']:          # the price with the other estimate: the truth lies between or near them
            b = dict(a, st=alt[0], r0=alt[1]); ref = s.at(s.transfer(**b).mean(0))
            for n in ('focus', 'coma', 'astigmatism', 'optics together'): p[n]['other'] = float(np.exp(np.log(s.at(s.transfer(**{**b, 'st': alt[0]*0 if n == 'optics together' else np.where(np.isin(js, GROUP[n]), 0, alt[0])}).mean(0))/ref).mean()))
        if not L and ny < 20: p.pop('vibration')
        if not (rf and rf['ok']): p.pop('refraction')
        cc = st*np.isin(js, GROUP['coma']); b = torch.as_tensor(cc, device=dev).float() @ s.B; psf = torch.roll(torch.fft.irfft2(s.otf(b[None]), s=(128, 128))[0], (64, 64), (0, 1)); i = int(psf.argmax()); y, x = [torch.arange(128, device=dev).float() - v for v in (i//128, i % 128)]; near = (y[:, None]**2 + x[None]**2 < 16**2)*psf; tail = [float((near*y[:, None]).sum()), float((near*x[None]).sum())]
        O['captures'].append(dict(tag=c['tag'], texp=c['texp'], dt=c['dt'], share=float(share[k]), time=float(sum(Z['n'][h][k] for h in (0, 1))*c['dt']/1e3) if 'n' in Z else 1., r0=r0, focus=1e3*st[2], coma=1e3*math.hypot(st[5], st[6]), astigmatism=1e3*math.hypot(st[3], st[4]), spherical=1e3*st[9], other=1e3*float(np.sqrt((np.where(np.isin(js, known), 0, st)**2).sum())), tail=tail, spread=(vec*sb).tolist(), vec=vec.tolist(), redblue=(vec*(refraction.centre(bands[2]) - refraction.centre(bands[0]))).tolist(), price=p, camera=m, estimates=other))
    # exposure: information per second, green, with everything as measured in the capture that carries most information
    k = int(share.argmax()); c = O['captures'][k]; m = c['camera']; S = m['light']/c['texp']; r = m['read']; dead = max(c['dt'] - c['texp'], .05); mean = Z['x'].mean(0).astype(float); H, W = [v//2*2 for v in mean.shape]; X = mean[:H, :W].reshape(H//2, 2, W//2, 2).mean((1, 3)).clip(0); X = X/X.max(); st = ST[k]; dmin = float(cfg.get('fastest_ms', min(7.0, fast['dt']))); grid = sorted({3., 5., 7.5, 10., 15., 20., 30., 45., 60., 100., 200., float(c['texp'])}); R, U = [], []
    for sp in (spec, calm):
        for t in grid:
            T = s.at(s.transfer(st, c['r0'], t, sp, c['vec']).mean(0)); dt = max(t + dead, dmin); q = s.known(X, st, c['r0'], t, dt, S*t, r) if sp is spec else U[grid.index(t)][1]; R.append(T*q*t/dt*noise(t, S, r)); U.append((t, q)) if sp is spec else None
    R = np.array(R).reshape(2, len(grid), 2); i = grid.index(float(c['texp'])); O['exposure'] = dict(ms=grid, now=c['texp'], rate=np.exp(np.log(R/R[0, i]).mean(2)).tolist(), sizes=(R[0]/R[0, i]).tolist(), known=[u[1].tolist() for u in U], fastest=dmin, electrons_per_ms=S)
    # focal length: pixels m times finer on the sky, exposure as it was
    q = [.63, .8, 1., 1.25, 1.6]; v = np.array([s.at(s.transfer(st, c['r0'], c['texp'], spec, c['vec'], pixel=1/m_).mean(0))*noise(c['texp'], S, r, 1/m_) for m_ in q]); O['focal'] = dict(factor=q, rate=np.exp(np.log(v/v[2]).mean(1)).tolist(), px_per_detail=[1/(s.FC*pix)*m_ for m_ in q]); return O

def text(O, cfg, label):
    C = O['captures']; w = np.array([c['share'] for c in C]); main = C[int(w.argmax())]; tel = cfg['telescope']; pix = tel['pix']; seen = [u for u in (fm.rawio.pixel_um(c['path']) for c in cfg.get('captures', []) if 'path' in c and os.path.exists(c['path'])) if u]; um = float(tel.get('pixel_um', seen[0] if seen else 2.9)); fnum = um*1e-6/pix*AS/tel['D']; T = []; todo = []; fine = []; unknown = []; say = T.append
    def tot(n): v = [(c['price'][n]['all'], a) for c, a in zip(C, w) if n in c['price']]; return None if not v else (sum(p*a for p, a in v)/max(sum(a for _, a in v), 1e-9), max(p for p, _ in v), max(c['price'][n]['error'] for c in C if n in c['price']), sum(c['price'][n].get('other', p)*a for c, a, (p, _) in zip([c for c in C if n in c['price']], [a for c, a in zip(C, w) if n in c['price']], v))/max(sum(a for _, a in v), 1e-9))
    pct = lambda p: f'{100*(p - 1):.0f} %'; rng = lambda k, f='%.0f': (f % min(abs(c[k]) for c in C)) + ('' if f % min(abs(c[k]) for c in C) == f % max(abs(c[k]) for c in C) else ' to ' + f % max(abs(c[k]) for c in C))
    def cost(n, name, change, good):          # one cause -> either a change or "in order"
        p = tot(n); k = dict(zip(GROUP, ('focus', 'coma', 'astigmatism', 'spherical', 'other'))).get(n)
        if p is None: return
        if k and max(abs(c[k]) for c in C) < TINY: fine.append((1., 0, name, good)); return
        (todo if p[0] >= LOW and p[0] - 1 > 2*p[2] else fine).append((p[0], p[2] if abs(p[3] - p[0]) < .05 else -p[3], name, change if p[0] >= LOW else good))
    mm = [16*math.sqrt(3)*fnum**2*abs(c['focus'])*1e-6 for c in C]; near = lambda v: f'{min(v):.1f}' + ('' if f'{min(v):.1f}' == f'{max(v):.1f}' else f' to {max(v):.1f}')
    cost('focus', 'Focus', f'The camera stood {near(mm)} mm out of focus ({rng("focus")} nm). Pictures taken at one focus position cannot tell the side: move it by this amount one way, and if the picture gets worse, by twice that the other way. (Counted at the camera; between telescope and Barlow it is this divided by the square of the Barlow factor.)', f'{near(mm)} mm off')
    cost('coma', 'Collimation (coma)', f'{rng("coma")} nm of coma; the flare of a star points to the {way(*main["tail"])} of the raw picture. Collimate on a star close to the planet, with the same optical train, until the flare is gone. If it comes back when you turn the ADC, the ADC or the Barlow is tilted.', f'{rng("coma")} nm')
    cost('astigmatism', 'Astigmatism', f'{rng("astigmatism")} nm. Usual reasons: camera, ADC or Barlow tilted, or a mirror held too tightly.', f'{rng("astigmatism")} nm')
    cost('spherical aberration', 'Spherical aberration', f'{rng("spherical")} nm. Usual reasons: distance of the mirrors or of the Barlow to the camera, telescope not yet at air temperature.', f'{rng("spherical")} nm (from one focus position it is only roughly known, and may be mixed up with focus)')
    cost('other aberrations', 'Other aberrations', f'{rng("other")} nm in all (trefoil and finer). Usual reasons: mirror cell too tight, telescope still cooling down.', f'{rng("other")} nm')
    vib = ' and at '.join(f'{l["hz"]:.1f} Hz ({l["rms"]:.2f} arcsec rms, {axis(l["y"], l["x"])}' + (f'; at this frame rate it could also be {2*O["nyquist"] - l["hz"]:.1f} Hz' if O['nyquist'] < 40 else '') + ')' for l in O['lines']); ex = O['exposure']; i0 = ex['ms'].index(float(ex['now'])) if float(ex['now']) in ex['ms'] else 0
    if O['nyquist'] < 20 and not O['lines']: unknown.append(f'Vibration of the mount: the frames came too slowly (only motions below {O["nyquist"]:.1f} Hz can be seen). A few seconds with exposures below 15 ms would show it.')
    elif O['lines']: cost('vibration', 'Vibration of the mount', f'It shakes at {vib}. Look for the source (fan, cable, motor, wind on the tube) and damp it; until then keep the exposure below {1e3/(4*O["lines"][0]["hz"]):.0f} ms.', f'it shakes at {vib}: too small to matter at {main["texp"]:.4g} ms' )
    else: fine.append((1., 0, 'Vibration of the mount', f'no line in the motion of the image up to {O["nyquist"]:.0f} Hz'))
    rb = [math.hypot(*c['redblue'])*pix for c in C]; alt = [math.degrees(math.atan2(1, max(math.hypot(*c['vec'])*pix/(1e-6*AS), 1e-6))) for c in C]; r_ = max(range(len(C)), key=lambda k: rb[k])
    cost('refraction', 'Refraction (colours spread by the air)', f'Blue and red lie {rb[r_]:.2f} arcsec apart (blue to the {way(*C[r_]["redblue"])} of the raw picture), as much as for a planet {alt[r_]:.0f} degrees above the horizon without any corrector. If you had no ADC, use one. If you had one, it was not set right: turn it until red and blue edges fall together.', f'blue and red {max(rb):.2f} arcsec apart')
    if tot('refraction') is None: unknown.append('Refraction: the offsets between the colours could not be measured (one colour only, or not like refraction).')
    cam = main['camera']; pr = cam['price']; clip = max(max(c['camera']['clip'].values()) for c in C)
    if clip > 1e-3: todo.append((1 + clip*5, 0, 'Gain', f'{100*clip:.1f} % of the pixels on the planet are at the top of the range (255) and lost. Lower the gain by about {max(3, 20*math.log10(max(cam["level"], 1)/190)):.0f} dB.'))
    for n, name, d in (('zero', 'Black level of the camera', f'The dark sky is cut off at zero ({cam["offset"]:.1f} electrons too low). Raise the offset (black level) until the darkest sky reads 5 to 20.'), ('filter', 'Hot-pixel filter of the camera', 'The camera replaces bright pixels before it writes the file. Switch this filter off; the program finds hot pixels by itself.')): (todo if pr[n] >= LOW else fine).append((pr[n], 0, name, d if pr[n] >= LOW else 'in order'))
    # exposure
    r = np.array(ex['rate'][0]); g = np.array(ex['ms']); b = int(r.argmax()); ok = g[r > .93*r[b]]; now = r[i0]; t = f'{ok.min():g} to {ok.max():g} ms' if len(ok) > 1 else f'about {g[b]:g} ms'; rn = np.array(ex['rate'][1]); okn = g[rn > .93*rn.max()]
    pe = cam['peak']/main['texp']*g[b]; gset = lambda dn: f' (setting about {cam["setting"] + 200*math.log10(dn/cam["gain"]):.0f})' if cam.get('setting') else ''; best = min(200/pe, 4.)
    rel = np.array([np.interp(c['texp'], g, r)/r[b] for c in C]); tm = np.array([c.get('time', 1.) for c in C]); lost = float(tm.sum()/(tm*rel).sum()); right = [c['texp'] for c, v in zip(C, rel) if v > .93]; wrong = [(c['texp'], v) for c, v in zip(C, rel) if v <= .93]; each = ', '.join(f'{a:.3g} ms gave {100*v:.0f} %' for a, v in wrong) + ' of the best possible information per second'; gain_ = f'Gain for it: about {best:.1f} raw units per electron{gset(best)}; higher brings nothing.'
    if lost >= LOW and right and wrong: todo.append((lost, 0, 'Exposure', f'Stay with {", ".join(f"{a:g}" for a in sorted(set(right)))} ms for the whole recording (good range {t}); {each}.'))
    elif lost >= LOW and wrong: todo.append((lost, 0, 'Exposure', f'It was too {"long" if g[b] < ex["now"] else "short"}: {each}. Best is {t}. {gain_}'))
    else: fine.append((lost, 0, 'Exposure', f'{", ".join(f"{a:.3g}" for a in sorted({c["texp"] for c in C}))} ms is right (good range {t})'))
    if O['nyquist'] < 20 and not (ok.max() <= 10): unknown.append(f'The best exposure is an upper limit: fast shaking of the mount is not visible in these frames, and it would favour shorter exposures. Choose the short end ({ok.min():g} ms).')
    fo = np.array(O['focal']['rate']); q = np.array(O['focal']['factor']); pp = np.array(O['focal']['px_per_detail']); allowed = pp >= (4 if cfg.get('mono') is None else 2); allowed = allowed if allowed.any() else q == q.max(); v = np.where(allowed, fo, 0); j = int(v.argmax())
    if v[j] >= LOW: todo.append((v[j], 0, 'Focal length', f'{q[j]:g} times the present one ({pix/q[j]:.3f} arcsec per pixel, f/{fnum*q[j]:.0f}).'))
    else: fine.append((1., 0, 'Focal length', f'f/{fnum:.0f} with {um:g} micrometre pixels ({pix:.4f} arcsec per pixel) is right; nothing between {q[allowed].min():g} and {q[allowed].max():g} times that would gain more than {max(0, 100*(v[j] - 1)):.0f} %'))
    say(f'Advice for the next recording, from the frames of "{label}"'); say('Captures: ' + ', '.join(f'{c["tag"]} ({c["texp"]:.4g} ms)' for c in C) + f'. Air: r0 {100*min(c["r0"] for c in C):.1f}' + (f' to {100*max(c["r0"] for c in C):.1f}' if len(C) > 1 else '') + ' cm.'); say(''); todo.sort(key=lambda v: -v[0]); say('WHAT TO CHANGE, the most rewarding first' if todo else 'NOTHING TO CHANGE: no cause cost more than 5 % of the recording time.')
    for n, (p, e, a, d) in enumerate(todo, 1): say(f'{n}. {a}: costs ' + (pct(p) if e >= 0 else f'{max(0, 100*(min(p, -e) - 1)):.0f} to {pct(max(p, -e))}') + ' more recording time' + (f' (+-{100*max(e, .01):.0f})' if e > 0 else ' (uncertain, see below)' if e < 0 else '') + f'. {d}')
    o = tot('optics together'); say(''); (say(f'All errors of the optics together (focus, collimation, the rest) cost {pct(o[0])}.') if o[0] >= LOW else None); say('IN ORDER'); [say(f'- {a}: {d}' + (f' (costs {max(0, 100*(p - 1)):.0f} %)' if p > 1.005 else '') + '.') for p, e, a, d in sorted(fine, key=lambda v: -v[0])]
    im, bo = tot('image motion'), tot('air changing'); say(''); say('NOT YOURS TO CHANGE'); say(f'- Motion of the image within the exposure (air and mount): {pct(im[0])}; air changing within the exposure: {pct(bo[0])}. Shorter exposures reduce both.')
    bad = [c for c in C if c.get('estimates') and c['estimates']['used']]
    if bad:
        b_ = bad[0]['estimates']; two = lambda k, f=1., g='%.0f': (g % abs(f*b_[k][0])) + ' or ' + (g % abs(f*b_[k][1])); r_ = f'r0 {two("r0", 100, "%.1f")} cm'
        unknown.append(('Focus and collimation are uncertain here: two independent estimates disagree (focus ' + two('focus') + ' nm, coma ' + two('coma') + f' nm, {r_}). The first ones are used above; the range of the prices covers both.' if b_['optics'] else f'The strength of the turbulence is uncertain: two independent estimates disagree ({r_}). The first one is used above.') + ' This happens with small targets and little light; more frames settle it.')
    if any(c['camera'].get('held') for c in C): unknown.append('With exposures this long only the focus is measured well. Coma and the other aberrations can be confused with faint features of the target; a short capture (below 20 ms) would settle them.')
    if unknown: say(''); say('NOT MEASURED, OR UNCERTAIN'); [say('- ' + u) for u in unknown]
    say(''); say(f'"Costs 50 %" means: with this fault you had to record 50 % longer for the same picture. Averaged over details of {O["sizes"][0]:.2f} and {O["sizes"][1]:.2f} arcsec (limit of the telescope {O["limit"]:.2f}). Causes hide each other, so removing two of them gains more or less than the sum.'); say(f'Assumed: pixels of {um:g} micrometres' + ('' if 'pixel_um' in tel else ' (from the name of the camera in the file)' if seen else ' (setting "pixel_um")') + f', camera not faster than one frame per {ex["fastest"]:.1f} ms' + ('' if 'fastest_ms' in cfg else ' (setting "fastest_ms")') + '.'); return '\n'.join(T)

def run(label, cfg, ms=None, log=print):
    t0 = time.time(); Z = np.load(f'data/fast_{label}.npz', allow_pickle=True); ms = ms or json.loads(str(Z['advice'])); O = prices(Z, cfg, ms); s = text(O, cfg, label); json.dump(O, open(f'data/advice_{label}.json', 'w'), indent=1, default=float); open(f'out/advice_{label}.txt', 'w').write(s + '\n'); log(s); log(f'wrote out/advice_{label}.txt   [{time.time() - t0:.0f}s]'); return O
if __name__ == '__main__':
    torch.set_grad_enabled(False); lab, cf = sys.argv[1:3]; cfg = json.load(open(cf)); Z = np.load(f'data/fast_{lab}.npz', allow_pickle=True)
    if 'advice' in Z and not int(os.environ.get('MEASURE', 0)): run(lab, cfg)
    else:                    # solution of an older version: refraction and camera values are measured now, and kept
        f = f'data/advice_{lab}.json'; ms = {c['tag']: c['camera'] for c in json.load(open(f))['captures']} if os.path.exists(f) and not int(os.environ.get('MEASURE', 0)) else None
        if ms is None: import solve; P = solve.Solve(json.loads(json.dumps(cfg)), log=lambda *a: None); P.typical(); ms = json.loads(json.dumps(measure(P), default=float)); json.dump(dict(captures=[dict(tag=k, camera=v) for k, v in ms.items()]), open(f, 'w')); del P; torch.cuda.empty_cache()
        run(lab, cfg, ms)
