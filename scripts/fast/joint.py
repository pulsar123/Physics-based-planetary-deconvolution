"""joint: one picture of the whole frame from the statistics of all patches (patches.py).
Every patch gives, per half of the frames, A = sum conj(H) Y and B = sum |H|^2: all that its frames say about the target, scale by scale.  A/B is its own best picture, without any smoothing; the patches are
laid over each other with weights that end inside the part of the window that the camera really saw (no edges), and the smoothing rule then works once, on the whole picture.
  gather(files) -> A, B of the whole frame for both halves + sum and the noise;   picture() -> brightness of all frames and of the two halves"""
import math, numpy as np, torch
dev = 'cuda'; f32, f64, c64, c128 = torch.float32, torch.float64, torch.complex64, torch.complex128
def fromq(a, Hf, Wf):          # statistics are kept inside the band (lower half of the frequencies)
    a = torch.as_tensor(a, device=dev); Hh = Hf//2; o = torch.zeros(Hf, Wf//2 + 1, dtype=a.dtype, device=dev); r = torch.cat([torch.arange(0, Hh//2), torch.arange(Hf - Hh//2, Hf)]).to(dev); o[r, :a.shape[-1]] = a; return o
def regrid(b, H, W):           # smooth function of the spatial frequency (rfft half plane) on another grid, periodic in y
    h, k = b.shape; w = 2*(k - 1); f = torch.roll(b, h//2, 0)[None, None].to(f32); ky = torch.fft.fftfreq(H, device=dev)[:, None]; kx = torch.fft.rfftfreq(W, device=dev)[None]; iy = (ky*h + h//2).expand(H, W//2 + 1); ix = (kx*w).expand(H, W//2 + 1); return torch.nn.functional.grid_sample(f, torch.stack([ix/(k - 1)*2 - 1, iy/(h - 1)*2 - 1], -1)[None], mode='bilinear', align_corners=True, padding_mode='border')[0, 0]
def ramp(n, a, b):             # 0 for the first a px, rising smoothly to 1 at b, the same at the other end
    x = torch.arange(n, device=dev, dtype=f32); d = torch.minimum(x, n - 1 - x); return torch.sin(.5*math.pi*((d - a)/(b - a)).clamp(0, 1))**2 + 1e-7*(d >= a)
def gather(res, H, W, pad=48, inner=14, rise=40):
    """res: list of results of Patches.patch (or loaded files) with crop, stats {(half, capture): (A, B)}, sig2;  crop in the coordinates of the target.  Returns dict(A [3, GH, GK], B, sig2, ...), 0: all frames"""
    from whole import good
    GH, GW = good(H + 2*pad), good(W + 2*pad); py, px = (GH - H)//2, (GW - W)//2; num = torch.zeros(3, GH, GW, device=dev); den = torch.zeros(GH, GW, device=dev); Bm = 0; sg = 0; wt = 0
    z = res[0]; Hf, Wf = z['x'][0].shape; oy, ox = (int(v) for v in z['pad']); st = lambda r, h, i: sum(fromq(v[i], Hf, Wf) for (q, k), v in r['stats'].items() if q == h)
    for r in res: b = st(r, 0, 1) + st(r, 1, 1); Bm = Bm + b; sg += r['sig2']
    Bm = (Bm/len(res)).to(f64); sg /= len(res); root = torch.sqrt(Bm); lim = 1e-6*float(Bm.max())
    for r in res:                # the scales are weighted with the root of the mean information before the patches are cut out: noise of scales that nobody saw stays out
        y, x, h, w = (int(v) for v in r['crop']); W2 = ramp(h, inner, rise)[:, None]*ramp(w, inner, rise)[None]; A = [st(r, q, 0) for q in (0, 1)]; B = [st(r, q, 1).to(f64) for q in (0, 1)]; s = (sg/r['sig2'])
        for i, (a, b) in enumerate(((A[0] + A[1], B[0] + B[1]), (A[0], B[0]), (A[1], B[1]))): v = torch.fft.irfft2(a.to(c128)/(b + lim)*root, s=(Hf, Wf))[oy:oy + h, ox:ox + w].to(f32); y0, x0 = max(py + y, 0), max(px + x, 0); y1, x1 = min(py + y + h, GH), min(px + x + w, GW); c = (slice(y0 - py - y, y1 - py - y), slice(x0 - px - x, x1 - px - x)); num[i, y0:y1, x0:x1] += (v*W2)[c]
        den[y0:y1, x0:x1] += W2[c]
    ok = den > 1e-5; v = torch.where(ok, num/den.clamp(min=1e-7), 0*num); edge = v[:, ok].reshape(3, -1)[:, ::101].median(1).values; v = torch.where(ok, v, edge[:, None, None]); keep = v; Bg = regrid(Bm.to(f32), GH, GW).clamp(min=0); A = torch.fft.rfft2(v)*torch.sqrt(Bg); return dict(A=A, B=Bg, sig2=sg, py=py, px=px, H=H, W=W, ok=ok[py:py + H, px:px + W], root=root, white=keep, nh=sum(float(np.sum(r['n'][0])) for r in res)/len(res))
def picture(G, lam, beta=4., eps=None, its=600, lmap=None, which=(0, 1, 2), log=None):
    """slope rule (image.solve2) on the whole picture.  sum of all frames: B; one half: B/2"""
    import image; out = []; py, px, H, W = G['py'], G['px'], G['H'], G['W']; GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1)
    for i in which:
        B = G['B']*(1 if i == 0 else .5); A = G['A'][i]*(1 if i == 0 else .5); x0 = torch.fft.irfft2(A*(B/(B + .02*float(B[0, 0])*1e-2))/(B + 1e-4*B[0, 0]), s=(GH, GW)); image.solve2.state = None; torch.cuda.empty_cache()
        x = image.solve2(A[None, None], B[None, None], [G['sig2']], [lam], beta, x0[None, None].clamp(min=0), eps=eps, iters=its, pos=True, scale=[1.], lmap=lmap)[0, 0]; out.append(x[py:py + H, px:px + W]); image.solve2.state = None
        if log: log(i)
    return out
def missing(res, power, log=print, band=(.003, .19), lim=3.0):
    """contrast that the joined statistics A/B lack, by scale.  The wavefronts of the model put the detail where it belongs but do not describe all the light that the frames show at fine scales (air moving during
    the exposure, differences inside a window, high orders); what is not described is missing in the picture.  The power of the frames says how much (speckle interferometry; no reference, no assumption
    about the target):  factor^2 = power of the frames / power of model x picture,  summed over all windows, free of noise.  The pictures of the windows are smoothed a little; that part is taken out with
    the agreement of the two halves of the frames.  -> function of the spatial frequency (cycles/px)"""
    per = power[0, 0]; f = np.sqrt(power[:, 1].sum(0)/np.maximum(power[:, 2].sum(0), 1e-12)); k = 1/per; s = np.zeros((2, len(per))); z = res[0]; Hf, Wf = z['x'][0].shape; ky = torch.fft.fftfreq(Hf, device=dev)[:, None]; kx = torch.fft.rfftfreq(Wf, device=dev)[None]; kr = torch.hypot(ky, kx); rg = [(kr > .94*q) & (kr < 1.06*q) for q in k]; st = lambda r, h, i: sum(fromq(v[i], Hf, Wf) for (q, c), v in r['stats'].items() if q == h)
    for r in res[::max(1, len(res)//60)]:
        E = [st(r, h, 0).to(c128)/(st(r, h, 1).to(f64) + 1e-9*float(st(r, h, 1).max())) for h in (0, 1)]; X = [torch.fft.rfft2(torch.as_tensor(np.asarray(r['x'][h]), device=dev).double()) for h in (0, 1)]
        for a in (0, 1): u, v, w = (X[a]*E[1 - a].conj()).real, (E[a]*E[1 - a].conj()).real, None; s[0] += [float(u[q].sum()) for q in rg]; s[1] += [float(v[q].sum()) for q in rg]
    keep = np.clip(s[0]/np.maximum(s[1], 1e-12), .2, 1.2); g = f*keep; g = np.where(np.isfinite(g), g, 1.0); ok = per >= 7.0; g = np.where(ok, g, g[ok][-1]); g = np.convolve(np.r_[g[0], g, g[-1]], [.25, .5, .25], 'valid'); g = np.clip(g, 1/lim, lim)
    log('   period px                 ' + ' '.join('%5.1f' % v for v in per)); log('   frames / model, amplitude ' + ' '.join('%5.2f' % v for v in f)); log('   smoothing of the windows  ' + ' '.join('%5.2f' % v for v in keep)); log('   contrast factor           ' + ' '.join('%5.2f' % v for v in g))
    lk = np.log(np.r_[1/200., k]); lg = np.log(np.r_[1.0, g]); return lambda q: np.exp(np.interp(np.log(np.maximum(q, 1e-4)), lk, lg))
def strengthen(G, fun):          # statistics of the joined picture with the missing contrast: estimate x f, its noise x f
    GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1); q = np.hypot(np.fft.fftfreq(GH)[:, None], np.fft.rfftfreq(GW)[None]); f = torch.as_tensor(fun(q), device=dev, dtype=f32); f[0, 0] = 1.0; G['A'] = G['A']/f; G['B'] = G['B']/f**2; G['f'] = f; return G

