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
def offset(A, B):          # shift (y, x) of the content of B against A, px, and how alike they are; details of 9-40 px
    h, w = A.shape; W = np.hanning(h)[:, None]*np.hanning(w)[None]; f = lambda v: np.fft.rfft2((v/v.mean() - 1)*W); ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.rfftfreq(w)[None]; k = np.hypot(ky, kx); u = (k > 1/40) & (k < 1/9); a, b = f(A)[u], f(B)[u]; C = a*b.conj(); K = 2*np.pi*np.stack([(ky + 0*kx)[u], (kx + 0*ky)[u]]); s = np.zeros(2); q = np.abs(C)
    H = (K*q)@K.T; H = H + 1e-3*np.trace(H)*np.eye(2)
    for _ in range(12): s = s + np.clip(np.linalg.solve(H, (K*q)@np.angle(C*np.exp(-1j*(s@K)))), -1, 1)
    return s, float((C*np.exp(-1j*(s@K))).real.sum()/np.sqrt((np.abs(a)**2).sum()*(np.abs(b)**2).sum()))
def align(res, free=.5, least=40, alike=.7, log=print):
    """place of every window: its frames can move together with its picture without any change of the misfit, so windows end a few tenths of a pixel apart.  The overlaps tell by how much (least squares over all pairs,
    error of a pair from the two halves of the frames; free: expected size of the shifts, px, keeps the whole in place).  -> shifts (y, x) that bring the windows together"""
    cr = np.array([[int(v) for v in r['crop']] for r in res]); n = len(res); p = [[(v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float64)[int(r['pad'][0]):int(r['pad'][0]) + c[2], int(r['pad'][1]):int(r['pad'][1]) + c[3]] for v in r['x']] for r, c in zip(res, cr)]; P = []
    for a in range(n):
        for b in range(a + 1, n):
            y0, x0 = np.maximum(cr[a, :2], cr[b, :2]); y1, x1 = np.minimum(cr[a, :2] + cr[a, 2:], cr[b, :2] + cr[b, 2:])
            if min(y1 - y0, x1 - x0) < least: continue
            q = [offset(p[a][i][y0 - cr[a, 0]:y1 - cr[a, 0], x0 - cr[a, 1]:x1 - cr[a, 1]], p[b][1 - i][y0 - cr[b, 0]:y1 - cr[b, 0], x0 - cr[b, 1]:x1 - cr[b, 1]]) for i in (0, 1)]
            if min(q[0][1], q[1][1]) > alike: P.append((a, b, *((q[0][0] + q[1][0])/2), *(q[0][0] - q[1][0])))
    if not P: return np.zeros((n, 2))
    Q = np.array(P); i, j = Q[:, 0].astype(int), Q[:, 1].astype(int); d = Q[:, 2:4]; se = np.hypot(np.abs(Q[:, 4:6])/2, .5*np.sqrt((Q[:, 4:6]**2).mean(0))) + .02; S = np.zeros((n, 2)); w = 1/se**2
    for _ in range(6):          # pairs that disagree with all others count less
        for c in (0, 1): M = np.eye(n)/free**2; b = np.zeros(n); np.add.at(M, (i, i), w[:, c]); np.add.at(M, (j, j), w[:, c]); np.add.at(M, (i, j), -w[:, c]); np.add.at(M, (j, i), -w[:, c]); np.add.at(b, i, w[:, c]*d[:, c]); np.add.at(b, j, -w[:, c]*d[:, c]); S[:, c] = np.linalg.solve(M, b)
        r = d - (S[i] - S[j]); w = 1/se**2/(1 + (r/(3*se))**2)
    log('   places of the windows: %d pairs, apart by %.2f, %.2f px rms (y, x); after alignment %.2f, %.2f; error of a pair %.2f, %.2f' % (len(P), *np.sqrt((d**2).mean(0)), *np.sqrt((r**2).mean(0)), *np.sqrt((Q[:, 4:6]**2).mean(0))/2)); return S
def beyond(v, ok, edge, reach=40):          # outside the part that the windows cover: mirror image, fading into a constant.  A step at the border would ring through the whole picture at the finest scale that the telescope passes
    from scipy import ndimage as ndi
    m = ok.cpu().numpy(); d, (iy, ix) = ndi.distance_transform_edt(~m, return_indices=True); y, x = np.indices(m.shape); q = lambda i, a, n: torch.as_tensor(np.clip(2*i - a, 0, n - 1), device=dev); my, mx = q(iy, y, m.shape[0]), q(ix, x, m.shape[1]); t = torch.as_tensor(np.cos(.5*np.pi*np.clip(d/reach, 0, 1))**2, device=dev, dtype=v.dtype); w = v[:, my, mx]; near = v[:, torch.as_tensor(iy, device=dev), torch.as_tensor(ix, device=dev)]; w = torch.where(ok[my, mx], w, near); e = edge[:, None, None]; return torch.where(ok, v, e + (w - e)*t)
def gather(res, H, W, pad=48, inner=14, rise=40, place=True, log=print):
    """res: list of results of Patches.patch (or loaded files) with crop, stats {(half, capture): (A, B)}, sig2;  crop in the coordinates of the target.  Returns dict(A [3, GH, GK], B, sig2, ...), 0: all frames"""
    from whole import good
    GH, GW = good(H + 2*pad), good(W + 2*pad); py, px = (GH - H)//2, (GW - W)//2; num = torch.zeros(3, GH, GW, device=dev); den = torch.zeros(GH, GW, device=dev); Bm = 0; sg = 0; wt = 0
    z = res[0]; Hf, Wf = z['x'][0].shape; oy, ox = (int(v) for v in z['pad']); st = lambda r, h, i: sum(fromq(v[i], Hf, Wf) for (q, k), v in r['stats'].items() if q == h)
    for r in res: b = st(r, 0, 1) + st(r, 1, 1); Bm = Bm + b; sg += r['sig2']
    Bm = (Bm/len(res)).to(f64); sg /= len(res); root = torch.sqrt(Bm); lim = 1e-6*float(Bm.max())
    sh = align(res, log=log) if place and len(res) > 1 else np.zeros((len(res), 2)); py_, px_ = 2*math.pi*torch.fft.fftfreq(Hf, device=dev)[:, None], 2*math.pi*torch.fft.rfftfreq(Wf, device=dev)[None]
    for r, mv in zip(res, sh):                # the scales are weighted with the root of the mean information before the patches are cut out: noise of scales that nobody saw stays out
        y, x, h, w = (int(v) for v in r['crop']); W2 = ramp(h, inner, rise)[:, None]*ramp(w, inner, rise)[None]; A = [st(r, q, 0) for q in (0, 1)]; B = [st(r, q, 1).to(f64) for q in (0, 1)]; s = (sg/r['sig2'])
        for i, (a, b) in enumerate(((A[0] + A[1], B[0] + B[1]), (A[0], B[0]), (A[1], B[1]))): v = torch.fft.irfft2(a.to(c128)*torch.exp(-1j*(py_*mv[0] + px_*mv[1]))/(b + lim)*root, s=(Hf, Wf))[oy:oy + h, ox:ox + w].to(f32); y0, x0 = max(py + y, 0), max(px + x, 0); y1, x1 = min(py + y + h, GH), min(px + x + w, GW); c = (slice(y0 - py - y, y1 - py - y), slice(x0 - px - x, x1 - px - x)); num[i, y0:y1, x0:x1] += (v*W2)[c]
        den[y0:y1, x0:x1] += W2[c]
    ok = den > 1e-5; v = torch.where(ok, num/den.clamp(min=1e-7), 0*num); edge = v[:, ok].reshape(3, -1)[:, ::101].median(1).values; v = beyond(v, ok, edge); keep = v; Bg = regrid(Bm.to(f32), GH, GW).clamp(min=0); A = torch.fft.rfft2(v)*torch.sqrt(Bg); return dict(A=A, B=Bg, sig2=sg, py=py, px=px, H=H, W=W, ok=ok[py:py + H, px:px + W], root=root, white=keep, nh=sum(float(np.sum(r['n'][0])) for r in res)/len(res))
def picture(G, lam, beta=4., eps=None, its=600, lmap=None, which=(0, 1, 2), log=None):
    """slope rule (image.solve2) on the whole picture.  sum of all frames: B; one half: B/2"""
    import image; out = []; py, px, H, W = G['py'], G['px'], G['H'], G['W']; GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1)
    for i in which:
        B = G['B']*(1 if i == 0 else .5); A = G['A'][i]*(1 if i == 0 else .5); x0 = torch.fft.irfft2(A*(B/(B + .02*float(B[0, 0])*1e-2))/(B + 1e-4*B[0, 0]), s=(GH, GW)); image.solve2.state = None; torch.cuda.empty_cache()
        x = image.solve2(A[None, None], B[None, None], [G['sig2']], [lam], beta, x0[None, None].clamp(min=0), eps=eps, iters=its, pos=True, scale=[1.], lmap=lmap)[0, 0]; out.append(x[py:py + H, px:px + W]); image.solve2.state = None
        if log: log(i)
    return out
def missing(res, power, log=print, lim=6.0, sure=.15):
    """contrast that the joined statistics A/B lack, by scale.  The wavefronts of the model put the detail where it belongs but do not describe all the light that the frames show at fine scales (air moving during
    the exposure, differences inside a window, high orders); what is not described is missing in the picture.  The power of the frames says how much (speckle interferometry; no reference, no assumption
    about the target):  factor^2 = power of the frames / power of model x picture X  *  |X|^2 / (E1 conj(E2)),  summed over all windows.  E1, E2: A/B of the two halves of the frames.  Their product is free of noise and
    of the smoothing that X got: without it noise in the picture passes for detail that is already there.  Simulated Moon (6.6, 6.2 px): 2.5, 3.2, needed 2.4, 3.3.  Scales where the halves agree by less than `sure` keep the
    value of the last sure one; beyond the finest measured scale the trend goes on.  -> function of the spatial frequency (cycles/px)"""
    per = power[0, 0]; F, M = power[:, 1].sum(0), power[:, 2].sum(0); k = 1/per; s = np.zeros((3, len(per))); z = res[0]; Hf, Wf = z['x'][0].shape; ky = torch.fft.fftfreq(Hf, device=dev)[:, None]; kx = torch.fft.rfftfreq(Wf, device=dev)[None]; kr = torch.hypot(ky, kx); rg = [(kr > .94*q) & (kr < 1.06*q) for q in k]; st = lambda r, h, i: sum(fromq(v[i], Hf, Wf) for (q, c), v in r['stats'].items() if q == h)
    h, w = (int(v) for v in z['crop'][2:]); oy, ox = (int(v) for v in z['pad']); hn = torch.hann_window(h, device=dev, dtype=f64)[:, None]*torch.hann_window(w, device=dev, dtype=f64)[None]; kq = torch.hypot(torch.fft.fftfreq(h, device=dev)[:, None], torch.fft.rfftfreq(w, device=dev)[None]); rq = [(kq > .94*q) & (kq < 1.06*q) for q in k]; cut = lambda v: (lambda u: torch.fft.rfft2((u - (u*hn).sum()/hn.sum())*hn))(v[oy:oy + h, ox:ox + w]); Q = lambda a, b: np.array([float((a*b.conj()).real[q].sum()) for q in rq])          # soft window: the border of a window is the same in both halves
    for r in res[::max(1, len(res)//60)]:
        B = [st(r, i, 1).to(f64) for i in (0, 1)]; root = torch.sqrt(B[0] + B[1]); lw = np.array([float((root[q]**2).mean()) for q in rg]); E = [cut(torch.fft.irfft2(st(r, i, 0).to(c128)/(B[i] + 1e-6*float(B[i].max()))*root, s=(Hf, Wf))) for i in (0, 1)]; X = cut(torch.as_tensor(np.asarray(r['x'][0]), device=dev).double()); s += np.stack([Q(E[0], E[1])/lw, (Q(E[0], E[0]) + Q(E[1], E[1]))/2/lw, Q(X, X)])
    c = s[0]/s[1]; ok = (c > sure) & (F > 0) & (M > 0); ok = np.cumprod(ok).astype(bool); g = np.ones(len(per)); g[ok] = np.sqrt(F[ok]/M[ok]*s[2][ok]/s[0][ok]); l = np.log(g[ok]); l[1:-2] = .25*l[:-3] + .5*l[1:-2] + .25*l[2:-1]; g[ok] = np.exp(l); n = int(ok.sum()); g[n:] = g[n - 1]; g = np.clip(g, 1/lim, lim); tr = np.clip(np.log(g[-1]/g[-2])/np.log(per[-2]/per[-1]), 0, 6) if n == len(per) else 0.0
    log('   period px                 ' + ' '.join('%5.1f' % v for v in per)); log('   frames / model, amplitude ' + ' '.join('%5.2f' % v for v in np.sqrt(np.abs(F/M)))); log('   halves of the frames agree' + ' '.join('%5.2f' % v for v in c)); log('   contrast factor           ' + ' '.join('%5.2f' % v for v in g))
    lk = np.log(np.r_[1/200., k]); lg = np.log(np.r_[1.0, g]); return lambda q: np.exp(np.minimum(np.interp(np.log(np.maximum(q, 1e-4)), lk, lg) + tr*np.maximum(np.log(np.maximum(q, 1e-4)) - lk[-1], 0), math.log(lim)))
def strengthen(G, fun):          # statistics of the joined picture with the missing contrast: estimate x f, its noise x f
    GH, GW = G['A'].shape[1], 2*(G['A'].shape[2] - 1); q = np.hypot(np.fft.fftfreq(GH)[:, None], np.fft.rfftfreq(GW)[None]); f = torch.as_tensor(fun(q), device=dev, dtype=f32); f[0, 0] = 1.0; G['A'] = G['A']/f; G['B'] = G['B']/f**2; G['f'] = f; return G

