"""skyblur: error of the common blur, scale by scale, measured on the frames themselves.  For targets next to a dark sky (planets).
A blur that is assumed wrong at some scale gives a picture that needs negative light in the sky or ripples beside sharp edges.  With "no negative light" and "slopes change slowly except at edges" as the only rules,
the picture from one half of the frames then predicts the other half worse.  So: smooth factor t(k) = exp(sum p_i hat_i(k)) on the transfer of all frames, p_i (8 scales, 28 ... 5.9 px at 0.105 arcsec, given in units of the
telescope's resolution) chosen for the best prediction of the unseen half.  No knowledge about the target enters.  Checked on simulated Saturn (FINDINGS 40): blur right -> factor 1 within 7 %; solver
told a wrong wavelength -> contrast error 34 -> 14 % (red) and 22 -> 11 % (blue).  Refuses targets whose blur was calibrated on their size (Uranus, Neptune).
  fit(A, B, sig2, x0, lod) -> p, report;   factor(k, p, lod);   main: skyblur.py LABEL OUT [col ...]   writes data/fast_OUT.npz = the solution with corrected statistics (A -> t A, B -> t^2 B)"""
import sys, math, time, numpy as np, torch
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/fast')
import image; from fmfbd import dev
f64 = torch.float64; KN = np.array([.187, .291, .403, .5, .603, .7, .795, .89])          # scales: spatial frequency / telescope's limit (green; 28 18 13 10.5 8.7 7.5 6.6 5.9 px for 200 mm, 0.105 arcsec)
def hats(k, lod):                 # triangles in log k; below the first scale fading to 0 (no light is gained or lost), beyond the last constant.  lod: lambda/D in px of the REFERENCE colour
    lk = torch.log(k.clamp(min=1e-4)); ln = [math.log(v/lod) for v in KN]; n = len(ln); o = []
    for i in range(n): l = ((lk - ln[i - 1])/(ln[i] - ln[i - 1])).clamp(0, 1) if i else ((lk - ln[0] + .45)/.45).clamp(0, 1); r = ((ln[i + 1] - lk)/(ln[i + 1] - ln[i])).clamp(0, 1) if i < n - 1 else torch.ones_like(lk); o.append(torch.where(lk <= ln[i], l, r))
    return torch.stack(o)
def grids(H, W): ky = torch.fft.fftfreq(H, device=dev, dtype=f64)[:, None]; kx = torch.fft.rfftfreq(W, device=dev, dtype=f64)[None]; return ky, kx, torch.sqrt(ky**2 + kx**2)
def together(A, B):               # half 1 shifted onto half 0 (the halves know their position only from themselves)
    H, K = A.shape[1:]; ky, kx, k = grids(H, 2*(K - 1)); u = (k > .02) & (k < .15); P = A/B.clamp(min=1e-9*B.max()); w = (B[1]/B[1].max())[u]*k[u]**2; s = torch.zeros(2, device=dev, dtype=f64); Y, X = (ky + 0*k)[u]*2*math.pi, (kx + 0*k)[u]*2*math.pi; J = torch.stack([Y, X])
    for _ in range(10): c = (P[1]*P[0].conj())[u]*torch.exp(1j*(Y*s[0] + X*s[1]))*w; s = s - torch.linalg.solve((J*c.abs()) @ J.T, J @ c.imag)
    return torch.stack([A[0], A[1]*torch.exp(2j*math.pi*(ky*s[0] + kx*s[1]))]), s.tolist()
def fit(A, B, sig2, x0, lod, rounds=3, sdp=.4, h=.08, noise=.0044, its=1200, bs=12, say=print):
    """A, B (2 halves, Hf, Wf//2+1), x0 (Hf, Wf) start.  Newton steps on the misfit of the unseen half (in units of -log likelihood); curvature between neighbouring scales included; weak prior: factor 1"""
    H, K = A.shape[1:]; W = 2*(K - 1); k = grids(H, W)[2]; hat = hats(k, lod); n = len(KN); wk = torch.full((K,), 2., device=dev, dtype=f64); wk[0] = wk[-1] = 1; x0 = x0[None, None].float(); eps = 2*noise*float(torch.quantile(x0.reshape(-1), .999)); t0 = time.time()
    mis = lambda X, a, b: ((.5*b*X.abs()**2 - (X.conj()*a).real)*wk).sum((-1, -2))/(H*W)/(2*sig2)
    def score(V, lam):
        o = []
        for j in range(0, len(V), bs): t = torch.exp(torch.einsum('vi,iyx->vyx', torch.as_tensor(np.array(V[j:j + bs]), device=dev, dtype=f64), hat)); Y = image.solve2((A[None]*t[:, None]).reshape(-1, 1, H, K), (B[None]*t[:, None]**2).reshape(-1, 1, H, K), [sig2], [lam]*2*len(t), 4., x0.expand(2*len(t), -1, -1, -1), eps=eps, iters=its); X = torch.fft.rfft2(Y[:, 0].double()).view(-1, 2, H, K); o += ((mis(X[:, 0], A[1]*t, B[1]*t*t) + mis(X[:, 1], A[0]*t, B[0]*t*t))/2).tolist()
        return np.array(o)
    p = np.zeros(n); L = [.012, .03, .08, .2, .5]; best = lambda p: min((score([p], l)[0], l) for l in L); s0, lam = best(p); f0 = s0; say('      scales ' + ' '.join(f'{lod/v:.1f}' for v in KN) + f' px; smoothing {lam:g}')
    for r in range(rounds):
        V = [p + s*h*np.eye(n)[i] for i in range(n) for s in (1, -1)] + [p + h*(np.eye(n)[i] + np.eye(n)[i + 1]) for i in range(n - 1)]; F = score(V, lam); up, dn = F[:2*n:2], F[1:2*n:2]; G = (up - dn)/2/h; M = np.diag(np.maximum((up + dn - 2*f0)/h**2, 1e-3))
        for i in range(n - 1): M[i, i + 1] = M[i + 1, i] = (F[2*n + i] - up[i] - up[i + 1] + f0)/h**2
        w, U = np.linalg.eigh(M); M = (U*np.maximum(w, 10)) @ U.T; I = np.eye(n)*30/sdp**2; d = -np.linalg.solve(M + I, G + I @ p); d *= min(1, .5/abs(d).max()); st = [p + d*q for q in (.25, .5, 1, 1.5)]; Q = score(st, lam); j = int(np.argmin(Q)); gain = f0 - Q[j]
        if gain <= 0: break
        p = st[j]; f0, l2 = best(p); lam = l2; say(f'      round {r + 1}: unseen half {f0 - s0:+.0f}; contrast of the picture x ' + ' '.join(f'{math.exp(-v):.2f}' for v in p) + f'   [{time.time() - t0:.0f}s]')
        if gain < 5: break
    return p, s0 - f0
def factor(k, p, lod): return torch.exp(torch.einsum('i,iyx->yx', torch.as_tensor(p, device=dev, dtype=f64), hats(k, lod)))
if __name__ == '__main__':
    import fmfbd as fm
    f, out = sys.argv[1:3]; cols = sys.argv[3:] or ['G', 'R', 'B']; path = f if f.endswith('.npz') else f'data/fast_{f}.npz'; Z = dict(np.load(path, allow_pickle=True)); H, K = Z['A'].shape[1:]; c = Z['crop']; g = fm.Grid(int(c[2]), int(c[3])); g = g if (g.Hf, g.Wf) == (H, 2*(K - 1)) else fm.Grid(int(c[2]), int(c[3]), H, 2*(K - 1)); nk = len(Z['tags']); pix = float(Z['pix']) if 'pix' in Z else .1054; D = float(Z['D']) if 'D' in Z else .2; LAM = dict(G=535e-9, R=620e-9, B=465e-9); k = grids(H, 2*(K - 1))[2]; x0 = torch.as_tensor(Z['x'].mean(0), device=dev)
    if 'blurerr' in Z and float(Z['blurerr']) > 0: sys.exit(f'{f}: the blur of this target was calibrated on its known size (small planet, slow exposures).  The test does not work there: hardly any detail, and the error of that calibration outweighs the noise (FINDINGS 40).  Nothing changed.')
    for nm in cols:
        p_ = dict(G='', R='0', B='2')[nm]
        if f'A{p_}_0_0' not in Z: continue
        q = lambda n, h: g.fromq(torch.as_tensor(sum(Z[f'{n}{p_}_{h}_{i}'] for i in range(nk)), device=dev)); A = torch.stack([q('A', h).to(torch.complex128) for h in (0, 1)]); B = torch.stack([q('B', h).double() for h in (0, 1)]); A2, s = together(A, B); lod = LAM[nm]/D/math.radians(pix/3600); print(f'{f} {nm}: halves apart {s[0]:+.2f} {s[1]:+.2f} px', flush=True); xs = torch.as_tensor(Z['x' + p_].mean(0), device=dev) if 'x' + p_ in Z else x0
        p, gain = fit(A2, B, float(Z['sig2' if not p_ else f'sig2_{p_}']), xs, lod, say=lambda *a: print(*a, flush=True)); t = g.toq(factor(k, p, lod)).cpu().numpy(); Z[f'skyblur{p_ or 1}'] = np.r_[p, gain]
        for h in (0, 1):
            for i in range(nk): Z[f'A{p_}_{h}_{i}'] = Z[f'A{p_}_{h}_{i}']*t; Z[f'B{p_}_{h}_{i}'] = Z[f'B{p_}_{h}_{i}']*t**2
        if nm == 'G': T = factor(k, p, lod).cpu().numpy(); Z['A'] = Z['A']*T; Z['B'] = Z['B']*T**2; Z['x'] = np.stack([np.fft.irfft2(np.fft.rfft2(v.astype(float))/T, s=v.shape) for v in Z['x']]).astype(np.float32)
        else: Z['x' + p_] = np.stack([np.fft.irfft2(np.fft.rfft2(v.astype(float))/factor(k, p, lod).cpu().numpy(), s=v.shape) for v in Z['x' + p_]]).astype(np.float32)
    if out != '-': np.savez(f'data/fast_{out}.npz', **Z); print(f'wrote data/fast_{out}.npz')
