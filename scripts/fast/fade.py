"""fade: how a finished picture ends at the finest scales, set by the noise budget alone (used by render.py)
  finished = beam x [ Y + w (E - Y) ]      Y = picture of the smoothing rule, E = A/B = what the frames say, w(k) = share put back
What the rule took away - real detail and noise alike - is put back from the frames, one spatial frequency at a time.  Radio astronomers finish their pictures the same way (residuals added to the CLEAN picture).
The noise then comes from the frames and looks like grain; noise that went through the rule looks patchy (calm areas with single blobs).
  w      flat noise: no frequency may carry more noise than a common level, w = min(1, level/(noise of the frames after the beam)); the level follows from the noise budget, for every colour
  beam   the finest one whose edges ring at most RING times the allowed noise.  The ringing (what no blur of the truth explains) is measured, not assumed: a test object (the picture itself with its edges made sharp, so that its truth is known) goes through
         the same statistics, rule, share and beam, with errors of the blur as large as the tests of edgering.py leave open (3 % at coarse scales, 15 % at the telescope's limit)
         And: at most BEYOND % of the fine detail may be finer than the telescope's limit.  Such detail comes from the rule alone, and the rule can only draw it at strong edges: knife-sharp outlines beside areas
         that end at the telescope's limit look painted (user's verdicts: 2 % painted, .5 % not).  A wider beam also leaves room in the noise budget, so more real detail is put back from the frames"""
import math, numpy as np, torch; from scipy import ndimage as ndi; import image
from fmfbd import dev
f64 = torch.float64; ERR = (.03, .15); inf = float('inf')
def fold(X, F):                   # spectrum on the fine grid -> camera's frequencies, same brightness
    if F == 1: return X
    H, K = X.shape[-2]//F, (X.shape[-1] - 1)//F + 1; return torch.cat([X[..., :H//2, :K], X[..., -(H//2):, :K]], -2)/F**2
def sharp(a, lod):                # the picture's own edges made as sharp as the grid, each where it is steepest
    o = ndi.median_filter(a, max(3, int(lod) | 1)); fp = ndi.generate_binary_structure(2, 1)
    for _ in range(int(round(1.35*lod))): d, e = ndi.grey_dilation(o, footprint=fp), ndi.grey_erosion(o, footprint=fp); o = np.where(d - o < o - e, d, np.where(d - o > o - e, e, o))
    return o
class Fade:
    def __init__(s, A, B, Y, F, KY, KX, k2, gauss, noise, crop, lod, peak, BN=None):
        """A, B: (all even odd, colour, frequencies); BN: the same as B without the allowance for a badly known blur (noise only); Y: picture of the rule (same order, F times finer); noise(Y, T): % per colour; lod: telescope's limit, camera pixels"""
        s.F, s.k2, s.gauss, s.noise, s.crop, s.lod, s.peak = F, k2, gauss, noise, crop, lod, peak; s.K2 = KY**2 + KX**2; s.B = B; s.shape = Y.shape[-2:]; b = (B if BN is None else BN)[0].double(); m = b.amax((1, 2), keepdim=True); s.v = torch.where(b > 1e-9*m, m/b.clamp(min=1e-300), inf)
        s.E = s.frames(A, B); s.X = torch.fft.rfft2(Y.double()); s.D = s.E - fold(s.X, F)
    def frames(s, A, B): return torch.where(B > 1e-9*s.B[0].double().amax((1, 2), keepdim=True)*.5, A/B.clamp(min=1e-300), 0)
    trust = None          # (colours, H, W/2+1): how far the two halves of the frames agree at every size (render.py: trusted); what they do not agree on is not put back: at the telescope's limit that is ringing of the limb and noise
    def share(s, mu, b): q = s.share_(mu, b); return q if s.trust is None else torch.minimum(q, s.trust[:len(q)])
    def share_(s, mu, b): return torch.stack([torch.where(torch.isfinite(v), (1/((m*v).sqrt()*s.gauss(b, s.K2)).clamp(min=1e-30)).clamp(max=1), 0) if m < inf else torch.zeros_like(v) for v, m in zip(s.v, mu)])
    def back(s, mu, b, X=None, D=None): X, D = (s.X, s.D) if X is None else (X, D); return torch.fft.irfft2(X + image.finer((s.share(mu, b)[:X.shape[1]]*D).to(torch.complex128), s.F)*s.F**2, s=s.shape)          # picture before the beam
    def level(s, N, b):           # share of every colour for this noise; None: the rule's picture alone is noisier than allowed
        T = s.gauss(b, s.k2); nc = len(s.v); n0, n1 = s.noise(s.back([inf]*nc, b), T), s.noise(s.back([0.]*nc, b), T); lo, hi = np.full(nc, -40.), np.full(nc, 12.)
        for _ in range(16): u = (lo + hi)/2; n = np.array(s.noise(s.back(np.exp(u).tolist(), b), T)); lo, hi = np.where(n > N, u, lo), np.where(n > N, hi, u)
        return [inf if n0[c] >= N else 0. if n1[c] <= N else math.exp(hi[c]) for c in range(nc)], n0, n1
    def test(s, solve, seed=1):   # the test object through the same statistics and rule; solve(A, B) -> picture
        F = s.F; o = sharp(s.crop(torch.fft.irfft2(s.X[0, 0]*s.gauss(s.lod/2, s.k2), s=s.shape), F).cpu().numpy(), s.lod*F); full = torch.fft.irfft2(s.X[0, 0]*s.gauss(s.lod/2, s.k2), s=s.shape).cpu().numpy(); t = torch.as_tensor(full, device=dev, dtype=f64).clone(); s.crop(t, F)[...] = torch.as_tensor(o, device=dev, dtype=f64)
        s.Tc = torch.fft.rfft2(t); g = torch.Generator(device=dev); g.manual_seed(seed); q = s.K2.sqrt()*s.lod; l = q.clamp(min=1e-3).log(); sd = (ERR[0] + (ERR[1] - ERR[0])*(q - .3)/.7).clamp(*ERR)
        er = torch.stack([1 + sd*sum(float(torch.randn(1, device=dev, generator=g))*torch.exp(-.5*((l - math.log(c))/.12)**2) for c in (.26, .33, .42, .52, .65, .81, 1.)) for _ in range(3)]); b = s.B[:1, :1].double().expand(3, -1, -1, -1); a = b*(fold(s.Tc, F)[None]*er)[:, None]
        s.Xt = torch.fft.rfft2(solve(a, b).double()); s.Dt = s.frames(a, b) - fold(s.Xt, F); c = s.crop(t, F).cpu().numpy(); e = np.hypot(*np.gradient(ndi.gaussian_filter(c, F)))*F > .06*s.peak; d = ndi.distance_transform_edt(~e)/F; w = (d >= .57*s.lod) & (d <= 3.8*s.lod); h = int(s.lod*F); w[:h] = w[-h:] = False; w[:, :h] = w[:, -h:] = False; s.next = torch.as_tensor(w, device=dev)
    def ringing(s, mu, b):        # rms next to the edges, % of the peak, of what no blur of the truth explains (a picture that is merely softer does not ring)
        R = torch.fft.rfft2(s.back(mu, b, s.Xt, s.Dt))*s.gauss(b, s.k2); f = lambda q: float((s.crop(torch.fft.irfft2(R - s.Tc*s.gauss(q, s.k2), s=s.shape), s.F)[:, 0][:, s.next]**2).mean().sqrt())
        q = [b*1.12**i for i in range(-2, 14)]; v = [f(q[0])]
        for u in q[1:]:
            v.append(f(u))
            if v[-1] > v[-2]: break
        s.blur = q[int(np.argmin(v))]; return 100*min(v)/s.peak
    def beyond(s, mu, b):         # what the rule alone has drawn finer than the telescope's limit, % of all detail finer than 50 px (green, all frames); noise of the frames near the limit does not count
        T = s.gauss(b, s.k2); w = image.finer(s.share(mu, b)[:1].to(torch.complex128), s.F).real[0]; q = torch.full((T.shape[-1],), 2., device=dev, dtype=f64); q[0] = q[-1] = 1; P = lambda a: q*(a*T).abs()**2
        return 100*float(P((1 - w)*s.X[0, 0])[s.k2 > s.lod**-2].sum()/P(torch.fft.rfft2(s.back(mu, b))[0, 0])[s.k2 > (.105/s.lod)**2].sum())
    def choose(s, N, ring, bmin, bmax=None, beam=None, most=inf):          # table: beam tried, noise of the rule's picture alone, ringing, blur (px) that explains the test object best
        s.table = []
        if beam: b = beam; mu, n0, n1 = s.level(N, b); return b, mu, s.ringing(mu, b), n0, n1
        s.table = []
        def bad(b): mu, n0, n1 = s.level(N, b); r = s.ringing(mu, b); s.table.append((b, n0[0], r, s.blur)); return n0[0] > N or r > ring*N or (most < inf and s.beyond(mu, b) > most)
        lo, hi = bmin, bmax or 1.5*s.lod
        if not bad(bmin): hi = bmin
        else:
            while bad(hi) and hi < 12*s.lod: lo, hi = hi, 1.4*hi          # faint target or few frames
            while hi - lo > .03: m = (lo + hi)/2; lo, hi = (m, hi) if bad(m) else (lo, m)
        mu, n0, n1 = s.level(N, hi); return hi, mu, s.ringing(mu, hi), n0, n1
