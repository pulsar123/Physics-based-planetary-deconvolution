"""waves: leftover ringing beside hard edges, found and taken out (step "ringing" of post.py), on the GPU.
What marks ringing: it runs parallel to an edge over a long stretch, alternates with a period near the telescope's limit, and is weak against the edge.  Clouds, craters and noise do not follow an edge.
  1. hard edges = crests of the steepness; for every pixel the distance from the nearest one, and the curve of equal distance through it
  2. mean along that curve (ALONG), same side of the same edge only; its slow course with the distance (cubic over FROM..TO) is no wave and stays
  3. kept as ringing: only what stands out from its own scatter along the curve (SURE), and not where it is stronger than MOST of the edge: that is a real line, such as Cassini's division beside the ring's edge
  4. the sky decides: there is no light, so every wave there is false.  On the target's side a wave is taken out only as far as the sky across the same edge shows one (MIRROR).  Without this rule Saturn's cloud belts,
     which run parallel to the ring's shadow, were weakened.  So edges between two bright areas (ring before the globe, shadow on it) are left as they are, and so are Moons that fill the picture
     And in the sky light is only taken away, and only as far as it rises above a darker gap nearer to the edge: before, the soft foot of Uranus' edge was taken for a wave and a false ring was added
     Exception: the colours prove it (prove).  Ringing of the telescope has a length in proportion to the wavelength, detail lies at the same place in all colours.  Where the waves of the colours agree at distances
     scaled with the wavelength, and clearly less at equal distances, they are taken out without a wave in the sky, in a pass of its own with distances from the outline only (strong waves are steep enough to pass for edges themselves): at a limb the sky cannot swing below zero, so its waves are weak (Mars' bright limb)
  5. this mean wave is subtracted.  Detail that is not parallel to the edge is untouched
Cannot be told from ringing: a real faint line parallel to an edge at just this distance.  Tried and rejected: waves of a slightly wrong blur, fitted beside edges or in the sky; edges followed as contour lines"""
import math, numpy as np, torch; from scipy import ndimage as ndi
f32 = torch.float32
ALONG = 5.0          # mean along the edge: sd in units of the telescope's limit
FROM, TO = .5, 5.0   # strip beside the edge, same unit
SURE = 3.0           # wave / its uncertainty from which it is believed (half way at this value); half of it where the colours prove the wave (they are evidence of their own, and the wave changes slowly along a limb)
MOST = .05           # largest wave, share of the edge's height
MIRROR = 1.5         # on the target's side: at most this x the wave which the sky shows at the same distance across the edge
PROVEN = .4          # the same where the colours prove it: the test itself protects real lines, this only stops nonsense
def prove(S, lods, spread):
    """S: answers of remove(..., scan=True), one per colour; lods: telescope's limit in every colour -> 0..1 per colour: these waves scale with the wavelength"""
    if len(S) < 2 or any(o['n'] == 0 for o in S): return [None]*len(S)
    H, W = S[0]['mean'].shape; dev = S[0]['mean'].device; yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=f32), torch.arange(W, device=dev, dtype=f32), indexing='ij'); av = lambda a, l: spread(a.double(), 1.2*l).to(f32); u = lambda t: (lambda t: t*t*(3 - 2*t))(t.clamp(0, 1)); out = []
    for a, la in zip(S, lods):
        fy, fx = a['foot']; best = torch.zeros(H, W, device=dev); m = a['mean']*(a['D'] > .8*la)
        for b, lb in zip(S, lods):
            if b is a or abs(math.log(lb/la)) < .08: continue
            def like(q):          # agreement with the other colour at q x the distance
                z = torch.stack([(fx + (xx - fx)*q)/(W - 1)*2 - 1, (fy + (yy - fy)*q)/(H - 1)*2 - 1], -1)[None]; o = torch.nn.functional.grid_sample(b['mean'][None, None], z, mode='bilinear', align_corners=True)[0, 0]*(m != 0); return av(m*o, la)/(av(m*m, la)*av(o*o, la)).clamp(min=1e-30).sqrt()
            s, e = like(lb/la), like(1.); best = torch.maximum(best, u((s - .5)/.3)*u((s - e - .1)/.3))
        out.append(best)
    return out
def remove(x, lod, edge, sky, spread, pool, scan=False, proof=None):
    """x: picture (H, W); lod: telescope's limit, px of x; edge: near hard edges (bool); sky: no light there (bool) -> correction to add, dictionary"""
    dev = x.device; H, W = x.shape; X = x.to(f32); s = spread(x, .35*lod).to(f32); r = 1.0*lod; step = pool(s, r) - pool(s, r, -1); gy, gx = torch.gradient(s); g = torch.hypot(gy, gx).clamp(min=1e-20); yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    def at(a, y, z): return torch.nn.functional.grid_sample(a[None], torch.stack([z/(W - 1)*2 - 1, y/(H - 1)*2 - 1], -1).reshape(1, 1, -1, 2), mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0].reshape(a.shape[0], *y.shape)
    ny, nx = gy/g, gx/g; up, dn = [at(g[None], yy + q*ny, xx + q*nx)[0] for q in (1, -1)]; crest = edge & (g >= up) & (g > dn) & (g*1.3*lod > .5*step); lab, n = ndi.label(crest.cpu().numpy(), np.ones((3, 3))); size = np.bincount(lab.ravel()); size[0] = 0; c = size[lab] > 2.5*lod
    if not c.any(): return dict(n=0) if scan else (torch.zeros_like(x), dict(n=0))
    D_, ix = ndi.distance_transform_edt(~c, return_indices=True); D = torch.as_tensor(D_, device=dev, dtype=f32); fy, fx = [torch.as_tensor(q.astype(np.int64), device=dev) for q in ix]; side = torch.sign((yy - fy)*ny[fy, fx] + (xx - fx)*nx[fy, fx])          # bright or dark side of its edge
    Ds = spread(D.double(), .3*lod).to(f32); dy, dx = torch.gradient(Ds); m_ = torch.hypot(dy, dx).clamp(min=1e-6); dy, dx = dy/m_, dx/m_; F = torch.stack([X, D, side, dy, dx]); k = (D > (FROM - .25)*lod) & (D < (TO + .25)*lod); P = torch.nonzero(k); y0, x0 = P[:, 0].to(f32), P[:, 1].to(f32); d0, s0 = D[k], side[k]
    def along(A, chunk=400000):          # weighted mean of the pictures A over the curve of equal distance through every pixel -> means, number of independent places
        O, N = [], []
        for i in range(0, len(y0), chunk):
            j = slice(i, i + chunk); d, sg = d0[j], s0[j]; h = max(1., lod/8); acc = at(A, y0[j], x0[j]); w = torch.ones_like(d)
            for way in (1, -1):
                y, z = y0[j].clone(), x0[j].clone(); alive = torch.ones_like(d); u = None
                for t in range(1, int(2.2*ALONG*lod/h)):
                    q = at(F[1:], y, z); ty, tx = -q[3], q[2]; l = torch.hypot(ty, tx).clamp(min=1e-6); ty, tx = ty/l, tx/l; f = way if u is None else torch.where(ty*u[0] + tx*u[1] < 0, -1., 1.); ty, tx = ty*f, tx*f; bend = 1. if u is None else ty*u[0] + tx*u[1]; u = (ty, tx); y, z = y + h*ty, z + h*tx; q = at(F[1:], y, z); off = d - q[0]; y, z = y + .5*off*q[2], z + .5*off*q[3]          # back onto the curve
                    alive = alive*((off.abs() < .2*lod) & (q[1]*sg > .3) & (y > 1) & (y < H - 2) & (z > 1) & (z < W - 2)); alive = alive*(bend > .7) if u is not None and t > 1 else alive; v = alive*math.exp(-.5*(t*h/(ALONG*lod))**2); acc = acc + v*at(A, y, z); w = w + v
            O.append(acc/w); N.append(w*h/(1.5*lod))
        return torch.cat(O, 1), torch.cat(N)
    put = lambda v: torch.zeros(H, W, device=dev, dtype=f32).index_put_((P[:, 0], P[:, 1]), v); M, n_ = along(X[None]); M = put(M[0]); t = torch.linspace(-1, 1, 36, device=dev); ds = (FROM + (TO - FROM)*(t + 1)/2)*lod; b = lambda t: torch.stack([torch.ones_like(t), t, t*t, t**3], -1); B = b(t); T = []; K = k.to(f32)
    for i in range(0, len(y0), 200000):          # slow course of the mean along the normal, up to the next edge
        j = slice(i, i + 200000); a, z = P[j, 0], P[j, 1]; e = torch.stack([a - fy[a, z], z - fx[a, z]], 1).to(f32); e = e/e.norm(dim=1, keepdim=True).clamp(min=1e-6); Y, Z = fy[a, z][:, None] + ds*e[:, :1], fx[a, z][:, None] + ds*e[:, 1:]; q = at(torch.stack([M, D, side, K]), Y, Z); ok = ((q[1] - ds).abs() < .3*lod) & (q[2]*s0[j][:, None] > .3) & (q[3] > .9); ok = torch.cummin(ok.to(f32), 1)[0]
        A_ = torch.einsum('sd,di,dj->sij', ok, B, B) + 1e-3*torch.eye(4, device=dev); co = torch.linalg.solve(A_.double(), torch.einsum('sd,di,sd->si', ok, B, q[0]).double()[..., None])[..., 0].to(f32); far = ok.sum(1)/36*(TO - FROM); low = torch.cummin(torch.where(ok > 0, q[0], q[0][:, :1]), 1)[0]; ps = ((d0[j]/lod - FROM)/(TO - FROM)*35).clamp(0, 34.999); l0 = ps.long()[:, None]; low = (low.gather(1, l0) + (low.gather(1, l0 + 1) - low.gather(1, l0))*(ps[:, None] - l0))[:, 0]          # darkest value between the edge and here
        T.append(torch.stack([(b((d0[j]/lod - FROM)/(TO - FROM)*2 - 1)*co).sum(1), far, (M[a, z] - low).clamp(min=0)]))
    T = torch.cat(T, 1); R = put(X[k] - T[0]); (mean, sq), n_ = along(torch.stack([R, R*R])); sure = mean.abs()/((sq - mean**2).clamp(min=0)/n_.clamp(min=.3) + 1e-12*float(X.max())**2).sqrt(); u = lambda q: (lambda t: t*t*(3 - 2*t))(q.clamp(0, 1)); far = u((T[1] - 1.2)/.8); long = u((n_ - 2)/2)
    if scan: return dict(n=1, mean=put(mean*far), D=D, foot=(fy.to(f32), fx.to(f32)))
    pr = proof[k] if proof is not None else torch.zeros_like(d0); most = MOST + (PROVEN - MOST)*pr
    sq = pool(put(sure*far*long), .35*lod)[k]; big = spread(pool(put(mean.abs()*far*(d0 > .8*lod)), .8*lod).double(), .8*lod).to(f32)[k]/step[fy, fx][k].clamp(min=1e-20); w = -mean*u(sq/(SURE*(1 - .5*pr)) - .5)*far*long*u(2*(1 - big/most) + .5)*u((d0/lod - FROM)/.3)*u((TO - d0/lod)/1.)
    w = torch.where(sky[k], -torch.minimum(w.abs()*(w < 0), T[2]), w)          # in the sky light is only taken away, and only what rises again above a darker gap nearer to the edge: the soft foot of an edge (Uranus) is no wave
    env = spread(pool(put(w.abs()*sky[k]), .8*lod).double(), .3*lod).to(f32); a, z = P[:, 0], P[:, 1]; other = at(env[None], 2*fy[a, z] - a.to(f32), 2*fx[a, z] - z.to(f32))[0]*MIRROR          # wave in the sky at the same distance on the other side of the edge
    w = torch.where(sky[k], w, torch.minimum(torch.maximum(w, -other), other)) if proof is None else torch.where(sky[k], 0., pr*w); fix = spread(put(w).double(), .12*lod); return fix, dict(n=int((np.unique(lab[c])).size), rms=float(w.pow(2).mean().sqrt()), top=float(w.abs().max()), length=int(c.sum()), sky=float(w[sky[k]].pow(2).mean().sqrt()) if sky[k].any() else 0., disk=float(w[~sky[k] & (d0 < 2*lod)].pow(2).mean().sqrt()), area=float(k.double().mean()), mean=put(mean), D=D)
