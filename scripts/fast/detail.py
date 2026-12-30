"""detail: contrast raised on all sizes at once, for the eye (step "detail" of post.py: one slider).  0: as it is, 1: as strong as in the best published pictures, up to 1.5: stronger
separate    the picture (brightness as shown, 0..1) is split into details of the sizes sd = 1, 2, 4 ... x the finest and a smooth rest.  Every mean is taken only over neighbours of similar brightness (RANGE) inside the target: a hard edge (limb, Cassini division,
            shadow) stays in the rest, so raising the details makes no bright or dark seams along it.  The two halves of the frames are split with the same weights: the split is linear for them, and what they do not share is noise
raise_      each size times its own factor, only the part that both halves of the frames show (tested for each direction and place), less on a planet that is hardly resolved (well); the finest sizes are raised less beside hard edges, where leftover waves lie
All colours of a pixel get the same factor: the colour stays.  What the published pictures gave are only the numbers GAIN, DEEP (strength for each size, middle tones), never a detail"""
import math, torch
f32 = torch.float32
RANGE = .10          # difference of brightness (display, 0..1) that counts as "similar"
LEVELS = 8
SLACK = .05          # steps^2: keeps the plane level where the neighbours cannot tell its slope
EDGE = .03           # brightness (linear, of full) where the target ends for this step: Saturn's dark C ring belongs to it
K = (.0625, .25, .375, .25, .0625)
def plane(M, V):          # value at the pixel itself of the plane fitted to the neighbours.  M: sums of w, wy, wx, wyy, wxx, wxy; V: sums of wv, wvy, wvx; places in units of sd
    b, my, mx, yy, xx, xy = M; b = b.clamp(min=1e-6); my, mx = my/b, mx/b; yy, xx, xy = yy/b - my*my + SLACK, xx/b - mx*mx + SLACK, xy/b - my*mx; v0 = V[0]/b; vy, vx = V[1]/b - my*v0, V[2]/b - mx*v0; det = yy*xx - xy*xy; return v0 - (vy*xx - vx*xy)/det*my - (vx*yy - vy*xy)/det*mx
def few(c, m, s, rng):          # small sizes: 5 x 5 neighbours, s px apart
    H, W = m.shape; r = 2*s; g = torch.nn.functional.pad(c[None], (r,)*4)[0]; w_ = torch.nn.functional.pad(m, (r,)*4); M = [torch.zeros_like(m) for _ in range(6)]; V = [torch.zeros_like(c) for _ in range(3)]
    for iy in range(5):
        for ix in range(5):
            cut = (slice(iy*s, iy*s + H), slice(ix*s, ix*s + W)); q = g[(slice(None), *cut)]; w = K[iy]*K[ix]*w_[cut]*torch.exp(-.5*((q[0] - c[0])/rng)**2); y, x = iy - 2, ix - 2
            for k, t in enumerate((1, y, x, y*y, x*x, y*x)):
                if t: M[k] += t*w
            for k, t in enumerate((1, y, x)):
                if t: V[k] += t*(w*q)
    return plane(M, V)
def all_(c, m, s, rng):          # large sizes: all neighbours, one layer of brightness after the other (sparse samples would leave stripes beside hard edges); between the layers straight
    F = torch.nn.functional; H, W = m.shape; f = max(1, int(s/3)); ph, pw = -H % f, -W % f; pad = lambda v: F.pad(v[None], (0, pw, 0, ph))[0]; sg = s/f; n = int(math.ceil(2.5*sg)); t = torch.arange(-n, n + 1, device=c.device, dtype=f32)/sg; g = torch.exp(-.5*t*t); g = g/g.sum(); G = [g, g*t, g*t*t]
    conv = lambda v, a, b: F.conv2d(F.conv2d(v[:, None], G[a][None, None, :, None], padding=(n, 0)), G[b][None, None, None, :], padding=(0, n))[:, 0]; up = lambda v: F.interpolate(v[None], size=(H + ph, W + pw), mode='bilinear', align_corners=False)[0, :, :H, :W] if f > 1 else v
    M = [torch.zeros_like(m) for _ in range(6)]; V = [torch.zeros_like(c) for _ in range(3)]; d = rng/2; p = c[0]; on = m > 0; lo, hi = int(math.floor(float(p[on].min())/d)), int(math.ceil(float(p[on].max())/d))
    for z in range(lo, hi + 1):
        near = (1 - (p/d - z).abs()).clamp(min=0)*on          # pixels whose brightness lies at this layer
        if not bool((near > 0).any()): continue
        w = m*torch.exp(-.5*((p - z*d)/rng)**2); I = pad(torch.cat([w[None], w*c])); I = F.avg_pool2d(I[None], f)[0] if f > 1 else I
        for k, (a, b) in enumerate(((0, 0), (1, 0), (0, 1))): o = up(conv(I, a, b)); M[k] += near*o[0]; V[k] += near*o[1:]
        for k, (a, b) in ((3, (2, 0)), (4, (0, 2)), (5, (1, 1))): M[k] += near*up(conv(I[:1], a, b))[0]
    return plane(M, V)
def separate(X, on, h=1, levels=LEVELS, rng=RANGE):          # X: (n, H, W), the first one decides the weights; on: target -> [details (n, H, W)] fine to coarse, rest
    """mean = value of the plane that fits the similar neighbours best, at the pixel itself: an even slope (fall-off towards the limb, where all neighbours lie on one side) is no detail"""
    c = X.to(f32); m = on.to(f32); o = []
    for j in range(levels):
        s = h*2**j
        if 4*s >= min(m.shape): break
        n = torch.where(m > 0, (few if s <= 2*h else all_)(c, m, s, rng), c); o.append(c - n); c = n
    return o, c
GAIN = ((.12, 3.), (.25, 3.), (.5, 3.), (1., 2.6), (2., 2.), (4., 1.6), (8., 1.35), (16., 1.2))          # (size sd in units of the telescope's limit, factor at slider 1): measured, data/scratch_s21/measure.py
DEEP = .45           # middle tones: brightness shown ^ (1 + DEEP x slider)
GRAIN = .35          # noise allowed, share of the visible detail of the same sizes (rms): beyond it the noise would be seen first
def factor(size): return math.exp(sum_(math.log(max(size, 1e-3))))
def sum_(l):          # straight line between the points of GAIN, both axes logarithmic
    p = [(math.log(a), math.log(b)) for a, b in GAIN]
    if l <= p[0][0]: return p[0][1]
    for (a, x), (b, y) in zip(p, p[1:]):
        if l <= b: return x + (y - x)*(l - a)/(b - a)
    return p[-1][1]
def mean(v, on, sg):          # Gaussian mean inside the target
    n = min(2*int(2.5*sg) + 1, 2*min(v.shape) - 1); t = torch.arange(n, device=v.device, dtype=f32) - n//2; g = torch.exp(-.5*(t/sg)**2); g = g/g.sum(); q = torch.stack([v*on, on])[:, None]; q = torch.nn.functional.conv2d(torch.nn.functional.conv2d(q, g[None, None, :, None], padding=(n//2, 0)), g[None, None, None, :], padding=(0, n//2)); return q[0, 0]/q[1, 0].clamp(min=1e-6)
WAYS = 8             # directions tested on their own: a strong belt must not vouch for the noise that lies on it (small Saturn: beads)
UNSURE = .5          # share of real detail that pure noise reaches by chance in so small a neighbourhood
POOR, WELL = 4., 12.          # radius of the globe in units of the telescope's limit: up to POOR nothing is raised (Uranus, Neptune: what is seen there is the shape of the blurred disk, not detail), from WELL on everything
def well(n): t = min(max((n - POOR)/(WELL - POOR), 0.), 1.); return t*t*(3 - 2*t)
def real(D, on, h, lod):          # -> of each detail the part that both halves show, direction by direction, around every pixel; coarse sizes are far above the noise and stay
    o = []
    for j, d in enumerate(D):
        s = h*2**j
        if s > 1.5*lod: o.append(d); continue
        d = d.to(f32)
        sg = min(max(4.*s, 3*lod), 48.); e = int(2*sg); H, W = d.shape[1:]; fit = lambda n: next(k for k in range(n, 2*n) if smooth(k)); a, b = fit(H + e), fit(W + e); X = torch.fft.rfft2(d, s=(a, b)); an = torch.atan2(torch.fft.fftfreq(a, device=d.device)[:, None].expand(-1, b//2 + 1), torch.fft.rfftfreq(b, device=d.device)[None].expand(a, -1)); t = torch.zeros_like(d)
        for k in range(WAYS):
            v = (an - k*math.pi/WAYS + math.pi/2) % math.pi - math.pi/2; q = torch.fft.irfft2(X*torch.cos((v*WAYS/2).clamp(-math.pi/2, math.pi/2))**2, s=(a, b))[:, :H, :W]; S = mean(q[1]*q[2], on, sg).clamp(min=0); N = mean((q[1] - q[2])**2/4, on, sg); t += q*((S/(S + N).clamp(min=1e-12) - UNSURE)/(1 - UNSURE)).clamp(0, 1)
        o.append((t*on).half())
    return o
def smooth(k):
    for p in (2, 3, 5, 7):
        while k % p == 0: k //= p
    return k == 1
STEEPEST = .15        # step of brightness (display) within the telescope's limit above which nothing is raised: there the averages jump from one side of the edge to the other and would draw a seam
WIDEST = 8.          # details with sd above 1/WIDEST of the target's inner radius are raised less, above 1/4 not at all: there the roundness of the globe itself would count as detail (Uranus)
def soft(v, sg):          # Gaussian blur, borders repeated
    n = max(int(3*sg), 1); t = torch.arange(-n, n + 1, device=v.device, dtype=f32); g = torch.exp(-.5*(t/sg)**2); g = g/g.sum(); F = torch.nn.functional; s = v.shape; v = F.pad(v.reshape(-1, 1, *s[-2:]), (n,)*4, mode='replicate'); return F.conv2d(F.conv2d(v, g[None, None, :, None]), g[None, None, None, :]).reshape(s)
def even(p, lod):          # 1 where the brightness changes slowly, 0 on the steep part of an edge
    q = soft(p, .12*lod); a = torch.zeros_like(q); a[1:-1] += ((q[2:] - q[:-2])/2)**2; a[:, 1:-1] += ((q[:, 2:] - q[:, :-2])/2)**2; a = a.sqrt()*lod; r = max(int(.4*lod), 1); a = torch.nn.functional.max_pool2d(a[None, None], 2*r + 1, 1, r)[0, 0]; return soft(1/(1 + (a/STEEPEST)**4), .3*lod)
def raise_(D, rest, sure, near, inside, h, lod, amount, quiet, R):          # -> new (3, H, W), noise and detail (% of full brightness) before, after, strength used against noise
    F = [1 + amount*(factor(h*2**j/lod) - 1)*min(max((R/(h*2**j) - 4)/(WIDEST - 4), 0), 1) for j in range(len(D))]; fine = [h*2**j < 1.01*lod for j in range(len(D))]
    def total(p):
        o = rest.clone(); more = torch.zeros_like(rest)
        for j, (d, f, w, e) in enumerate(zip(D, F, sure, fine)):
            o += d.to(f32); a = w.to(f32)*((f - 1)*(p if e else 1.)*inside*((1 - near) if e else 1.))
            if h*2**j < .5*lod: o += a
            else: more += a
        return o + soft(more, .3*lod)          # coarse details smoothed a little: no seams, nothing visible lost
    small = [j for j, e in enumerate(fine) if e]
    def seen(p):          # rms of noise and of real detail in the sizes up to the telescope's limit
        a = sum(D[j].to(f32) + (sure[j].to(f32)*((F[j] - 1)*p*(1 - near)) if p is not None else 0.) for j in small); a = a[:, quiet]; n = float(((a[1] - a[2])**2).mean()/4)**.5; return 100*n, 100*max(float((a[1]*a[2]).mean()), 0.)**.5
    a = seen(None); p = 1.; b = seen(p)
    while b[0] > max(GRAIN*b[1], 1.02*a[0]) and p > .1: p *= .75; b = seen(p)
    return total(p), a, b, p
