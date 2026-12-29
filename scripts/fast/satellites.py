"""satellites: moons in the window, found in what the frames show beyond the planet, each followed on its own track.
Search on the statistics of the slots (derotate.py): A_k - B_k X_k = what the frames of slot k saw and the picture without its sky does not explain, already filtered with every frame's own blur, the best filter for a point.
  1. moons in the plane of the planet's equator: place -> distance from the planet -> speed (Kepler): one trial per place.   2. anything else: every straight track, not faster than a circular orbit at that distance.
Whatever stands still is taken out first (mean of the slots, place by place: leftovers of the blur beside a bright target look like points, but do not move).  So only moons that move by MOVE px (about the width of the blur) or more can be found;
the others need no motion: they stay part of the picture.  The strongest is taken out (with its own blur in every slot) before the next is looked for, otherwise the wings of a bright moon pass for more moons.
A moon counts when it stands out by ZK / ZF from the scatter at the same distance from the target (the free search tries many tracks), both halves of the frames show it, all the time, also in the plain sum, and it is not just a leftover (REST) of a brighter one; slow ones (less than 1.5 MOVE: leftovers that change with
the seeing look like that) must be 3 times clearer, and lose little when they are missed.
Its way must be possible: near the plane of the equator (within TILTED degrees; all bright moons that move fast enough to matter are), or that of a star, which the planet passes at a known speed (Search.odd)."""
import memory
import math, numpy as np, torch, fmfbd as fm
from scipy import ndimage as ndi
dev = 'cuda'; f64 = torch.float64; ZK, ZF, VMAX, MOVE, REST, EDGE, TILTED = 6.0, 8.0, 1.6/60, 6.0, .3, 3.0, 2.0          # signal/noise (orbit known, free), px per second, px between the first and the last slot, share of the light of a brighter moon whose track is near, degrees: equator seen closer to edge-on than this -> place says nothing about the orbit, straight tracks only (Jupiter); degrees: tilt of a moon's orbit against the equator
class Sat:
    def __init__(s, y, x, vy=0., vx=0., geo=None, c=None, flux=0., z=0., reach=None): s.y, s.x, s.vy, s.vx, s.geo, s.c, s.flux, s.z, s.reach, s.halves = y, x, vy, vx, geo, c, flux, z, reach or 9.*fm.UNIT, (0., 0.)
    kind, name, way = 'sky', '', None          # front: before the globe, shadow: a shadow on it; way: known way (times, px down, px right) relative to y, x (transits.py)
    def at(s, t):                 # place in the window (px) t seconds from the reference time
        if s.way is not None: return s.y + float(np.interp(t, s.way[0], s.way[1])), s.x + float(np.interp(t, s.way[0], s.way[2]))
        if s.geo is None: return s.y + s.vy*t, s.x + s.vx*t
        dy, dx, _ = s.geo.orbit(s.y - s.c[0], s.x - s.c[1], t); return float(dy) + s.c[0], float(dx) + s.c[1]
    def __repr__(s): a, b = s.at(-30.), s.at(30.); return f'y {s.y:.1f} x {s.x:.1f}, moving {b[0] - a[0]:+.2f} {b[1] - a[1]:+.2f} px/min' + (f', way of {s.name}' if s.way is not None else f', orbit {float(s.geo.orbit(s.y - s.c[0], s.x - s.c[1], 0.)[2])/1e3:.0f} thousand km' if s.geo is not None else ', free track') + f', signal/noise {s.z:.1f} (halves {s.halves[0]:.1f} {s.halves[1]:.1f}), light {s.flux:.0f}'
def sky(g, geo, x, gap=None):       # places outside the target (px of the full grid); target: globe and rings by geometry, or whatever is brighter than 3 % of the picture's bright parts
    import limbsmooth as ls; q = x.double().cpu().numpy(); gap = gap or 7.*fm.UNIT
    if geo is not None: u, v = ls.sky2body(q.shape, geo.p, geo.tilt, geo.gl.pol); m = (np.hypot(u, v/geo.gl.pol) < 1) | (geo.gl.ringzone(u, v) if geo.gl.rings else False)
    else: a = ndi.gaussian_filter(q, 2); l = np.quantile(a, .2); m = a - l > .03*(np.quantile(a, .998) - l)
    d = ndi.distance_transform_edt(~m); w = np.zeros(d.shape, bool); e = int(math.ceil(10*fm.UNIT)); w[g.py + e:g.py + g.H - e, g.px + e:g.px + g.W - e] = True; return torch.as_tensor(d, device=dev), torch.as_tensor(d > gap, device=dev), torch.as_tensor(w, device=dev)          # near the window's edge a moon's light is partly outside: no model of it
mad = lambda q: 1.4826*float(q.abs().median())
class Search:
    def __init__(s, g, geo, move, X, ST, ts, low=None):
        """X: pictures of the two halves; ST[h] = (A, B) of all slots (n, Hh, qc); ts: times of the slots"""
        s.g, s.geo, s.ts = g, geo, np.asarray(ts, float); low = low or 60.*fm.UNIT; s.far, out, win = sky(g, geo, (X[0] + X[1])/2); s.n = len(ts); s.hp2 = (1 - torch.exp(-(g.kr*low)**2/2))**2*g.band; w = torch.where(g.kx > 0, 2., 1.)*s.hp2; s.good = (out & win).float(); s.a, s.b = g.Hf, g.Wf; s.ky, s.kx = torch.fft.fftfreq(s.a, device=dev, dtype=f64)[:, None], torch.fft.rfftfreq(s.b, device=dev, dtype=f64)[None]; N, D, s.B = [], [], []
        for h in (0, 1):
            x = X[h].double(); x = torch.where(out, x[out & win].median(), x); keep = move.sats; move.sats = []; P = move.spectra(x); move.sats = keep; A, B = ST[h]; N.append(s.image(A - B*P)); s.plain = getattr(s, 'plain', 0) + N[-1].sum(0)/2; D.append((B*w).sum((1, 2))/(s.a*s.b)); s.B.append(B)
        s.D = torch.stack(D).double(); s.full = float(s.D.sum()); s.N = torch.stack([s.still(q, h) for h, q in enumerate(N)]); s.T = torch.as_tensor(s.ts, device=dev); s.span = float(np.ptp(s.ts)) + 1.; s.ring = (s.far/8/fm.UNIT).long(); s.oy, s.ox = torch.meshgrid(torch.arange(s.a, device=dev, dtype=f64), torch.arange(s.b, device=dev, dtype=f64), indexing='ij')
        psi = torch.fft.irfft2(g.fromq((sum(b.sum(0) for b in s.B)*s.hp2).to(torch.complex128)), s=(s.a, s.b)); psi = (psi/psi[0, 0])[0, :s.b//2].cpu().numpy(); sf = (np.arange(400) + .5)/400; s.q_ = [2*float(np.mean((1 - sf)*np.interp(m*sf, np.arange(len(psi)), psi))) for m in np.arange(0, 120.)]          # share of a moon's own light that goes with the mean, by its way (px)
        if geo is not None: s.vmax = (geo.moon(1.)*torch.sqrt(geo.R/torch.hypot(s.oy - geo.p[0], s.ox - geo.p[1]).clamp(min=geo.R))).float()
    def image(s, Q): return torch.cat([torch.fft.irfft2(s.g.fromq((q*s.hp2).to(torch.complex128)), s=(s.a, s.b)).float() for q in Q.split(memory.portion(16, 40*s.a*s.b, .3))]) if Q.ndim > 2 else torch.fft.irfft2(s.g.fromq((Q*s.hp2).to(torch.complex128)), s=(s.a, s.b)).float()
    def still(s, q, h): d = s.D[h]/s.D[h].sum(); return q - d[:, None, None].float()*q.sum(0, keepdim=True)          # without what stands still
    def own(s, way): return 1 - torch.as_tensor(np.interp(way, np.arange(0, 120.), s.q_), device=dev)
    def along(s, Y, X, h=(0, 1), N=None):          # light of a point moving along Y, X (n, ...; px of the full grid) and its weight
        o = v = 0; N = s.N if N is None else N
        for c in torch.arange(s.n, device=dev).split(memory.portion(s.n, 80*X[0].numel(), .3, 2)):          # in portions: the raw frames may fill the card
            gr = torch.stack([X[c]/(s.b - 1)*2 - 1, Y[c]/(s.a - 1)*2 - 1], -1).float(); m = (torch.nn.functional.grid_sample(s.good[None, None].expand(len(c), 1, -1, -1), gr, align_corners=True)[:, 0] > .99).double()
            for i in h: o = o + (torch.nn.functional.grid_sample(N[i][c][:, None], gr, mode='bicubic', align_corners=True)[:, 0]*m).sum(0); v = v + (s.D[i][c][:, None, None]*m).sum(0)
        return o, v
    def scatter(s, z):           # usual size of z at every distance from the target (z: (..., H, W))
        o = torch.ones(s.a, s.b, device=dev)*1e9; q = z[..., ::2, ::2].reshape(-1, *s.ring[::2, ::2].shape); r2 = s.ring[::2, ::2]; al = q[q != 0]
        if len(al) < 300: return o
        sc = mad(al[::max(1, len(al)//400000)])
        for r in range(1 + int(s.ring.max())):
            for w in range(4):          # few places so close to the target: its neighbours too
                c = q[:, (r2 - r).abs() <= w]; c = c[c != 0]
                if len(c) > 150: break
            o[s.ring == r] = max(sc, mad(c[::max(1, len(c)//100000)])) if len(c) > 30 else 1e9
        F = torch.nn.functional; w = 12; al = []          # and around every place (49 px): leftovers beside a one-sided tail of the blur or the window's edge
        for m in q[::max(1, len(q)//12)]: u = F.unfold(F.pad(torch.where(m != 0, m.abs(), torch.full_like(m, float('nan')))[None, None, ::2, ::2], (w//2,)*4, value=float('nan')), w + 1); al.append(torch.nanmedian(u[0], 0).values)
        al = 1.4826*torch.nanmedian(torch.stack(al), 0).values.view(1, 1, *q[0, ::2, ::2].shape); al = F.interpolate(torch.nan_to_num(al, nan=0.), size=(s.a, s.b), mode='bilinear')[0, 0]; return torch.maximum(o, al)
    def track(s, q): p = np.array([q.at(float(t)) for t in s.ts]); return torch.as_tensor(p[:, 0] + s.g.py, device=dev)[:, None, None], torch.as_tensor(p[:, 1] + s.g.px, device=dev)[:, None, None]
    def measure(s, q, sc, h=(0, 1)): Y, X = s.track(q); o, v = s.along(Y, X, h); p = [q.at(float(t)) for t in (s.ts[0], s.ts[-1])]; way = math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1])*s.n/max(s.n - 1, 1); full = sum(float(s.D[i].sum()) for i in h); seen = float(v) > .5*full; return float(o/torch.sqrt((v*s.own(way)).clamp(min=.02*full)))/sc if seen and way > MOVE*fm.UNIT else 0.
    def finer(s, make, p, st, sc):          # pattern search of the track's numbers
        best = s.measure(make(p), sc); st = list(st); n = 0
        while n < 7:
            imp = False
            for i in range(len(p)):
                for sg in (1, -1): q = list(p); q[i] += sg*st[i]; z = s.measure(make(q), sc); (p, best, imp) = (q, z, True) if z > best else (p, best, imp)
            if not imp: st = [v/2 for v in st]; n += 1
        q = make(p); q.z = best; q.sc = sc; q.halves = [s.measure(q, sc, (h,)) for h in (0, 1)]; return q
    def kepler(s):
        g, geo, n = s.g, s.geo, s.n; cy, cx = geo.p[0], geo.p[1]; yy, xx = np.mgrid[:s.a, :s.b].astype(float); R = [geo.orbit(yy - cy, xx - cx, float(t)) for t in s.ts]; Y, X = [(torch.as_tensor(np.stack([r[i] for r in R]), device=dev) + c).float() for i, c in ((0, cy), (1, cx))]; way = np.hypot(R[-1][0] - R[0][0], R[-1][1] - R[0][1])*n/max(n - 1, 1)
        s.kt = (Y, X, way) if not hasattr(s, 'kt') else s.kt; o, v = s.along(Y, X); seen = v > .5*s.full; z = o/torch.sqrt((v*s.own(way)).clamp(min=.02*s.full))*seen*torch.as_tensor(way > MOVE*fm.UNIT, device=dev)*s.good; sc = s.scatter(z); z = z/sc; i = int(z.argmax()); y0, x0 = i//s.b, i % s.b
        if float(z[y0, x0]) < ZK*.8: s.top_k = float(z[y0, x0]); return None
        s.top_k = float(z[y0, x0]); return s.finer(lambda p: Sat(p[0] - g.py, p[1] - g.px, geo=geo, c=(cy - g.py, cx - g.px)), [float(y0), float(x0)], (.5, .5), float(sc[y0, x0]))
    def free(s):                 # neighbouring slots together (at most 20 groups), sums along all straight tracks by Fourier transforms
        n, a, b, g = s.n, s.a, s.b, s.g; gn = min(n, 20); top = max(VMAX*fm.UNIT, 1.05*float(s.vmax[s.good > 0].max())) if s.geo is not None else VMAX*fm.UNIT; who = torch.as_tensor(np.minimum(np.arange(n)*gn//n, gn - 1), device=dev); w_ = s.D.sum(0); W = torch.zeros(gn, device=dev, dtype=f64).index_add_(0, who, w_); T = (torch.zeros(gn, device=dev, dtype=f64).index_add_(0, who, w_*s.T)/W).float(); FN, FG = torch.fft.rfft2(torch.zeros(gn, a, b, device=dev).index_add_(0, who, s.N.sum(0))*s.good), torch.fft.rfft2(s.good); ky, kx = s.ky.float(), s.kx.float()
        dv = 3.*fm.UNIT/s.span; m = int(top/dv); vs = np.arange(-m, m + 1)*dv; V = [(p, q) for p in vs for q in vs if math.hypot(p, q)*s.span >= MOVE*fm.UNIT and (s.geo is None or math.hypot(p, q) <= 1.05*float(s.vmax[s.good > 0].max()))]; s.top_f = 0.
        if not V: return None
        V = torch.tensor(V, device=dev).float(); Z = []; z = torch.full((a, b), -1e30, device=dev); j = torch.zeros((a, b), device=dev, dtype=torch.long); every = max(1, len(V)//40); at = 0
        for c in V.split(memory.portion(16, 24*gn*a*b, .3)):
            d = c[:, :, None]*T[None, None]; ph = torch.polar(torch.ones(1, device=dev), 2*math.pi*(ky[None, None]*d[:, 0, :, None, None] + kx[None, None]*d[:, 1, :, None, None])); o, v = torch.fft.irfft2((FN[None]*ph).sum(1), s=(a, b)), torch.fft.irfft2(FG[None]*(W.float()[None, :, None, None]*ph).sum(1), s=(a, b)); sp = c.norm(dim=1)
            q = o/torch.sqrt((v*s.own((sp*s.span).cpu().numpy()).float()[:, None, None]).clamp(min=.02*s.full))*(v > .5*s.full)*s.good; q = q if s.geo is None else q*(sp[:, None, None] <= 1.05*s.vmax[None]); m_, k_ = q.max(0); j = torch.where(m_ > z, k_ + at, j); z = torch.maximum(z, m_.to(z.dtype)); Z += [q[i].float() for i in range(len(c)) if (at + i) % every == 0]; at += len(c)
        sc = s.scatter(torch.stack(Z)); z = z/sc; i = int(z.argmax()); y0, x0 = i//b, i % b; s.top_f = float(z[y0, x0])
        if s.top_f < ZF*.8: return None
        return s.finer(lambda p: Sat(p[0] - g.py, p[1] - g.px, p[2]/s.span, p[3]/s.span), [float(y0), float(x0), float(V[j[y0, x0]][0])*s.span, float(V[j[y0, x0]][1])*s.span], (.5, .5, 1.5, 1.5), float(sc[y0, x0]))
    def odd(s, q):               # a free track that neither a moon near the plane of the equator nor a star can have -> True
        if s.geo is None or q.geo is not None: return False
        a, b = np.array(q.at(float(s.ts[0]))), np.array(q.at(float(s.ts[-1]))); T = s.span; v = (b - a)/T; k = math.radians(s.geo.tilt); c = np.array([s.geo.p[0] - s.g.py, s.geo.p[1] - s.g.px]); r = max(float(np.hypot(*((a + b)/2 - c))), s.geo.R); top = s.geo.moon(1.)*math.sqrt(s.geo.R/r)          # speed of a circular orbit, upper limit at this distance
        across = abs(v[0]*math.cos(k) - v[1]*math.sin(k)); slack = 2.*fm.UNIT/T; return across > top*math.sin(math.radians(abs(math.degrees(s.geo.gl.B)) + TILTED)) + slack and float(np.hypot(*(v - np.array(s.geo.drift())))) > slack
    def light(s, q):             # brightness by least squares against a moon of unit light on this track, and its removal
        P = np.array([q.at(float(t)) for t in s.ts]); d = torch.as_tensor(P, device=dev); ph = s.g.toq(torch.exp(-2j*math.pi*(s.ky[None]*(d[:, 0, None, None] + s.g.py) + s.kx[None]*(d[:, 1, None, None] + s.g.px)))); M0 = [s.image(s.B[h]*ph) for h in (0, 1)]; M = torch.stack([s.still(M0[h], h) for h in (0, 1)]); Y, X = s.track(q); q.flux = float(s.along(Y, X)[0]/s.along(Y, X, N=M)[0]); q.part = s.parts(q, M, Y, X); m0 = (M0[0].sum(0) + M0[1].sum(0))/2; i = int(m0.argmax()); near_ = (torch.hypot(s.oy - i//s.b, s.ox - i % s.b) < 40*fm.UNIT) & (m0.abs() > .1*m0.max()) & (s.good > 0); q.sum = float((s.plain*m0)[near_].sum()/(m0*m0)[near_].sum())/q.flux; s.plain = s.plain - max(q.flux, 0.)*m0;          # its light in the plain sum of all slots, in units of the light found by its motion
        s.N = s.N - max(q.flux, 0.)*M; return q
    def parts(s, q, M, Y, X, m=4):          # light in the four quarters of the time, in units of the whole, and its uncertainty: a moon is there all the time, leftovers of the blur come and go with the seeing
        o = []; e = np.linspace(0, s.n, min(m, s.n//2) + 1).round().astype(int)
        for a, b in zip(e[:-1], e[1:]):
            k = torch.zeros(s.n, device=dev); k[a:b] = 1; n_, v = s.along(Y, X, N=s.N*k[None, :, None, None]); m_, _ = s.along(Y, X, N=M*k[None, :, None, None]); w = float(s.D[:, a:b].sum()); o.append((float(n_/m_)/q.flux, q.sc*math.sqrt(w)/abs(float(m_)*q.flux)) if float(m_) > 0 else (0., 9.))
        return o
def near(q, r, ts):               # smallest distance of two tracks (at the same time or not: a wing, or a trace left behind)
    a, b = [np.array([v.at(float(t)) for t in ts[::max(1, len(ts)//12)]]) for v in (q, r)]; return float(np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min())
SLIP, ZT = 4., 5.               # UNITs beside its calculated place; signal/noise that a satellite with a known way needs: one trial, not millions
def follow(s, t, log):             # a satellite whose way is known (transits.py): only its light and a small error of its place are looked for -> Sat or None
    d = np.array([t.at(float(v)) for v in s.ts]) - np.array(t.at(0.)); way = float(np.hypot(*(d[-1] - d[0]))); y0, x0 = t.y + s.g.py, t.x + s.g.px
    if way*s.n/max(s.n - 1, 1) <= MOVE*fm.UNIT or not (0 <= y0 < s.a and 0 <= x0 < s.b): return None          # hardly moves (it stays part of the picture), or outside
    dy, dx = [torch.as_tensor(d[:, i], device=dev)[:, None, None] for i in (0, 1)]; o, v = s.along(s.oy[None] + dy, s.ox[None] + dx); z = o/torch.sqrt((v*float(s.own(way*s.n/max(s.n - 1, 1)))).clamp(min=.02*s.full))*(v > .5*s.full)*s.good; sc = s.scatter(z); z = z/sc*(torch.hypot(s.oy - y0, s.ox - x0) < SLIP*fm.UNIT); i = int(z.argmax()); y, x = i//s.b, i % s.b
    if float(z[y, x]) < .7*ZT: return None
    def make(p): q = Sat(p[0] - s.g.py, p[1] - s.g.px, reach=t.reach); q.way, q.name = t.way, t.name; return q
    q = s.finer(make, [float(y), float(x)], (.5, .5), float(sc[y, x])); return q if q.z > ZT and min(q.halves) > .35*q.z else None
def find(g, geo, move, X, ST, ts, log=print, most=8, told=()):
    s = Search(g, geo, move, X, ST, ts); L = []; bad = 0
    for t in told:
        q = follow(s, t, log)
        if q is not None: s.light(q); L.append(q); log(f'   satellite: {q}, {q.y - t.y:+.2f} {q.x - t.x:+.2f} px beside its calculated place')
    while len(L) < most and bad < 4:
        k, f = s.kepler() if geo is not None and abs(math.degrees(geo.gl.B)) >= EDGE else None, s.free(); k = k if k and k.z > ZK else None; f = f if f and f.z > ZF else None
        if not k and not f: break
        if k:                    # real orbits are tilted a little (Tethys 1.1 degrees = 8 px): the track itself is fitted freely from there
            a, b = k.at(-30.), k.at(30.); u = s.finer(lambda p: Sat(p[0] - g.py, p[1] - g.px, p[2]/s.span, p[3]/s.span), [k.y + g.py, k.x + g.px, (b[0] - a[0])/60*s.span, (b[1] - a[1])/60*s.span], (.5, .5, 1.5, 1.5), k.sc); k = u if u.z**2 - k.z**2 > 4 else k          # two more free numbers must earn their place
        q = s.light(k if k and (not f or k.z > .8*f.z) else f); why = '' if min(q.halves) > .4*q.z/math.sqrt(2) else 'only in one half' if q.flux > 0 else 'negative'; why = why or ('' if all(max(.1, 1.5*e) < a < 2.5 or abs(a - 1) < 2.5*e for a, e in q.part) else 'not there all the time: ' + ' '.join(f'{a:.2f}+-{e:.2f}' for a, e in q.part)) or (f'moves only {way:.0f} px and is not clear enough for that' if (way := math.hypot(*(np.array(q.at(float(s.ts[-1]))) - q.at(float(s.ts[0]))))) < 1.5*MOVE*fm.UNIT and q.z < 3*ZF else '') or ('no moon near the equator\'s plane and no star can move like that' if s.odd(q) else '') or (f'the plain sum has only {q.sum:.1f} of this light' if q.sum < .4 else '')
        for r in L: why = why or (f'leftover of a moon {r.flux/max(q.flux, 1e-9):.0f} times brighter' if (d := near(q, r, s.ts)/fm.UNIT) < 25 and q.flux < REST*r.flux or d < 12 else '')
        log(f'   satellite: {q}' + (f' -> ignored: {why}' if why else '')); s.good = s.good if not why else s.good*(torch.hypot(s.oy - g.py - q.y, s.ox - g.px - q.x) > 6*fm.UNIT).float(); L += [] if why else [q]; bad += bool(why)
    if not L: log(f'   no satellite in the window (strongest place: signal/noise {max(getattr(s, "top_k", 0.), getattr(s, "top_f", 0.)):.1f})')
    find.last = s; return L
