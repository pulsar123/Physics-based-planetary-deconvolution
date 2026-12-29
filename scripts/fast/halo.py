"""halo: false rings around satellites and around their shadows on the planet, taken out (step "halo" of post.py).
A picture holds nothing finer than the telescope's limit, so a small bright spot on a bright globe gets a faint dark ring at 1.2 x that limit, then a bright one; a dark shadow the same reversed.  Not from the derotation (FINDINGS 61, 62)
  1. places: satellites and shadows that the solver followed, satellites found in the sky (points.py), places given by hand
  2. around each: brightness = smooth surface (cubic in y and x; on the planet also any belts, by its axis) + the image of a spot made of sizes down to the telescope's limit only (weights 0 or more, K): this is the only form that ringing can have.  Both are fitted together.  Hard edges, and what lies across them, take no part
  3. the image of the spot: its core (a round Gaussian) is the spot and stays; what is left beyond the core is the ring and is subtracted.  Detail that is not a ring around exactly this place stays
  Left alone: spots weaker than CLEARLY x the scatter around them, rings stronger than MOST of the spot (no ringing is that strong), spots with less than 40 % of their surroundings free
Lengths in units of the telescope's limit (lod).  Chosen by hand: CLEARLY, MOST, RING, FIT, K, BELT, CLEAR"""
import numpy as np; from scipy import ndimage as ndi, optimize as op, special
CLEARLY = 6.; MOST = .30; RING = 2.6; FIT = 3.6; BELT = .4; CLEAR = .9
ease = lambda u: (lambda q: q*q*(3 - 2*q))(np.clip(u, 0, 1))
def cut(v, y, x, r): a, b = max(int(y - r), 0), max(int(x - r), 0); s = (slice(a, min(int(y + r) + 2, v.shape[-2])), slice(b, min(int(x + r) + 2, v.shape[-1]))); yy, xx = np.mgrid[s]; return s, yy, xx
def centre(v, y, x, lod):          # the spot's own middle in the picture, at most .6 lod from the place given
    s, yy, xx = cut(v, y, x, 1.6*lod); q = v[s]; u, w = (yy - y)/lod, (xx - x)/lod; r = np.hypot(u, w); on = r < 1.5; A = np.stack([np.ones(on.sum()), u[on], w[on]], 1); g = lambda p: np.exp(-((u[on] - p[0])**2 + (w[on] - p[1])**2)/2/p[2]**2)
    def res(p): B = np.column_stack([A, g(p)]); return B @ np.linalg.lstsq(B, q[on], rcond=None)[0] - q[on]
    p = op.least_squares(res, (0., 0., .45), bounds=((-.6, -.6, .2), (.6, .6, 1.))).x; return y + p[0]*lod, x + p[1]*lod
K = np.array([0., .4, .6, .75, .9, 1.05, 1.2]); R_ = np.linspace(0, 6., 601)          # sizes (cycles per lod) of which the image of a spot is made up; distances
def waves_():          # images of a point made of the sizes K[i]..K[i + 1] alone, over the distance R_; each 1 in the middle
    o = []
    for a, b in zip(K[:-1], K[1:]): k = np.linspace(a, b, 60); o.append((special.j0(2*np.pi*k[:, None]*R_)*k[:, None]).sum(0)/k.sum())
    return np.array(o)
W_ = waves_()
def ring(v, y, x, lod, bad, tilt=None):          # v: one colour (H, W); tilt: direction of the planet's axis, degrees clockwise from up, for a spot in front of the planet; bad: pixels that may not take part (H, W) -> slice, correction to add, dictionary
    s, yy, xx = cut(v, y, x, FIT*lod); u, w = (yy - y)/lod, (xx - x)/lod; r = np.hypot(u, w); k = (r < FIT) & ~bad[s]; free = k.sum()/(np.pi*(FIT*lod)**2)
    if free < .4: return s, None, dict(why='too close to an edge')
    t = u/FIT, w/FIT; m = 4 if tilt is not None else 3; poly = np.stack([t[0]**i*t[1]**j for i in range(m) for j in range(m - i)], -1)
    if tilt is not None: a = np.radians(tilt); z = u*np.cos(a) - w*np.sin(a); b = np.arange(-FIT, FIT + BELT, BELT); poly = np.concatenate([poly, .3*np.stack([np.clip(1 - np.abs(z - i)/BELT, 0, 1) for i in b], -1)], -1)          # belts: any course from north to south
    n = poly.shape[-1]; q = v[s]; scale = float(np.median(np.abs(q[k]))) + 1e-12; mid = q[r < .35].mean() - np.median(q[k & (r > 1.6) & (r < 2.6)]); sign = 1. if mid > 0 else -1.; P_ = np.stack([np.interp(r, R_, j) for j in W_], -1); A = np.concatenate([poly[k], sign*P_[k]], 1); m = np.ones(k.sum())
    for _ in range(4):          # a cloud's edge or another spot nearby weighs less
        B, h = (A*m[:, None]), q[k]*m; N = B.T @ B; N[np.arange(n), np.arange(n)] += 1e-6*k.sum(); L = np.linalg.cholesky(N + 1e-9*k.sum()*np.eye(len(N))); c = op.lsq_linear(L.T, np.linalg.solve(L, B.T @ h), bounds=(np.r_[np.full(n, -np.inf), np.zeros(len(W_))], np.inf)).x; e = q[k] - A @ c; sd = 1.48*np.median(np.abs(e)) + 1e-12; m = np.sqrt(1/np.maximum(np.abs(e)/(2.5*sd), 1))
    f = sign*c[n:].sum(); level = float((poly @ c[:n]).reshape(-1)[np.argmin(r)])
    if abs(f) < CLEARLY*sd: return s, None, dict(why='spot not clear')
    g = (c[n:] @ W_)/c[n:].sum(); half = float(R_[np.argmax(g < .5)]); core = np.exp(-R_**2/2/(half/1.1774)**2); d = (g - core)*ease((R_ - half)/(.5*half))*ease((FIT - R_)/(FIT - RING))          # the core stays as it is
    j = int(np.argmax(np.abs(d))); top = float(abs(d[j]))
    if top > MOST: return s, None, dict(why=f'what surrounds it is no ringing ({100*top:.0f} % of the spot)')
    return s, -f*np.interp(r, R_, d), dict(spot=float(f), level=level, ring=float(f*d[j]), at=float(R_[j]), half=half)
