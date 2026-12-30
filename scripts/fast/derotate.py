"""derotate: a target whose parts move while the captures run.  The picture belongs to one moment; for every short stretch of time (slot) it is turned into what the telescope saw then:
  globe       every point moves along its circle of latitude with the planet's rotation (System III plus the known equatorial jet), foreshortening and limb included.  What stays in place is what the Sun and the
              geometry make: fall-off to the limb, the soft edge itself, night side, belts (they do not change with longitude), rings, shadows of rings and globe.  So the picture is divided by its own smooth part S
              (belts x fall-off, fitted latitude by latitude, x mean profile of the edge), the rest is turned, and S put back:  X_t(r) = S(r) x(r')/S(r'),  r' = place of the same cloud at the reference time.  Clouds that were not in view then: S alone
  satellites  every one moves on its own track (place and speed found in the frames: satellites.py): its small surroundings are lifted out of the picture and put down where it was
The operator T_t is linear in the picture (S and the sky behind a satellite are renewed from the last picture), so the frames' statistics A_t, B_t of all slots give the exact gradient of the common picture:
  A = sum T_t'(A_t - B_t T_t x) + B x,   B = sum B_t        -> the usual object step, one picture for all captures, no frame is ever resampled
Nothing here knows how the planet looks: only its shape, axis and speed of rotation (ephem.py)."""
import weakref, memory
import math, json, ctypes, numpy as np, torch
import limbsmooth as ls, fmfbd as fm
from os import environ as E
dev = 'cuda'; f64 = torch.float64; _p = lambda t: ctypes.c_void_p(t.data_ptr()); _st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
RATE = dict(mercury=6.1385, venus=-82., mars=350.8920, jupiter=870.5360, saturn=810.7939, uranus=-501.1601, neptune=536.3128)          # degrees per day about the IAU north pole (System III; Venus: its cloud tops, once in 4.4 days, the only thing one sees of it)
JET = dict(jupiter=(105., 8.), saturn=(400., 20.))          # equatorial jet, m/s in the direction of the rotation, half-width in degrees of latitude; the winds of Uranus and Neptune move a cloud by less than .2 px in 20 minutes
GM = dict(mercury=2.2032e13, venus=3.2486e14, mars=4.2828e13, jupiter=1.26687e17, saturn=3.7931e16, uranus=5.7940e15, neptune=6.8365e15)          # m^3/s^2: speed of the satellites
RKM = dict(mercury=2440.5, venus=6051.8, mars=3396.2, jupiter=71492., saturn=60268., uranus=25559., neptune=24764.)
class Geometry:
    """where the globe is in the picture and how it turns.  tilt: direction of the equator in the picture (degrees, down to the right), p: centre y, x and equatorial radius (px, full grid).  mirror: -1 if the picture is
    mirrored (odd number of mirrors, e.g. a star diagonal): an input.  The direction: roughly from orient.py or the user, or from the shape and the frames, then fine-tuned (solve.sense)"""
    def __init__(s, planet, utc, pix, tilt=None, north=None, rate=None, p=None, mirror=1, size=1.):
        import edgering; s.planet, s.utc, s.pix = planet, utc, pix; s.mirror = mirror; s.gl, s.g = edgering.globe_of(planet, utc, mirror=mirror); s.size = size; s.R = float(s.g['ang_radius_arcsec']/pix*size); s.tilt = tilt if tilt is not None else north - mirror*s.g['pole_PA'] if north is not None else None; s.p = p; s.rate = mirror*RATE[planet] if rate is None else rate; s.shows = bool(s.gl.rings) or s.R*(1 - s.gl.pol) > 2.; s.known = s.tilt is not None          # shows: the outline tells the direction of the axis
        if s.tilt is not None: s.tilt = (s.tilt + 180) % 360 - 180
        s.wind = JET.get(planet, (0., 1.))
    def fit(s, P):                # centre (and direction of the equator, if the rings show it) from a picture on the full grid
        from scipy import ndimage as ndi; gl = s.gl
        if s.tilt is None: t = ls.axis(P) if s.shows else 0.; s.tilt = t if t < 90 else t - 180
        clear = (lambda u, v: gl.bare(u, v, .06) | (~gl.ringzone(u, v, .08) & (np.hypot(u, v/gl.pol) >= 1))) if gl.rings or gl.phased else (lambda u, v: np.ones(np.shape(u), bool)); b = ndi.gaussian_filter(P, 2) > .5*np.percentile(P, 99.5); s.p, s.scatter = ls.outline(P, (*ls.middle(b, s.R, s.tilt, gl), s.R), s.tilt, gl.pol, clear, s.R, gl=gl, blur=5.*fm.UNIT, strip=min(.2, 12.*fm.UNIT/s.R)); return s
    def measured(s, P):           # size of the globe in a sharp picture / size expected from the image scale, and its error; None if it does not show.  The scale is often measured on the mean picture, where the air hides the limb: .6 and 1.1 % too large on two real Jupiters.
        """steepest place of the sunlit limb, every 3 degrees.  A globe drawn 4-7 px too large turns the true limb with the clouds and damps it like a cloud: bright rim, glow beside it"""
        from scipy import ndimage as ndi, optimize as opt; U = fm.UNIT; gl = s.gl; t = math.radians(s.tilt); f = np.radians(np.arange(0, 360, 3.)); lit = gl.sun(.995*np.cos(f), .995*np.sin(f)*gl.pol); sun = lit > .25*max(lit.max(), .1) if gl.phase() > .05 else np.ones(len(f), bool)
        if gl.rings:          # the rings are the ruler (ringsize.py).  Real error .3-.7 % on two Saturns of known scale, whatever the start (+-3 %)
            if s.R < 20*U: return None
            import ringsize; z, h, mis, _ = ringsize.sharp(ndi.gaussian_filter(P, 1.5*U), gl, s.p, s.R, s.tilt, 5.*U); return (z, max(h, .004)) if mis < 5 and h < .015 else None
        if s.R < 60*U: return None
        d = np.arange(-.045*s.R, .035*s.R, .25); a = ndi.gaussian_filter(P, 1.2*U); e, wide, A = [], [], []
        for q in f[sun]:
            g = q + np.radians(np.arange(-1.5, 1.6, .5))[:, None]; r = s.R*gl.pol/np.sqrt((gl.pol*np.cos(g))**2 + np.sin(g)**2) + d[None]; v = -np.gradient(ndi.map_coordinates(a, [s.p[0] + r*np.sin(g + t), s.p[1] + r*np.cos(g + t)], order=1).mean(0)); i = int(v.argmax()); on = v > .5*v[i]
            if 4 < i < len(d) - 5: e.append(d[i]); wide.append(on.sum()*.25); A.append(q)
        if len(e) < 25 or np.median(wide) > 9*U: return None          # not sharp yet
        A, e = np.array(A), np.array(e); M = np.stack([np.cos(A), np.sin(A), np.ones(len(A))], 1); k = opt.least_squares(lambda z: np.r_[(M @ z - e)/U, z[:2]/(1.*U)], (0, 0, np.median(e)), loss='soft_l1', f_scale=.7).x; o = e - M @ k; sd = 1.4826*float(np.median(abs(o - np.median(o))))
        return (1 + (float(k[2]) + 1.25*U)/s.R, sd/s.R*3/math.sqrt(len(e))) if sd < 1.5*U else None          # 1.25: a disk that is darker towards its limb is steepest a little inside it (four simulated Jupiters: 1.1-1.4)
    def rough(s, P):              # how far the bare sunlit globe is from smooth (belts and fall-off free), for the orientation assumed: a wrong one puts rings, their shadow or the night side into it
        import edgering; return float(edgering.unsmooth(P, s.gl, s.tilt, s.p))
    def turned(s, tilt, mirror, P, rate=None): q = Geometry(s.planet, s.utc, s.pix, tilt=tilt, mirror=mirror, rate=rate, size=s.size); q.known = s.known; return q.fit(P)
    def speed(s, lat):            # rotation in radians per second at a latitude (radians)
        u, w = s.wind; w0 = math.radians(s.rate)/86400; return w0 + np.sign(w0)*u*np.exp(-(np.degrees(lat)/w)**4)/(RKM[s.planet]*1e3)
    def moon(s, r=2.5): return math.sqrt(GM[s.planet]/(r*RKM[s.planet]*1e3))/(RKM[s.planet]*1e3)*s.R          # speed of a satellite r radii from the centre, px per second
    def drift(s):                 # how a star behind the planet moves in the picture (px per second, y x): the planet's own way across the sky, backwards
        import datetime as dt, ephem; t = dt.datetime.fromisoformat(s.utc); a, b = [-ephem.geometry(s.planet, (t + dt.timedelta(seconds=q)).isoformat())['to_e'] for q in (-300., 300.)]; d = -(b - a)/600*180/math.pi*3600/s.pix; n = math.radians(s.tilt + s.mirror*s.g['pole_PA']); e, no = float(d @ s.g['east']), float(d @ s.g['north']); return -no*math.cos(n) - s.mirror*e*math.sin(n), no*math.sin(n) - s.mirror*e*math.cos(n)
    def fastest(s): return s.R*float(np.max(np.abs(s.speed(np.radians(np.arange(-80, 81, 5.)))*np.cos(np.radians(np.arange(-80, 81, 5.))))))          # px per second, upper limit
    def pixels(s, sh, depth=1.):         # points of the globe behind every pixel; depth: distance from the limb (px)
        s.sh = sh; u, v = ls.sky2body(sh, s.p, s.tilt, s.gl.pol); r = np.hypot(u, v/s.gl.pol); x, y, z, ok = s.gl.body(u, v); f2 = (1 - s.gl.f)**2; rho = np.hypot(x, y); s.lat = np.arctan2(z/f2, rho); s.lon = np.arctan2(y, x); s.rho, s.z = rho, z; s.d = s.gl.depth(u, v)*s.R; s.bare = (r < 1) & s.gl.bare(u, v, 0.0, zone=False); s.mu = np.sqrt(np.clip(1 - r*r, 1e-3, 1)); s.mu = np.sqrt(s.mu*np.clip(s.gl.sun(u, v), 1e-3, 1)); return s
    def apart(s, sh, f=5):          # px from every pixel to the nearest ring or shadow on the globe, on a grid f times finer (odd).  From a mask of whole pixels it would have steps: along an edge inclined by 8 degrees one every 7 px, and they came out as stripes beside the shadow (1 % on Saturn)
        from scipy import ndimage as ndi; import copy; f = f if sh[0]*sh[1]*f*f < 6e6 else min(f, 3); key = (s.planet, s.utc, s.tilt, s.mirror, s.R, *map(float, s.p[:3]), *sh, f)
        if key in s.kept_: return s.kept_[key]
        q = copy.copy(s); q.R = s.R*f; q.p = np.array(s.p, float); q.p[:2] = (q.p[:2] + .5)*f - .5; q.p[2] = q.p[2]*f; G = q.pixels((sh[0]*f, sh[1]*f)); c = (G.d > 3*fm.UNIT*f) & ~G.bare; h = f//2; o = ndi.distance_transform_edt(~c)[h::f, h::f]/f if c.any() else np.full(sh, 99.); s.kept_.clear() if len(s.kept_) > 8 else None; s.kept_[key] = o; return o
    kept_ = {}
    def place(s, lon, m):          # sky position (px y, x) and depth below the limb of the points m of the globe, turned to longitude lon
        gl = s.gl; x, y, z = s.rho[m]*np.cos(lon), s.rho[m]*np.sin(lon), s.z[m]; u = y; v = (z*math.cos(gl.B) - x*math.sin(gl.B))*gl.n; f2 = (1 - gl.f)**2; front = x*math.cos(gl.B) + z/f2*math.sin(gl.B) > 0; t = math.radians(s.tilt); X = s.p[1] + s.p[2]*(u*math.cos(t) + v*math.sin(t)); Y = s.p[0] + s.p[2]*(u*math.sin(t) - v*math.cos(t)); d = np.where(front, (1 - np.hypot(u, v/gl.pol))*s.R, -1.); return Y, X, d, (u, v)
    def orbit(s, dy, dx, t):      # satellite on a circle in the plane of the equator, seen (dy, dx) px from the centre at t = 0 -> where it is after t seconds, and the orbit's radius (km)
        gl = s.gl; k = math.radians(s.tilt); u, v = (dx*math.cos(k) + dy*math.sin(k))/s.R, (dx*math.sin(k) - dy*math.cos(k))/s.R; sb = math.sin(gl.B); X = -v*gl.n/sb; r = np.hypot(X, u); km = r*RKM[s.planet]; f = np.arctan2(u, X) + math.copysign(1, s.rate or RATE[s.planet])*np.sqrt(GM[s.planet]/(km*1e3)**3)*t; u2, v2 = r*np.sin(f), -r*np.cos(f)*sb*gl.n; return (u2*math.sin(k) - v2*math.cos(k))*s.R, (u2*math.cos(k) + v2*math.sin(k))*s.R, km
class Times(torch.autograd.Function):          # sparse matrix x vector, with the transpose at hand for the way back
    @staticmethod
    def forward(c, M, Mt, v): c.Mt = Mt; return M @ v
    @staticmethod
    def backward(c, g): return None, None, c.Mt @ g
def times(M, v): return Times.apply(*M, v)
class Heavy:                    # the large tables of one globe.  Only the globe at work has them on the card: every colour has its own one, and four of them would fill it
    all = weakref.WeakSet()
    def __init__(s, **q): s.q = q; s.on = False; Heavy.all.add(s)
    def to(s, d): s.q = {k: tuple(w.to(d) for w in v) if isinstance(v, tuple) else v.to(d) for k, v in s.q.items()}; s.on = d != 'cpu'
    def __getattr__(s, k):
        if k in ('q', 'on'): raise AttributeError(k)
        if not s.on: [h.to('cpu') for h in list(Heavy.all) if h.on and h is not s]; s.to(dev)
        return s.q[k]
class Moving:
    """geo: Geometry with its centre fitted, or None (satellites only); times: seconds from the reference time, one per slot; sats: list of satellites.Sat; g: fmfbd.Grid"""
    LIMB = property(lambda s: (1.0*fm.UNIT, 4.0*fm.UNIT))             # px from the limb: from here a cloud is followed partly / fully (nearer to the limb the picture has no resolution left along the globe); it may come from anywhere inside the first number
    def __init__(s, g, geo, times, sats=()):
        s.g, s.geo, s.t, s.sats = g, geo, np.asarray(times, float), list(sats); s.n = len(s.t); s.maps = None; s.S = None; s.power = {}; sh = (g.Hf, g.Wf); s.ky = torch.fft.fftfreq(g.Hf, device=dev, dtype=f64)[:, None]; s.kx = torch.fft.rfftfreq(g.Wf, device=dev, dtype=f64)[None]
        if geo is not None and geo.rate: s.build(sh)
        if s.sats: yy, xx = torch.meshgrid(torch.arange(sh[0], device=dev, dtype=f64), torch.arange(sh[1], device=dev, dtype=f64), indexing='ij'); s.win = [((q.reach + 1.5*fm.UNIT - torch.hypot(yy - g.py - q.at(0.)[0], xx - g.px - q.at(0.)[1]))/3/fm.UNIT).clamp(0, 1) for q in s.sats]; s.win = [w*w*(3 - 2*w) for w in s.win]; s.beds = [None]*len(s.sats); s.fence(sh, yy, xx) if any(q.kind != 'sky' for q in s.sats) else None
    def fence(s, sh, yy, xx):     # what is lifted out of the globe ends before the limb, the rings and their shadow: these edges stay where they are, and a piece of them must not travel with the spot
        if s.geo is None: return
        G = s.geo.pixels(sh); U = fm.UNIT; far = np.minimum(np.where(G.bare, G.d, 0.), s.geo.apart(sh, s.FINE) if (~G.bare & (G.d > 3*U)).any() else 1e9); s.open = torch.as_tensor(np.where(G.bare, far, 0.), device=dev); a = ((s.open/U - .5)/2.5).clamp(0, 1); a = a*a*(3 - 2*a)
        for i, q in enumerate(s.sats):
            if q.kind != 'sky': s.win[i] = s.win[i]*a; s.beds[i] = s.bed(q, yy, xx)
    def bed(s, q, yy, xx):        # what a satellite before the globe, or its shadow, hides: a curved surface through the pixels around it -> (its functions on the picture, the pixels used, solution)
        y, x = q.at(0.)[0] + s.g.py, q.at(0.)[1] + s.g.px; r = torch.hypot(yy - y, xx - x); on = (r > q.reach) & (r < q.reach + 9*fm.UNIT); bare = s.open > 4*fm.UNIT; on = on & bare if int((on & bare).sum()) > 40 else on
        u, v = (yy - y)/q.reach, (xx - x)/q.reach; F = torch.stack([torch.ones_like(u), u, v, u*u, u*v, v*v]); i = torch.nonzero(on.reshape(-1))[:, 0]; M = F.reshape(6, -1)[:, i]; return F*(r < 3*q.reach), i, torch.linalg.solve(M @ M.T + 1e-6*len(i)*torch.eye(6, device=dev, dtype=f64), M)
    HID = property(lambda s: (1.0*fm.UNIT, 3.0*fm.UNIT))              # px from a ring or a shadow on the globe: the same (a sharp dark edge has a fixed rim in every deconvolved picture; it must not travel with the clouds)
    def build(s, sh):
        import scipy.sparse as sp; U = fm.UNIT; up_ = lambda a: torch.sparse_csr_tensor(torch.as_tensor(a.indptr, dtype=torch.int32), torch.as_tensor(a.indices, dtype=torch.int32), torch.as_tensor(a.data), a.shape, dtype=f64); G = s.geo.pixels(sh); lo, hi = s.LIMB; m = (G.bare & (G.d > 0)) | ((G.d <= 0) & (G.d > -4*U) & ~G.gl.ringzone(*ls.sky2body(sh, G.p, G.tilt, G.gl.pol), .03)); s.px = torch.as_tensor(np.nonzero(m.ravel())[0], device=dev); bare = G.bare.astype(float); from scipy import ndimage as ndi; step = lambda q: (lambda a: a*a*(3 - 2*a))(np.clip((q - lo)/(hi - lo), 0, 1)); om = G.speed(G.lat[m]); own = step(G.d[m])*G.bare[m]
        cover = (G.d > 3*U) & ~G.bare & bool(G.gl.rings or G.gl.phased); far = s.geo.apart(sh, s.FINE) if cover.any() else np.full(sh, 99.); hid = np.where(G.bare, (lambda a: a*a*(3 - 2*a))(np.clip((far - s.HID[0])/(s.HID[1] - s.HID[0]), 0, 1)), 0.); near = np.where(G.bare, np.clip(far - s.HID[0] + 1, 0, 1), 0.)          # hid: 0 beside rings and shadows, 1 farther away: these pixels follow the clouds; near: where a cloud may come from, 1 wherever hid > 0, so that nothing changes at the reference moment
        up = lambda v: torch.as_tensor(v, device=dev, dtype=f64); s.sh, s.lon, s.om, s.rho, s.z, s.own = sh, up(G.lon[m]), up(om), up(G.rho[m]), up(G.z[m]), up(own*hid[m]); s.free = torch.stack([up(bare), up(near)])[None]; s.kept_t = memory.Table(); memory.SPARE.add(s.kept_t); s.maps = True
        lat = np.degrees(G.lat[m]); d = G.d[m]; n = max(8, int(round(2*G.R/3.0/U))); k = np.linspace(-90, 90, n + 1); a = np.clip((lat + 90)/180*n, 0, n - 1e-6); b = a.astype(int); e = np.arange(len(a)); L = np.log(G.mu[m]); y = np.sin(G.lon[m])*np.cos(np.radians(lat)); F = sp.csr_matrix((np.r_[1 - a + b, a - b], (np.r_[e, e], np.r_[b, b + 1])), shape=(len(a), n + 1))
        wide = max(4, int(n*.12)); u_ = np.clip((lat + 90)/180, 0, 1)*(wide - 1); i_ = np.minimum(u_.astype(int), wide - 2); f_ = u_ - i_; hat = lambda q: sp.csr_matrix((np.r_[(1 - f_)*q, f_*q], (np.r_[e, e], np.r_[i_, i_ + 1])), shape=(len(a), wide)); F = sp.hstack([F, *[hat(q) for q in (L, L**2, y)]]).tocsr()          # hat functions of the latitude, two numbers per pixel: written as full tables they would fill the main memory
        light = (G.mu[m]/G.mu[m].max())**2; fade = min(s.FADE, .4*G.R/U); s.inner = up((lambda a: a*a*(3 - 2*a))(np.clip((abs(G.d)/U - 1.)/fade, 0, 1))); s.w = (d > 4.0*U)*hid[m]*(light if s.WEIGH & 1 else 1.); e_ = np.clip(d/U + 4, 0, 9.999);          # the matrices are nearly empty (8 numbers per pixel): kept as such, a large globe would fill the card otherwise
        q_ = e_.astype(int); E_ = np.zeros((len(d), 11)); E_[e, q_] = 1 - e_ + q_; E_[e, q_ + 1] = e_ - q_; Et = torch.as_tensor(E_*np.maximum(hid[m], (d <= 0))[:, None]); del E_; nf = F.shape[1]; D = np.zeros((n - 1, nf)); [D.__setitem__((q, slice(q, q + 3)), [1, -2, 1]) for q in range(n - 1)]; FT = F.multiply(s.w[:, None]).T.tocsr(); M = (FT @ F).toarray(); c_ = s.FIRM*np.diag(M)[:n + 1].mean();          # FIRM: belts next to each other are tied by a tenth of their mean weight; one that only a few pixels at the pole show would otherwise swing the whole profile there (Saturn: every change x 344, now x 5)
        pr = D.T @ D*max(.3, 10*c_) + np.eye(nf)*1e-2; K = torch.as_tensor(np.linalg.inv(M + pr)); s.wt = up(s.w); Fs = up_(F), up_(F.T.tocsr())          # with its transpose: torch would sort millions of numbers for it in every step
        c = np.sqrt(np.clip(1 - y*y/np.maximum(np.cos(np.radians(lat))**2, 1e-3), 0, 1)); r_ = 1 - np.clip(d, 0, None)/G.R; w2 = (d > 1.*U)*hid[m]*(light if s.WEIGH & 2 else 1.); q = np.exp(-np.clip(d, 0, None)/U/np.array([[1.5], [4.], [12.]])); az = np.arctan2(np.sin(np.radians(lat)), y); T_ = [f*b_ for b_ in q for f in (1, np.cos(az), np.sin(az), np.cos(2*az), np.sin(2*az))]          # what the first fit leaves: soft edge and fall-off, smooth around the limb and along the globe
        # whatever runs parallel to the limb, or to the edge of a ring or of a shadow, and changes only slowly along it, is no cloud: it is the trace that every edge leaves in a deconvolved picture, and it stays where it is.
        # Taken along with the clouds it would contradict the frames, and the fit answers with more of it (rings along the limb, 2 % on Saturn in red).  Clouds lose next to nothing: none runs evenly along a whole edge (simulated Saturn: error of the spots .46 -> .48 %)
        edge = []; nb = max(4, int(min(s.EDGE, .5*G.R/U)/1.5))          # hat functions of the distance, 1.5 UNITs apart
        def bands(dist, along): edge.append(sp.hstack([sp.csr_matrix((np.clip(1 - abs(dist/U/1.5 - 1 - i), 0, 1)*(dist > 0))[:, None]*along) for i in range(nb)]))
        if s.EDGE and s.ROUND: bands(d, np.stack([np.ones_like(az)] + [f(j*az) for j in range(1, s.ALONG + 1) for f in (np.cos, np.sin)], 1))
        if s.EDGE and cover.any(): lb, nl = ndi.label(G.bare); [bands(far[m]*(lb[m] == i), np.stack([y**j for j in range(s.ALONG + 1)], 1)) for i in range(1, nl + 1) if (lb == i).sum() > .02*G.bare.sum()]
        F2 = sp.hstack([*edge, sp.csr_matrix(np.where(np.abs(T_ := np.stack(T_, 1)) > 1e-10, T_, 0.)), *[hat(q_) for q_ in (y, y**2, y**3, y**4, L, L**3/9, np.ones_like(y))]]).tocsr(); FT = F2.multiply(w2[:, None]).T.tocsr(); s.wt2 = up(w2); s.big = Heavy(E=Et, K=K, F=Fs, K2=torch.as_tensor(np.linalg.inv((FT @ F2).toarray() + np.eye(F2.shape[1])*1e-1)), F2=(up_(F2), up_(F2.T.tocsr())))
    def smooth(s, x):             # S: belts x fall-off of the last picture, on the pixels of the globe (log of the brightness: fall-offs multiply)
        b = s.big; v = x.reshape(-1)[s.px].double(); w = torch.as_tensor(s.w > 0, device=dev); lv = float(v[w].median()); xs = torch.fft.irfft2(torch.fft.rfft2(x.double())*torch.exp(-2*(math.pi*4*fm.UNIT/2.3548)**2*(s.ky**2 + s.kx**2)), s=x.shape).reshape(-1)[s.px]; l = torch.log((xs/lv).clamp(min=.05, max=5.))          # 4 px smoother: the logarithm of a noisy picture is biased
        q = (torch.exp(times(b.F, b.K @ times(b.F[::-1], s.wt*l)))*lv).clamp(min=.03*lv, max=4*float(v.max())); e = ((b.E*v[:, None]).sum(0) + 1e-3*lv)/((b.E*q[:, None]).sum(0) + 1e-3*lv); e[9:] = 1.0
        q = (q*((b.E @ e) + (1 - b.E.sum(1)))).clamp(min=.02*lv); return q*torch.exp(times(b.F2, b.K2 @ times(b.F2[::-1], s.wt2*(v/q - 1).clamp(-.5, .5))).clamp(-.3, .3))
    def displaced(s, d):          # the same motion for a colour whose picture lies d = (y, x) px beside this one (refraction of the air): globe, rings and moons go with it.  With green's position the limb of red and blue would lie outside the globe and travel with the clouds
        import copy; geo = copy.copy(s.geo); sats = [copy.copy(q) for q in s.sats]
        if geo is not None: geo.p = np.array(geo.p, float); geo.p[:2] += d
        for q in sats: q.y += d[0]; q.x += d[1]; q.c = None if q.c is None else (q.c[0] + d[0], q.c[1] + d[1])
        return Moving(s.g, geo, s.t, sats)
    def paced(s, f):              # the same with the globe turning f times as fast (0: it stands still, everything else alike; -1: the wrong way)
        import copy; q = copy.copy(s); q.om = s.om*f if s.maps else None; q.kept_t = memory.Table(); q.power = {}; memory.SPARE.add(q.kept_t); return q
    def still(s):                 # the globe stands still for good (satellites go on)
        import copy; q = copy.copy(s); q.maps = q.S = None; q.geo = copy.copy(s.geo); q.geo.rate = 0. if q.geo is not None else None; return q
    def renew(s, x):              # S and the background of the satellites from the current picture (constants of the operator)
        s.bg = [None]*len(s.sats)
        if s.sats:
            z = x.double()
            for i, w in enumerate(s.win):
                if s.beds[i] is not None: F, j, K = s.beds[i]; s.bg[i] = torch.einsum('k,kyx->yx', K @ z.reshape(-1)[j], F); continue
                rim = ((w > 0) & (w < .5)); s.bg[i] = float(z[rim].median()) if bool(rim.any()) else 0.0
            s.dark = [None]*len(s.sats); m = None
            for i, q in enumerate(s.sats):          # a shadow takes the same share of the light everywhere: where the globe is darker it is weaker
                if q.kind == 'shadow':
                    if m is None: m = torch.fft.irfft2(torch.fft.rfft2(s.without(z))*torch.exp(-2*(math.pi*6*fm.UNIT/2.3548)**2*(s.ky**2 + s.kx**2)), s=z.shape)
                    p = torch.as_tensor(np.array([q.at(t) for t in (0., *s.t)]), device=dev) + torch.tensor([s.g.py, s.g.px], device=dev, dtype=f64); l = torch.nn.functional.grid_sample(m[None, None], torch.stack([p[:, 1]/(z.shape[1] - 1)*2 - 1, p[:, 0]/(z.shape[0] - 1)*2 - 1], -1)[None, None], align_corners=True)[0, 0, 0]; s.dark[i] = (l[1:]/l[0].clamp(min=1e-9)).clamp(.2, 5.)
        if s.maps: s.xs = s.without(x.double()).reshape(-1); s.S = s.smooth(s.xs.view(x.shape)); Sg = torch.zeros(s.g.Hf*s.g.Wf, device=dev, dtype=f64); Sg[s.px] = s.S; Sg[Sg == 0] = float(s.S.median()); s.Sg = Sg
        return s
    def clouds(s, x): return x.double()*s.inner          # the picture without the surroundings of the limb: the law of the clouds (solve.expected) does not hold for it
    def without(s, x, bg=None):   # the picture without its satellites
        for w, b in zip(s.win if s.sats else [], s.bg if bg is None else bg): x = x*(1 - w) + w*b
        return x
    def table(s, ks):             # the places of the slots ks; kept from call to call as long as they take less than a quarter of the free memory (16 bytes per pixel of the globe and slot)
        T = s.kept_t; o = []; fits = (len(T) + len(ks))*20*len(s.px) < .35*(memory.free() + len(T)*20*len(s.px))
        for a in range(0, len(ks), 4):
            c = ks[a:a + 4]
            if any(k not in T for k in c):
                q = s.places(c)
                if fits: [T.__setitem__(k, tuple(v[i].clone() for v in q)) for i, k in enumerate(c)]
                o.append(q)
            else: o.append([torch.stack(v) for v in zip(*[T[k] for k in c])])
        o = o[0] if len(o) == 1 else [torch.cat(v) for v in zip(*o)]; return o[0], o[1], o[2], o[3].double()
    def look(s, v, t): o = torch.empty(t[0].shape, dtype=f64, device=dev); v = v.double().contiguous(); fm._lib.fk_turn_look(_p(v), _p(t[0]), _p(t[1]), _p(t[2]), _p(o), ctypes.c_long(o.numel()), s.sh[1], _st()); return o          # (turn.cu)
    def drop(s, v, t, o): v = v.double().contiguous(); fm._lib.fk_turn_drop(_p(v), _p(t[0]), _p(t[1]), _p(t[2]), _p(o), ctypes.c_long(v.numel()), s.sh[1], _st()); return o
    def places(s, ks):            # where every pixel's cloud was in the slots ks: the 16 pixels around that place, their weights (cubic convolution), 1 if it could be seen there.  Made when needed: a long capture has hundreds of slots
        G = s.geo; gl = G.gl; H, W = s.sh; lon = s.lon - s.om*torch.as_tensor(s.t[np.asarray(ks)], device=dev)[:, None]; x, y = s.rho*torch.cos(lon), s.rho*torch.sin(lon); cb, sb, a = math.cos(gl.B), math.sin(gl.B), math.radians(G.tilt); v = (s.z*cb - x*sb)*gl.n; X = G.p[1] + G.p[2]*(y*math.cos(a) + v*math.sin(a)); Y = G.p[0] + G.p[2]*(y*math.sin(a) - v*math.cos(a)); d = torch.where(x*cb + s.z/(1 - gl.f)**2*sb > 0, gl.depth(y, v)*G.R, -1.)
        q = torch.nn.functional.grid_sample(s.free, torch.stack([X/(W - 1)*2 - 1, Y/(H - 1)*2 - 1], -1)[None], align_corners=True)[0]; src = (d - s.LIMB[0] + 1).clamp(0, 1)*(q[0] > .999)*q[1]*(d > 0); src = src.float(); i, j = Y.floor(), X.floor(); return ((i.int().clamp(1, H - 3) - 1)*W + j.int().clamp(1, W - 3) - 1).contiguous(), (Y - i).float().contiguous(), (X - j).float().contiguous(), src
    def turns(s, x, ks):          # the picture as it was in the slots ks (n, H, W), without the satellites' motion
        v = x.reshape(-1); n = len(ks); y = v.expand(n, -1).clone()
        if s.maps: t = s.table(ks); src = t[3]; q = s.look(v/s.Sg, t); y[:, s.px] = v[s.px]*(1 - s.own) + s.own*s.S*(src*q + (1 - src))
        return y.view(n, *x.shape)
    def tangent(s, v, ks):        # derivative of turns at the last picture, direction v.  S is made from the picture too: without that part an error of the limb's own profile is handed to the clouds and never corrected
        n = len(ks); v = v.reshape(-1); y = v.expand(n, -1).clone(); sh = (s.g.Hf, s.g.Wf)
        if not s.maps: return y.view(n, *sh)
        e = 1e-4*float(s.xs.abs().max())/max(float(v.abs().max()), 1e-300); dS = (s.smooth((s.xs + e*v).view(sh)) - s.smooth((s.xs - e*v).view(sh)))/(2*e); u = v/s.Sg; u[s.px] -= s.xs[s.px]*dS/s.S**2; t = s.table(ks); src = t[3]; q, du = s.look(s.xs/s.Sg, t), s.look(u, t)
        y[:, s.px] = v[s.px]*(1 - s.own) + s.own*(s.S*src*du + dS*(src*q + 1 - src)); return y.view(n, *sh)
    def turn(s, x, k): return s.turns(x, [k])[0]
    def turned(s, r, ks, gS=None):         # transpose of tangent: (n, H, W) -> their sum, brought back; gS: collects what belongs to S (settle it with through_S)
        if not s.maps: return r.sum(0)
        v = r.reshape(len(ks), -1); o = v[:, s.px]*s.own; y = v.sum(0); y[s.px] -= o.sum(0); t = s.table(ks); src = t[3]; z = s.drop(o*s.S*src, t, torch.zeros_like(y, dtype=f64))/s.Sg
        if gS is not None: q = s.look(s.xs/s.Sg, t); gS += (o*(src*q + 1 - src)).sum(0) - (s.xs*z)[s.px]/s.S
        return (y + z).view(r.shape[1:])
    def through_S(s, gS):         # transpose of dS/dx
        with torch.enable_grad(): v = s.xs.view(s.g.Hf, s.g.Wf).clone().requires_grad_(True); return torch.autograd.grad(s.smooth(v), v, gS)[0].detach()
    def phase(s, i, ks):          # shift of satellite i from the reference moment to the slots ks, as a factor of the spectrum
        a = np.array(s.sats[i].at(0.)); d = torch.as_tensor(np.array([np.array(s.sats[i].at(s.t[k])) - a for k in ks]), device=dev); f = getattr(s, 'dark', None); f = 1. if f is None or f[i] is None else f[i][torch.as_tensor(np.asarray(ks), device=dev)][:, None, None]; return f*torch.exp(-2j*math.pi*(s.ky[None]*d[:, 0, None, None] + s.kx[None]*d[:, 1, None, None]))
    def spectra(s, x, ks=None, lin=False):   # picture (full grid) -> its spectrum in every slot (n, Hh, qc), same units as Grid.toq(rfft2(x)); ks: only these slots; lin: x is a small change of the last picture
        g = s.g; x = x.double(); lin or s.renew(x); ks = list(range(s.n)) if ks is None else list(ks); o = []; bg = [0.]*len(s.sats) if lin else s.bg; m = s.without(x, bg); P = [torch.fft.rfft2(w*(x - b)) for w, b in zip(s.win if s.sats else [], bg)]
        for c in s.parts(ks):
            q = g.toq(torch.fft.rfft2((s.tangent if lin else s.turns)(m, c)))
            for i, p in enumerate(P): q = q + g.toq(p*s.phase(i, c))
            o.append(q)
        return torch.cat(o)
    def parts(s, ks): n = memory.portion(len(ks), 60*s.g.Hf*s.g.Wf + (100*len(s.px) if s.maps else 0), .25, 2); return [ks[i:i + n] for i in range(0, len(ks), n)]          # slots per batch: what fits into a quarter of the memory that is left
    def gather(s, x, A, B, ks=None, pin=None, W=None):          # statistics of the slots ks (n, Hh, qc) -> statistics (A, B) of the picture at the reference time, exact at x
        """pin: (a, b, f), a measurement on the mean of all frames (solve.pinned): it saw the mean of the slots' pictures, f: share of the frames in every slot
        W (for the statistics that are saved): moving a part of the picture mixes scales; what leaks into scales that the frames hardly see would be divided by almost nothing there (rings around a moon, x 100).  So the difference between the moved and the unmoved residual counts only with the weight W = information / step limit"""
        g = s.g; ks = list(range(s.n)) if ks is None else list(ks); X = s.spectra(x, ks); x = x.double(); Bt = 0 if B is None else B.sum(0); P = None
        if pin is not None: a, b, f = pin; f = f.to(dev).double()[:, None, None]; P = a - b*(f*X).sum(0); Bt = Bt + b
        R = (0 if A is None else A - B*X) + (0 if P is None else f*P); G = s.back(R, ks); R = None if W is None else R.sum(0); return (G if W is None else R + W*(G - R)) + Bt*g.toq(torch.fft.rfft2(x)), Bt
    def limit(s, x, B, pairs, its=12):          # B_ >= sum T'B T, for the picture step.  Turning stretches and squeezes detail: a scale that the frames do not see (B = 0) can be turned into one that they do see, and a step with B itself runs away there
        """B: sum over all frames; pairs: [(slots, B of these slots, pin)].  Shape: B over a range of scales (STRETCH); height: the largest ratio of both operators, found by power iteration"""
        g = s.g; k = g.kr; n = 160; km = float(k.max()); i = (k/km*(n - 1)).round().long().reshape(-1); one = torch.ones(len(i), device=dev, dtype=f64); m = torch.zeros(n, device=dev, dtype=f64).index_add_(0, i, B.double().reshape(-1))/torch.zeros(n, device=dev, dtype=f64).index_add_(0, i, one).clamp(min=1); u = torch.arange(n, device=dev); top = torch.stack([m[(u*f).round().long().clamp(max=n - 1)] for f in np.linspace(1/s.STRETCH, 1, 8)]).amax(0); Bs = torch.maximum(top[i].view_as(k), B.double()) + 1e-3*float(m.max())
        q = Bs.sqrt(); gen = torch.Generator(device=dev); gen.manual_seed(1); key = (g.Hf, g.Wf, s.n, len(pairs)); go = s.power.get(key); v = g.toq(torch.fft.rfft2(torch.randn(g.Hf, g.Wf, device=dev, dtype=f64, generator=gen))) if go is None else go; its = its if go is None else 4; lam = 1.; s.renew(x)          # the direction found last time is still nearly right: a few steps are enough
        for _ in range(its):
            y = torch.fft.irfft2(g.fromq(v/q), s=(g.Hf, g.Wf)); G = 0
            for ks, b, pin in pairs:
                X = s.spectra(y, ks, lin=True); f = None if pin is None else pin[2].to(dev).double()[:, None, None]; G = G + s.back((b*X if b is not None else 0) + (0 if f is None else f*pin[1]*(f*X).sum(0)), ks)
            w = G/q; lam = float(w.abs().pow(2).sum().sqrt()/v.abs().pow(2).sum().sqrt()); v = w/w.abs().pow(2).sum().sqrt()
        s.power.clear(); s.power[key] = v; return Bs*max(1.02, 1.08*lam), lam
    ROUND = int(E.get('ROUND', 0)); WEIGH = int(E.get('WEIGH', 0)); FIRM = float(E.get('FIRM', .01)); FADE = float(E.get('FADE', 20.)); STRETCH = 1.25; FINE = int(E.get('FINE', 5)); EDGE = float(E.get('EDGE', 24.))          # EDGE: how far from an edge its traces are looked for (UNITs, about 5 rings of the blur); ALONG: how slowly they change along the edge (order of the harmonics)
    ALONG = int(E.get('ALONG', 2))
    def back(s, R, ks):           # sum T'R over the slots, on the half grid
        g = s.g; G = 0; R = torch.stack(R) if isinstance(R, list) else R; at = 0; gS = torch.zeros(len(s.px), device=dev, dtype=f64) if s.maps else None
        for c in s.parts(ks):
            q = g.fromq(R[at:at + len(c)].to(torch.complex128)); at += len(c); y = torch.fft.irfft2(q, s=(g.Hf, g.Wf))
            y = s.turned(y, c, gS)
            for w in s.win if s.sats else []: y = y*(1 - w)
            for j, w in enumerate(s.win if s.sats else []): y = y + w*torch.fft.irfft2((q*s.phase(j, c).conj()).sum(0), s=(g.Hf, g.Wf))
            G = G + y
        if gS is not None: z = s.through_S(gS); [z := z*(1 - w) for w in (s.win if s.sats else [])]; G = G + z
        return g.toq(torch.fft.rfft2(G))
    def gain(s, x, A, B, ks=None):          # log-likelihood of the frames for the picture x up to a constant (nats): 2 Re<A, X> - <B, |X|^2>
        g = s.g; X = s.spectra(x, ks); w = torch.where(g.kx > 0, 2., 1.); return (((2*(A.conj()*X).real - B*(X.real**2 + X.imag**2))*w).sum((1, 2)))
def beside(x, ref):           # where the picture x lies against ref, (y, x) px: peak of the correlation, then least squares on everything brighter than a tenth of the target (smoothed: noise and the colours' own detail do not matter)
    from scipy import ndimage as ndi
    a, b = [ndi.gaussian_filter(v.double().cpu().numpy(), 2.5*fm.UNIT) for v in (x, ref)]; q = np.fft.irfft2(np.fft.rfft2(a)*np.fft.rfft2(b).conj(), s=a.shape); i = np.unravel_index(q.argmax(), q.shape); d = np.array([float((k + n//2) % n - n//2) for k, n in zip(i, a.shape)]); f = float((a*a).sum()/max((a*b).sum(), 1e-9)); m = ndi.binary_dilation(b > .1*np.quantile(b, .99), iterations=int(4*fm.UNIT) + 1)
    for _ in range(10): t = f*ndi.shift(b, d, order=3); m_ = m if not d.any() else ndi.shift(m.astype(float), d, order=1) > .5; gy, gx = np.gradient(t); s = np.linalg.lstsq(np.stack([t[m_], gy[m_], gx[m_]], 1), (a - t)[m_], rcond=None)[0]; f *= 1 + s[0]; d = d - np.clip(s[1:], -2, 2)
    return d
def slots(caps, width):       # stretches of time, all captures of a target on one clock: c['start'] (s) + frame x c['dt'] (ms); -> times (s) from the reference time, which is the middle of the collected light
    L = [c['N']*c['texp'] for c in caps]; assert len(caps) == 1 or all('start' in c for c in caps), 'derotation of several captures needs their start times ("start", seconds, in the settings of every capture)'; T0 = [float(c.get('start', 0.0)) for c in caps]; T0 = [t + 86400*round((T0[0] - t)/86400) for t in T0]; ref = sum(l*(t + c['N']*c['dt']/2000) for l, t, c in zip(L, T0, caps))/sum(L); o = []
    for c, t in zip(caps, T0): n = max(1, int(math.ceil(c['N']*c['dt']/1000/width))); c['slots'] = (len(o), n); o += [t + (k + .5)*c['N']*c['dt']/1000/n - ref for k in range(n)]
    return np.array(o), ref
def slot_of(c, idx): a, n = c['slots']; return a + np.minimum(np.asarray(idx)*n//c['N'], n - 1)
def reload(label, change=None, log=print):          # a finished solution with its slots, without the frames: motion, satellites and last step can be repeated with other settings (seconds)
    import types, solve, fmfbd as fm; Z = np.load(f'data/fast_{label}.npz', allow_pickle=True); Y = np.load(f'data/slots_{label}.npz', allow_pickle=True); cfg = json.loads(str(Y['cfg'])); cfg['derotate'] = {**cfg['derotate'], **(change or {})}; P = object.__new__(solve.Solve); P.cfg, P.log, P.crop, P.before = cfg, log, tuple(int(v) for v in Z['crop']), [json.loads(str(Z['inputs']))] if 'inputs' in Z.files else None; P.g = fm.Grid(P.crop[2], P.crop[3], margin=36 if cfg.get('extended') else 8); up = lambda v: torch.as_tensor(v, device=dev)
    P.x = [up(v).double() for v in Z['x']]; P.AB = [(up(a), up(b)) for a, b in zip(Z['A'], Z['B'])]; P.ob = [types.SimpleNamespace(Hg=P.g.Hf, Wg=P.g.Wf, _admm=None, sig2=None) for _ in (0, 1)]; P.times, P.tref = Y['times'], json.loads(str(Y['motion']))['tref']; P.caps = [dict(slots=tuple(int(v) for v in q), maps=dict(sig2=float(Z['sig2'])), middle=c.get('middle'), tag=str(t)) for q, c, t in zip(Y['slots'], cfg['captures'], Z['tags'])]; P.lamo = float(Y['lamo'][0]) or None; P.S = None; P.stats = {}; P.sats = []
    get = lambda p, h, k: (up(Y[f'A{p}_{h}_{k}']).to(torch.complex128), up(Y[f'B{p}_{h}_{k}']).double(), int(Y[f'n{p}_{h}_{k}']), (up(Y[f'P{p}_{h}_{k}']).to(torch.complex128), up(Y[f'Q{p}_{h}_{k}']).double(), up(Y[f'f_{h}_{k}']).double()) if f'P{p}_{h}_{k}' in Y.files else None); P.slotAB = {(h, k): get('', h, k) for h in (0, 1) for k in range(len(P.caps))}; P.col = {}; P.Z = dict(Z); P.turning()
    for ch in ('0', '2'):
        if f'A{ch}_0_0' in Y.files: import copy; P.col[int(ch)] = dict(x=[up(v).double() for v in Z['x' + ch]], stats={}, sig2=float(Z['sig2_' + ch]), slots={(h, k): get(ch, h, k) for h in (0, 1) for k in range(len(P.caps))}, moves=[P.moves[0].displaced(beside(up(Z['x' + ch]).mean(0), (P.x[0] + P.x[1])/2))]*2, ob=[types.SimpleNamespace(Hg=P.g.Hf, Wg=P.g.Wf, _admm=None, sig2=None) for _ in (0, 1)])
    return P
