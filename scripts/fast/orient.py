"""orient: which way is north in the picture of a planet?  Measured on averages of the raw frames, before anything is solved (used by newtarget.py; under a minute).
Whether the picture is mirrored is NOT measured, it is an input (--mirrored yes|no): a mirrored picture turned upside down moves almost like an upright one, and frames cannot tell them apart safely.  --north, if given, is taken as the rough start.
In this order; the first clear answer counts, the others are printed as a check:
  1. motion    the detail of the disk drifts with the planet's rotation.  Its direction gives the axis AND which end is north.  The speed is known, so it is a test: a drift with the wrong speed is not the rotation
  2. shape     rings or the flattened globe give the axis, but not which end is north: together with a weak motion, a rough --north, or (rings) the solver itself, that is enough
  3. moons     bright satellites on the sensor against their places from JPL Horizons (sent: numbers of the bodies and the time)
  4. nothing clear: the user is asked for a rough direction (--north, 30 degrees are good enough)
The answer comes with its error; solve.py then tunes the direction within that error on the frames (Solve.sense)"""
import sys, math, json, datetime as dt, numpy as np
from scipy import ndimage as ndi
CLEAR = 6.           # error of the direction from the motion (degrees) x this must stay below 180; the measured speed must lie between SPEED x the true one
SPEED = (.7, 1.8)
END = (.5, 1.8)       # the same if the axis is known from the outline and the motion only says which end is north (picked by hand; Jupiter 2022-09-10, 75 s: .65)
wr = lambda a: (a + 180.) % 360. - 180.
def stacks(A, reg, bayer, bins=8, most=2400, lut=None):          # registered averages in stretches of time, two independent halves -> (2, bins, H, W), green or mono
    from concurrent.futures import ThreadPoolExecutor; N, H, W = A.shape; m = np.zeros((H, W), bool); e = np.linspace(0, N, bins + 1).astype(int); import memory; bins = memory.lots(bins, ram=2.2*2*H*W*8, least=5); e = np.linspace(0, N, bins + 1).astype(int); per = max(8, min(most//bins, int(4e9/(bins*H*W*A.dtype.itemsize))))
    for k, c in enumerate(bayer): m[k//2::2, k % 2::2] = c in 'GM'
    def one(q):
        h, b = q; ix = np.unique(np.linspace(e[b], e[b + 1] - 1, per).astype(int))[h::2]; s, w = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        for i in ix: d = np.round(reg[i]).astype(int); f = np.asarray(A[i]); f = f if lut is None else lut[f]; s += np.roll(np.where(m, f, 0), (-d[1], -d[0]), (0, 1)); w += np.roll(m, (-d[1], -d[0]), (0, 1))
        k = np.ones((3, 3), np.float32); return ndi.convolve(s, k)/np.maximum(ndi.convolve(w, k), 1e-9)
    with ThreadPoolExecutor(6) as ex: o = list(ex.map(one, [(h, b) for h in (0, 1) for b in range(bins)]))
    return np.array(o, np.float32).reshape(2, bins, H, W), (e[:-1] + e[1:])/2
def shading(a, X, Y, m):          # smooth light of the disk, which stands still while the detail turns: exp(polynomial in log mu, X, Y)
    u = np.log(np.sqrt(np.clip(1 - X*X - Y*Y, .04, 1))); V = np.stack([np.ones_like(X), u, u*u, X, Y, X*u, Y*u, X*X - Y*Y, X*Y], -1); return np.exp(V @ np.linalg.lstsq(V[m], np.log(np.maximum(a[m], 1e-3*a[m].max())), rcond=None)[0])
def drift(I, t, c, R, rate, B, blur, mirror=1, clear=None):          # I (bins, H, W), t (s), c centre (y, x), R (px), rate (degrees per day), B latitude of the observer (degrees) -> direction of north (degrees clockwise from up), its error, speed / true speed
    """every average = mean picture moved by  shift + (rotation vector x point of the sphere) x time;  linear in the unknowns, so no direction has to be tried.  Focus and air also change with time: every average has its own shift, size,
    blur and contrast beside that, or their slow changes are taken for motion (20 degrees wrong on a real Jupiter).  Error: every stretch of time left out in turn"""
    H, W = I.shape[1:]; y, x = np.mgrid[:H, :W].astype(float); X, Y = (x - c[1])/R, -(y - c[0])/R; r = np.hypot(X, Y); m = (r < .75) & (y > 4) & (y < H - 5) & (x > 4) & (x < W - 5)
    if clear is not None: m &= clear
    if m.sum() < 150: return 0., 180., 0.          # hardly any free globe (small Saturn, open rings): the motion says nothing
    z = np.sqrt(np.clip(1 - r*r, 0, 1)); sh = shading(np.mean(I, 0), X, Y, (r < .88) & (clear if clear is not None else True)); k_ = (r < .93).astype(float); G = lambda a, q: ndi.gaussian_filter(a*k_, q)/np.maximum(ndi.gaussian_filter(k_, q), 1e-3); hp = lambda a: np.where(k_ > 0, G(a, .5*blur) - G(a, .16*R + blur), 0); w0 = math.radians(rate)/86400; T = t - t.mean(); J = [hp(np.where(k_ > 0, a/sh/np.median((a/sh)[m]), 0)) for a in I]; n = len(I); w = np.zeros(3); s = np.zeros((n, 2)); L = None
    for it in range(8):
        K = [ndi.map_coordinates(a, [y - (w[2]*X - w[0]*z)*q*R + v[0], x + (w[1]*z - w[2]*Y)*q*R + v[1]], order=1, mode='nearest') for a, q, v in zip(J, T, s)]; M = np.mean(K, 0); gy, gx = np.gradient(M)
        P = np.stack([gy*z, gx*z, -(gx*Y + gy*X)], -1)[m]*R; S = np.stack([gy, gx, gx*X - gy*Y, ndi.laplace(M), M], -1)[m]; U, _, _ = np.linalg.svd(S, full_matrices=False); free = lambda a: a - U @ (U.T @ a)          # what shift, size, blur and contrast of one average can explain
        F = free(P); D = np.stack([free((M - k)[m]) for k in K]); N = F.T @ F; g = D @ F; Si = np.linalg.pinv(S)
        def rate_(on):
            T_ = T[on] - T[on].mean(); A = N*float(T_ @ T_); h = T_ @ g[on]; k = 1e3*np.trace(A); A[2, 2] += k; h = h + np.array([0, 0, k*(w0*mirror*math.sin(math.radians(B)) - w[2])]); return np.linalg.solve(A, h)          # turning in the plane of the picture is known: rotation x sin(latitude)
        all_ = np.ones(n, bool); q = rate_(all_); w = w + q; s = s + np.stack([Si[:2] @ ((M - k)[m] - P @ (q*u)) for k, u in zip(K, T)])
        if abs(q).max() < 1e-3*abs(w0): break
    d = [w + rate_(np.arange(n) != i) for i in range(n)]; f = mirror*np.sign(w0); an = lambda v: math.degrees(math.atan2(v[0]*f, v[1]*f)); e = math.sqrt((n - 1)/n*sum(wr(an(v) - an(w))**2 for v in d)); return an(w), e, math.hypot(w[0], w[1])/abs(w0*math.cos(math.radians(B)))
def shape(P, gl, R):                # axis (degrees clockwise from up, two ends) from rings or flattening, None if the outline is too round
    import limbsmooth as ls
    if not gl.rings and R*(1 - gl.pol) < 2.: return None
    a = ls.axis(P); return a if a < 90 else a - 180
def moons(planet, when, A, reg, dt_, pix, mirror, say=print):          # north from bright satellites: (direction, signal/noise, how many) or None
    import faint
    try: t0 = dt.datetime.fromisoformat(when); T = len(A)*dt_/1000; E = faint.ephemeris(planet, t0 - dt.timedelta(seconds=T/2), t0 + dt.timedelta(seconds=T/2), log=say)
    except (SystemExit, Exception) as e: say(f'   satellites: {str(e)[:160]}'); return None
    N = len(A); s = 0; w = 0; r = reg; H, W = A.shape[1:]; Q = 32
    for i in np.unique(np.linspace(0, N - 1, min(N, 1200)).astype(int)):
        d = np.round(r[i]).astype(int); f = np.zeros((H + 2*Q, W + 2*Q), np.float32); k = np.zeros_like(f); dx, dy = Q - d[0], Q - d[1]
        if 0 <= dx <= 2*Q and 0 <= dy <= 2*Q: f[dy:dy + H, dx:dx + W] = A[i]; k[dy:dy + H, dx:dx + W] = 1; s = s + f; w = w + k
    if np.isscalar(s): return None
    k = w > .5*w.max(); M = np.where(k, s/np.maximum(w, 1), 0); sig = max(.35/pix, 1.); g = ndi.gaussian_filter(M, 2); on = g > .2*np.percentile(g[k], 99.8); c = ndi.center_of_mass(g > .4*np.percentile(g[k], 99.8)); far = ndi.distance_transform_edt(~on); ok = ndi.binary_erosion(k, iterations=8) & (far > max(1./pix, 6)); I = ndi.gaussian_filter(M, sig) - ndi.median_filter(ndi.gaussian_filter(M, sig), int(6*sig) | 1); q = (far/6).astype(int); Z = np.zeros_like(I)
    for j in range(q.max() + 1):
        n = ok & (abs(q - j) < 2)
        if n.sum() > 200: u = ok & (q == j); Z[u] = (I[u] - np.median(I[n]))/max(faint.clean(I[n]), 1e-12)
    slip = int(max(1.2/pix, 2)); Z = ndi.maximum_filter(np.clip(Z, -3, 30), 2*slip + 1); V = [m for m in E['moons'] if m['mag'] is not None and not m.get('dark') and m['mag'] < E['planet']['mag'] + 9]; best = []
    for a in range(0, 360, 1):
        z = []
        for m in V: y_, x_ = faint.Way(m, E['start'], t0, pix, a, mirror)(0.); p = int(round(y_ + c[0])), int(round(x_ + c[1])); z.append(Z[p]) if 0 <= p[0] < Z.shape[0] and 0 <= p[1] < Z.shape[1] and ok[p] else None
        best.append((sum(z)/math.sqrt(len(z)) if z else 0., len([v for v in z if v > 6])))
    if not V or max(b[0] for b in best) <= 0: return None
    v = np.array([b[0] for b in best]); i = int(v.argmax()); top = np.nonzero(v > .9*v[i])[0]; mid = math.degrees(np.angle(np.exp(1j*np.radians(top)).mean())); away = v[np.abs(wr(np.arange(360) - mid)) > 25].max(initial=0.)
    return (wr(mid), float(v[i]), float(away), best[i][1]) if v[i] > 0 else None
def need(planet, when, pix, D, seconds, lam=535e-9):          # does the direction matter?  Way of the fastest point of the disk against the finest detail: -> px, px that would show
    import derotate, ephem; g = ephem.geometry(planet, when); return g['ang_radius_arcsec']/pix*abs(math.radians(derotate.RATE[planet])/86400)*seconds, .67*lam/D/math.radians(pix/3600)
def find(A, reg, bayer, dt_, planet, when, pix, D, mirror=1, near=None, lut=None, ask_moons=True, lam=535e-9, say=print):
    """-> dict(tilt: direction of the planet's north pole, error, source) or dict(why=...); near: rough direction of the POLE (degrees clockwise from up) if the user gave one"""
    import edgering, derotate, limbsmooth as ls; gl, g = edgering.globe_of(planet, when, mirror=mirror); R = float(g['ang_radius_arcsec']/pix); lod = lam/D/math.radians(pix/3600); I, k = stacks(A, reg, bayer, lut=lut); P = I.mean((0, 1)).astype(float); P -= np.percentile(P, 3); cy, cx = [int(v) for v in ndi.center_of_mass(ndi.gaussian_filter(P, 3) > .3*np.percentile(P[::2, ::2], 99.8))]; e_ = int((2.6 if gl.rings else 1.25)*R) + 12; cut = (slice(max(cy - e_, 0), cy + e_), slice(max(cx - e_, 0), cx + e_)); I = I[(slice(None), slice(None)) + cut].copy(); P = P[cut]; t = k*dt_/1000; axis = shape(P, gl, R); T = float(t[-1] - t[0]); a = ndi.gaussian_filter(P, 2); c = ls.middle(a > .5*np.percentile(a, 99.5), R, axis or 0., gl) if not gl.rings else ndi.center_of_mass(a > .3*np.percentile(a, 99.8))
    clear = None; way = R*abs(math.radians(derotate.RATE[planet])/86400)*T; o = dict(axis=axis); say(f'north: the disk turns by {way:.1f} px during the capture' + (f'; rings or flattening: axis {axis:+.1f} degrees clockwise from up (or the other end)' if axis is not None else ''))
    if gl.rings: y, x = np.indices(P.shape); p = (*c, R); u, v = ls.sky2body(P.shape, p, axis, gl.pol); clear = gl.bare(u, v, .08) & gl.bare(u, -v, .08)          # both ends possible
    b_ = max(1, int(R//150)); h_, w_ = [v//b_*b_ for v in P.shape]; bin_ = lambda a: a[..., :h_, :w_].reshape(*a.shape[:-2], h_//b_, b_, w_//b_, b_).mean((-3, -1)); low = clear if clear is None else bin_(clear.astype(float)) > .99          # large disks: on a coarser grid
    f = lambda J: drift(bin_(J - np.percentile(J, 3)), t, [(v - (b_ - 1)/2)/b_ for v in c], R/b_, derotate.RATE[planet], g['B_earth'], max(2., .7*lod/b_), mirror, low); q = [f(I[0]), f(I[1]), f(I.mean(0))]; m, e, v = q[2]; e = max(abs(wr(q[0][0] - q[1][0]))/2, e, 2.5); good = SPEED[0] < v < SPEED[1] and all(SPEED[0]*.8 < u[2] < SPEED[1]*1.25 for u in q[:2]) and CLEAR*e/2 < 90
    say(f'   motion of the detail: north pole {m:+.1f} +- {e:.1f} degrees clockwise from up (halves of the frames {q[0][0]:+.1f} {q[1][0]:+.1f}), speed {v:.2f} x the rotation ({q[0][2]:.2f} {q[1][2]:.2f})' + (' -> clear' if good else ' -> not clear')); o.update(motion=m, motion_error=e, speed=v)
    if not good and axis is not None:          # the axis is known, only its end is asked: a much easier question.  What counts is the speed along it: about + the rotation for one end, - the rotation for the other
        s = axis if abs(wr(axis - m)) < 90 else wr(axis + 180); along = [u[2]*math.cos(math.radians(wr(u[0] - s))) for u in q]; miss = v*math.radians(e); good = all(END[0] < a < END[1] for a in along) and along[2] > 4*miss*abs(math.sin(math.radians(wr(m - s)))) + 2*abs(along[0] - along[1]) and abs(wr(m - s)) < max(30., 2*e) and e < 25
        say(f'   along the axis of the outline ({s:+.1f}): {along[2]:+.2f} x the rotation (halves {along[0]:+.2f} {along[1]:+.2f}; the other end would need -1)' + (' -> clear' if good else ' -> not clear'))
    if good and axis is not None:          # the axis of the shape is the better number, the motion says which end
        s = axis if abs(wr(axis - m)) < 90 else wr(axis + 180)
        if abs(wr(s - m)) > max(30., 3*e): good = False; say(f'   but it does not lie along the axis of the outline ({s:+.1f}): not used')
        else: m, e = s, 2. if gl.rings else 3.
    if near is not None and not (good and abs(wr(m - near)) < 60):          # the user knows it roughly: that is the start, the outline makes it sharper, a clear contradiction is told
        a = near if axis is None else axis if abs(wr(axis - near)) < 90 else wr(axis + 180); o.update(tilt=wr(a), error=20. if axis is None else 3., source='--north' if axis is None else 'outline, end as given by --north')
        if good: say(f'   WARNING: --north puts the north pole at {a:+.0f} degrees, the motion of the detail at {m:+.0f}.  Check --north and --mirrored: a mirrored picture turns the other way')
    elif good: o.update(tilt=wr(m), error=max(e, 3. if axis is not None else 10.), source='motion of the detail' + (' and outline' if axis is not None else '') + (', agrees with --north' if near is not None else ''))          # better than a rough number from the user.  Real errors: 2, 3, 17 degrees (Jupiter, Mars, Jupiter with 12 as its own estimate)
    elif gl.rings: o.update(tilt=None, error=None, source='rings: the solver sees which end is north')
    if 'source' not in o and ask_moons:
        q = moons(planet, when, A, reg, dt_, pix, mirror, say)
        if q: n, z, z2, k = q; s = wr(n - mirror*g['pole_PA']); sure = z > 7 and z > 1.35*z2; say(f'   satellites: celestial north {n:+.0f} degrees (north pole {s:+.0f}), signal/noise {z:.1f}, any other direction at most {z2:.1f}' + (' -> clear' if sure else ' -> not clear')); (o.update(tilt=s, error=3., source='satellites') if sure else None)
    if 'source' not in o: o['why'] = 'neither the motion, nor the outline, nor satellites show it'
    return o
