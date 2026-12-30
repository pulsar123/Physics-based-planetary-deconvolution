"""ringsize: image scale of a capture of Saturn, measured on its rings (newtarget.py --planet saturn --pix auto, or without --pix).
Globe and rings are drawn from the ephemeris (geometry only: flattening, tilt, shadow of the globe on the rings, shadow of the rings on the globe, edges of the C, B and A ring and of the Cassini division) and compared with the mean picture.
Free: radius of the globe in px, centre, direction, blur; and the brightness of the globe (fall-off, belts), of the parts of the rings and of the sky, which come from the picture alone.  Nothing of the drawing goes into any result.
scale(img, globe) -> (equatorial radius px, direction of the axis, misfit %, its own error %) or None.  The error: the two halves of the picture (left and right along the rings) fitted on their own"""
import math, numpy as np
from scipy import ndimage as ndi, optimize as opt
import limbsmooth as ls
EDGES = ((1.239, 1.526), (1.526, 1.65), (1.65, 1.80), (1.80, 1.951), (1.951, 2.027), (2.027, 2.2694)); LIGHT = (.85, .3, .1, .1, .8, .5); BELTS = 9          # C, B (three parts), Cassini, A in equatorial radii (74658, 91975, 117570, 122170, 136775 km / 60268)
def drawn(gl, shape, cy, cx, R, tilt, fwhm, over=2):          # one picture per region, blurred like a long exposure through the air
    H, W = shape; y, x = np.mgrid[:H*over, :W*over]; y, x = (y + .5)/over - .5, (x + .5)/over - .5; t = math.radians(tilt); dx, dy = (x - cx)/R, (y - cy)/R; u, v = dx*math.cos(t) + dy*math.sin(t), dx*math.sin(t) - dy*math.cos(t)
    a, b, z, on = gl.body(u, v); rr, near, dark = gl.plane(u, v); mu = np.sqrt(np.clip(1 - u*u - (v/gl.pol)**2, 0, 1)); m0 = np.clip(gl.sun(u, v), 0, 1); S = np.array([math.cos(gl.Bs)*math.cos(gl.dl), math.cos(gl.Bs)*math.sin(gl.dl), math.sin(gl.Bs)]); q = -z/S[2] if abs(S[2]) > 1e-4 else 0*z; r = np.hypot(a + q*S[0], b + q*S[1]); light = np.ones_like(u)
    for (lo, hi), g in zip(EDGES, LIGHT): light = np.where((q > 0) & (r > lo) & (r < hi), g, light)          # light let through by the rings: rough, a narrow band
    globe = on & ~(near & (rr > EDGES[1][0]) & (rr < EDGES[-1][1])); la = (np.arcsin(np.clip(z/np.maximum(np.sqrt(a*a + b*b + z*z), 1e-9), -1, 1))/math.pi + .5)*(BELTS - 1); mm = np.maximum(mu*m0, 1e-6); L = [np.where(globe, np.clip(1 - abs(la - j), 0, 1)*mm**k*light, 0) for k in (.1, .6) for j in range(BELTS)] + [np.where((rr > lo) & (rr < hi) & ~dark & (near | ~on), 1., 0.) for lo, hi in EDGES]
    L = np.stack(L).astype(np.float32).reshape(len(L), H, over, W, over).mean((2, 4)); f = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]); return np.fft.irfft2(np.fft.rfft2(L)*np.exp(-3.44*(f*abs(fwhm)/.98)**(5/3)), s=(H, W))
N = 2*BELTS + len(EDGES)
def fit(img, gl, p, w=None, n=40):
    w = np.ones(img.shape) if w is None else w
    def res(p, full=False):
        M = np.concatenate([drawn(gl, img.shape, p[0], p[1], p[2], p[3], p[4]).reshape(N, -1), np.ones((1, img.size))]).T*w.reshape(-1, 1); A = np.vstack([M, 1e-3*np.linalg.norm(M, axis=0).max()*np.eye(N + 1)]); c = opt.nnls(A, np.r_[(img*w).ravel(), np.zeros(N + 1)])[0]; e = M @ c - (img*w).ravel(); return e if not full else (e, c)
    o = opt.least_squares(res, p, x_scale=(.5, .5, 1., 1., 1.), diff_step=3e-3, max_nfev=n); return o.x, res(o.x, True)
def scale(img, gl, say=None):
    a = img - np.median(img[:12]); top = np.percentile(ndi.gaussian_filter(a, 2), 99.9); l, n = ndi.label(ndi.gaussian_filter(a, 2) > .12*top)
    if n == 0: return None
    m = l == 1 + np.argmax(ndi.sum(a, l, range(1, n + 1))); cy, cx = ndi.center_of_mass(ndi.gaussian_filter(a, 2)*m); t = ls.axis(ndi.gaussian_filter(a, 1.5)*m); ext = np.nonzero(m); r = np.hypot(ext[0] - cy, ext[1] - cx).max()
    if r > .5*max(img.shape): return None
    q = int(max(1, r//70)); e = int(1.25*r); y0, x0 = max(int(cy) - e, 0), max(int(cx) - e, 0); c = a[y0:int(cy) + e, x0:int(cx) + e]; H, W = [v//q*q for v in c.shape]; c = c[:H, :W].reshape(H//q, q, W//q, q).mean((1, 3))/top; best = None
    for end in (0, 180):          # which end of the axis is north: both tried
        p, (e_, b) = fit(c, gl, [(cy - y0 - (q - 1)/2)/q, (cx - x0 - (q - 1)/2)/q, r/q/2.35, t + end, .06*r/q])
        if best is None or e_ @ e_ < best[0]: best = (e_ @ e_, p, b)
    p, b = best[1:]; mis = 100*math.sqrt(best[0]/c.size)/max(c.max(), 1e-9); y, x = np.mgrid[:c.shape[0], :c.shape[1]]; side = (x - p[1])*math.cos(math.radians(p[3])) + (y - p[0])*math.sin(math.radians(p[3])); R = [fit(c, gl, p, (s*side > 0).astype(float), 12)[0][2] for s in (1, -1)]
    if say: say(f'   rings and globe drawn on the mean picture: brightness against the brightest place: C ring {b[N - 6]:.2f}, B {b[N - 5]:.2f} {b[N - 4]:.2f} {b[N - 3]:.2f}, division {b[N - 2]:.2f}, A {b[N - 1]:.2f}; blur {abs(p[4])*q:.1f} px; radius from the two halves {R[0]*q:.2f} {R[1]*q:.2f} px')
    return float(p[2]*q), float((p[3] + 180) % 360 - 180), float(mis), float(100*abs(R[0] - R[1])/2/p[2])
def sharp(P, gl, p, R, tilt, fwhm):          # the same on a sharp picture: size / size expected, and its error (from the two halves); starts at the known place
    e = int(2.5*R); y0, x0 = max(int(p[0]) - e, 0), max(int(p[1]) - e, 0); a = P[y0:int(p[0]) + e, x0:int(p[1]) + e]; q = max(1, int(R//45)); H, W = [v//q*q for v in a.shape]; c = a[:H, :W].reshape(H//q, q, W//q, q).mean((1, 3)); c = c/np.percentile(c, 99.8); z = [(p[0] - y0 - (q - 1)/2)/q, (p[1] - x0 - (q - 1)/2)/q, R/q, tilt, fwhm/q]
    z, (r, b) = fit(c, gl, z, n=15); y, x = np.mgrid[:c.shape[0], :c.shape[1]]; side = (x - z[1])*math.cos(math.radians(z[3])) + (y - z[0])*math.sin(math.radians(z[3])); k = [fit(c, gl, z, (s*side > 0).astype(float), 8)[0][2]*q/R for s in (1, -1)]
    return float(z[2]*q/R), float(abs(k[0] - k[1])/2), float(100*r.std()/max(c.max(), 1e-9)), float(z[3])
