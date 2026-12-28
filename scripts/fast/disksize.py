"""disksize: does a pixel scale fit the size of a planet's disk in the mean picture?  The mean picture is blurred by the air (several px to a third of the disk) and planets are darker towards the limb, so the half-brightness
line alone lies up to 10 % inside the true limb.  Here the areas above several levels (this forgives flattening, direction and a slim phase) are compared with those of a drawn globe: fall-off mu^k and blur free, radius given.
scale(img, flat, phase) -> the radius itself, when the scale of the picture is not known (newtarget.py without --pix)
check(img, R, flat, phase) -> (error of the areas' radii with the given radius, %; with the best of the radii SIZES x R, %; its factor).  Not for disks smaller than about 7 lambda/D: there the blur hides the size (Uranus, Neptune)
Tested: simulated Jupiter and Mars (error .2-.3 % at the true size, 1-9 % at sizes wrong by 5-10 %).  img: mean picture, R: equatorial radius expected (px)"""
import math, numpy as np
from scipy import ndimage as ndi, optimize as opt
LEV = np.array([.12, .2, .3, .4, .5, .6, .7]); SIZES = (.8, .85, .9, .93, .96, 1., 1.04, 1.07, 1.1, 1.15, 1.2)
def radii(a, top): return np.sqrt([max((a > l*top).sum(), 1)/math.pi for l in LEV])
def drawn(R, k, s, ph=0., n=96):          # radii of a drawn globe, lit from the side by the phase angle ph (radians), computed on a grid of its own (n px across the radius + room)
    z = 40./R; N = 2*n; y, x = np.mgrid[:N, :N] - n + .5; m = np.sqrt(np.clip(1 - (x*x + y*y)/1600., 0, 1)); I = (m*np.clip(m*math.cos(ph) + x/40.*math.sin(ph)*(m > 0), 0, 1))**(k/2); f = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None]); b = np.fft.irfft2(np.fft.rfft2(I)*np.exp(-3.44*(f*s*z/.98)**(5/3)), s=(N, N)); return radii(b, np.percentile(b[I > .75], 50))/z
def scale(img, flat=0., ph=0.):             # equatorial radius (px) that fits best, nothing known about the size, and its misfit (%)
    q = levels(img, flat)
    if q is None: return None
    r = q[4]; v = [(fit(q, r*m, ph), m) for m in np.arange(.9, 1.32, .04)]; m = min(v)[1]; o = opt.minimize_scalar(lambda m: fit(q, r*m, ph), bounds=(m - .04, m + .04), method='bounded', options=dict(xatol=3e-4)); return r*float(o.x), float(o.fun)
def fit(r, R, ph=0.):                       # misfit (%) of the areas' radii r with a globe of radius R, fall-off and blur free
    f = lambda p: (drawn(R, np.clip(p[0], .3, 1.3), abs(p[1])*r[4], ph) - r)/r[4]; g = [opt.least_squares(f, (k, .3), diff_step=.03, max_nfev=25) for k in (.6, 1.)]; return 100*math.sqrt(2*min(q.cost for q in g)/len(LEV))
def check(img, R, flat=0., ph=0.):
    r = levels(img, flat)
    if r is None: return None
    v = [fit(r, R*q, ph) for q in SIZES]; i = int(np.argmin(v)); return fit(r, R, ph), v[i], SIZES[i]
def levels(img, flat=0.):            # radii of the areas above the levels LEV, as if the globe were round
    a = ndi.gaussian_filter(img, 1.); a = a - np.percentile(a, 5); l, n = ndi.label(a > .1*np.percentile(a, 99.9))
    if n == 0: return None
    a = np.where(ndi.binary_dilation(l == 1 + np.argmax(ndi.sum(a, l, range(1, n + 1))), iterations=3), a, 0); m = a > .5*np.percentile(a[a > 0], 95); d = ndi.distance_transform_edt(m); return radii(a, np.median(a[d > .34*d.max()]))/math.sqrt(1 - flat)
