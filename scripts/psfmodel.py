"""Physical PSF model (all in the Fourier domain, array coordinates x right, y DOWN).
OTF = Diffraction_c(k) * Pixel(k) * Debayer_c(k) * Core(sig1,sig2,theta) * [ (1-h-f) + h*Halo(a_h) + f*Wing ]
 Diffraction: annular pupil (obstruction eps), polychromatic over the channel band, D=200 mm, scale PIX arcsec/px.
 Halo: Moffat beta=3/2 profile, whose 2-D OTF is exp(-2 pi a k).
 Wing (asymmetric), two shapes:
   'blob': Moffat(3/2, a_w) displaced by d toward angle th_w
   'exp' : Moffat(3/2, a_w) convolved with a one-sided exponential of mean length lam toward th_w
 Angles th are given in the y-UP convention (0 = +x, 90 = up) for reporting; internally converted."""
import numpy as np, cv2
D_M, EPS, PIX = 0.200, 0.45, 0.1054
BANDS = {0: (620., 45.), 1: (535., 45.), 2: (465., 40.)}    # R,G,B: centre, sigma (nm), truncated to 400-690 nm
_H = {}
def annular_mtf_table(eps=EPS, n=1024):
    eps = round(float(eps), 4)
    if eps in _H: return _H[eps]
    y, x = (np.indices((n, n)) - n/2)/(n/8)   # pupil radius = n/8 px -> cutoff at n/4 (diameter)
    r = np.hypot(x, y); P = ((r <= 1) & (r >= eps)).astype(float)
    A = np.real(np.fft.ifft2(np.abs(np.fft.fft2(P))**2)); A = np.fft.fftshift(A)/A.max()
    prof = A[n//2, n//2:n//2 + n//4 + 1]; nu = np.arange(len(prof))/(n/4)
    _H[eps] = (nu, prof); return _H[eps]
def diffraction_otf(kr, ch, pix=PIX, eps=EPS):
    if abs(eps - round(eps*20)/20) > 1e-9:         # linear interpolation between tabulated obstructions (smooth in eps)
        e0 = np.floor(eps*20)/20; t = (eps - e0)*20
        return (1 - t)*diffraction_otf(kr, ch, pix, e0) + t*diffraction_otf(kr, ch, pix, e0 + 0.05)
    nu_t, h_t = annular_mtf_table(eps); lam = np.linspace(400, 690, 30)
    c, s = BANDS[ch]; w = np.exp(-0.5*((lam - c)/s)**2); w /= w.sum()
    out = np.zeros_like(kr)
    for l, wi in zip(lam, w):
        kc = D_M*np.radians(pix/3600)/(l*1e-9)        # cutoff in cycles/px
        out += wi*np.interp(kr/kc, nu_t, h_t, right=0.0)
    return out
def band_taper(kr, ch, pix=PIX):
    """Smooth spectral window for output targets (own design): 1 below f1 kc, cos^2 roll-off to 0 at f2 kc, kc = D / lambda_centre of the
    channel in cycles/px (G: 0.191).  A target that still passes 20-30% at the diffraction cutoff cuts the restored spectrum off sharply
    there and every edge rings with the cutoff period (~5 px); this window removes that Gibbs ringing.  env TAPER=f1,f2 (0.6,1.1)."""
    import os
    f1, f2 = [float(v) for v in os.environ.get('TAPER', '0.6,1.1').split(',')]
    kc = D_M*np.radians(pix/3600)/(BANDS[ch][0]*1e-9); u = np.clip((kr - f1*kc)/((f2 - f1)*kc), 0, 1)
    return np.cos(0.5*np.pi*u)**2
def target_otf(t, kr, ch, boxn, eps=EPS):
    """Output targets: 'T' diffraction OTF, 'G<fwhm>' Gaussian, 'G<fwhm>w' Gaussian x band_taper (no cutoff ringing); all x pixel box.
    'G<fwhm>wG': the same Gaussian with the G channel's taper whatever ch is (B rendered with exactly G's transfer: no colour fringes;
    not for R, whose diffraction cutoff lies inside G's taper)."""
    if t == 'T': return diffraction_otf(kr, ch, eps=eps)*boxn
    tch = 1 if t.endswith('wG') else ch; t = t[:-1] if t.endswith('wG') else t
    w = t.endswith('w'); g = np.exp(-2*np.pi**2*(float(t[1:].rstrip('w'))/2.3548)**2*kr**2)*boxn
    return g*band_taper(kr, tch) if w else g
_DB = {}
def debayer_kernel(ch, n=16):
    """dither-averaged impulse response of OpenCV bilinear debayer (GRBG -> COLOR_BayerGB2RGB) for channel ch (0=R,1=G,2=B)"""
    if ch in _DB: return _DB[ch]
    K = np.zeros((n, n))
    for py in range(2):
        for px in range(2):
            raw = np.zeros((n, n), np.float32); y0, x0 = n//2 + py, n//2 + px; raw[y0, x0] = 1
            rgb = cv2.cvtColor((raw*1000).astype(np.uint16), cv2.COLOR_BayerGB2RGB).astype(float)/1000
            K += np.roll(np.roll(rgb[..., ch], -py, 0), -px, 1)
    K /= 4; _DB[ch] = K; return K
def debayer_otf(kx, ky, ch):
    K = debayer_kernel(ch); n = K.shape[0]; yy, xx = np.indices(K.shape) - n//2
    out = np.zeros(kx.shape, complex)
    for (y, x), v in np.ndenumerate(K):
        if v != 0: out += v*np.exp(-2j*np.pi*(kx*(x - n//2) + ky*(y - n//2)))
    return out.real if np.allclose(out.imag, 0, atol=1e-9) else out
def grids(shape):
    ky = np.fft.fftfreq(shape[0])[:, None]*np.ones(shape); kx = np.fft.fftfreq(shape[1])[None, :]*np.ones(shape)
    return kx, ky
PNAMES = ['l11', 'l21', 'l22', 'h', 'ah', 'f', 'aw', 'wx', 'wy']
# core covariance (array coords, y down) = L L^T with L = [[l11,0],[l21,l22]]; wing vector (wx,wy) in array coords (px)
def otf(p, kx, ky, ch, wing='blob', stack='debayer', static=None, beta=2.0):
    l11, l21, l22, h, ah, f, aw, wx, wy = p
    kr = np.hypot(kx, ky)
    if static is None:
        static = diffraction_otf(kr, ch)*np.sinc(kx)*np.sinc(ky)
        if stack == 'debayer': static = static*debayer_otf(kx, ky, ch)
    sxx, sxy, syy = l11**2, l11*l21, l21**2 + l22**2
    q = 2*np.pi**2*np.maximum(sxx*kx**2 + 2*sxy*kx*ky + syy*ky**2, 0)
    core = np.exp(-q) if beta == 2.0 else np.exp(-q**(beta/2))      # beta<2: heavier-tailed (Kolmogorov 5/3, Moffat-like ~1)
    halo = np.exp(-2*np.pi*ah*kr); kd = kx*wx + ky*wy
    if wing == 'blob': W = np.exp(-2*np.pi*aw*kr)*np.exp(-2j*np.pi*kd)
    else: W = np.exp(-2*np.pi*aw*kr)/(1 + 2j*np.pi*kd)
    return static*core*((1 - h - f) + h*halo + f*W)
def describe(p):
    """human-readable: core sigmas/angle (y-up), wing length and direction (y-up)"""
    l11, l21, l22, h, ah, f, aw, wx, wy = p
    C = np.array([[l11**2, l11*l21], [l11*l21, l21**2 + l22**2]]); w, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(-V[1, 1], V[0, 1])) % 180
    return dict(core_major=np.sqrt(w[1]), core_minor=np.sqrt(w[0]), core_angle=ang, halo_frac=h, halo_a=ah,
                wing_frac=f, wing_a=aw, wing_len=np.hypot(wx, wy), wing_dir=np.degrees(np.arctan2(-wy, wx)) % 360)
def psf_image(p, ch, size=129, wing='blob', stack='debayer'):
    kx, ky = grids((size, size)); P = np.real(np.fft.ifft2(otf(p, kx, ky, ch, wing, stack)))
    return np.fft.fftshift(P)
