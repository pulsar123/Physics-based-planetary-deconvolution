"""aniso: image distortion by turbulence above the telescope (tilt anisoplanatism), from first principles.
A layer at distance h whose strength corresponds to a Fried parameter r0 displaces the image of the field point theta by the slope of its phase over the aperture seen at h*theta: best-fit
plane (Z-tilt, default; agrees with simulated frames) or mean slope (G-tilt).
Covariance of the displacements of two field points (von Karman spectrum, annular aperture):
  <u_a(0) u_b(D)> = (lam/2pi)^2 pi Int kappa Phi(kappa) q(kappa)^2 [ delta_ab J0(z) - (2 e_a e_b - delta_ab) J2(z) ] dkappa,   z = 2 pi kappa h |D|,  e = D/|D|
q: Fourier transform of the slope estimator over the annulus.  No tuning: telescope, pixel scale, layer distances; the layer strengths are learned from the frames."""
import math, numpy as np, torch
import fmfbd as fm
from scipy.special import jv
from scipy.interpolate import RectBivariateSpline
dev = 'cuda'; TILT = 'Z'
def slope(k, R, a):              # Fourier transform of the slope estimator over the annulus a < r < R, -> 2 pi k for k -> 0
    if TILT == 'G': return 2*(R*jv(1, 2*math.pi*k*R) - a*jv(1, 2*math.pi*k*a))/(R*R - a*a)
    return (R*R*jv(2, 2*math.pi*k*R) - a*a*jv(2, 2*math.pi*k*a))/k/(math.pi*(R**4 - a**4)/4)
class Layer:
    """displacement covariance (px^2) of one layer at distance h (m) for r0 = 1 m at 500 nm, as functions of the separation in px"""
    def __init__(self, D, eps, pix, h, L0=20.0, smax=700.0, ns=701, blur=0.0):
        p = math.radians(pix/3600); R, a = D/2, D*eps/2; k = np.geomspace(1e-4, 60/D, 6000); Phi = 0.023*(k*k + 1/L0**2)**(-11/6); q = slope(k, R, a); c = (500e-9/(2*math.pi)/p)**2*math.pi
        s = np.linspace(0, smax, ns); w = np.gradient(np.log(k))*k*k*Phi*q*q*c*(np.exp(-(2*math.pi*k*blur)**2) if blur else 1.0); z = 2*math.pi*k[None]*h*p*s[:, None]; z, wt = torch.as_tensor(z, device=dev), torch.as_tensor(w, device=dev); j0 = torch.special.bessel_j0(z); j2 = torch.where(z > 1e-3, 2*torch.special.bessel_j1(z)/z.clamp(min=1e-9) - j0, z*z/8); self.s, self.c0, self.c2, self.h = s, (j0 @ wt).cpu().numpy(), (j2 @ wt).cpu().numpy(), h
    def matrix(self, y, x):      # (2 n, 2 n) covariance of (u_y at all points, u_x at all points)
        dy, dx = y[:, None] - y[None], x[:, None] - x[None]; r = np.hypot(dy, dx); a, b = np.interp(r, self.s, self.c0), np.interp(r, self.s, self.c2); r = np.maximum(r, 1e-9); ey, ex = dy/r, dx/r; return np.block([[a - (2*ey*ey - 1)*b, -2*ey*ex*b], [-2*ey*ex*b, a - (2*ex*ex - 1)*b]])
class LayerWarp:
    """displacement field of every frame for the engine (same interface as fmfbd.Warp): image motion of the whole field (free, sg px) + the differential field of one turbulent
    layer at distance h.  Vector modes (u_y and u_x together: the field is nearly curl-free), prior variances av = r0^(-5/3) for the layer, 1 for the common shift"""
    def __init__(self, g, D, eps, pix, h=5000.0, sg=3.0, L0=20.0, tol=1.5e-3, cell=16):
        self.g, self.h, self.sg = g, h, sg; self.prad = math.radians(pix/3600); self.Cy, self.Cx = g.H//cell + 1 + (g.H % cell > 0), g.W//cell + 1 + (g.W % cell > 0); st = int(np.clip(.2*D/h/self.prad/cell, 1, 6))          # the field is smooth over D/h (seen from the telescope): a large telescope or fine pixels need only every st-th node (memory and time grow with the 2nd and 3rd power of their number), the others follow by cubic splines
        cy, cx = [q if st == 1 else -(-(q - 1)//st) + 1 for q in (self.Cy, self.Cx)]; y, x = [q.reshape(-1).astype(float)*cell*st for q in np.meshgrid(np.arange(cy), np.arange(cx), indexing='ij')]; n = len(y); self.layer = Layer(D, eps, pix, h, L0, smax=math.hypot(g.H, g.W) + 40 + 2*cell*st); K = self.layer.matrix(y, x)
        c = np.zeros((2*n, 2)); c[:n, 0] = c[n:, 1] = 1/math.sqrt(n); Q = np.eye(2*n) - c @ c.T; w, V = np.linalg.eigh(Q @ K @ Q); o = np.argsort(-w); w, V = w[o], V[:, o]; k = int((w > tol*w[0]).sum()); B = np.concatenate([(c*math.sqrt(n)*sg).T, (V[:, :k]*np.sqrt(w[:k])).T]);
        if st > 1: q = [np.arange(v)*cell*st for v in (cy, cx)]; f = [np.arange(v)*cell for v in (self.Cy, self.Cx)]; B = np.stack([np.concatenate([RectBivariateSpline(*q, v.reshape(cy, cx), kx=min(3, cy - 1), ky=min(3, cx - 1))(*f).reshape(-1) for v in (b[:n], b[n:])]) for b in B])
        self.lost = float((w[k:].clip(min=0).sum())/w.clip(min=0).sum()); self.K = k + 2; self.nc = 2
        self.B = torch.as_tensor(B, device=dev, dtype=torch.float32).contiguous(); b = self.B.view(self.K, 2, self.Cy, self.Cx); mid = (b[:, :, 1:, 1:] + b[:, :, :-1, 1:] + b[:, :, 1:, :-1] + b[:, :, :-1, :-1])/4; self.Fy, self.Fx = mid[:, 0].reshape(self.K, -1), mid[:, 1].reshape(self.K, -1); self.iu = torch.triu_indices(self.K, self.K, device=dev); i, j = self.iu; pr = lambda a, b_: (a[i]*b_[j]).T.contiguous()
        self.Pyy, self.Pyx, self.Pxx = pr(self.Fy, self.Fy), pr(self.Fy, self.Fx) + pr(self.Fx, self.Fy), pr(self.Fx, self.Fx); self.sum2 = (self.B[2:].view(k, 2, -1)**2).mean((1, 2)); self.cell, self.sep = cell, 80.0
    def apart(self, img, orders, D, L0=20.0, n=6000):
        """share of the layer's aberrations (by radial order) that differs from point to point of the target.  The rest is common to the whole target: it belongs to the wavefront of the frame.
        Zernike modes seen through two pupils at a distance s (von Karman spectrum): correlation = Int k Phi(k) [J_{n+1}(pi k D)/(pi k D)]^2 J0(2 pi k s) dk / the same with s = 0"""
        a = (img - torch.quantile(img.reshape(-1)[::5].float(), 0.3)).clamp(min=0); a = a*(a > 0.4*torch.quantile(a.reshape(-1)[::3].float(), 0.995)); W = a.shape[1]; gen = torch.Generator(device=dev); gen.manual_seed(1); i = torch.multinomial(a.reshape(-1).float(), 2*n, replacement=True, generator=gen).view(2, n); d = (torch.hypot((i[0] // W - i[1] // W).float(), (i[0] % W - i[1] % W).float())*self.prad*self.h).cpu().numpy()
        k = np.geomspace(1e-2, 60/D, 3000); w = np.gradient(np.log(k))*k*k*(k*k + 1/L0**2)**(-11/6); s = np.linspace(0, max(d.max(), 1e-3), 60); J = jv(0, 2*math.pi*k[None]*s[:, None]); o = {}
        for q in orders: f = w*(jv(q + 1, math.pi*k*D)/(math.pi*k*D))**2; r = (J*f).sum(1)/f.sum(); o[q] = float(np.clip(1 - np.interp(d, s, r).mean(), 0.0, 1.0))
        return o
    def weigh(self, img):            # img (H, W): mean frame.  What counts is the displacement relative to the mean displacement of the target, where the target is: a small one is distorted less
        a = (img - torch.quantile(img.reshape(-1)[::5].float(), 0.3)).clamp(min=0).double(); a = a*(a > 0.02*a.max()); H, W = a.shape; y, x = [torch.arange(q, device=dev, dtype=torch.float64) for q in (H, W)]; w = torch.zeros(self.Cy*self.Cx, device=dev, dtype=torch.float64); fy, fx = y/self.cell, x/self.cell; iy, ix = fy.floor().long().clamp(max=self.Cy - 2), fx.floor().long().clamp(max=self.Cx - 2); fy, fx = fy - iy, fx - ix
        for j, u in ((0, 1 - fy), (1, fy)):
            for i, v in ((0, 1 - fx), (1, fx)): w.index_add_(0, ((iy + j)[:, None]*self.Cx + (ix + i)[None]).reshape(-1), (a*u[:, None]*v[None]).reshape(-1))
        w = w/w.sum(); b = self.B[2:].view(self.K - 2, 2, -1).double(); m = (b*w).sum(2, keepdim=True); self.sum2 = ((b - m)**2*w).sum(2).mean(1).float(); s = a.sum(); my, mx = (a.sum(1)*y).sum()/s, (a.sum(0)*x).sum()/s; self.sep = float(torch.sqrt((a.sum(1)*(y - my)**2).sum()/s + (a.sum(0)*(x - mx)**2).sum()/s)); return self.sep
    def av0(self, r0): return torch.cat([torch.ones(2, device=dev), torch.full((self.K - 2,), r0**(-5/3), device=dev)])
    def r0(self, av): return float(av[2:].mean())**(-3/5)
    def learn(self, a, av, relax=2.0): q = float((a[:, 2:]**2/av[2:]).mean()); n = av.clone(); n[2:] = n[2:]*min(max(q, 0.7), 1.4)**relax; return n      # one strength for all modes (over-relaxed EM)
    def strength(self, S, a, am, av, span=1.6, n=9, lim=0.12, start=None, nf=1, sg=0.5):
        """maximum-likelihood strength of the layer: the displacement fields of the frames are integrated out (Gaussian around the coefficients a, where the sums S were taken); am: mean field, geometry of
        the object, not turbulence.  Replaces the slow EM step of learn().  start: value found by the start stage, known to a factor exp(+-sg) in strength (counts like one piece of evidence against
        that of all nf frames)"""
        H, gr = self.normal(S); b = torch.einsum('nij,nj->ni', H, a - am) - gr; r = self.r0(av); q = np.geomspace(1/span, span, n); e = []
        for f in q: d = self.av0(r*f).sqrt(); M = H*d[None, :, None]*d[None, None] + torch.eye(self.K, device=dev); L = fm.chol(M); y = torch.linalg.solve_triangular(L, (b*d)[..., None], upper=False)[..., 0]; e.append(float((0.5*(y**2).sum(1, dtype=torch.float64) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1, dtype=torch.float64)).mean()) - (0.5*(5/3*math.log(r*f/start)/sg)**2/nf if start else 0.0))
        i = int(np.clip(np.argmax(e), 1, n - 2)); l = np.log(q); c = np.polyfit(l[i - 1:i + 2] - l[i], np.array(e[i - 1:i + 2]) - e[i], 2); x = l[i] + (np.clip(-c[1]/(2*c[0]), l[i - 1] - l[i], l[i + 1] - l[i]) if c[0] < 0 else 0.0); return self.av0(r*math.exp(float(np.clip(x, -lim, lim))))
    def rms(self, av): return float((self.sum2*av[2:]).sum().sqrt())           # differential displacement, px per axis
    def field(self, a, r): return ((a @ self.B).view(-1, 2, self.Cy, self.Cx) + r[:, :, None, None]).permute(0, 2, 3, 1).contiguous()
    def normal(self, S):         # normal matrix and gradient of the likelihood in the mode coefficients from the kernel's sums per cell
        n = len(S); S = S.view(n, -1, 6); h = S[..., 0] @ self.Pyy + S[..., 1] @ self.Pyx + S[..., 2] @ self.Pxx; H = torch.zeros(n, self.K, self.K, device=dev); i, j = self.iu; H[:, i, j] = h; H[:, j, i] = h; return H, S[..., 3] @ self.Fy.T + S[..., 4] @ self.Fx.T
    def step(self, S, a, iv=1.0):
        H, gr = self.normal(S); H.diagonal(dim1=1, dim2=2).add_(iv); L, _ = torch.linalg.cholesky_ex(H); st = torch.cholesky_solve((gr + a*iv)[..., None], L)[..., 0]; mx = ((st @ self.B).abs().amax(1, keepdim=True)/4.0).clamp(min=1.0); return a - st/mx, L          # at most 4 px per step
    def evidence(self, S, a, r0s):   # log marginal likelihood per frame of the displacement field for layer strengths r0s (relative), from the sums S taken at the coefficients a
        H, gr = self.normal(S); b = torch.einsum('nij,nj->ni', H, a) - gr; out = []
        for r in r0s: d = self.av0(r).sqrt(); M = H*d[None, :, None]*d[None, None] + torch.eye(self.K, device=dev); L = fm.chol(M); y = torch.linalg.solve_triangular(L, (b*d)[..., None], upper=False)[..., 0]; out.append(float((0.5*(y**2).sum(1, dtype=torch.float64) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1, dtype=torch.float64)).mean()))
        return out
def averaging(layer, D, eps, pix, path, sep=80.0, L0=20.0, n=160):
    """variance of the exposure-averaged differential displacement of two points `sep` px apart relative to a snapshot, when the layer moves by `path` (m) during the exposure (mean over directions)"""
    p = math.radians(pix/3600); k = np.geomspace(1e-3, 30/D, n); t = (np.arange(24) + 0.5)*math.pi/24; R, a = D/2, D*eps/2; q = slope(k, R, a); P = 0.023*(k*k + 1/L0**2)**(-11/6)*q*q*k*k; s = layer.h*p*sep; num = den = 0
    for w in np.arange(0, math.pi, math.pi/6): f = P[:, None]*(1 - np.cos(2*math.pi*k[:, None]*s*np.cos(t[None]))); den += f.sum(); num += (f*np.sinc(k[:, None]*path*np.cos(t[None] - w))**2).sum()
    return num/den
def fit_wind(layer, D, eps, pix, texp, theta, sep=80.0, v0=12.0, sv=0.6, st=0.2, r00=0.20, s0=0.7):
    """total layer strength r0^(-5/3) and wind speed from the strengths theta that captures with exposures texp (s) resolve; one exposure only: wind v0 (m/s).
    sv: spread of ln(wind) known in advance, st: error of ln(theta) (seeing changes between the captures, fit errors): small differences between captures must not run away into a huge wind.
    r00, s0: typical layer (Fried parameter, spread of ln strength), decides where a long exposure has averaged the motion away and the extrapolation says little.  sep: size of the target (rms, px)"""
    texp, theta = np.asarray(texp, float), np.asarray(theta, float); best = None
    for v in ([v0] if np.ptp(texp) < 0.3*texp.max() else np.geomspace(3, 60, 25)):
        g_ = np.array([averaging(layer, D, eps, pix, v*t, sep) for t in texp]); l = np.log(np.maximum(theta, 1e-3)/g_); w = 1/(st**2 + (sv*np.log(g_))**2/4); m = (float((w*l).sum()) - 5/3*math.log(r00)/s0**2)/(float(w.sum()) + 1/s0**2); th = math.exp(m); e = float((w*(l - m)**2).sum()) + ((m + 5/3*math.log(r00))/s0)**2 + (math.log(v/v0)/sv)**2
        if best is None or e < best[0]: best = (e, th, v, g_)
    return best[1:]
if __name__ == '__main__':
    for h in (500, 1000, 2000, 4000, 8000, 14000): L = Layer(0.2, 0.465, 0.1054, h); v = L.c0*0.05**(-5/3); print(f'h {h:6d} m: sd per axis at r0 = 5 cm {math.sqrt(v[0]):.2f} px;  sd of the difference along the separation, r0 = 10 cm: ' + ' '.join(f'{s:.0f} px {math.sqrt(2*0.1**(-5/3)*max(0, L.c0[0] - (L.c0[int(s)] - L.c2[int(s)]))):.2f}' for s in (10, 20, 40, 80, 160, 320)))
