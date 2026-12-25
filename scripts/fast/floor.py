"""The darkest true shadow as a ruler for the blur.  Nothing in the picture can be darker than a deep shadow (light scattered in the air and the telescope; for a planet: the sky, 0).  A blur that is too wide
cannot explain the stack without going below: the misfit with the limit is larger than without it.  excess() measures this, narrow() finds the smallest change of the blur that removes it.
  p = (turbulence exponent: relative change, blur by motion yy, xx, yx [px^2])"""
import copy, math, numpy as np, torch, fullframe as ff
from scipy import ndimage as ndi
dev = 'cuda'
def level(G, ok, width=40):          # G: stack of one colour (offset removed), ok: valid area -> level of the deepest wide shadow
    s = ndi.uniform_filter(np.where(ok, G, G[ok].max()).astype(np.float32), width); return float(s[ok].min())
class Patch:
    def __init__(s, y, spec, floor, lam=.16, beta=4., eps=None, edge=24, ref=None):          # y (2, H, W) halves;  ref: the blur whose turbulence exponent is the unit of p[0] (default: spec)
        s.y = torch.as_tensor(np.ascontiguousarray(y), device=dev).float() - floor; s.nv = ff.noisevar((s.y[0] - s.y[1])/2); s.y = s.y.mean(0); s.H, s.W = s.y.shape; s.M = torch.ones(s.H, s.W, device=dev); s.M[:edge] = s.M[-edge:] = 0; s.M[:, :edge] = s.M[:, -edge:] = 0; s.b = ff.Blur(s.H, s.W, spec); s.T0 = s.b.T.clone(); s.E = s.b.E if ref is None else ff.Blur(s.H, s.W, ref).E; s.lam, s.beta, s.eps = lam, beta, eps or .018*float(s.y.median() + floor)
        ky, kx = np.meshgrid(np.fft.fftfreq(s.H), np.fft.rfftfreq(s.W), indexing='ij'); s.q = [torch.as_tensor(v, device=dev).float() for v in (-2*np.pi**2*ky**2, -2*np.pi**2*kx**2, -4*np.pi**2*ky*kx)]
    def picture(s, p, pos, x0=None, outer=5, its=60): s.b.T = s.T0*torch.exp(-s.E*p[0] + sum(a*b for a, b in zip(s.q, p[1:]))); return ff.solve([(s.y[None], s.M, [s.b], [s.nv])], s.lam, s.beta, s.eps, [1.], outer=outer, its=its, x0=x0, pos=pos)
    def misfit(s, x): return float(((s.M*(s.y - s.b(x)[0]))[40:-40, 40:-40]**2).sum()/s.nv)
    def excess(s, p, outer=5, its=60, more=3):          # both go on from the same picture for the same number of steps: a fair comparison
        a = s.picture(p, False, outer=outer, its=its); f = s.picture(p, False, x0=a, outer=more, its=its); l = s.picture(p, True, x0=a, outer=more, its=its); return s.misfit(l) - s.misfit(f), f
def survey(Y, spec, ok, floor, qs=(0., -.1, -.2, -.3), h=480, w=512, log=print, **k):
    """the ruler on a grid of patches over the whole frame -> list of (y, x, misfit caused by the limit for every relative change of the turbulence exponent)"""
    H, W = Y.shape[-2:]; out = []
    for y in np.linspace(0, H - h, max(2, round((H - h)/(.85*h)) + 1)).astype(int)//2*2:
        for x in np.linspace(0, W - w, max(2, round((W - w)/(.85*w)) + 1)).astype(int)//2*2:
            if ok[y:y+h:16, x:x+w:16].mean() < .999: continue
            P = Patch(Y[:, y:y+h, x:x+w], spec, floor, **k); e = []
            for q in qs:
                e.append(P.excess((q, 0, 0, 0))[0])
                if e[0] < 300: break          # no deep shadow beside something bright here: the patch says nothing
            out.append((int(y), int(x), e + [np.nan]*(len(qs) - len(e)))); del P
    return out
def zero(e, qs, tol=100.):          # the misfit grows as the square of the error (checked with known truth): its root goes to zero at the right blur
    e, qs = np.array(e, float), np.array(qs, float); g = np.isfinite(e) & (e > tol)
    if g.sum() < 2: return np.nan if not g.any() else float(qs[np.argmax(~g)]) if (~g & np.isfinite(e)).any() else np.nan
    a, b = np.polyfit(qs[g][-3:], np.sqrt(e[g][-3:]), 1); return float(-b/a) if a > 0 else np.nan
