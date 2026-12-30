"""points: satellites in the sky beside the target, found by themselves and made brighter for the eye (step "satellites" of post.py).  Only the picture to look at; linear files keep the measured brightness
find   a point counts when it stands LOUD x above what the sky of this picture shows elsewhere (ripples and noise peaks, 95 % of them), SURE x above the noise, and both halves of the frames show it alike.
       Also taken: places of the satellites that the solver followed (satellites.py), from TOLD x the noise on.  Not found: satellites closer to the target than NEAR, or in front of it
       ROUND: 1.2 to 1.8 limits away on two opposite sides the light must be below this share of the peak, else it is a piece of a ghost ring along the limb
gains  how much brighter each one is shown: the slider changes the ratios of their total light, not their pictures.  Light above the local sky, inside the core only (REACH), so faint side ripples and the sky do not grow
Lengths in units of the telescope's limit"""
import numpy as np, torch; from scipy import ndimage as ndi
LOUD, SURE, TOLD, ALIKE, NEAR, REACH, ROUND = 2.5, 12., 6., .6, 2., 1.5, .2
HUE = .6, 1.5          # red and blue of the light that is added, against green: no known satellite is more coloured; beyond it the colour is noise (Enceladus with 200 mm)
CLOSE, FULL = .9, .9          # slider at the right end: a satellite of 1 % of the brightest one is shown at 63 % of it; brightest point of a satellite, share of white (linear)
def globe(on):          # the target itself: the largest piece; a bright satellite beside it is a piece of its own
    n, k = ndi.label(on); return n == 1 + np.argmax(np.bincount(n.ravel())[1:]) if k > 1 else on
def find(P):          # -> [(y, x, brightness in % of the target)], brightest first
    if P.dist is None: return []
    l = P.lod; s = lambda a: ndi.gaussian_filter(a.double().cpu().numpy(), .25*l); i = P.cols.index('G'); a, b = s(P.half[0, i]), s(P.half[1, i]); sky = ~globe(P.dist.cpu().numpy() > 0); d = ndi.distance_transform_edt(sky); H, W = a.shape; e = int(1.5*l) + 1; far = sky & (d > NEAR*l); far[:e] = far[-e:] = False; far[:, :e] = far[:, -e:] = False
    if far.sum() < 50*l*l: return []
    n = int(2.5*l/2)*2 + 1; q = max(int(l/5), 1); back = ndi.zoom(ndi.median_filter(((a + b)/2)[::q, ::q], max(n//q, 3)), (H/len(range(0, H, q)), W/len(range(0, W, q))), order=1)[:H, :W]; raw = s(P.half.mean((0, 1))); raw = raw - np.median(raw[far]); a, b = a - back, b - back; m = (a + b)/2; sd = 1.4826*np.median(np.abs(m[far])); y, x = np.nonzero((m == ndi.maximum_filter(m, 2*int(l) + 1)) & far); v = m[y, x]; o = np.argsort(-v); out = []
    told = [(t['y']*P.F, t['x']*P.F) for t in (P.I.get('motion') or {}).get('sats') or []]; common = float(np.percentile(v[v > 0], 95)) if (v > 0).sum() > 20 else 0.
    for k in o[:40]:
        p = (int(y[k]), int(x[k])); known = any(np.hypot(p[0] - u, p[1] - w) < l for u, w in told); alike = min(a[p], b[p]) > ALIKE*m[p]
        t = np.arange(16)*np.pi/8; ro = [ndi.map_coordinates(raw, [p[0] + q*l*np.sin(t), p[1] + q*l*np.cos(t)], order=1, mode='nearest') for q in (1.2, 1.5, 1.8)]
        if max(np.minimum(q[:8], q[8:]).max() for q in ro) > ROUND*raw[p] and not known: continue
        if any(np.hypot(p[0] - u, p[1] - w) < 4*l and z > 4*100*m[p]/P.top for u, w, z in out): continue          # ripple of a brighter one
        if alike and m[p] > (TOLD*sd if known else max(SURE*sd, LOUD*common)): out.append((*p, 100*float(m[p])/P.top))
    return out
def image(V, y, x, l):          # -> where, the satellite alone (3, h, w) without its sky
    H, W = V.shape[1:]; r = int(2.5*REACH*l); c = (slice(None), slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))); q = V[c]; yy, xx = torch.meshgrid(torch.arange(c[1].start, c[1].stop, device=V.device), torch.arange(c[2].start, c[2].stop, device=V.device), indexing='ij'); d = torch.hypot((yy - y).double(), (xx - x).double())/(REACH*l)
    sky = q[:, (d > 1.2) & (d < 1.9)].median(1)[0][:, None, None]; t = ((1 - d)/.6).clamp(0, 1); e = (q - sky).clamp(min=0)*t*t*(3 - 2*t); m = e.mean(0); k = e.sum((1, 2)); k = torch.stack([k[0].clamp(HUE[0]*k[1], HUE[1]*k[1]), k[1], k[2].clamp(HUE[0]*k[1], HUE[1]*k[1])]) if len(k) == 3 else k; return c, m*(k/m.sum().clamp(min=1e-30))[:, None, None]          # one shape for all colours: no coloured rim
def gains(flux, peak, level, first, white):          # -> factor for every satellite
    """level 0..1.  The total light of a satellite becomes  brightest x (its share of the brightest)^(1 - CLOSE x level): 0 as measured, 1 nearly equal.  The brightest one goes from `first` x its brightness to just below white.  One factor for a whole satellite: its picture is only made brighter, never bent; none is cut off at white"""
    k = int(np.argmax(flux)); g = first**(1 - level)*(FULL*white/peak[k])**level; return [min(g*max(f/flux[k], 1e-6)**(-CLOSE*level), max(FULL*white/p, 1. if level == 0 else 0.)) for f, p in zip(flux, peak)]
