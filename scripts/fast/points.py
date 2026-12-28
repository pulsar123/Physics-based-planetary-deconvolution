"""points: satellites in the sky beside the target, found by themselves and made brighter for the eye (step "satellites" of post.py).  Only the picture to look at; linear files keep the measured brightness
find   a point counts when it stands LOUD x above what the sky of this picture shows elsewhere (ripples and noise peaks, 95 % of them), SURE x above the noise, and both halves of the frames show it alike.
       Also taken: places of the satellites that the solver followed (satellites.py), from TOLD x the noise on.  Not found: satellites closer to the target than NEAR, or in front of it
boost  light above the local sky x boost, inside the core of the point only (REACH), so its faint side ripples and the sky do not grow.  Same factor in every colour, colour of the whole point.  A strongly boosted point is cut off at white and looks larger
Lengths in units of the telescope's limit"""
import numpy as np, torch; from scipy import ndimage as ndi
LOUD, SURE, TOLD, ALIKE, NEAR, REACH = 2.5, 12., 6., .6, 2., 1.5
def find(P):          # -> [(y, x, brightness in % of the target)], brightest first
    if P.dist is None: return []
    l = P.lod; s = lambda a: ndi.gaussian_filter(a.double().cpu().numpy(), .25*l); i = P.cols.index('G'); a, b = s(P.half[0, i]), s(P.half[1, i]); sky = P.dist.cpu().numpy() <= 0; d = ndi.distance_transform_edt(sky); H, W = a.shape; e = int(1.5*l) + 1; far = sky & (d > NEAR*l); far[:e] = far[-e:] = False; far[:, :e] = far[:, -e:] = False
    if far.sum() < 50*l*l: return []
    n = int(2.5*l/2)*2 + 1; q = max(int(l/5), 1); back = ndi.zoom(ndi.median_filter(((a + b)/2)[::q, ::q], max(n//q, 3)), (H/len(range(0, H, q)), W/len(range(0, W, q))), order=1)[:H, :W]; a, b = a - back, b - back; m = (a + b)/2; sd = 1.4826*np.median(np.abs(m[far])); y, x = np.nonzero((m == ndi.maximum_filter(m, 2*int(l) + 1)) & far); v = m[y, x]; o = np.argsort(-v); out = []
    told = [(t['y']*P.F, t['x']*P.F) for t in (P.I.get('motion') or {}).get('sats') or []]; common = float(np.percentile(v[v > 0], 95)) if (v > 0).sum() > 20 else 0.
    for k in o[:40]:
        p = (int(y[k]), int(x[k])); known = any(np.hypot(p[0] - u, p[1] - w) < l for u, w in told); alike = min(a[p], b[p]) > ALIKE*m[p]
        if any(np.hypot(p[0] - u, p[1] - w) < 4*l and z > 4*100*m[p]/P.top for u, w, z in out): continue          # ripple of a brighter one
        if alike and m[p] > (TOLD*sd if known else max(SURE*sd, LOUD*common)): out.append((*p, 100*float(m[p])/P.top))
    return out
def boost(V, places, f, l):          # V: (3, H, W) linear -> the same with brighter points
    if f == 1 or not places: return V
    V = V.clone(); H, W = V.shape[1:]; r = int(2.5*REACH*l)
    for y, x, _ in places:
        c = (slice(None), slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))); q = V[c]; yy, xx = torch.meshgrid(torch.arange(c[1].start, c[1].stop, device=V.device), torch.arange(c[2].start, c[2].stop, device=V.device), indexing='ij'); d = torch.hypot((yy - y).double(), (xx - x).double())/(REACH*l)
        sky = q[:, (d > 1.2) & (d < 1.9)].median(1)[0][:, None, None]; t = ((1 - d)/.6).clamp(0, 1); w = t*t*(3 - 2*t); e = (q - sky).clamp(min=0)*w; m = e.mean(0); V[c] = q + (f - 1)*m*(e.sum((1, 2))/m.sum().clamp(min=1e-30))[:, None, None]          # one shape for all colours: no coloured rim
    return V
