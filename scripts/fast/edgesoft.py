"""edgesoft: outline of the target no sharper than its detail (step "edge" of post.py), for the eye
The solver knows that the sky is dark, so it can place the outline of a disk far more sharply (.3 of the telescope's limit) than it can show a cloud or a spot (1 x).  Such an edge looks cut out.
Here the width of the edge is measured at every place of the outline, in every colour, and the picture is blurred there by just what is missing to FINEST.  Edges that are soft enough, and everything away from the outline, stay"""
import torch; from detail import soft
FINEST = 1.          # width (fwhm of the slope) an edge should have at slider 1, in units of the telescope's limit: that of the smallest spots in these pictures (satellites, shadows: halo.py)
REACH = (.9, 1.8)    # distance from the outline (same unit): full effect up to the first, none from the second on
STEPS = 6
f32 = torch.float32
def widths(p, lod):          # fwhm of the steepest slope around every pixel, px: height of the step / steepest slope (Gaussian edge: 1.06 x fwhm)
    F = torch.nn.functional; r = max(int(round(.6*lod)), 2); k = 2*r + 1; q = p[None, None]; big = lambda v: F.max_pool2d(v, k, 1, r); y, x = torch.zeros_like(q), torch.zeros_like(q); y[..., 1:-1, :] = (q[..., 2:, :] - q[..., :-2, :])/2; x[..., 1:-1] = (q[..., 2:] - q[..., :-2])/2; return ((big(q) + big(-q))/big(torch.hypot(y, x)).clamp(min=1e-12)/1.064)[0, 0]
def soften(V, others, off, lod, amount):          # V: (colours, H, W); others: pictures that get the same blur; off: distance from the outline, px -> new V, new others, narrowest width before (units of lod) per colour
    w = ((REACH[1] - off/lod)/(REACH[1] - REACH[0])).clamp(0, 1).to(f32); w = w*w*(3 - 2*w); line = off < .5*lod; new, rest, seen = V.clone(), [o.clone() for o in others], []
    for i in range(len(V)):
        p = V[i].to(f32); a = widths(p, lod); seen.append(float(torch.quantile(a[line][::7], .1))/lod); need = ((amount*FINEST*lod)**2 - a*a).clamp(min=0).sqrt()/2.3548; need = soft(need, .5*lod)*w; top = float(need.max())
        if top < .3: continue
        at = need/top*STEPS; j = at.floor().clamp(max=STEPS - 1); t = at - j; j = j.long()
        for src, dst in ((V, new), *zip(others, rest)):
            q = src[i].to(f32); o = torch.zeros_like(q); lo = q
            for n in range(STEPS): hi = soft(q, top*(n + 1)/STEPS); o += torch.where(j == n, lo*(1 - t) + hi*t, 0.); lo = hi
            dst[i] = torch.where(need > 0, o.to(dst.dtype), src[i])
    return new, rest, seen
