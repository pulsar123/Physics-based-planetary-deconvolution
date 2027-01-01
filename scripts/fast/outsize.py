"""outsize: size of the picture that is written (step "size" of post.py), chosen by the user.  Without it a picture keeps the size in which it was solved.
  percent=200                 pixels per arcsec, in % of the camera's: 200 draws two pixels for every pixel of the raw frames (in each direction)
  pixel=0.05                  arcsec per pixel; width and height follow
  width=1920  or  height=1080 pixels; the other side and the size of a pixel follow
  width=1920,height=1080      both: the whole picture fits inside, never stretched or cut; what is left over is filled with the sky beside the target (black where there is no sky)
The linear data are resampled, before the brightness curve and the grain, so colours and brightness stay as they are.  Nothing is gained by more pixels: detail ends at the telescope's limit.
  finer, or still fine enough for all detail     sinc with a window (Lanczos, 3 lobes): exact for data without detail at the scale of a pixel
  coarser than that (ROOM)                       mean over the area of the new pixel, as a camera with such pixels would have seen it: no ringing beside the limb
Chosen by hand: ROOM, MOST, LEAST, FADE"""
import math, numpy as np
ROOM = 4.            # px per lambda/D of the new picture that the sinc needs: below it would ring at sharp edges
MOST = 40e6          # pixels of the largest picture
LEAST = 16           # shortest side, px
FADE = 12            # px over which the edge of the picture goes over into the sky around it
def args(q):          # {'percent': .., 'pixel': .., 'width': .., 'height': ..} as text or numbers, empty ones left out -> checked numbers
    o = {}
    for k in ('percent', 'pixel', 'width', 'height'):
        v = str(q.get(k) if q.get(k) is not None else '').strip().rstrip('%').strip().replace(',', '.')
        if not v: continue
        try: x = float(v); assert math.isfinite(x) and x > 0 and (k in ('pixel', 'percent') or x == int(x))
        except (ValueError, AssertionError): raise ValueError('The size of a pixel must be a number above 0, in arcsec' if k == 'pixel' else 'The percentage must be a number above 0' if k == 'percent' else f'The {k} must be a whole number of pixels')
        o[k] = x if k in ('pixel', 'percent') else int(x)
    if ('pixel' in o or 'percent' in o) and len(o) > 1: raise ValueError('Choose only one: the percentage, the size of a pixel, or the dimensions of the picture.  The others follow from it')
    return o
def plan(h, w, pix, lod, pixel=None, width=None, height=None, percent=None, raw=None):          # h, w, pix (arcsec), lod (lambda/D, px): picture as it was solved, raw: arcsec per pixel of the camera -> what is to be made; None: as it is
    if percent and not raw: raise ValueError('The scale of the raw frames is not stored in this older picture: choose the size of a pixel instead')
    if percent: pixel = 100*raw/percent
    if pixel: s = pix/pixel; H, W = round(h*s), round(w*s)
    elif width and height: s = min(width/w, height/h); H, W = height, width
    elif width or height: s = width/w if width else height/h; H, W = height or round(h*s), width or round(w*s)
    else: return None
    if min(H, W) < LEAST: raise ValueError(f'{W} x {H} pixels is too small: at least {LEAST} on each side')
    if H*W > MOST: raise ValueError(f'{W} x {H} pixels is too large: at most {MOST/1e6:.0f} million pixels (this picture was solved with {w} x {h})')
    return dict(h=h, w=w, H=H, W=W, scale=s, pixel=pix/s, lod=lod*s, percent=100*raw*s/pix if raw else None)
def text(p, pix):
    t = f'{p["W"]} x {p["H"]} px, {p["pixel"]:.4f} arcsec per pixel{f", {p["percent"]:.4g} % of the raw scale" if p["percent"] else ""} (solved with {p["w"]} x {p["h"]} px, {pix:.4f})'
    return t + ('; such pixels are too coarse for the finest detail of this telescope' if p['lod'] < 2.5 else '; enlarged, so it shows no more detail' if p['scale'] > 1.001 else '')
def fits_in(p):          # enough main memory?  picture, grain and file are made in single precision
    import memory; need = 75.*p['H']*p['W']
    if need > memory.main(): raise ValueError(f'{p["W"]} x {p["H"]} pixels need about {need/1e9:.1f} GB of main memory, and only {memory.main()/1e9:.1f} GB are free: choose a smaller picture')
def weights(n, N, s, sinc, dev):          # (n, N): value of the new pixel i from the old ones
    import torch; x = (torch.arange(n, device=dev, dtype=torch.float64) + .5 - n/2)/s + N/2 - .5; r = 3/min(s, 1.) if sinc else .5/s + .5; k = int(math.ceil(r)) + 1; o = torch.zeros(n, N, device=dev, dtype=torch.float64); j0 = torch.floor(x).long()
    for d in range(-k, k + 1):
        j = j0 + d; u = (x - j); g = torch.where((u*min(s, 1.)).abs() < 3, torch.sinc(u*min(s, 1.))*torch.sinc(u*min(s, 1.)/3), 0.) if sinc else (torch.minimum(x + .5/s, j + .5) - torch.maximum(x - .5/s, j - .5)).clamp(min=0)
        o.scatter_add_(1, j.clamp(0, N - 1)[:, None], g[:, None])          # beyond the border: its last pixel
    return (o/o.sum(1, keepdim=True).clamp(min=1e-12)).float(), ((x > -.5 - .5/s) & (x < N - .5 + .5/s))
def apply(p, v):          # v: (colours, h, w), numpy or torch, linear -> (colours, H, W), single precision, main memory
    import torch, memory; fits_in(p); dev = v.device if isinstance(v, torch.Tensor) else 'cuda' if torch.cuda.is_available() else 'cpu'; v = torch.as_tensor(v) if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
    assert v.shape[1:] == (p['h'], p['w']), 'the plan belongs to another picture'; s, H, W = p['scale'], p['H'], p['W']; sinc = s >= 1 or p['lod'] >= ROOM; a, ya = weights(H, p['h'], s, sinc, dev); b, xa = weights(W, p['w'], s, sinc, dev); o = torch.empty(len(v), H, W); n = max(32, memory.portion(H, 8.*W + 4*p['w'], least=32)) if dev != 'cpu' else 512
    for c in range(len(v)):
        q = v[c].to(dev, torch.float32)
        for i in range(0, H, n): o[c, i:i + n] = (a[i:i + n] @ q @ b.T).cpu()
    ya, xa = ya.cpu(), xa.cpu()
    if not (ya.all() and xa.all()):          # room around the picture
        r = max(1, min(p['h'], p['w'])//16); t = max(1, r//8); e = torch.cat([q.float().cpu().reshape(len(v), -1) for q in (v[:, :r, ::t], v[:, -r:, ::t], v[:, ::t, :r], v[:, ::t, -r:])], 1); sky = e.median(1).values; top = torch.quantile(v[:, ::max(1, p['h']//300), ::max(1, p['w']//300)].float().cpu().reshape(len(v), -1), .99, dim=1); dark = bool((sky < .05*top).all()); sky = sky if dark else 0*sky
        f = lambda m: (lambda i: torch.minimum(i - i[m][0], i[m][-1] - i).float())(torch.arange(len(m))); inside = lambda m: f(m) if not m.all() else torch.full((len(m),), 1e9); y, x = inside(ya), inside(xa); g = lambda u: ((u + 1)/(FADE if dark else 1)).clamp(0, 1); k = g(y)[:, None]*g(x)[None]
        for c in range(len(v)): o[c] = sky[c] + (o[c] - sky[c])*k
    return o
