"""zero: brightness of "no light" in the frames.  Around a planet the sky is black and the object cannot be darker than 0.  On the Moon scattered light lies over the whole field: its night side is 5 DN bright where
the ground has 27.  With 0 as the lowest allowed brightness a shadow could fall far below real black, and nothing stopped a blur that was assumed too strong.
  level(...)   brightness of a large flat dark area in the mean frame (night side), one value per colour; 0 if the frame has none: the darkest place of a picture without a night side is only blurred, not black
  LEVEL        {colour: level}, used by every image step (mfbd.solve_object_admm, image.solve, image.solve2): the object is solved without this uniform light, which no blur changes, and gets it back afterwards"""
import numpy as np, torch
LEVEL = {}; now = [1]            # now: colours of the current single-colour step
def get(nc=1): return [float(LEVEL.get(c, 0.0)) for c in (now if nc == len(now) else (1, 0, 2)[:nc])]
def level(path, lattices, det, n=96, block=16):
    import rawio
    A = rawio.open_raw(path); m = 0; ix = np.unique(np.linspace(0, len(A) - 1, n).astype(int))
    for i in ix: a = np.asarray(A[i]); m = m + sum(a[y::2, x::2].astype(np.float32) for y, x in lattices)/len(lattices)
    m = m/len(ix); b = block//2; h, w = m.shape[0]//b*b, m.shape[1]//b*b; q = m[:h, :w].reshape(h//b, b, w//b, b).mean((1, 3)); lo = np.quantile(q, .003); flat = q < 1.08*lo + .15; share = float(flat.mean())
    if share < .01 or lo > .5*np.median(q[~flat]): return 0.0, share
    return float(det.light(torch.as_tensor([np.median(q[flat])], device='cuda', dtype=torch.float32))[0]), share
def shifted(f, batch):           # image step f(A, B, ...) on statistics without the uniform light
    def g(*a, **k):
        a = list(a); i = 0 if batch else 1; A, B = a[i], a[i + 1]; L = get(A.shape[1] if batch else 1)
        if not any(L): return f(*a, **k)
        A = A.clone(); H, W = A.shape[-2], 2*(A.shape[-1] - 1); L_ = torch.as_tensor(L, device=A.device, dtype=torch.float64)
        if batch: A[..., 0, 0] -= (B[..., 0, 0].double()*L_*H*W).to(A.dtype)
        else: A[0, 0] -= (B[0, 0].double()*L_[0]*H*W).to(A.dtype)
        a[i] = A; sh = L_.view(1, -1, 1, 1) if batch else L_[0]; j = None
        for p, v in enumerate(a[i + 2:], i + 2):                                       # start value: the only picture among the arguments
            if torch.is_tensor(v) and v.dim() >= 2 and not v.is_complex(): j = p
        if j is not None: a[j] = (a[j].double() - sh).to(a[j].dtype)
        elif torch.is_tensor(k.get('x0')): k['x0'] = (k['x0'].double() - sh).to(k['x0'].dtype)
        x = f(*a, **k); return (x.double() + sh).to(x.dtype)
    g.state = None; g.plain = f; return g
def install():
    import mfbd, image
    if not hasattr(image.solve, 'plain'): image.solve, image.solve2, mfbd.solve_object_admm = shifted(image.solve, True), shifted(image.solve2, True), shifted(mfbd.solve_object_admm, False)
