"""image: the object from the statistics of all frames, A = sum conj(H) Y and B = sum |H|^2, on a grid as fine as wanted, all colours together.
  minimise  sum_colours 1/(2 sig2) [1/2 <x, B x> - <x, A>]  +  lam sum ( sqrt(sum_colours |grad x|^2 + eps^2) - eps ),   x >= 0
The rule "neighbours are similar except at edges" sees the colours together: an edge of the object lies at the same place in every colour.  It adds no edge where a colour has none.
There is no frequency limit in here: the frames decide wherever B > 0 (the telescope passes light), beyond that only the two rules act.  Alternating directions (ADMM), single precision, admm.cu"""
import memory
import math, ctypes, torch, fmfbd as fm
from fmfbd import dev
f32 = torch.float32; _l = fm._lib; _p = lambda t: ctypes.c_void_p(t.data_ptr())
def finer(Q, F):                    # (..., Hf, Wf//2 + 1) spectrum -> same absolute frequencies on a grid F times finer
    if F == 1: return Q
    H, K = Q.shape[-2:]; O = torch.zeros(*Q.shape[:-2], F*H, F*(K - 1) + 1, dtype=Q.dtype, device=Q.device); O[..., :H//2, :K] = Q[..., :H//2, :]; O[..., -(H//2):, :K] = Q[..., -(H//2):, :]; return O
TOL = 3e-6                          # rms change of the picture within 100 steps, relative to its brightest part: far below any noise.  The number of steps asked for is only the upper limit
def still(q, was): return bool(((q - was).pow(2).mean((2, 3)).sqrt() <= TOL*q.flatten(2)[..., ::7].abs().amax(2).clamp(min=1e-20)).all())
@memory.again
def solve(A, B, sig2, lam, x0=None, F=1, eps=0.3, iters=2000, pos=True, scale=None, check=0, warm=None, keep=False):
    """A (np, nc, Hf, Wf//2+1) complex, B real, both on the coarse grid; sig2 (nc,), lam (np,); scale (nc,): brightness that counts as the same step in every colour.
    -> x (np, nc, F Hf, F Wf), brightness per coarse pixel area.  keep: the state of the iteration stays in solve.state; warm: go on from such a state (same grid; sig2 and lam may have changed)"""
    px = A.shape[1]*A.shape[2]*2*(A.shape[3] - 1)*F*F; m = int(min(max((.85*memory.room() - 24*px*len(A)*keep)/(170*px), 1), len(A)))
    if m < len(A):                   # pictures that do not depend on each other: as many at a time as fit
        lam = torch.as_tensor(lam, device=dev, dtype=f32).view(-1); o = None; S = None          # results go into place at once: joining them at the end would need twice the room
        for i in range(0, len(A), m):
            t = solve(A[i:i + m], B[i:i + m], sig2, lam[i:i + m], None if x0 is None else x0[i:i + m], F, eps, iters, pos, scale, check, None if warm is None else tuple(q[i:i + m] for q in warm), keep); st = solve.state; solve.state = None; new = lambda q: torch.empty(len(A), *q.shape[1:], dtype=q.dtype, device=q.device)
            if o is None: o = new(t); S = tuple(new(q) for q in st) if keep else None
            o[i:i + m] = t; [a.__setitem__(slice(i, i + m), b) for a, b in zip(S, st)] if keep else None; del t, st
        solve.state = S; return o
    n, nc, H, K = A.shape; W = 2*(K - 1); s = torch.ones(nc, device=dev, dtype=torch.float64) if scale is None else torch.as_tensor(scale, device=dev, dtype=torch.float64); s2 = torch.as_tensor(sig2, device=dev, dtype=torch.float64).view(1, nc, 1, 1); s_ = s.view(1, nc, 1, 1)
    Aq = finer(A.to(torch.complex128)*s_/(2*s2), F).to(torch.complex64).contiguous(); Bq = finer(B.double()*s_**2/(2*s2)/F**2, F).float().contiguous(); Hf, Wf = F*H, F*W; nk = Hf*(Wf//2 + 1)
    ky, kx = torch.fft.fftfreq(Hf, device=dev, dtype=torch.float64)[:, None], torch.fft.rfftfreq(Wf, device=dev, dtype=torch.float64)[None]; DD = (4*torch.sin(math.pi*ky)**2 + 4*torch.sin(math.pi*kx)**2).float().contiguous()
    lam = torch.as_tensor(lam, device=dev, dtype=f32).view(n)/F; e = eps/F; rv = (lam/e).clone(); rw = rv.clone(); st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); N = Hf*Wf
    x = torch.zeros(n, nc, Hf, Wf, device=dev) if x0 is None else torch.nn.functional.interpolate((x0.double()/s_).float(), size=(Hf, Wf), mode='bilinear') if x0.shape[-2:] != (Hf, Wf) else (x0.double()/s_).float().contiguous()
    u = torch.zeros(n, nc, 3, Hf, Wf, device=dev); a = torch.stack([torch.roll(x, -1, -2) - x, torch.roll(x, -1, -1) - x, x.clamp(min=0) if pos else x], 2).contiguous(); r = torch.empty(n, nc, Hf, Wf, device=dev); X = torch.empty(n, nc, Hf, Wf//2 + 1, dtype=torch.complex64, device=dev); two = torch.tensor(2.0, device=dev); half = 1/two; one = two/two; self_ = solve; self_.trace = []
    if warm is not None: a, u, rv, rw, l0 = warm; f_ = lam/l0; v = a + u; u = u*f_.view(n, 1, 1, 1, 1); a = (v - u).contiguous(); u = u.contiguous(); rv, rw = rv.clone(), rw.clone()          # duals follow lambda
    was = None
    for it in range(iters):
        kap = lam/rv; _l.fk_rhs(_p(a), _p(r), _p(rv), _p(rw), n, nc, Hf, Wf, st); R = torch.fft.rfft2(r); _l.fk_div(_p(R), _p(Aq), _p(Bq), _p(DD), _p(X), _p(rv), _p(rw), n, nc, ctypes.c_long(nk), st); x = torch.fft.irfft2(X, s=(Hf, Wf)); bal = it % 10 == 9
        if bal: vo = a + u; uo = u.clone()
        _l.fk_prox(_p(x), _p(u), _p(a), _p(kap.contiguous()), ctypes.c_float(e), int(pos), n, nc, Hf, Wf, st)
        if bal:                     # keep primal and dual residuals balanced
            v = a + u; rp = torch.sqrt((u - uo).pow(2).sum((1, 2, 3, 4), dtype=torch.float64)); q = (v - vo).pow(2).sum((3, 4), dtype=torch.float64).sum(1); rd = torch.sqrt(rv.double()**2*(q[:, 0] + q[:, 1]) + rw.double()**2*q[:, 2]); fac = torch.where(rp > 10*rd, two, torch.where(rd > 10*rp, half, one)); rv = rv*fac; rw = rw*fac; f_ = fac.view(n, 1, 1, 1, 1); a = (v - u/f_).contiguous(); u = (u/f_).contiguous()
            if check and it % check == check - 1: self_.trace.append((it + 1, rp.tolist(), rd.tolist()))
        if it % 100 == 99:          # finished when 100 steps no longer change the picture
            q = a[:, :, 2] + u[:, :, 2]
            if was is not None and still(q, was): break
            was = q
    w = a[:, :, 2] + u[:, :, 2]; self_.state = (a, u, rv, rw, lam) if keep else None; return w*s_.float()
SQ = math.sqrt(0.05)                # weight of the checkerboard term of the cell differences (slope.cu)
def cell(f, back=False):            # differences on 2 x 2 cells: vertical, horizontal, checkerboard; back: the cell up and left of the pixel instead of down and right
    r = lambda a, b: torch.roll(f, (b*a[0], b*a[1]), (-2, -1)); a, b, c, d = (r((1, 1), 1), r((1, 0), 1), r((0, 1), 1), f) if back else (f, r((0, 1), -1), r((1, 0), -1), r((1, 1), -1)); return 0.5*((c - a) + (d - b)), 0.5*((b - a) + (d - c)), (a - b) - (c - d)
@memory.again
def solve2(A, B, sig2, lam, beta, x0=None, F=1, eps=0.3, iters=3000, pos=True, scale=None, warm=None, keep=False, check=0, own=False, lmap=None):          # own: the state "warm" may be overwritten (saves memory)
    """like solve, with the slope rule:  lam [ sum |grad x - w| + beta sum |E w| ], w: free slope field, beta in camera pixels.  "Neighbours are equal except at edges" (solve) turns a gentle slope, such as the
    darkening of a planet towards its limb, into steps; here a constant slope costs nothing, a change of slope costs beta times as much as the same step of brightness, an edge costs what it costs in solve.
    The differences are taken on 2 x 2 cells, so that an edge costs the same in every direction: round stays round (slope.cu)"""
    px = A.shape[1]*A.shape[2]*2*(A.shape[3] - 1)*F*F; m = int(min(max(.9*memory.room()/((190 if px < 1.5e7 else 170)*px), 1), len(A)))
    if m < len(A) or warm is not None and len(warm) == 1:          # pictures that do not depend on each other: as many at a time as fit.  The state of the iteration (18 numbers per point) would not fit either: only the picture is kept, and a later call starts from it
        x0 = warm[0] if warm is not None and len(warm) == 1 else x0 if warm is None else warm[0][:, :, 8] + warm[1][:, :, 8]; o = []; lam = torch.as_tensor(lam, device=dev, dtype=f32).view(-1); be = torch.as_tensor(beta, device=dev, dtype=f32).expand(len(A)); sl = slice(None)
        for i in range(0, len(A), m): sl = slice(i, i + m); o.append(solve2(A[sl], B[sl], sig2, lam[sl], be[sl], None if x0 is None else x0[sl], F, eps, iters*(1 + (warm is not None and len(warm) == 1)), pos, scale, None, False, check, own, lmap))
        o = torch.cat(o); solve2.state = (o,) if keep else None; return o
    n, nc, H, K = A.shape; W = 2*(K - 1); f64 = torch.float64; s = torch.ones(nc, device=dev, dtype=f64) if scale is None else torch.as_tensor(scale, device=dev, dtype=f64); s2 = torch.as_tensor(sig2, device=dev, dtype=f64).view(1, nc, 1, 1); s_ = s.view(1, nc, 1, 1)
    Aq = finer(A.to(torch.complex128)*s_/(2*s2), F).to(torch.complex64).contiguous(); Bq = finer(B.double()*s_**2/(2*s2)/F**2, F).float().contiguous(); Hf, Wf = F*H, F*W; Kf = Wf//2 + 1; nk = Hf*Kf; tw = lambda k: torch.complex(-2*torch.sin(math.pi*k)**2, torch.sin(2*math.pi*k))
    ty, tx = tw(torch.fft.fftfreq(Hf, device=dev, dtype=f64))[:, None], tw(torch.fft.rfftfreq(Wf, device=dev, dtype=f64))[None]; dy, dx, q2 = (ty*(1 + tx/2)).to(torch.complex64).contiguous(), (tx*(1 + ty/2)).to(torch.complex64).contiguous(), (SQ**2*(ty.abs()*tx.abs())**2).float().contiguous(); sq = ctypes.c_float(SQ)
    lam = torch.as_tensor(lam, device=dev, dtype=f32).view(n); be = torch.as_tensor(beta, device=dev, dtype=f32).expand(n).contiguous(); l1, l2 = lam/F, lam*be; b0 = float(be[0]); e1, e2 = eps/F, eps/(b0*F*F); rv = (l1/e1).clone(); rq = rv*(be*F)**2; rw = rv.clone(); st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); z6 = lambda t: t.view(n, 1, 1, 1, 1)
    x = torch.zeros(n, nc, Hf, Wf, device=dev) if x0 is None else torch.nn.functional.interpolate((x0.double()/s_).float(), size=(Hf, Wf), mode='bilinear') if x0.shape[-2:] != (Hf, Wf) else (x0.double()/s_).float().contiguous()
    if own and warm is not None and torch.equal(warm[5], lam): a, u, rv, rq, rw = warm[0], warm[1], *[v.clone() for v in warm[2:5]]          # goes on in place
    elif warm is not None: a, u, rv, rq, rw, l0 = warm; f_ = lam/l0; v = a + u; u = u*z6(f_); a = (v - u).contiguous(); u = u.contiguous(); rv, rq, rw = rv.clone(), rq.clone(), rw.clone()
    else: gy, gx, q = cell(x); y, z = cell(gy, True), cell(gx, True); a = torch.stack([torch.zeros_like(x), torch.zeros_like(x), SQ*q, y[0], z[1], math.sqrt(.5)*(y[1] + z[0]), SQ*y[2], SQ*z[2], x.clamp(min=0) if pos else x], 2).contiguous(); u = torch.zeros_like(a); del gy, gx, q, y, z          # start: the slope field is the gradient
    r = torch.empty(n, nc, Hf, Wf, device=dev); rs = torch.empty(n, nc, 2, Hf, Wf, device=dev); X = torch.empty(n, nc, Hf, Kf, dtype=torch.complex64, device=dev); V = torch.empty(n, nc, 2, Hf, Kf, dtype=torch.complex64, device=dev); solve2.trace = []
    sk = 1 if n*nc*Hf*Wf < 1.5e7 else 4          # large pictures: the residuals are compared on every 4th row (memory)
    was = None
    for it in range(iters):
        _l.fk_rhs2(_p(a), _p(r), _p(rs), _p(rv), _p(rq), _p(rw), sq, n, nc, Hf, Wf, st); R, G = torch.fft.rfft2(r), torch.fft.rfft2(rs); _l.fk_div2(_p(R), _p(G), _p(Aq), _p(Bq), _p(dy), _p(dx), _p(q2), _p(X), _p(V), _p(rv), _p(rq), _p(rw), n, nc, ctypes.c_long(nk), st); x, w = torch.fft.irfft2(X, s=(Hf, Wf)), torch.fft.irfft2(V, s=(Hf, Wf)); bal = it % 10 == 9; k1, k2 = l1/rv, l2/rq
        if bal: vo = a[..., ::sk, :] + u[..., ::sk, :]; uo = u[..., ::sk, :].clone()
        _l.fk_prox2(_p(x), _p(w), _p(u), _p(a), _p(k1), _p(k2), ctypes.c_float(e1), ctypes.c_float(e2), sq, int(pos), _p(lmap) if lmap is not None else None, n, nc, Hf, Wf, st)
        if bal:                     # keep primal and dual residuals balanced
            rp = torch.sqrt(sum((u[:, :, j, ::sk] - uo[:, :, j]).pow(2).sum((1, 2, 3), dtype=f64) for j in range(9))); q = torch.stack([(a[:, :, j, ::sk] + u[:, :, j, ::sk] - vo[:, :, j]).pow(2).sum((1, 2, 3), dtype=f64) for j in range(9)], 1); del vo, uo; rd = torch.sqrt(rv.double()**2*q[:, :3].sum(1) + rq.double()**2*q[:, 3:8].sum(1) + rw.double()**2*q[:, 8]); fac = torch.where(rp > 10*rd, 2.0, torch.where(rd > 10*rp, 0.5, 1.0)).float(); rv, rq, rw = rv*fac, rq*fac, rw*fac
            if bool((fac != 1).any()):          # component by component: large pictures
                for j in range(9): f_ = fac.view(n, 1, 1, 1); a[:, :, j] += u[:, :, j]*(1 - 1/f_); u[:, :, j] /= f_
            if check and it % check == check - 1: solve2.trace.append((it + 1, rp.tolist(), rd.tolist(), energy2(a[:, :, 8] + u[:, :, 8], w, Aq, Bq, l1, l2, e1, e2)))
        if it % 100 == 99:
            q = a[:, :, 8] + u[:, :, 8]
            if was is not None and still(q, was): break
            was = q
    solve2.state = (a, u, rv, rq, rw, lam) if keep else None; return (a[:, :, 8] + u[:, :, 8])*s_.float()
def energy2(x, w, Aq, Bq, l1, l2, e1, e2):          # value of what solve2 minimises (for checks)
    X = torch.fft.rfft2(x.double()); wk = torch.full((X.shape[-1],), 2.0, device=dev, dtype=torch.float64); wk[0] = wk[-1] = 1; d = ((0.5*Bq.double()*X.abs()**2 - (X.conj()*Aq).real)*wk).sum((1, 2, 3))/(x.shape[-1]*x.shape[-2]); x, w = x.double(), w.double(); wy, wx = w[:, :, 0], w[:, :, 1]; gy, gx, q = cell(x); y, z = cell(wy, True), cell(wx, True)
    t = (torch.sqrt(((gy - wy)**2 + (gx - wx)**2 + SQ**2*q**2).sum(1) + e1**2) - e1).sum((1, 2)); r = (torch.sqrt((y[0]**2 + z[1]**2 + 0.5*(y[1] + z[0])**2 + SQ**2*(y[2]**2 + z[2]**2)).sum(1) + e2**2) - e2).sum((1, 2)); return (d + l1*t + l2*r).tolist()
