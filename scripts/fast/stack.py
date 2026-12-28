"""stack: one pass over all raw frames of a target that fills the sensor -> full-size stacks (R, G, B, two independent halves) and the local seeing, everything on the GPU.
Every frame is followed as a whole (correlation) and locally (a smooth field of small shifts, window about D/height of the turbulence), and its raw pixels are laid down where they belong:
no colour interpolation; the only blur added is a triangle of 1 px (known, sinc^2).  Two stacks at once: plain (every frame counts the same) and sharp (frames count by their local sharpness).
Local seeing without knowing the scene (spectral ratio, von der Luehe 1984): |mean spectrum|^2 / mean |spectrum|^2 in every patch; the noise drops out because the two green lattices are independent.
usage: stack.py capture out.npz [frames] [step]      frames: at most so many, spread evenly"""
import sys, os, math, time, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F
import ctypes, rawio, fmfbd as fm
dev = 'cuda'; _l = fm._lib; _p = lambda t: ctypes.c_void_p(t.data_ptr()); _st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
class Reader:                    # batches of whole frames, read ahead by threads while the GPU works
    def __init__(s, path, idx, bs, threads=8):
        A = rawio.open_raw(path); s.N, s.H, s.W = A.shape; s.off = A.offset; s.fd = os.open(path, os.O_RDONLY); s.idx, s.bs = np.asarray(idx), bs; s.ex = ThreadPoolExecutor(threads); s.bufs = [torch.empty((bs, s.H, s.W), dtype=torch.uint8).pin_memory() for _ in range(3)]
    def _rd(s, b, j, i): rawio.fill(s.fd, s.bufs[b].numpy()[j], s.off + int(i)*s.H*s.W)
    def __iter__(s):
        sub = lambda n: [s.ex.submit(s._rd, n % 3, j, i) for j, i in enumerate(s.idx[n*s.bs:(n + 1)*s.bs])]; m = math.ceil(len(s.idx)/s.bs); q = {0: sub(0), 1: sub(1) if m > 1 else []}
        for n in range(m):
            [f.result() for f in q.pop(n)]; ix = s.idx[n*s.bs:(n + 1)*s.bs]; t = s.bufs[n % 3][:len(ix)].to(dev)
            if n + 2 < m: q[n + 2] = sub(n + 2)
            yield ix, t
class Stack:
    def __init__(s, path, win=30.0, wide=110.0, cell=16, patch=256, power=3.0, reg=.15, stiff=1.0, its=3, log=print, pat=None):
        s.path, s.log, s.reg, s.stiff, s.its = path, log, reg, stiff, its; A = rawio.open_raw(path); s.N, s.H, s.W = A.shape; s.pat = pat or rawio.pattern(path); assert A.dtype == np.uint8 and sorted(s.pat) == list('BGGR'), f'{path}: 8-bit frames of a colour camera expected ({A.dtype}, {s.pat})'; s.h, s.w = s.H//2, s.W//2; s.cell, s.patch, s.power = cell, patch, power; s.G = [(i//2, i % 2) for i, c in enumerate(s.pat) if c == 'G']
        ky = torch.fft.fftfreq(s.h, device=dev)[:, None]/2; kx = torch.fft.rfftfreq(s.w, device=dev)[None]/2; s.ky, s.kx = ky, kx; k2 = ky**2 + kx**2; g = lambda sig: torch.exp(-2*math.pi**2*sig**2*k2)     # cycles per full px
        s.bp = g(2.6)*(1 - g(14.0)); s.hp = g(1.3)*(1 - g(4.0)); s.lo = g(6.0)*(1 - g(40.0))
        s.edge = torch.hann_window(s.h, device=dev)[:, None].clamp(min=0)**.2*torch.hann_window(s.w, device=dev)[None].clamp(min=0)**.2
        def ker(sig): r = int(3*sig/cell) + 1; x = torch.arange(-r, r + 1, device=dev).float(); q = torch.exp(-x**2/(2*(sig/cell)**2)); return q/q.sum()
        s.k1, s.k2, s.k3 = ker(win), ker(wide), ker(60.0); s.gh, s.gw = s.h*2//cell, s.w*2//cell
        m = torch.zeros(3, s.H, s.W, device=dev)
        for i, c in enumerate(s.pat): m['RGB'.index(c), i//2::2, i % 2::2] = 1
        s.mask = m; yy = (torch.arange(s.h, device=dev)*2 + .5); xx = (torch.arange(s.w, device=dev)*2 + .5); s.Yh, s.Xh = yy[:, None].expand(s.h, s.w), xx[None].expand(s.h, s.w); s.Yf, s.Xf = torch.arange(s.H, device=dev).float()[:, None], torch.arange(s.W, device=dev).float()[None]
    def green(s, t): (a, b), (c, d) = s.G; return (t[:, a::2, b::2].float() + t[:, c::2, d::2].float())/2
    def filt(s, v, *fs): f = torch.fft.rfft2(v); return [torch.fft.irfft2(f*q, s=(s.h, s.w)) for q in fs]
    def sm(s, v, k):             # Gaussian window on the coarse grid; v (n, c, gh, gw); borders: nothing outside
        n, c = v.shape[:2]; r = len(k)//2; v = v.reshape(n*c, 1, *v.shape[2:]); v = F.conv2d(F.pad(v, (0, 0, r, r)), k[None, None, :, None]); v = F.conv2d(F.pad(v, (r, r, 0, 0)), k[None, None, None]); return v.reshape(n, c, *v.shape[2:])
    def pool(s, v): return F.avg_pool2d(v, s.cell//2)
    def up(s, u, size): return F.interpolate(u, size=size, mode='bicubic', align_corners=False)
    def take(s, v, sh, u):       # half-size pictures v (n, c, h, w) at the places p + sh + u(p)
        y, x = s.Yh + sh[:, 0, None, None], s.Xh + sh[:, 1, None, None]
        if u is not None: U = s.up(u, (s.h, s.w)); y, x = y + U[:, 0], x + U[:, 1]
        return F.grid_sample(v, torch.stack([(x + .5)/s.W*2 - 1, (y + .5)/s.H*2 - 1], -1), mode='bilinear', padding_mode='zeros', align_corners=False)
    def reference(s, r):         # r: half-size green mean (h, w), NaN-free
        f = torch.fft.rfft2((r - r.mean())*s.edge); s.Rl = torch.conj(f*s.lo); s.rb, s.rh = s.filt(r[None], s.bp, s.hp); s.rb, s.rh = s.rb[0], s.rh[0]
        gy = torch.zeros_like(s.rb); gx = torch.zeros_like(s.rb); gy[1:-1] = (s.rb[2:] - s.rb[:-2])/4; gx[:, 1:-1] = (s.rb[:, 2:] - s.rb[:, :-2])/4; e = 8; b = torch.zeros_like(gy); b[e:-e, e:-e] = 1; s.gy, s.gx, s.b = gy*b, gx*b, b
        s.R5 = torch.stack([s.rb, s.rh, s.gy, s.gx, b]).contiguous()
    def lk(s, v, sh, u): n = len(sh); o = torch.empty(n, 7, s.gh, s.gw, device=dev); _l.fk_stack_lk(_p(v[0]), _p(v[1]), _p(s.R5), _p(sh), _p(u), n, s.h, s.w, s.gh, s.gw, s.cell//2, _p(o), _st()); return o
    def follow(s, g, its=None, local=True):       # g (n, h, w) -> whole shift (n, 2: y, x px), local field (n, 2, gh, gw), local sharpness and how well it is known
        f = torch.fft.rfft2((g - g.mean((1, 2), keepdim=True))*s.edge); c = torch.fft.irfft2(f*s.lo*s.Rl, s=(s.h, s.w)).flatten(1).argmax(1); sh = torch.stack([(c//s.w + s.h//2) % s.h - s.h//2, (c % s.w + s.w//2) % s.w - s.w//2], 1).float()*2
        f = torch.fft.rfft2(g); v = [torch.fft.irfft2(f*q, s=(s.h, s.w)).contiguous() for q in (s.bp, s.hp)]; u = torch.zeros(len(g), 2, s.gh, s.gw, device=dev); its = its or s.its; solve = lambda a, b, c, r: torch.stack([(c*r[:, 0] - b*r[:, 1])/(a*c - b*b), (a*r[:, 1] - b*r[:, 0])/(a*c - b*b)], 1)
        for it in range(its + 1):
            o = s.lk(v, sh, u)
            if it == its: break
            if it == 0 or not local: t = o.sum((2, 3)); sh = (sh + solve(t[:, 0], t[:, 1], t[:, 2], t[:, 3:5]).clamp(-2, 2)).contiguous(); continue
            typ = o[:, [0, 2]].mean((1, 2, 3))[:, None, None]; m = s.sm(o[:, :5], s.k2); W = solve(m[:, 0] + .02*typ, m[:, 1], m[:, 2] + .02*typ, m[:, 3:]); m = s.sm(o[:, :5], s.k1); k = s.reg*typ; k0 = s.stiff*typ; u = (u + solve(m[:, 0] + k + k0, m[:, 1], m[:, 2] + k + k0, m[:, 3:] + k[:, None]*W - k0[:, None]*u).clamp(-2.5, 2.5)).contiguous()
        num, den = s.sm(o[:, 5:], s.k3).unbind(1); t = den.mean((1, 2), keepdim=True); return sh, u, num/(den + .1*t), den/(den + .1*t)
    def build(s, nmax=None, nref=96, bs=8, ref=None, plain=True, idx=None):      # ref: green picture (H, W) to follow, e.g. the stack of another capture: both stacks then lie on the same grid
        t0 = time.time(); idx = np.asarray(idx) if idx is not None else np.arange(s.N) if not nmax or nmax >= s.N else np.unique(np.linspace(0, s.N - 1, nmax).astype(int)); s.idx = idx; ir = idx[np.unique(np.linspace(0, len(idx) - 1, nref).astype(int))]; ir = np.r_[ir[len(ir)//2], np.delete(ir, len(ir)//2)]
        if ref is not None: s.reference(F.avg_pool2d(torch.as_tensor(ref, device=dev).float()[None, None], 2)[0, 0])
        else:
            gs = torch.cat([s.green(t).half().cpu() for _, t in Reader(s.path, ir, bs)]).float(); s.reference(gs[0].to(dev))
            for it in range(3):
                num = den = 0
                for a in range(0, len(gs), bs):
                    g = gs[a:a + bs].to(dev); sh, u, q, _ = s.follow(g, local=it > 0)
                    if it == 0: sh = sh - 0
                    w = s.take(torch.stack([g, torch.ones_like(g)], 1), sh, u); num = num + w[:, 0].sum(0); den = den + w[:, 1].sum(0)
                r = num/den.clamp(min=1); r = torch.where(den > .5*len(gs), r, r[den > .5*len(gs)].median()); s.reference(r)
            s.log(f'reference from {len(gs)} frames   [{time.time() - t0:.0f}s]'); del gs
        pat = sum('RGB'.index(c) << (2*i) for i, c in enumerate(s.pat)); acc = torch.zeros(2, 2, 6, s.H, s.W, device=dev); P = s.patch//2; ny, nx = (s.h - P)//(P//2) + 1, (s.w - P)//(P//2) + 1; s.py, s.px = np.arange(ny)*(P//2), np.arange(nx)*(P//2); hw = torch.hann_window(P, device=dev)[:, None]*torch.hann_window(P, device=dev)[None]
        S1 = torch.zeros(2, ny, nx, P, P//2 + 1, dtype=torch.complex64, device=dev); S2 = torch.zeros(ny, nx, P, P//2 + 1, device=dev); ns = 0; s.sh = np.zeros((len(idx), 2), np.float32); s.ur = np.zeros(len(idx), np.float32); Q = []; qm = None; every = max(1, len(idx)//(bs*100)); pos = {int(i): j for j, i in enumerate(idx)}; ky = torch.fft.fftfreq(P, device=dev)[:, None]/2; kx = torch.fft.rfftfreq(P, device=dev)[None]/2
        uu = torch.zeros(2, s.gh, s.gw, device=dev); u2 = torch.zeros(s.gh, s.gw, device=dev)
        for ib, (ix, t) in enumerate(Reader(s.path, idx, bs)):
            g = s.green(t); sh, u, q, conf = s.follow(g); n = len(ix); j0 = pos[int(ix[0])]; s.sh[j0:j0 + n] = sh.cpu().numpy(); s.ur[j0:j0 + n] = u.square().sum(1).mean((1, 2)).sqrt().cpu().numpy(); uu += u.sum(0); u2 += u.square().sum((0, 1))
            qm = q.mean(0) if qm is None else qm + (q.mean(0) - qm)*max(1/(ib + 1), .02); rel = (1 + conf*(q/qm.clamp(min=.05) - 1)).clamp(.05, 4); wt = rel**s.power; Q.append(q[:, ::4, ::4].half().cpu())
            _l.fk_stack_lay(_p(t.contiguous()), _p(sh), _p(torch.cat([u, wt[:, None]], 1).contiguous()), n, s.H, s.W, s.gh, s.gw, ctypes.c_float(s.cell), pat, int(plain), _p(acc[(j0//32) % 2]), _st())
            if ib % every == 0:                                                   # local seeing: spectra of the two green lattices, each patch moved by its own shift
                i0 = torch.as_tensor(s.py, device=dev); i1 = torch.as_tensor(s.px, device=dev); (a, b), (c, d) = s.G; two = torch.stack([t[:, a::2, b::2].float(), t[:, c::2, d::2].float()], 1); r = torch.round(sh/2).long(); yy = (i0[:, None] + torch.arange(P, device=dev))[None] + r[:, 0, None, None]; xx = (i1[:, None] + torch.arange(P, device=dev))[None] + r[:, 1, None, None]
                good = (yy.amin((0, 2)) >= 0)[:, None] & (yy.amax((0, 2)) < s.h)[:, None] & (xx.amin((0, 2)) >= 0)[None] & (xx.amax((0, 2)) < s.w)[None]; s.good = good if ib == 0 else s.good & good; yy, xx = yy.clamp(0, s.h - 1), xx.clamp(0, s.w - 1)
                um = F.avg_pool2d(F.pad(u, (0, 0, 0, 0)), s.patch//s.cell, s.patch//s.cell//2) + (sh - 2*r)[:, :, None, None]
                for j in range(n):
                    v = two[j][:, yy[j][:, None, :, None], xx[j][None, :, None, :]]; v = (v - (v*hw).sum((-1, -2), keepdim=True)/hw.sum())*hw; f = torch.fft.rfft2(v); ph = torch.exp(2j*math.pi*(ky*um[j, 0][..., None, None] + kx*um[j, 1][..., None, None])); f0, f1 = f[0]*ph, f[1]*ph*torch.exp(-2j*math.pi*(ky*(c - a) + kx*(d - b))); S1[0] += f0; S1[1] += f1; S2 += (f0*f1.conj()).real; ns += 1
        torch.cuda.synchronize(); s.S1, s.S2, s.ns = S1, S2, ns; s.acc = acc; Q = torch.cat(Q).float(); s.um = (uu/len(idx)).cpu().numpy(); s.u2 = float((u2/len(idx) - (uu/len(idx)).square().sum(0)).mean())
        s.log(f'{len(idx)} frames in {time.time() - t0:.0f}s; whole shift y {s.sh[:, 0].min():.0f}..{s.sh[:, 0].max():.0f} x {s.sh[:, 1].min():.0f}..{s.sh[:, 1].max():.0f} px; local shifts {s.u2**.5:.2f} px rms (both axes); GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GB'); s.t = time.time() - t0
    def save(s, out):
        o = {}
        for k, name in enumerate(('plain', 'sharp')):
            v = s.acc[:, k, :3]/s.acc[:, k, 3:].clamp(min=1e-3); o[name] = v.cpu().numpy().astype(np.float32); o['w_' + name] = (s.acc[:, k, 3:].sum(0)).half().cpu().numpy() if False else s.acc[:, k, 3:].sum(0).cpu().numpy().astype(np.float32)
        a = (s.S1[0]*s.S1[1].conj()).real/s.ns**2; b = s.S2/s.ns; a = a - (b - a)/s.ns; np.savez(out, **o, meanpow=a.cpu().numpy(), power=b.cpu().numpy(), good=s.good.cpu().numpy(), py=2*s.py, px=2*s.px, patch=s.patch, ns=s.ns, shift=s.sh, um=s.um, idx=s.idx, seconds=s.t)
if __name__ == '__main__':
    a = sys.argv; s = Stack(a[1]); s.build(int(a[3]) if len(a) > 3 else None); s.save(a[2])
