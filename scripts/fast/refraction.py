"""refraction: the atmosphere (and what is left of it after a dispersion corrector) shifts every wavelength by a different amount.  Between the colours this is an offset, inside one colour band a blur.
Both follow from one vector, which the raw frames show directly: the offsets of the red and the blue from the green lattice of the mean frame, divided by the difference of the refractivity of air.
No ephemeris, site or corrector data needed.
  measure(c, ...)   -> dict(vec: image shift (y, x) in px per unit refractivity x 1e6, red, blue: offsets from green, px, rest: misfit of the one-vector model, px)
  shifts(vec, lams, weights)  -> image shift (y, x) of every wavelength relative to the band's centre, px"""
import math, numpy as np, torch
import fmfbd as fm, memory; from detector import Detector
dev = 'cuda'
def air(l): s = (1e3/np.asarray(l, float))**2; return 1e-2*(8060.51 + 2480990/(132.274 - s) + 17455.7/(39.32957 - s))      # refractivity of air x 1e6 (Peck & Reeder), l in nm
def centre(band): L = fm.wavelengths(band); w = np.exp(-0.5*((L - band[0])/band[1])**2); return float((w*air(L)).sum()/w.sum())
def spread(band): L = fm.wavelengths(band); w = np.exp(-0.5*((L - band[0])/band[1])**2); w /= w.sum(); q = air(L); return float(np.sqrt((w*(q - (w*q).sum())**2).sum()))
def shifts(vec, lams, al): n = air(lams); al = np.asarray(al, float); n = n - (al*n).sum()/al.sum(); return np.outer(n, vec)
@memory.again
def measure(c, crop, bands, wbs, n=1024, kmax=0.04, taper=0.0, max_px=60.0, det=None):
    """c: capture (path, reg, ref, det or setting); bands: {0: red, 1: green, 2: blue} (centre, sd in nm); wbs: white balance factors of the camera x 128, or det: camera of a colour (function).  Whole capture, n frames.  All px: working grid"""
    y0, x0, H, W = crop; idx = np.unique(np.linspace(0, c['N'] - 1, n).astype(int)); wbs = {1: c.get('wb', 128), **{int(k): v for k, v in wbs.items()}}; F = {}; A = {}; pitch = 2*fm.ZOOM; ky = fm.raster(H//2, pitch)[:, None]; kx = fm.rrast(W//2, pitch)[None]
    u = lambda m: torch.sin(math.pi*(torch.arange(m, device=dev) + .5)/m).clamp(max=math.sin(math.pi*max(taper, 1e-6)))/math.sin(math.pi*max(taper, 1e-6)) if taper else torch.ones(m, device=dev); win = u(H//2)[:, None]*u(W//2)[None]
    for ch in (0, 1, 2):
        fr = fm.Frames(c['path'], c['reg'], idx, crop, ch, ref=c['ref'], chunk=max(16, int(4e8/(H*W*4)))); dt_ = det(ch) if det is not None and 'setting' not in c else Detector.sv705c(c['setting'], wbs[ch], rule=c.get('hotfilter', True), **({'b_e': c['bes'][ch]} if 'bes' in c else {})) if 'setting' in c else c['det']; S = 0
        for k, (sy, sx) in enumerate(fr.sub): I = dt_.light(sum(dt_.lin(b).sum(0) for b in fr.D[:, k].split(memory.portion(256, 16*fr.D[0, 0].numel(), .3)))/fr.n); I = (I - (torch.quantile(I.reshape(-1), 0.1) if not taper else I.mean()))*win; S = S + torch.fft.rfft2(I.double())*torch.exp(-2j*math.pi*(ky*sy + kx*sx))/len(fr.sub)
        F[ch] = S; A[ch] = fr.n; del fr
    kr = torch.sqrt(ky**2 + kx**2); m = (kr > 0.004) & (kr < kmax); Y, X = (2*math.pi*ky*torch.ones_like(kr))[m], (2*math.pi*kx*torch.ones_like(kr))[m]; o = {}
    for ch in (0, 2):
        P = F[ch]*torch.conj(F[1]); q = torch.fft.irfft2((P*m).to(torch.complex64), s=(H//2, W//2)); i = int(q.argmax()); d = np.array([(i//(W//2) + H//4) % (H//2) - H//4, (i % (W//2) + W//4) % (W//2) - W//4], float)*pitch; d = d*(np.abs(d).max() > 6)          # far apart (low altitude, no corrector): start from the best overlap
        for _ in range(25):
            p = (P*torch.exp(2j*math.pi*(ky*d[0] + kx*d[1])))[m]; w = p.abs(); f = torch.angle(p); H_ = torch.stack([torch.stack([(w*Y*Y).sum(), (w*Y*X).sum()]), torch.stack([(w*Y*X).sum(), (w*X*X).sum()])]).cpu().numpy(); g_ = torch.stack([(w*Y*f).sum(), (w*X*f).sum()]).cpu().numpy(); st = -np.linalg.solve(H_, g_); d = d + np.clip(st, -1.0, 1.0)
            if np.abs(st).max() < 1e-5: break
        o[ch] = d
    q = {ch: centre(bands[ch]) for ch in (0, 1, 2)}; dn = np.array([q[0] - q[1], q[2] - q[1]]); D = np.stack([o[0], o[2]]); v = (dn[:, None]*D).sum(0)/(dn**2).sum(); r = D - dn[:, None]*v; rest = float(np.sqrt((r**2).sum(1).mean())); ok = np.abs(D).max() < max_px and rest < 0.6*np.hypot(*D.T).max() + 0.15
    return dict(vec=v if ok else np.zeros(2), red=o[0], blue=o[2], rest=rest, ok=bool(ok), blur=[float(np.hypot(*v))*spread(bands[ch]) if ok else 0.0 for ch in (0, 1, 2)])
