"""render: final images from the statistics of solve.py.  The only user input is the noise budget (sd of the noise on the target, % of its peak brightness); several budgets can be given at once.
  1. colours      red, green and blue are solved together (image.py) on a grid F times finer than the camera's pixels, after red and blue have been moved onto green (atmospheric refraction)
  2. smoothing    two rules fill in what the frames cannot decide: no negative light, and neighbouring SLOPES are similar except at edges (image.solve2; a rule on the brightness itself, BETA=0, turns the soft
                  darkening towards a limb into steps).  The scale beta on which slopes may change is measured: at the allowed noise, the image made from one half of the frames must predict the other half best
                  A step smaller than twice the allowed noise (per camera pixel) never counts as an edge, only as a gentle change: noise cannot draw contours
  2b. blur error  where the blur was calibrated on a small planet it is known to a few percent only, the same error in all frames: it counts like noise (temper), so that the picture does not bend
                  its outline to follow a wrong blur
  3. noise        the rule is never stronger than what predicts the unseen half of the frames best (RULE=1; stronger looks plastered).  What is left above the budget is removed by frequency (FILT=1): every scale is
                  kept according to signal and noise of the frames, 1/(1 + (mu noise/signal)^SOFT), mu from the budget; or by a wider beam where that keeps more.  Detail the frames do not support fades out
  4. calibrated blur   (small planets) the beam is not finer than the edge width which the error of the blur leaves open, and red and blue are brought onto the outline of green
  noise = sd((even - odd)/2) of the two independent halves of the frames, on the target's interior, for every colour
  5. fade-out     (FADE=1, default for planets; replaces 3) a picture of the rule as weak as the budget allows; what the rule took away is put back from the frames, frequency by frequency, up to the noise budget, and the beam is the finest
                  one whose edges do not ring and do not look painted: fade.py.  env RING=0.7 (ringing allowed / noise allowed), BEYOND=0.5 (% of the detail that may be finer than the telescope's limit, i.e. drawn by the rule), QUIET=0.6 (share of the budget that noise of the rule may fill), BEAM (fixed beam, px), SHOWFADE=1
usage: render.py label budget[,budget...] [name]     env F=2, FILT=1 (noise removed by frequency, signal/(signal + mu noise); 0: by a wider beam), FMIN=1.0 (px), RULE=1 (see 3), TGT=auto (or a fixed beam, e.g. G3w: Gaussian 3 px fwhm x band taper), BETA=auto (camera px; 0: rule on the brightness itself), EPS=auto (brightness per px), ITO=4000, CAPS
writes out/s15/{name}_n{budget}_{G,R,B}.fits (planes all, even, odd; camera pixels), _rgb.{fits,png} (camera pixels), _fine.{fits,png} (F times finer),
       _asinh.png (the picture to look at: F times finer, 16 bit, non-linear brightness; with GRAIN=1 also _asinh_grain.png: the same with 1 % of fine grain made by the computer, which hides that an enlarged picture has no
       texture below the telescope's limit; for the eye only, never in the data files),
       _view.png (enlarged, linear brightness), _natural.png (the same with the settings' white reference).  All others are linear in brightness unless GAMMA is set (display only; default 1)
white balance: _rgb, _fine, _view: red and blue scaled so that the target is grey on average;  _natural: red and blue divided by the colour of a white source in this camera ("white": [R/G, B/G] in the settings,
       e.g. measured on moonlight), nothing assumed about the target"""
import sys, os
if len(sys.argv) < 3 and __name__ == '__main__': sys.exit(__doc__)
if __name__ == '__main__' and int(os.environ.get('SATS', 1)):          # satellites that have a window of their own (beside.py): the same for each of them, then all into the file of the planet's picture
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import beside; L, J = beside.of(sys.argv[1])
    if L:
        import subprocess; env = dict(os.environ, SATS='0'); me = [sys.executable, '-u', sys.argv[0]]; name = sys.argv[3] if len(sys.argv) > 3 else sys.argv[1]; r = subprocess.call([*me, *sys.argv[1:]], env=env)
        if r: sys.exit(r)
        bad = [o for o in L if subprocess.call([*me, o['label'], sys.argv[2], f'{name}-{o["label"]}'], env=dict(env, CONTRAST='0'), stdout=open(f'data/{o["label"]}_render.log', 'w'))]; good = [o for o in L if o not in bad]
        for o in bad: print(f'WARNING: the picture of {o.get("name") or "a satellite"} failed, see data/{o["label"]}_render.log')
        for b in sys.argv[2].split(',') if good else []: print(f'{beside.join(name, float(b), good, J)}: with {", ".join(o.get("name") or "an unnamed satellite" for o in good)}')
        sys.exit(0)
import time, json, math, numpy as np, torch, cv2
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/fast')
from scipy import ndimage as ndi
from astropy.io import fits
import memory, fmfbd as fm, zero, coarse, image, fade, show, psfmodel as pm, provenance as prov; from fmfbd import dev
E = os.environ; t0 = time.time(); label = sys.argv[1]; BUD = [float(v) for v in sys.argv[2].split(',')]; name = sys.argv[3] if len(sys.argv) > 3 else label; prov.guard({f'data/fast_{label}.npz': 'statistics of all frames (solve.py)'}); Z = np.load(f'data/fast_{label}.npz'); before = json.loads(str(Z['inputs'])) if 'inputs' in Z.files else None
H, W = [int(v) for v in Z['crop'][2:]]; py_, px_ = [int(v) for v in Z['pad']]; g = fm.Grid(H, W) if Z['x'].shape[1:] == (fm.Grid(H, W).Hf, fm.Grid(H, W).Wf) else fm.Grid(H, W, *Z['x'].shape[1:]); assert (g.py, g.px) == (py_, px_); g.open = 'mean_0' in Z.files; TGT = E.get('TGT', 'auto'); F = int(E.get('F', 2 if 3*200*4*g.Hf*g.Wf < .85*memory.limit() else 1));          # drawn twice as fine as the camera's grid; not when even one picture of that size would not fit
if F == 1 and 'F' not in E: print(f'   (memory: {memory.limit()/1e9:.1f} GB on the card are not enough to draw {g.Hf} x {g.Wf} twice as fine: the picture has one pixel per grid point, half the size, its finest detail up to 6 % weaker)', flush=True)
ITO = int(E.get('ITO', 4000)); nk = len(Z['tags']); use = [int(v) for v in E['CAPS'].split(',')] if E.get('CAPS') else range(nk); FMIN = float(E.get('FMIN', 1.0)); os.makedirs('out/s15', exist_ok=True); pix = float(Z['pix']) if 'pix' in Z.files else 0.1054
WHITE = [float(v) for v in E['WHITE'].split(',')] if E.get('WHITE') else [float(v) for v in Z['white']] if 'white' in Z.files else None; f64, c128 = torch.float64, torch.complex128; say = lambda *a: print(*a, f'  [{time.time() - t0:.0f}s]', flush=True); freq = lambda f: (torch.fft.fftfreq(g.Hf*f, device=dev, dtype=f64)[:, None]*f, torch.fft.rfftfreq(g.Wf*f, device=dev, dtype=f64)[None]*f); KY, KX = freq(1); ky, kx = freq(F); k2 = ky**2 + kx**2
CH = [c for c, p in ((1, ''), (0, '0'), (2, '2')) if f'A{p}_0_0' in Z.files and str(c) in E.get('COL', '012')]; NAME = {0: 'R', 1: 'G', 2: 'B'}; P = {0: '0', 1: '', 2: '2'}; q = lambda n, h: g.fromq(torch.as_tensor(sum(Z[f'{n}_{h}_{k}'] for k in use), device=dev)); A, B, s2 = [], [], []
for c in CH: a = [q('A' + P[c], h).to(c128) for h in (0, 1)]; b = [q('B' + P[c], h).double() for h in (0, 1)]; A.append(torch.stack([a[0] + a[1], *a])); B.append(torch.stack([b[0] + b[1], *b])); s2.append(float(Z['sig2' if c == 1 else f'sig2_{c}']))
A, B = torch.stack(A, 1), torch.stack(B, 1)        # (all even odd, colour, frequencies)
gauss = lambda f, kk: torch.exp(-2*math.pi**2*(f/2.3548)**2*kk); crop = lambda a, f: a[..., g.py*f:(g.py + H)*f, g.px*f:(g.px + W)*f]; blur = lambda a, T, f: torch.fft.irfft2(torch.fft.rfft2(a.double())*T, s=(g.Hf*f, g.Wf*f))
# --- colours onto green: sub-pixel offset, brightness ratio
def fshift(a, dy, dx): return np.fft.irfft2(np.fft.rfft2(a)*np.exp(-2j*np.pi*(np.fft.fftfreq(a.shape[0])[:, None]*dy + np.fft.rfftfreq(a.shape[1])[None]*dx)), s=a.shape)
def onto(a, ref, its=25):        # least squares for shift, gain and offset on the target
    d = np.array(ndi.center_of_mass(np.where(ref > .2*np.percentile(ref, 99.5), ref, 0))) - np.array(ndi.center_of_mass(np.where(a > .2*np.percentile(a, 99.5), a, 0))); d = d*(not g.open); m = ndi.binary_dilation(ndi.gaussian_filter(ref, 2) > .05*np.percentile(ref, 99.5), iterations=6)
    if g.open: e_ = min(16, H//8, W//8); m[:e_] = m[-e_:] = False; m[:, :e_] = m[:, -e_:] = False          # the target is cut off at the border: shifted there, the picture shows its opposite side, which had stopped the alignment 1 px short on the Moon
    for _ in range(its):
        s_ = fshift(a, *d); gy, gx = (np.roll(s_, 1, 0) - np.roll(s_, -1, 0))/2, (np.roll(s_, 1, 1) - np.roll(s_, -1, 1))/2; M = np.stack([s_[m], np.ones(m.sum()), gy[m], gx[m]], 1); q_ = np.linalg.lstsq(M, ref[m], rcond=None)[0]; st = q_[2:]/q_[0]; d = d + np.clip(st, -1, 1)
        if np.abs(st).max() < 1e-4: break
    return d, 1/max(q_[0], 1e-6)
zero.LEVEL = dict(zip((1, 0, 2), Z['dark'].tolist())) if 'dark' in Z.files else {}; zero.install()          # brightness of "no light" (scattered light over the Moon)
def one(c): zero.now = [c]; return image
X0 = torch.stack([one(CH[i]).solve(A[:1, i:i + 1], B[:1, i:i + 1], [s2[i]], [0.1], iters=1500)[0, 0] for i in range(len(CH))]); lo_ = crop(blur(X0, gauss(3.0, KY**2 + KX**2), 1), 1).cpu().numpy(); off = {1: (0.0, 0.0)}; scale = [1.0]; zero.now = [1]
for i, c in list(enumerate(CH))[1:]: d, s_ = onto(lo_[i], lo_[0]); off[c] = d; scale.append(s_); A[:, i] = A[:, i]*torch.exp(-2j*math.pi*(KY*d[0] + KX*d[1])); X0[i] = torch.fft.irfft2(torch.fft.rfft2(X0[i].double())*torch.exp(-2j*math.pi*(KY*d[0] + KX*d[1])), s=(g.Hf, g.Wf)).float()
if len(CH) > 1: say('onto green (dy dx px, brightness relative to green): ' + '  '.join(f'{NAME[c]} {off[c][0]:+.2f} {off[c][1]:+.2f}, {scale[i]:.3f}' for i, c in enumerate(CH) if c != 1))
DIA, OBS, LAM = [float(Z[k]) if k in Z.files else v for k, v in (('D', 0.2), ('eps', 0.465), ('lam', 535e-9))]          # telescope and green wavelength of this solution (older files: this telescope)
MERR = float(E['MERR']) if E.get('MERR') else float(Z['blurerr']) if 'blurerr' in Z.files else 0.0          # error of a blur that was calibrated on a small planet (outline.py measures it); 0: the frames themselves determined the blur
def temper(err, dk=0.012):
    """the blur is not known exactly, and its error is the same in all frames: more frames do not reduce it.  The contrast that a scale has left is K = exp(-D); D is known to the relative error err, so
    the transfer is wrong by err*D: nothing at the coarsest scales (no light is lost), more where the blur takes more.  Every spatial frequency of the picture A/B then has the variance
    noise + (err D)^2 S  with S = mean power of the picture at that scale, and the frames count with the weight  noise/(noise + (err D)^2 S)"""
    kr = torch.sqrt(KY**2 + KX**2); kb = torch.linspace(0, .3, 140, device=dev, dtype=f64); W = torch.exp(-0.5*((kr[None] - kb[:, None, None])/dk)**2); i = (kr/.3*139).clamp(0, 138.999); j = i.long(); f = i - j; out = []
    for c in range(len(CH)): b = B[0, c].double(); vn = 2*s2[c]*g.Hf*g.Wf/b.clamp(min=1e-12); w = W*(b > 1e-6*b.max()); p = ((A[0, c].abs()**2/b.clamp(min=1e-12)**2 - vn)[None]*w).sum((1, 2))/w.sum((1, 2)).clamp(min=1e-12); l = p.clamp(min=1e-6*float(p.max())).log(); P_ = torch.exp(l[j]*(1 - f) + l[j + 1]*f); D = 0.5*torch.log(b.max()/b.clamp(min=1e-8*b.max())); out.append(vn/(vn + (err*D)**2*P_))
    return torch.stack(out)
BN = B                           # weight of the frames by their noise alone (fade.py)
if MERR > 0: TM = temper(MERR); say(f'blur exponent known to {100*MERR:g} %: weight of the frames in green at 0.01 0.02 0.04 0.06 0.08 0.10 0.13 cycles/px ' + ' '.join(f'{float(TM[0][(torch.sqrt(KY**2 + KX**2) - q).abs() < .004].median()):.2g}' for q in (.01, .02, .04, .06, .08, .10, .13))); A, B = A*TM[None], B*TM[None]
OPEN = 0.0                       # width (px fwhm) of an edge that the error of a calibrated blur leaves open: Gaussian whose exponent equals err*D, where the frames still count half
if MERR > 0: kr_ = torch.sqrt(KY**2 + KX**2); D_ = 0.5*torch.log((B[0, 0]/TM[0]).max()/(B[0, 0]/TM[0]).clamp(min=1e-30)); m_ = (TM[0] < .75) & (TM[0] > .25) & (kr_ > .01); OPEN = float((MERR*D_/(2*math.pi**2*kr_**2))[m_].median().sqrt())*2.3548 if m_.any() else 0.0; FMIN = max(FMIN, math.hypot(FMIN, OPEN)); say(f'an edge is known to {OPEN:.1f} px fwhm: finest beam {FMIN:.2f} px')
wk = torch.full((g.Wf//2 + 1,), 2.0, device=dev, dtype=f64); wk[0] = wk[-1] = 1
def misfit(x, i, c=0): X = torch.fft.rfft2(x.double()); return float(((0.5*B[i, c]*X.abs()**2 - (X.conj()*A[i, c]).real)*wk).sum()/(g.Hf*g.Wf)/(2*s2[c]))       # -log likelihood of half i (up to a constant)
MSK = {}
HPF = float(E.get('HPF', 14.0*fm.unit(DIA, pix, LAM)))   # px fwhm (2.67 lambda/D): noise = grain, differences of the halves on scales finer than this.  Coarser differences (brightness of large areas, a slightly different geometry) are errors, not grain: no beam takes them out
hp = lambda f: 1 - gauss(HPF, (KY**2 + KX**2) if f == 1 else k2)
def mask(r, f):                   # interior of the target; a target that fills the window (Moon) has no outline: everything but the steepest quarter, where a shift of .1 px would count as noise
    if f not in MSK and g.open:
        a = ndi.gaussian_filter(r.cpu().numpy(), 2.0*f); q_ = ndi.maximum_filter(np.hypot(*np.gradient(a)), 5*f); e_ = 8*f; m = q_ < np.quantile(q_, .75); m[:e_] = m[-e_:] = False; m[:, :e_] = m[:, -e_:] = False; MSK[f] = torch.as_tensor(m, device=dev)
    if f not in MSK:
        a = r.cpu().numpy(); m0 = ndi.gaussian_filter(a, 3*f) > 0.2*np.percentile(a, 99.9)
        for it in (6, 4, 3, 2, 1):
            m = ndi.binary_erosion(m0, iterations=it*f)
            if m.sum() > 80*f*f: break
        MSK[f] = torch.as_tensor(m, device=dev)
    return MSK[f]
def noise(Y, T): R = crop(blur(Y, T, F), F); m = mask(R[0, 0], F); D_ = crop(blur(Y[1] - Y[2], T*hp(F), F), F)/2; noise.all = 100*float(((R[1, 0] - R[2, 0])/2)[m].std()/torch.quantile(R[0, 0].reshape(-1)[::3*F*F], 0.999)); return [100*float(D_[c][m].std()/torch.quantile(R[0, c].reshape(-1)[::3*F*F], 0.999)) for c in range(len(CH))]
TB = gauss(FMIN, KY**2 + KX**2) if TGT == 'auto' else torch.as_tensor(pm.target_otf(TGT, torch.sqrt(KY**2 + KX**2).cpu().numpy(), 1, (torch.sinc(KY)*torch.sinc(KX)).cpu().numpy(), eps=OBS), device=dev); lod = LAM/DIA/math.radians(pix/3600)
POS = bool(int(E['POS'])) if 'POS' in E else not g.open          # brightness below 0 forbidden?  Next to a black sky it is a strong help.  A target that fills the window has none, scattered light lies over it, and a small error of the blur
                                                                 # makes deep shadows slightly negative: forbidden, the missing light piles up as a bright ring around the shadow
def solver(a, b, sg, lam, beta, x0, **kw): f = image.solve2 if beta else image.solve; x = f(a, b, sg, lam, *([beta] if beta else []), x0, eps=eps, pos=POS, **kw); return x, f.state
# --- scale of the slope rule: prediction of the other half at the allowed noise (green, camera pixels)
peak = float(np.quantile(lo_[0], 0.999))
def support(Y, dk=0.008):         # noise-to-signal power of the frames at every spatial frequency (green): noise from the statistics, signal = power of the picture at that scale, falling on smoothly where it drowns
    kr = torch.sqrt(KY**2 + KX**2); b = B[0, 0].double(); X = torch.fft.rfft2(crop_in(Y)); vn = 2*s2[0]*g.Hf*g.Wf/b.clamp(min=1e-12*b.max()); kb = torch.linspace(0, .5, 200, device=dev, dtype=f64); W = torch.exp(-0.5*((kr[None] - kb[:, None, None])/dk)**2); av = lambda v: (v[None]*W).sum((1, 2))/W.sum((1, 2)); S_ = av(X.abs()**2); n_ = torch.exp(av(vn.log())); ok = (S_ > 3*n_) & (kb > .03); i0 = int(torch.nonzero(~ok & (kb > .03))[0]); fit = ok.clone(); fit[i0:] = False; x = kb[fit].log(); y = S_[fit].log(); p = float(((x - x.mean())*(y - y.mean())).sum()/((x - x.mean())**2).sum())
    S_ = torch.where(kb < kb[i0], S_, S_[i0 - 1]*(kb/kb[i0 - 1]).clamp(min=1e-3)**p); i = (kr/.5*199).clamp(0, 198.999); j = i.long(); f = i - j; l = S_.log(); return vn/torch.exp(l[j]*(1 - f) + l[j + 1]*f), float(kb[i0])
def crop_in(Y): y = Y[0, 0].double(); return torch.nn.functional.avg_pool2d(y[None, None], F)[0, 0] if F > 1 else y
def gain(ns, mu):                 # weight of every spatial frequency on the fine grid: signal/(signal + mu noise)
    q = 1/(1 + (mu*ns)**SOFT); h = g.Hf//2; o = torch.zeros(g.Hf*F, g.Wf*F//2 + 1, device=dev, dtype=f64); o[:h, :g.Wf//2 + 1] = q[:h]; o[-h:, :g.Wf//2 + 1] = q[-h:]; return o*gauss(FMIN, k2)
FILT = int(E.get('FILT', 1)); SOFT = float(E.get('SOFT', 0.5));          # SOFT < 1: gentler fall-off than signal/(signal + noise), which would draw a thin bright line along sharp edges
RULE = float(E.get('RULE', 1.0)); BM = [round(FMIN*1.12**i, 3) for i in range(20)]          # allowed strength of the rule relative to the best for prediction (0: no limit, always the finest beam); beams tried
def curve(beta, LG):                  # noise (%), score of the blurred and of the plain image for a range of lambda
    ix = [i for l in LG for i in (1, 2)]; Y, _ = solver(A[ix][:, :1], B[ix][:, :1], s2[:1], [l/2 for l in LG for i in (1, 2)], beta, X0[None, :1].expand(len(ix), -1, -1, -1), iters=1200); R = blur(Y, TB, 1); m = mask(torch.as_tensor(lo_[0]), 1); h1 = hp(1); o = []
    for j in range(len(LG)): d = crop(blur(Y[2*j, 0] - Y[2*j + 1, 0], TB*h1, 1), 1)/2; o.append((100*float(d[m].std())/peak, (misfit(R[2*j, 0], 2) + misfit(R[2*j + 1, 0], 1))/2, (misfit(Y[2*j, 0], 2) + misfit(Y[2*j + 1, 0], 1))/2, *[100*float((crop(blur(Y[2*j, 0] - Y[2*j + 1, 0], gauss(b, KY**2 + KX**2)*h1, 1), 1)/2)[m].std())/peak for b in BM]))
    return np.array(o)
LG = [0.004*2.2**i for i in range(12)]; BE = [round(v*lod, 2) for v in (.4, .8, 1.6)] if E.get('BETA', 'auto') == 'auto' else [float(E['BETA'])]
def at(x, y, x0): o = np.argsort(x); return float(np.interp(x0, x[o], y[o]))
def run(lam, om, its, warm=None): Y, run.state = solver(A, B, [v*o for v, o in zip(s2, om)], [lam, lam/2, lam/2], beta, X0[None].expand(3, -1, -1, -1), F=F, iters=its, scale=scale, warm=warm, keep=True); return Y          # om: a colour that would be too noisy counts less against the smoothing rule
kc = DIA*np.radians(pix/3600)/LAM; w2 = torch.full((g.Wf*F//2 + 1,), 2.0, device=dev, dtype=f64); w2[0] = 1
def halves(Y):                    # agreement of the two halves, band by band, in green on the target
    f = torch.sqrt(k2); a, b = [torch.fft.rfft2(Y[i, 0].double()) for i in (1, 2)]; m = torch.zeros(g.Hf*F, g.Wf*F, dtype=torch.bool, device=dev); crop(m, F)[...] = torch.as_tensor(ndi.binary_dilation(mask(None, F).cpu().numpy(), iterations=8*F), device=dev); o = []
    for l, h in ((.10, .13), (.13, .16), (.16, .19), (.19, .22), (.22, .26), (.26, .32)): w = torch.sigmoid((f - l)/.003)*torch.sigmoid((h - f)/.003); p, r = [torch.fft.irfft2(z*w, s=(g.Hf*F, g.Wf*F))[m] for z in (a, b)]; o.append(f'{pix/l:.2f}-{pix/h:.2f}": {float((p*r).mean()/(p.std()*r.std())):.2f}')
    return '  '.join(o)
def trusted(FD):                  # -> share of the detail of every size that may be put back: agreement r of the two halves inside the target, for all frames together 2 r/(1 + r); never rising again towards finer sizes
    Y = FD.back([0.]*len(CH), FMIN); f = torch.sqrt(k2); m = torch.zeros(g.Hf*F, g.Wf*F, dtype=torch.bool, device=dev); crop(m, F)[...] = torch.as_tensor(ndi.binary_erosion(mask(None, F).cpu().numpy(), iterations=max(1, int(lod*F))), device=dev); o = []; e = [.02*1.13**i for i in range(26)]; c_ = [math.sqrt(a*b) for a, b in zip(e, e[1:])]
    if int(m.sum()) < 40*(lod*F)**2: return None          # too small a target to tell
    for c in range(len(CH)):
        a, b = [torch.fft.rfft2(Y[i, c].double()) for i in (1, 2)]; r = []
        for l, h in zip(e, e[1:]): w = torch.sigmoid((f - l)/.002)*torch.sigmoid((h - f)/.002); p, q_ = [torch.fft.irfft2(z*w, s=(g.Hf*F, g.Wf*F))[m] for z in (a, b)]; r.append(float((p*q_).mean()/(p.std()*q_.std()).clamp(min=1e-30)))
        r = np.clip(r, 0, 1); r = np.minimum.accumulate(2*r/(1 + r)); say(f'   {NAME[CH[c]]}: put back at most ' + '  '.join(f'{pix/k_:.2f}": {100*v:.0f}%' for k_, v in zip(c_, r) if .5 < k_*lod < 1.3)); o.append(torch.as_tensor(np.interp(torch.sqrt(FD.K2).cpu().numpy(), c_, r), device=dev, dtype=f64))
    return torch.stack(o)
rec = prov.record([before] if before else None); clean = bool(before) and prov.check(rec); u16 = lambda v, wp: (np.clip(v/wp, 0, 1)*65535 + .5).astype(np.uint16)
FADE = int(E.get('FADE', 0 if g.open else 1)) and TGT == 'auto'; RING = float(E.get('RING', 0.7)); QUIET = float(E.get('QUIET', 0.6)); BEYOND = float(E.get('BEYOND', 0.5)); FD = None          # FADE=1: a picture of the rule as weak as the budget allows, what it took away is put back up to the budget (fade.py); 0: a budget is met by the rule and a filter (older pictures; still the default for targets that fill the window: on a Moon tile with few frames FADE=1 is softer at .44 %, better at 1 %)
CUR = None; GRAIN = float(E.get('GRAIN', 0))          # GRAIN=1: a second picture for the eye with fine grain made by the computer (show.dither), rms in % of full brightness; no data file is touched
def look(a, order, wb):          # picture for the eye: non-linear brightness (show.curve), F times finer than the camera; natural colours if the white of the camera is known, else grey on average
    w = (1/WHITE[0], 1, 1/WHITE[1]) if WHITE is not None and len(CH) == 3 else wb; v = np.stack([a[i]*q for i, q in zip(order, w)], -1).astype(float); top = 1.03*np.percentile(v, 99.95); m = float(np.median(v[v[..., 1] > .3*top])); v, top = show.fit(v, top); return show.curve(v, m, top, soft=.5)
def rule_picture(N, old=None):   # the rule at the strength that predicts unseen frames best, or stronger where its own (patchy) noise would fill more than QUIET of the budget N - what it takes away is put back anyway.  Not stronger than needed: a strong rule rounds the edges, and what is put back up to the noise limit then rings beside them (simulation: 1.19 % at 36 x the best strength, .94 at 4 x, .80 at 1 x); steps below twice the noise of the frames at 2/3 of the telescope's limit are no edges
    global eps, beta, lam, lamc, om, CUR
    if CUR is None: Ef = torch.where(B > 1e-9*B.amax((2, 3), keepdim=True), A/B.clamp(min=1e-300), 0); nf = noise(torch.fft.irfft2(image.finer(Ef, F)*F**2, s=(g.Hf*F, g.Wf*F)), gauss(.67*lod, k2)*(k2 < lod**-2))[0]; eps = 2*nf/100*peak if E.get('EPS', 'auto') == 'auto' else float(E['EPS']); 
    if CUR is None:
        CU, old_ = {}, []
        for _ in range(4):          # strengths of the rule tried: more of them while the best one lies at an end (the list grows; when it was moved instead, the strength that the noise budget needs fell out of it)
            new = [l for l in LG if l not in old_]; add = {b: curve(b, new) for b in BE}; CU = {b: np.concatenate([CU[b], add[b]]) if CU else add[b] for b in BE}; CU = {b: v[np.argsort(old_ + new)] for b, v in CU.items()}; LG[:] = old_ = sorted(old_ + new); beta = min(CU, key=lambda b: CU[b][:, 2].min()); i_ = int(np.argmin(CU[beta][:, 2]))
            if 0 < i_ < len(LG) - 1: break
            LG[:] = [LG[0]*2.2**-i for i in range(8, 0, -1)] + LG if i_ == 0 else LG + [LG[-1]*2.2**i for i in range(1, 9)]; say(f'best strength of the rule at the end of the list: now {LG[0]:.2g} ... {LG[-1]:.2g}')
        CUR = (CU, nf)
    CU, nf = CUR; lamc = LG[int(np.argmin(CU[beta][:, 2]))]/2; ib = int(np.argmin(np.abs(np.array(BM) - max(FMIN, .5*lod)))); lq = math.exp(at(np.log(CU[beta][:, 3 + ib]), np.log(LG), math.log(QUIET*N))); new = max(RULE*lamc, lq)
    if old is not None and abs(math.log(new/lam)) < .05: return old
    if old is not None: old.__dict__.clear()          # the pictures of the last budget give way first: with a large picture both sets do not fit
    memory.quiet()
    lam = new; om = [1.0]*len(CH)
    say(f'rule: lambda {lam:.3g} ({RULE*lamc:.3g} predicts unseen frames best, {lq:.3g} keeps its own noise at {QUIET:g} x the budget of {N:g} %), slope scale {beta:g} px; noise of the frames alone at {.67*lod:.1f} px {nf:.2f} %: steps below {eps:.2g} are no edges'); Y = run(lam, om, ITO); fd = None
    for t in range(4):            # a colour which is too noisy for the budget even without anything put back: more smoothing, for this colour only
        n = noise(Y, gauss(max(FMIN, .5*lod), k2)); hot = [c for c in range(1, len(CH)) if n[c] > .97*max(N, n[0])]
        if not hot or t == 3: break
        for c in hot: om[c] = min(om[c]*(n[c]/(.9*max(N, n[0])))**3.5, 50.0)
        Y = run(lam, om, 1500, run.state)
    run.state = None; fd = fade.Fade(A, B, Y, F, KY, KX, k2, gauss, noise, crop, lod, peak, BN); fd.trust = trusted(fd) if int(E.get('TRUST', 1)) else None; fd.test(lambda a, b: solver(a, b, s2[:1], [lam]*3, beta, X0[None, :1].expand(3, -1, -1, -1), F=F, iters=ITO//2)[0]); say('noise of the picture of the rule ' + ' '.join(f'{NAME[c]} {v:.2f}' for c, v in zip(CH, noise(Y, gauss(max(FMIN, .5*lod), k2)))) + f' % at {max(FMIN, .5*lod):.1f} px' + (f'; extra smoothing R {om[1]:.2f} B {om[2]:.2f}' if len(CH) == 3 else '')); return fd
for N in BUD:
    Y = R = S = Pw = ST = None; torch.cuda.empty_cache(); fb = FMIN; T = gauss(fb, k2) if TGT == 'auto' else torch.as_tensor(pm.target_otf(TGT, torch.sqrt(k2).cpu().numpy(), 1, (torch.sinc(ky)*torch.sinc(kx)).cpu().numpy(), eps=OBS), device=dev)
    if FADE:
        FD = rule_picture(N, FD); fb, mu, rg, n0, n1 = FD.choose(N, RING, FMIN, beam=float(E['BEAM']) if E.get('BEAM') else None, most=BEYOND); T = gauss(fb, k2); Y = FD.back(mu, fb); trace = [0]; kr_ = torch.sqrt(KY**2 + KX**2); sh = FD.share(mu, fb)[0]
        if E.get('SHOWFADE'): print('   beam, noise of the rule alone, ringing, blur: ' + ' | '.join(' '.join(f'{v:.2f}' for v in q) for q in FD.table))
        say(f'budget {N:g} %: finest beam whose edges ring at most {RING:g} x the noise and with at most {BEYOND:g} % of detail from the rule alone: {fb:.2f} px (ringing {rg:.2f} %); noise without / with everything put back ' + ' '.join(f'{NAME[c]} {a:.2f}/{b:.2f}' for c, a, b in zip(CH, n0, n1)) + ' %; share put back at ' + ' '.join(f'{pix/k_:.2f}": {100*float(sh[(kr_ - k_).abs() < .004].median()):.0f}%' for k_ in (.10, .12, .14, .16, .17, .18, .19, .20)) + ('' if n1[0] > N else '   (the frames have no more noise to give: budget not used up)'))
    else:
        wide = False; eps = 2*N/100*peak if E.get('EPS', 'auto') == 'auto' else float(E['EPS']); CU = {b: curve(b, LG) for b in BE}; best = {b: LG[int(np.argmin(c[:, 2]))]/2 for b, c in CU.items()}          # (the halves were made with half of lambda: the same balance between frames and rule as in the image from all frames)
        sc = {b: at(np.log(c[:, 0]), c[:, 1], math.log(N)) for b, c in CU.items()}; beta = min(sc, key=sc.get); lamc = best[beta]; lam = math.exp(at(np.log(CU[beta][:, 0]), np.log(LG), math.log(N))); om = [1.0]*len(CH)
        if RULE and TGT == 'auto':     # the rule may not be stronger than what predicts unseen frames best: the rest of the noise is taken out by a wider beam, which flattens nothing
            lim = {b: RULE*best[b] for b in BE}; pl = {b: float(c[:, 2].min()) for b, c in CU.items()}; b_ = min(pl, key=pl.get)
            if lam > lim[beta]:
                beta = b_; lamc = best[beta]; lam = lim[beta]; nb = [at(np.log(LG), np.log(CU[beta][:, 3 + i]), math.log(lam)) for i in range(len(BM))]; fb = float(np.interp(-math.log(N), -np.array(nb), BM)); T = gauss(fb, k2); say(f'budget {N:g} %: rule at {RULE:g} x the strength that predicts unseen frames best (slope scale {beta:g} px), beam widened to {fb:.2f} px')
                if FILT: wide = True
        say(f'budget {N:g} %: at this noise, -log likelihood of the other half above the best, for slope scale ' + '  '.join(f'{b:g} px: {v - min(sc.values()):.0f}' for b, v in sc.items()) + f' -> {beta:g} px; steps below {eps:.2g} are no edges; start with lambda {lam:.3g}'); Y = run(lam, om, 2000); ST = run.state
        if wide:                      # what the frames support stays, what drowns in noise goes: mu from the noise budget
            ns, klim = support(Y); lo, hi = -14.0, 14.0
            for _ in range(26): mu = (lo + hi)/2; lo, hi = (mu, hi) if noise(Y, gain(ns, math.exp(mu)))[0] > N else (lo, mu)
            Tb = T; T = gain(ns, math.exp(hi)); q_ = 1/(1 + (math.exp(hi)*ns)**SOFT); kr_ = torch.sqrt(KY**2 + KX**2); say(f'filter by frequency instead of a beam: mu {math.exp(hi):.3g}, signal above noise up to {klim:.3f} cycles/px ({pix/klim:.2f} arcsec); share kept at ' + ' '.join(f'{pix/k_:.2f}": {100*float(q_[(kr_ - k_).abs() < .004].median()):.0f}%' for k_ in (.05, .08, .10, .12, .14, .16, .18, .20)) + f'   (a {fb:.2f} px beam: ' + ' '.join(f'{100*math.exp(-2*math.pi**2*(fb/2.3548)**2*k_*k_):.0f}%' for k_ in (.05, .08, .10, .12, .14, .16, .18, .20)) + ')')
        if wide:
            kg = lambda t, k_: float(t[(torch.sqrt(k2) - k_).abs() < .004].median()); less = [f for f in (.15, .3, .45, .6, .75) if kg(T, f*klim) < kg(Tb, f*klim)]
            if less: T = Tb; say('   the filter keeps less than the beam at a supported scale: beam used')
        if MERR > 0 and len(CH) > 1:   # small planet, blur calibrated in green: an error of the blur in red or blue moves that colour (coloured rims).  All colours show the same disk: centres of the outlines are brought together
            def centre(a): w = torch.sigmoid((a/torch.quantile(a.reshape(-1)[::3], .995) - .5)/.04); return np.array([float((w*torch.arange(a.shape[i], device=dev).view(-1, 1) if i == 0 else w*torch.arange(a.shape[1], device=dev)).sum()/w.sum())/F for i in (0, 1)])
            for _ in range(4):
                Q = crop(blur(Y, T, F), F)[0]; ce = [centre(q_) for q_ in Q]; mv = [ce[i] - ce[0] for i in range(len(CH))]
                for i in range(1, len(CH)): A[:, i] = A[:, i]*torch.exp(2j*math.pi*(KY*mv[i][0] + KX*mv[i][1]))
                say('   colours apart by (y, x px): ' + ' '.join(f'{NAME[c]} {mv[i][0]:+.2f} {mv[i][1]:+.2f}' for i, c in enumerate(CH) if i))
                if max(abs(v).max() for v in mv) < .03: break
                Y = run(lam, om, 1500, ST); ST = run.state
        XM = math.log(50.0); L = [math.log(lam)]*len(CH); prev = None; last = False; trace = []        # smoothing strength of every colour (log); noise ~ exp(p L), p from the last two steps; red and blue are never smoothed less than green
        for step in range(24):
            n = noise(Y, T); ln = [math.log(v) for v in n]; trace.append(f'{n[0]:.2f}'); tol = [.015 if c == 0 else .03 for c in range(len(CH))]; act = [c for c in range(len(CH)) if (abs(ln[c] - math.log(N)) > tol[c] if (c == 0 or L[c] > L[0] + 1e-6) else ln[c] > math.log(N) + tol[c]) and not (c > 0 and L[c] > L[0] + XM - 1e-6 and ln[c] > math.log(N))]
            if not act or L[0] < math.log(1e-7):
                if last: break
                last = True; Y = run(lam, om, ITO, ST); ST = run.state          # converged?  the noise must still be right after many more iterations
                prev = None if not act else prev; continue
            last = False; new = list(L)
            for c in act: d = L[c] - prev[0][c] if prev else 0.0; p = min(max((ln[c] - prev[1][c])/d, -1.0), -.12) if abs(d) > .03 else -.3; new[c] = L[c] + max(min((math.log(N) - ln[c])/p, 2.5), -2.5)
            prev = (L, ln); new = [new[0]] + [min(max(v if abs(ln[0] - math.log(N)) < .1 else new[0] + L[i + 1] - L[0], new[0]), new[0] + XM) for i, v in enumerate(new[1:])];      # green first, red and blue follow; at most exp(XM) times more smoothing than green
            L = new; lam = math.exp(L[0]); om = [math.exp(v - L[0]) for v in L]; Y = run(lam, om, 1500, ST); ST = run.state
    R = blur(Y, T, F); n = noise(Y, T)
    if g.open and int(E.get('COARSE', 1)) and 'mean_0' in Z.files:          # contrast of the coarse scales against the plain mean frames (coarse.py)
        px = lambda a: torch.nn.functional.avg_pool2d(a[None, None], F)[0, 0].cpu().numpy() if F > 1 else a.cpu().numpy(); sc_, g_, msg = coarse.gain(px(crop(R[0, 0], F)), [Z[f'mean_{k}'][g.py:g.py + H, g.px:g.px + W].astype(float) for k in use], [float(Z[f'r0_{k}']) for k in use], [Z[f'stat_{k}'] for k in use], [float(Z['n'][:, k].sum()) for k in use], DIA, OBS, LAM, pix)
        if E.get('COARSEG'): g_ = np.array([float(v) for v in E['COARSEG'].split(',')]); msg += ' | contrast kept, given by hand: ' + ' '.join(f'{100*v:.0f}' for v in g_) + ' %'
        R = blur(Y, T*torch.as_tensor(coarse.curve(torch.sqrt(k2).cpu().numpy(), sc_, g_), device=dev), F); say('coarse contrast: ' + msg)
    pre = f'{name}_n{N:g}'; Rf = crop(R, F).float().cpu().numpy(); ker = torch.tensor([.25, .5, .25], device=dev, dtype=f64) if F == 2 else None
    Rn = crop(torch.nn.functional.conv2d(torch.nn.functional.pad(R.reshape(-1, 1, g.Hf*F, g.Wf*F), (1, 1, 1, 1), mode='circular'), (ker[:, None]*ker[None])[None, None])[..., ::2, ::2].reshape(3, len(CH), g.Hf, g.Wf), 1).float().cpu().numpy() if F == 2 else crop(R, F)[..., ::F, ::F].float().cpu().numpy()      # camera pixels: mean over the pixel's area
    S = torch.fft.rfft2(R[0, 0]); Pw = w2*S.abs()**2; share = 100*float(Pw[k2 > kc**2].sum()/Pw[k2 > .02**2].sum()); tgt = f'G{fb:.2f}' if TGT == 'auto' else TGT
    say(f'budget {N:g} %: ' + (f'beam {fb:.2f} px fwhm ({fb*pix:.2f} arcsec), ' if TGT == 'auto' else f'beam {TGT}, ') + f'lambda {lam:.3g} ({lam/lamc:.2f} x the best for prediction), slope scale {beta:g} px, steps up to {eps:.2g} are no edges; noise ' + ' '.join(f'{NAME[c]} {n[i]:.2f}' for i, c in enumerate(CH)) + f' % (all differences of the halves, coarse ones too: {noise.all:.2f} %)' + (f'; extra smoothing R {om[1]:.2f} B {om[2]:.2f}' if len(CH) == 3 else '') + f'; {len(trace)} trials'); print(f'   detail beyond the telescope\'s limit {pix/kc:.2f}" in the green picture (from the rules, not measured): {share:.2f} % of all detail finer than {pix/.02:.1f}"'); print('   agreement of the two halves of the frames in green, by size of the detail: ' + halves(Y))
    inp = f'out/s15/{pre}_inputs.json'; json.dump(rec, open(inp, 'w'), indent=1); hd = fits.Header(); hd['ORIGIN'] = 'measured frames only' if clean else 'not verified'; hd['INPUTS'] = inp; hd['BEAM'] = tgt; hd['BUDGET'] = N; hd['LAMBDA'] = lam; hd['SLOPE'] = (beta, 'px'); hd['STEP'] = (eps, 'smaller steps are no edges'); [hd.__setitem__(q_, (v_, 'white of the camera relative to green')) for q_, v_ in zip(('WHITE_R', 'WHITE_B'), WHITE or ())]; hd['RINGING'] = (round(rg, 3) if FADE else -1, '% of peak next to edges, test object'); hd['BEYOND'] = (round(share, 3), '% of detail beyond the telescope limit')
    for i, c in enumerate(CH): hd['NOISE'] = round(n[i], 4); fits.writeto(f'out/s15/{pre}_{NAME[c]}.fits', Rn[:, i], hd, overwrite=True)
    order = [CH.index(c) for c in (0, 1, 2)] if len(CH) == 3 else [0, 0, 0]
    for tag, a in (('rgb', Rn[0]), ('fine', Rf[0])):
        G_ = a[0].astype(float); f = F if tag == 'fine' else 1; m = ndi.binary_erosion(ndi.gaussian_filter(G_, 3*f) > .5*np.percentile(G_, 99.5), iterations=5*f); m = m if m.sum() > 50 else G_ > .5*np.percentile(G_, 99.5); wb = [np.median(G_[m])/np.median(a[i][m]) for i in order]; rgb = np.stack([a[i]*w for i, w in zip(order, wb)], -1).astype(float)
        fits.writeto(f'out/s15/{pre}_{tag}.fits', np.stack([a[i] for i in order]).astype(np.float32), hd, overwrite=True); v = u16(rgb, show.white(rgb, 1.05*np.percentile(rgb, 99.99)))[..., ::-1]; cv2.imwrite(f'out/s15/{pre}_{tag}.png', v)
    try: import onefile; onefile.complete(name, N, label); say(f'out/s15/{pre}_fine.fits holds everything for the post-processing: it can be copied and opened anywhere')
    except Exception as e_: print(f'WARNING: {pre}_fine.fits holds only the picture: {type(e_).__name__}: {e_}')          # the working files still serve post.py here
    show_ = lambda v, f_: cv2.imwrite(f_, (255*np.clip((b_ := cv2.resize(v.astype(np.float32), None, fx=1.7, fy=1.7, interpolation=cv2.INTER_CUBIC) if max(v.shape) < 1200 else v)/show.white(b_, 1.03*np.percentile(b_, 99.95)), 0, 1)[..., ::-1]**(1/float(E.get('GAMMA', 1))) + .5).astype(np.uint8)); show_(rgb, f'out/s15/{pre}_view.png'); hd['WB_R'], hd['WB_B'] = round(float(wb[0]), 4), round(float(wb[2]), 4)
    cv2.imwrite(f'out/s15/{pre}_asinh.png', (65535*look(Rf[0], order, wb) + .5).astype(np.uint16)[..., ::-1]); GRAIN and cv2.imwrite(f'out/s15/{pre}_asinh_grain.png', (65535*show.dither(look(Rf[0], order, wb), GRAIN) + .5).astype(np.uint16)[..., ::-1])
    if WHITE is not None and len(CH) == 3: show_(np.stack([Rf[0][order[0]]/WHITE[0], Rf[0][order[1]], Rf[0][order[2]]/WHITE[1]], -1), f'out/s15/{pre}_natural.png')
if int(E.get('CONTRAST', 1)):          # last output: measured contrast against the size of the detail (contrast.py); a failure here must not cost the picture
    try: import contrast; torch.cuda.empty_cache(); [contrast.run(name, N, label, log=lambda *a: print(*a, flush=True)) for N in BUD]; say('contrast measured')
    except Exception as e_: print(f'no contrast plot: {type(e_).__name__}: {e_}')
say(f'origin: {"measured frames only" if clean else "not verified"}; wrote out/s15/{name}_n*')
