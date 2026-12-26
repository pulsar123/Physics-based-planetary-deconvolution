"""framepower: contrast of a solution, scale by scale, from the power of the raw frames (speckle interferometry on the target itself).
The solver describes every frame by one wavefront.  What it leaves out (change of the wavefront during the exposure, air cells finer than its terms, differences over the field) weakens the finest scales of the picture,
although the frames contain them.  The power of the frames, free of noise (product of the two green pixel lattices), averaged over all frames, must equal the power of the model:
    contrast factor f(k) = sqrt(power of the frames / power of the model) x (share of the picture that the smoothing has left)      -> statistics A/f, B/f^2, so the noise grows as it must
Null test: beyond the telescope's limit both must be zero.  Errors from the spread between captures and halves; a factor that is not significant is drawn towards 1.  No knowledge about the target enters.
Red and blue get the factor of green at the same spatial frequency k: the lost contrast goes with (baseline = wavelength x k)^(5/3)/wavelength^2 = k^(5/3) wavelength^(-1/3), nearly the same for all colours.
   framepower.py CONFIG STATE LABEL OUT [col ...]      state and data/fast_LABEL.npz of the same run -> data/fast_OUT.npz"""
import sys, json, time, numpy as np, torch; sys.path[:0] = [p for p in ('scripts/fast', 'scripts') if p not in sys.path]; import fmfbd as fm, solve
def periods(limit): return np.r_[limit*1.05*1.12**np.arange(20)[::-1], limit*np.array([.90, .85, .80])]          # tiles of +-6 %; the last three: null test
def power(P, per, say=print):
    R = []; tag = []
    for h in (0, 1):
        for k, c in enumerate(P.caps): s = P.S[h][k]; r = P.sols[h].agreement(s, P.x[h].float(), n=s.n, periods=tuple(per)); R.append([s.n*np.nan_to_num(r['frames']), s.n*np.nan_to_num(r['model']), s.n*np.nan_to_num(r['slope']*r['model'])]); tag.append(c['tag'])
    return np.array(R), tag
def ratio(R):          # frames/model over everything, error by leaving one group out
    F, M = R[:, 0], R[:, 1]; n = len(R); r = F.sum(0)/np.maximum(M.sum(0), 1e-12); J = np.array([(F.sum(0) - F[i])/np.maximum(M.sum(0) - M[i], 1e-12) for i in range(n)]); return r, np.sqrt((n - 1)/n*((J - J.mean(0))**2).sum(0))
def kept(A, B, x, per):          # share of every scale that the smoothing has left in the pictures x (each half against the unsmoothed other half)
    H, W = x.shape[1:]; k = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]); X = np.fft.rfft2(x.astype(float)); E = A/(B + 1e-9*B.max()); o = []
    for p in per: q = (k > .94/p) & (k < 1.06/p); e = (E[0]*E[1].conj())[q].real.sum(); o.append((sum((X[h]*E[1 - h].conj())[q].real.sum() for h in (0, 1))/2/e, e/np.sqrt((abs(E[0])**2)[q].sum()*(abs(E[1])**2)[q].sum())))
    return np.array(o).T
def factor(k, per, lf): u = np.argsort(1/per); return np.exp(np.interp(np.log(np.maximum(k, 1e-4)), np.log(1/per)[u], lf[u], left=0.0))
def main(cf, state, label, out, cols=('', '0', '2'), sd=.5, say=lambda *a: print(*a, flush=True)):
    t0 = time.time(); P = solve.Solve(json.load(open(cf)), log=lambda *a: None); P.restore(state); T_ = P.cfg['telescope']; limit = 535e-9/T_['D']/np.radians(T_['pix']/3600); per = periods(limit); R, tag = power(P, per); r, e = ratio(R); Z = dict(np.load(f'data/fast_{label}.npz', allow_pickle=True)); s, hh = kept(Z['A'], Z['B'], Z['x'], per)
    m = 20; lf = np.where(r > 0, np.log(np.sqrt(np.maximum(r, 1e-3))*s), 0.0); el = .5*e/np.maximum(r, .2); lf = lf/(1 + (el/sd)**2); lf[per > 24] = 0; lf[m:] = lf[m - 1]; use = np.arange(len(per)) < m; q = lf.copy(); q[1:m - 1] = .25*lf[:m - 2] + .5*lf[1:m - 1] + .25*lf[2:m]; q[m - 1:] = .5*(lf[m - 2] + lf[m - 1]); q[per > 24] = 0
    say(f'   period px   arcsec  frames/model power   halves agree   smoothing left   contrast factor   [{time.time() - t0:.0f}s]')
    u = R[:, 1].sum(0)[17]; F_, M_ = R[:, 0].sum(0)/u, R[:, 1].sum(0)/u; J = np.array([R[:, 0].sum(0) - R[i, 0] for i in range(len(R))])/u*len(R)/(len(R) - 1); eF = np.sqrt((len(R) - 1)/len(R)*((J - J.mean(0))**2).sum(0))          # absolute powers in units of the model's at the 18th scale
    for i, p in enumerate(per): say(f'   {p:8.2f} {p*T_["pix"]:8.2f}   ' + (f'{r[i]:6.2f} +- {e[i]:4.2f}     {hh[i]:8.2f}        {s[i]:8.3f}          {np.exp(q[i]):6.3f}      power: frames {F_[i]:.2f} +- {eF[i]:.2f}, model {M_[i]:.2f}' if i < m else f'null test: power of the frames {F_[i]:.2f} +- {eF[i]:.2f} (same units)'))
    f = lambda H, W: 1/factor(np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]), per[:m], q[:m]); H, K = Z['A'].shape[1:]; T = f(H, 2*(K - 1)); c = Z['crop']; g = fm.Grid(int(c[2]), int(c[3])); g = g if (g.Hf, g.Wf) == (H, 2*(K - 1)) else fm.Grid(int(c[2]), int(c[3]), H, 2*(K - 1)); t = g.toq(torch.as_tensor(T, device=fm.dev)).cpu().numpy()
    return Z, per, q, R, T, t
def write(Z, a, b, out, cols, per, q):          # a, b: 1/f on the full and on the solver's grid = transfer of the frames relative to the assumed one (complex: one-sided errors)
    for p_ in cols:
        if f'A{p_}_0_0' in Z:
            for h in (0, 1):
                for i in range(len(Z['tags'])): Z[f'A{p_}_{h}_{i}'] = Z[f'A{p_}_{h}_{i}']*np.conj(b); Z[f'B{p_}_{h}_{i}'] = Z[f'B{p_}_{h}_{i}']*abs(b)**2
        if not p_: Z['A'] = Z['A']*np.conj(a); Z['B'] = Z['B']*abs(a)**2
        if 'x' + p_ in Z: Z['x' + p_] = np.stack([np.fft.irfft2(np.fft.rfft2(v.astype(float))/a, s=v.shape) for v in Z['x' + p_]]).astype(np.float32)
    Z['framepower'] = np.stack([per[:20], q[:20]]); np.savez(f'data/fast_{out}.npz', **Z); print(f'wrote data/fast_{out}.npz')
if __name__ == '__main__':
    torch.set_grad_enabled(False); cols = [dict(G='', R='0', B='2')[c] for c in sys.argv[5:]] or ['', '0', '2']; Z, per, q, R, T, t = main(*sys.argv[1:5]); write(Z, T, t, sys.argv[4], cols, per, q)
