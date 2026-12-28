"""motion: image motion inside the exposure, from the frames' own registration.
Every frame is smeared along a straight line of length L (px, y and x).  L is predicted from the mean positions of the neighbouring frames (optimal linear prediction with the measured
spectrum of the image motion); what the prediction cannot know is the prior spread of L, and the engine finds L itself from the frame.  The motion around the straight line
(curvature, vibration of the mount) is a Gaussian blur whose variance differs a lot from frame to frame, because vibrations come in bursts: ln(variance) is normally distributed to good accuracy; its
mean and spread are measured on windows of the fast capture, and the engine finds the variance of every frame.  The spectrum comes from the fastest capture (same mount, same night) or, with one capture only, from its own
registration, continued beyond the Nyquist frequency.  For slow captures (200 ms) of other targets the fastest capture of the same night can be named ("seeing_capture" in the settings)."""
import numpy as np
def series(reg_file): z = np.load(reg_file)['shift'].astype(float); return z.mean(1)[:, ::-1], (z[:, 0] - z[:, 1])[:, ::-1]/2 if z.shape[1] > 1 else np.zeros_like(z[:, 0])      # (y, x) px, and the noise from the two green lattices
def spectrum(x, n, fs, fe, n0, tail=8.0):  # one-sided spectra (y, x) of the true position per Hz: noise removed, averaging over the exposure undone, continued to `tail` x Nyquist with slope -3
    w = np.hanning(n0); f = np.fft.rfftfreq(n0, 1/fs); P = 0; N = 0; k = 0
    for i in range(0, len(x) - n0 + 1, n0//2): P = P + np.abs(np.fft.rfft((x[i:i + n0] - x[i:i + n0].mean(0))*w[:, None], axis=0))**2; N = N + np.abs(np.fft.rfft((n[i:i + n0] - n[i:i + n0].mean(0))*w[:, None], axis=0))**2; k += 1
    c = 2/(k*fs*(w**2).sum()); Q = np.maximum(np.maximum(P - N, 0)*c/np.maximum(np.sinc(f*fe)**2, 0.05)[:, None], 1e-12); a = Q[f > 0.75*f[-1]].mean(0); f2 = np.arange(1, int(tail*len(f)))*f[1] + f[-1]; return np.r_[f, f2], np.concatenate([Q, a*((f2/f[-1])**-3.0)[:, None]])
def smear(f, q, T, dt, noise, K=4):     # one axis: prediction weights of L from the mean positions k = -K..K, variance of L given them, variance around the straight line
    df = f[1]; u = (np.arange(81) - 40)/81*T; e = np.exp(2j*np.pi*f[:, None]*u[None]); m = np.sinc(f*T); S = 12/T**2*(e*u[None]).mean(1)*T; k = np.arange(-K, K + 1); d = (k[:, None] - k[None])*dt; C = np.array([[(q*m**2*np.cos(2*np.pi*f*a)).sum()*df for a in r] for r in d]) + noise**2*np.eye(len(k)) + 1e3
    c = np.array([(q*(S*np.conj(m*np.exp(2j*np.pi*f*a*dt))).real).sum()*df for a in k]); w = np.linalg.solve(C, c); vL = (q*np.abs(S)**2).sum()*df; tot = (q*(1 - m**2)).sum()*df; return w, max(vL - c @ w, 1e-4), max(tot - vL/12, 0.0), vL
def step(f, q, T, dt, x, n):      # variance of the motion from frame to frame: measured in this capture / expected from the spectrum q of another one
    r = []
    for l in (1, 2): s = (x[l:] - x[:-l])**2; r.append((np.minimum(s, np.quantile(s, 0.999)).mean() - 2*n**2)/((2*q*np.sinc(f*T)**2*(1 - np.cos(2*np.pi*f*l*dt))).sum()*f[1]))
    return float(np.clip(np.mean(r), 0.4, 2.5))
def bursts(x, n, m):                 # spread of ln(variance of the motion around the straight line) over windows of m frames
    N = len(x)//m; t = np.arange(m) - (m - 1)/2; line = lambda w: w - w.mean(1, keepdims=True) - ((w - w.mean(1, keepdims=True))*t).sum(1, keepdims=True)/(t**2).sum()*t; V, e = [(line(q[:N*m].reshape(N, m))**2).sum(1)/m for q in (x, n)]; v = np.log(np.maximum(V - e.mean(), 0.02*V.mean())); q = np.quantile(v, [.16, .5, .84]); return float(np.clip((q[2] - q[0])/2, 0.3, 1.8))
def captures(caps, seen=None, zoom=1.0):   # seen: a fast capture of the same night (dict tag, dt, texp) whose image motion is used if it is faster than all of these; caps: dicts with tag, dt (ms), texp (ms), regfile -> per capture dict(L: predicted smear of every frame (n, 2), var: its uncertainty, curv: Gaussian rest), all (y, x), px of the working grid (zoom: of them per sensor px)
    fast = min(caps + ([dict(seen, regfile=f'data/reg_{seen["tag"]}.npz')] if seen else []), key=lambda c: c['dt']); x, n = [zoom*q for q in series(fast['regfile'])]; fs = 1000/fast['dt']; n0 = min(1024, 2**int(np.log2(max(len(x)//4, 16)))); f, Q = spectrum(x, n, fs, fast['texp']/1000, n0); out = []
    for c in caps:
        x, n = [zoom*q for q in series(c['regfile'])]; L = np.zeros_like(x); var, cur, tot = [], [], []
        sc = [1.0, 1.0] if c['tag'] == fast['tag'] else [step(f, Q[:, a], c['texp']/1000, c['dt']/1000, x[:, a], n[:, a].std()) for a in (0, 1)]
        for a in (0, 1): w, v, r, t = smear(f, sc[a]*Q[:, a], c['texp']/1000, c['dt']/1000, n[:, a].std()); K = len(w)//2; p = np.pad(x[:, a], K, mode='edge'); L[:, a] = np.convolve(p, w[::-1], mode='valid'); var.append(v); cur.append(r); tot.append(t)
        out.append(dict(L=L, var=np.array(var), curv=np.array(cur), tot=np.array(tot), scale=np.array(sc))); x, n = [zoom*q for q in series(fast['regfile'])]; m = max(4, int(round(c['texp']/fast['dt']))); sg = np.array([bursts(x[:, a], n[:, a], m) for a in (0, 1)]) if len(x) > 20*m else np.ones(2); out[-1]['vib'] = (np.log(np.maximum(out[-1]['curv'], 1e-4)) - sg**2/2, sg)
    return out
if __name__ == '__main__':
    caps = [dict(tag=t, dt=d, texp=e, regfile=f'data/reg_{t}.npz') for t, d, e in (('sat7', 7.605, 7.5), ('sat20b', 20.22, 20.), ('sat20a', 20.4, 20.225), ('sat30', 30.3, 30.))]
    for c, v in zip(caps, captures(caps)): print(c['tag'], 'smear L (y, x): expected rms', np.sqrt(v['tot']).round(2), ' predicted rms', v['L'].std(0).round(2), ' uncertainty of the prediction', np.sqrt(v['var']).round(2), ' Gaussian rest (px^2)', v['curv'].round(3))
