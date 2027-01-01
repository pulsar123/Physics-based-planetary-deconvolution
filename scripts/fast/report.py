"""report: what a running program tells the application (app.py) while it works.  Switched on by the environment variable REPORT = folder; without it every call returns at once.
The folder gets events.jsonl (one JSON object per line: t = seconds since 1970, kind, numbers) and small preview pictures (PNG).  Nothing is ever read back, nothing here draws random numbers,
and an error in here never stops the calculation: the result is the same with and without a listener.
kinds: stage (name, title) | search (tag, starts done before this batch, of any kind, names and units of the unknowns) | descent (misfit of every start, unknowns of the best one) | found (result of the search) |
       progress (part of the current round, 0-1) | round (stage, number, misfit of both halves, shared numbers of every capture) | picture (name, file)"""
import os, json, time, struct, zlib, math, numpy as np
DIR = os.environ.get('REPORT', ''); N = [0]; LAST = {}; NOW = {}          # NOW: what the running search belongs to
def safe(f):
    def g(*a, **k):
        if not DIR: return None
        try: return f(*a, **k)
        except Exception as e:
            if not LAST.get('failed'): LAST['failed'] = True; print(f'   (no live report: {type(e).__name__}: {e})', flush=True)
    return g
def num(v):          # JSON knows no infinity
    if isinstance(v, dict): return {k: num(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [num(x) for x in v]
    if hasattr(v, 'tolist'): return num(v.tolist())
    if isinstance(v, float): return float(f'{v:.7g}') if math.isfinite(v) else None
    return v
@safe
def emit(kind, **v):
    with open(os.path.join(DIR, 'events.jsonl'), 'a') as f: f.write(json.dumps(dict(t=round(time.time(), 3), **num(dict(kind=kind, **v)))) + '\n')
def due(key, every):          # not more often than every so many seconds
    t = time.time(); ok = t - LAST.get(key, 0) >= every
    if ok: LAST[key] = t
    return ok
def stage(name, title): emit('stage', name=name, title=title); LAST.pop('progress', None); NOW['at'] = name
@safe
def progress(done, total, what=''):
    if due('progress', .5) or done >= total: emit('progress', part=done/max(total, 1), what=what)
def png(a):          # (H, W) or (H, W, 3), 8 bit -> PNG
    a = np.ascontiguousarray(a, np.uint8); h, w = a.shape[:2]; c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d)); return b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2 if a.ndim == 3 else 0, 0, 0, 0)) + c(b'IDAT', zlib.compress(b''.join(b'\0' + r.tobytes() for r in a), 3)) + c(b'IEND', b'')
def eye(a, soft=.12):          # non-linear brightness (asinh), 8 bit; soft=0: linear
    a = np.asarray(a, float); t = max(float(np.percentile(a, 99.8)), 1.01*float(a.max()), 1e-12)
    if not soft: return (255*np.clip(a/t, 0, 1) + .5).astype(np.uint8)
    return (255*np.arcsinh(np.clip(a/t, 0, 1)/soft)/math.asinh(1/soft)).astype(np.uint8)
@safe
def picture(name, a, **v):          # a: function that gives the picture for a stretch, see eye(); both kinds are kept, the page chooses
    N[0] += 1; f = f'{name}_{os.getpid()}_{N[0]:04d}.png'; g = f'{name}linear_{os.getpid()}_{N[0]:04d}.png'
    for q, s in ((f, .12), (g, 0)):
        with open(os.path.join(DIR, q), 'wb') as o: o.write(png(a(s)))
    emit('picture', name=name, file=f, linear=g, **v)          # after the file is complete
# --- the global search of the start (speckle.py)
@safe
def search(tag, model):
    done = NOW['done'] + NOW['n'] if NOW.get('tag') == tag else 0; js, ns = [int(j) + 2 for j in model.js], list(model.ns); NOW.update(tag=tag, done=done, n=0, first=None); emit('search', tag=tag, done=done, names=[f'Z{j}' for j in js] + [f'air, order {n}' for n in ns] + ['distant layer r0'] + ['common blur']*bool(model.hasm), units=['nm']*len(js) + ['']*len(ns) + ['cm'] + ['px²']*bool(model.hasm), aberrations=len(js))
def physical(m, th):          # unknowns as the search uses them -> nm, strength, cm
    s, e, w = m.split(th); return [1e3*float(v) for v in s[m.js]] + [float(v) for v in e] + [100*float(w)**(-6/5)] + ([float(m.extra(th))*100/(2*math.pi**2)] if m.hasm else [])
@safe
def descent(m, f, th, running, last=False):          # f: misfit of every start, th: their unknowns
    if NOW.get('tag') is None: return
    if NOW['first'] is None: NOW['first'] = th.detach().clone()
    if not (last or due('descent', .2)): return
    f = [float(v) for v in f]; NOW['n'] = len(f); i = min(range(len(f)), key=lambda j: f[j] if math.isfinite(f[j]) else math.inf); emit('descent', tag=NOW['tag'], done=NOW['done'], misfit=f, running=int(running), best=i, now=physical(m, th[i]), first=physical(m, NOW['first'][i]), last=last)
def tried(): return NOW.get('done', 0) + NOW.get('n', 0)
def quiet(): NOW['tag'] = None
# --- rounds of the solver (solve.py)
@safe
def shared(P):          # numbers that all frames of a capture have in common
    o = P.o; q = []
    for c in P.caps: s = 1e3*o.dec(c.get('stat', P.stat)); d = dict(tag=c['tag'], stat=s.tolist(), r0=100*float(c.get('r0', P.r0))); d.update({'layer_r0': 100*float(P.gp.r0(c['av']))} if 'av' in c and hasattr(P.gp, 'r0') else {}); q.append(d)
    return q
@safe
def round_(P, name, number, total, misfit, acceptance=None, frames=None, **v):
    if NOW.get('at') == 'trial': return          # a candidate that is only tried
    import torch
    with torch.no_grad():
        emit('round', stage=name, number=number, total=total, misfit=[float(q) for q in misfit], captures=shared(P), acceptance=acceptance, frames=frames, **v); H, W = P.pack[2:]; y, x = P.g.py, P.g.px
        half = [q.float().cpu().numpy()[y:y + H, x:x + W] for q in P.x]; picture('object', lambda s: eye((half[0] + half[1])/2, s), stage=name, number=number)
        if getattr(P, 'S', None) and due('blur', 5): s = P.S[0][0]; n = min(8, s.n); i = torch.linspace(0, s.n - 1, n).long().to(s.c.device); p = P.o.psf(s.c[i]).float().cpu().numpy(); r = p.shape[-1]//2; p = np.fft.fftshift(p, axes=(1, 2)) if p[0, 0, 0] > p[0, r, r] else p; k = min(24, r); picture('blur', lambda s: np.concatenate([eye(q[r - k:r + k, r - k:r + k], s) for q in p], 1), stage=name, count=n)
