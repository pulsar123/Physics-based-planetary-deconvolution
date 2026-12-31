"""turned: the telescope's aberrations as one target showed them, for another target of the same night recorded after the camera had been turned in the focuser.
A target that fills the sensor (Moon) shows the fixed aberrations only faintly: many mixtures explain its frames almost equally well.  A planet recorded with the same telescope shows them clearly.  They belong to the tube, the
picture belongs to the camera, so between two targets they only turn.
  angle     how far celestial north moved in the picture from the first target to the second, degrees clockwise (equatorial mount; 180 more if the mount was turned over at the meridian in between)
  air       seeing and distant layer are those of the second target: from an earlier solution of it
    python turned.py TELESCOPE.npz ANGLE AIR.npz OUT.npz          data/fast_*.npz of the first target, of the second one -> file for ref= of moonchain.py"""
import sys, numpy as np
def noll(j):
    n = 0
    while (n + 1)*(n + 2)//2 < j: n += 1
    k = j - n*(n + 1)//2 - 1; am = 2*((k + 1)//2) if n % 2 == 0 else 2*(k//2) + 1; return n, (0 if am == 0 else (am if j % 2 == 0 else -am))
def turn(v, deg):          # v: coefficients of the Zernike terms j = 2, 3, ...; the angle of the terms grows clockwise in the picture (rows downwards)
    v = np.asarray(v, float); o = v.copy(); at = {noll(j): j - 2 for j in range(2, len(v) + 2)}
    for (n, m), c in at.items():
        if m <= 0: continue
        s = at.get((n, -m))
        if s is None: raise ValueError(f'term {c + 2} has no partner in the list: end it with a complete pair')
        z = (v[c] + 1j*v[s])*np.exp(1j*m*np.radians(deg)); o[c], o[s] = z.real, z.imag
    return o
def main(tel, deg, air, out):
    T = np.load(tel, allow_pickle=True); A = np.load(air, allow_pickle=True); s = np.mean([T[f'stat_{k}'] for k in range(len(T['tags']))], 0); assert len(s) == len(A['stat']), f'{len(s)} and {len(A["stat"])} terms: solutions with different settings'
    q = turn(s, float(deg)); n = range(len(A['tags'])); np.savez(out, tags=A['tags'], stat=q.astype(np.float32), telescope=tel, angle=float(deg), air=air, **{f'{k}_{i}': A[f'{k}_{i}'] for k in ('r0', 'av') for i in n}, **{f'stat_{i}': q.astype(np.float32) for i in n})
    print(f'telescope of {tel} (mean of {len(T["tags"])} captures) turned by {float(deg):g} degrees: ' + ' '.join(f'Z{j} {1e3*q[j - 2]:+.0f}' for j in range(4, 16)) + f'; air of {air} -> {out}')
if __name__ == '__main__': main(*sys.argv[1:5]) if len(sys.argv) == 5 else sys.exit(__doc__)
