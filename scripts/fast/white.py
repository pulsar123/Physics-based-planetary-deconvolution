"""white: colour of a white source in this camera, from any capture of the Moon taken with the same white-balance settings: mean red/green and blue/green of the raw frames (camera offset added back,
saturated and dark pixels left out).  Moonlight is sunlight reflected by almost grey rock (a little redder than sunlight).  Put the two numbers into the settings as "white": [R/G, B/G]; render.py then also
writes a picture in natural colours, with nothing assumed about the target.     usage: white.py capture [gain setting]        (CPU)"""
import sys, numpy as np; sys.path.insert(0, 'scripts/fast'); import rawio

if len(sys.argv) < 2: sys.exit(__doc__)
src = sys.argv[1]; t = rawio.settings(src); setting = float(sys.argv[2]) if len(sys.argv) > 2 else t.get('setting', 484); A = rawio.open_raw(src); pat = rawio.pattern(src)
if A.dtype != np.uint8 or 'M' in pat or 'SV705C' not in t.get('camera', 'SV705C'): sys.exit(f'{src}: only for 8-bit colour captures of the SVBONY SV705C: the zero level and the colour factors of other cameras are not known here ({A.dtype}, {pat}, {t.get("camera", "camera unknown")})')
wb = {'R': 158/128, 'G': 1.0, 'B': 243/128}; off = 2.6*1.76*10**((setting - 484)/200); o = {c: [] for c in 'RGB'}
for i in np.linspace(0, len(A) - 1, 16).astype(int):
    q = np.stack([np.asarray(A[i])[a::2, b::2].astype(np.float32) for a in (0, 1) for b in (0, 1)]); g = q[[k for k in range(4) if pat[k] == 'G']].mean(0); m = (g > np.percentile(g, 30)) & (q.max(0) < 250)
    for k in range(4): o[pat[k]].append(q[k][m].mean() + off*wb[pat[k]])
r, g, b = [np.mean(o[c]) for c in 'RGB']; print(f'{src}: R/G {r/g:.3f}  B/G {b/g:.3f}   -> "white": [{r/g:.3f}, {b/g:.3f}]')
