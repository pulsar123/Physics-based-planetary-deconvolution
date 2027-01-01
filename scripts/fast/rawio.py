"""rawio: raw captures as arrays, and the position of the target in every frame.  Everything a new capture needs before solve.py can run, without any setting that depends on the object.
  open_raw(path)       .npy (N, H, W) or a SER file, 8 to 16 bit, with or without colour filters: memory-mapped array; nothing is copied (more than 8 bits: camera.py makes 8-bit codes finer than the noise)
  stamps(path)         time of every frame from the end of a SER file (seconds of the day, UTC), None if there are none
  convert(folder, out) folder of single raw frames (PNG/TIFF/FITS, 8 or 16 bit) or a FITS cube -> one .npy (once; 16 threads)
  settings(path)       numbers from the capture program's text file (SharpCap): gain setting, exposure, frame interval, start time
  register(path, out)  position of the target in every frame, both green lattices separately, all on the GPU: every frame is matched to the mean image (maximum likelihood shift from the low
                       spatial frequencies), the mean image is rebuilt from the registered frames, four times.  Works for a planet in a dark sky and for a piece of the Moon
usage: rawio.py convert folder out.npy  |  rawio.py register capture reg.npz [y0,x0,H,W]"""
import sys, os, errno, glob, re, math, struct, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
def fill(fd, buf, off):          # read len(buf) bytes at off, all of them.  A read may come back short, and a drive outside Linux (WSL: /mnt/D) refuses large ones while the memory is in pieces ("Cannot allocate memory"): then in smaller parts, after a moment
    v = memoryview(buf).cast('B'); at = 0; n = len(v); part = n; miss = 0
    while at < n:
        try: k = os.preadv(fd, [v[at:at + part]], off + at)
        except OSError as e:
            if e.errno not in (errno.ENOMEM, errno.EAGAIN, errno.EINTR, errno.EIO) or miss > 60: raise
            miss += 1; part = max(4096, part//2); time.sleep(min(1., .01*2**min(miss, 7))); continue
        if k <= 0: raise EOFError(f'the file ends at byte {off + at}: frames are missing (capture or copy not complete?)')
        at += k; miss = 0
def header(path):
    with open(path, 'rb') as f: h = f.read(178)
    assert h[:14] == b'LUCAM-RECORDER', f'{path}: not a SER file'; col, end, W, H, depth, N = struct.unpack('<6i', h[18:42]); assert col < 100, f'{path}: the frames were already turned into colour pictures (colour code {col}), interpolated pixels are of no use here: record RAW frames'
    b = 1 if depth <= 8 else 2; have = (os.path.getsize(path) - 178)//(H*W*b); return dict(col=col, end=end, W=W, H=H, depth=depth, N=min(N, have) if N > 0 else have, bytes=b)
PIXEL = {120: 3.75, 130: 3.75, 174: 5.86, 178: 2.4, 183: 2.4, 224: 3.75, 226: 1.85, 249: 5.86, 287: 6.9, 290: 2.9, 294: 4.63, 385: 3.75, 432: 9., 455: 3.76, 462: 2.9, 464: 2.9, 482: 5.8, 485: 2.9, 533: 3.76, 571: 3.76, 585: 2.9, 662: 2.9, 664: 2.9, 676: 2., 678: 2., 715: 1.45, 1600: 3.8, 2600: 3.76, 6200: 3.76}          # size of the pixels (micrometres) by the number of the sensor in the camera's name (Sony IMX..., ZWO ASI..., QHY5III...)
def camera_name(path):              # as the capture program wrote it into the file
    if not path.lower().endswith('.ser'): return ''
    import re          # SharpCap and others write MAKER=NAMEtemp=19.3
    with open(path, 'rb') as f: f.seek(82); return re.sub(r'\s*temp=.*$', '', re.sub(r'^\w+=', '', f.read(40).decode('latin1').strip('\0 ')))
NAMED = {'uranus': 585, 'neptune-c ii': 464, 'neptune-m ii': 464, 'neptune': 178, 'mars': 462, 'saturn': 533}          # Player One names its cameras after planets: the sensor in them
def pixel_um(path):                 # None: not known
    import re; c = camera_name(path).lower(); n = next((v for k, v in NAMED.items() if re.search(rf'(?<![a-z]){k}(?![a-z])', c.replace('_', '-'))), None)
    return PIXEL[n] if n else next((PIXEL[int(n)] for n in re.findall(r'(?<!\d)\d{3,4}(?!\d)', re.sub(r'(?i)5III', ' ', camera_name(path))) if int(n) in PIXEL), None)
def open_raw(path):
    if not path.lower().endswith('.ser'):
        if not path.lower().endswith('.npy'): sys.exit(f'{path}: this kind of file is not read.  Captures are SER files, .npy arrays, FITS cubes, or folders of single raw frames (PNG, TIFF, FITS).  AVI and other video files are not suitable')
        A = np.load(path, mmap_mode='r'); assert A.ndim == 3 and A.dtype.kind == 'u' and A.dtype.itemsize <= 2, f'{path}: raw frames (frames, rows, columns) of 8 or 16 bit expected, not {A.dtype} {A.shape}'; return A
    h = header(path); A = np.memmap(path, np.uint8 if h['bytes'] == 1 else '<u2', 'r', 178, (h['N'], h['H'], h['W']))
    if h['bytes'] == 2:          # programs do not agree on the meaning of the byte order flag: the right order gives the smoother picture
        q = np.array(A[len(A)//2]); rough = [np.abs(np.diff(v.astype(float), axis=1)).mean()/max(v.std(), 1e-9) for v in (q[::2, ::2], q.byteswap()[::2, ::2])]
        if rough[1] < .8*rough[0]: A = np.memmap(path, '>u2', 'r', 178, (h['N'], h['H'], h['W']))
    return A
def stamps(path):
    if not path.lower().endswith('.ser'): return None
    h = header(path); at = 178 + h['N']*h['H']*h['W']*h['bytes']
    if os.path.getsize(path) < at + 8*h['N'] or h['N'] < 3: return None
    t = np.fromfile(path, '<i8', offset=at, count=h['N']); d = np.diff(t); return (t - t[0]//864000000000*864000000000)/1e7 if t[0] > 6e17 and (d >= 0).mean() > .99 and d.max() > 0 else None          # .NET ticks, 100 ns
def ticks(s): u = np.diff(np.unique(np.round(s, 7))); d = np.diff(s); return float(np.percentile(u, 5))*1e3 if len(u) > 2 and (d < 1e-6).mean() > .02 else 0.          # step of the clock behind the time stamps (ms), 0: fine enough (frames that share a stamp give a coarse one away)
def notes(path):                    # free text in the header: observer, camera, telescope
    with open(path, 'rb') as f: return ' '.join(f.read(178)[42:162].decode('latin1').replace('\0', ' ').split())
def overexposed(q, pat, unit):          # q: a few frames (n, y, x), pat: colour pattern -> [(colour, share of its pixels on the target in %, value)] where light was cut off: at the end of the range, or in a heap at a lower highest value (camera or program stopped counting before)
    o = []
    for c in dict.fromkeys(pat):
        a = np.concatenate([q[:, k//2::2, k % 2::2].ravel() for k in range(4) if pat[k] == c]); m = float(a.max()); on = max(int((a > .3*np.percentile(a, 99.9)).sum()), 1); n = int((a >= .998*m).sum()); below = int(((a >= .994*m) & (a < .998*m)).sum()) if m > 1000 else int((a == np.max(a[a < m], initial=0)).sum())
        if m >= .998*unit and n > 1e-3*on or m > .5*unit and n > 5e-3*on and n > 3*below: o.append((dict(R='red', G='green', B='blue').get(c, ''), 100*n/on, m))
    return o
def cut(path, n=16):          # the same for a capture, and as a sentence; '' if nothing was cut off
    A = open_raw(path); H, W = A.shape[1:]; q = np.stack([np.asarray(A[int(i)])[:H//2*2, :W//2*2] for i in np.unique(np.linspace(0, len(A) - 1, n).astype(int))]); b = 8*A.dtype.itemsize; unit = 2.**(8 if b == 8 else header(path)['depth'] if path.lower().endswith('.ser') else 16) - 1; return said(overexposed(q, pattern(path, 'MMMM'), 65535. if q.max() > unit else unit))
def said(o): return ', '.join(f'{v:.1f} % of the target' + (f' in {c}' if c else '') for c, v, _ in o) + ' is overexposed: that light is lost, and the finished picture will be flat there' if o else ''
def pattern(path, default='GRBG'):          # Bayer pattern stored in a SER file; MMMM: no colour filters
    if not path.lower().endswith('.ser'): return default
    return {0: 'MMMM', 8: 'RGGB', 9: 'GRBG', 10: 'GBRG', 11: 'BGGR'}.get(header(path)['col'], default)
def convert(folder, out, threads=16):
    import cv2
    fits = lambda f: f.lower().endswith(('.fit', '.fits')); fix = lambda a: np.asarray(a, a.dtype.newbyteorder('=')) if a.dtype.kind == 'u' else np.clip(np.round(a), 0, 65535).astype(np.uint16)
    def read(f):
        if fits(f): from astropy.io import fits as F; return fix(F.getdata(f))
        return cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if os.path.isfile(folder): a = read(folder); assert a.ndim == 3 and min(a.shape[1:]) > 16, 'a FITS cube of raw frames is expected'; np.save(out, a); return len(a), a.shape[1:]
    e = ('.png', '.tif', '.tiff', '.fit', '.fits'); fs = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(e)], key=lambda f: [int(v) if v.isdigit() else v for v in re.split(r'(\d+)', os.path.basename(f))]); assert fs, f'{folder}: no single frames (PNG, TIFF, FITS)'; a0 = read(fs[0]); assert a0.dtype in (np.uint8, np.uint16) and a0.ndim == 2, f'{fs[0]}: single-channel raw frames expected, not {a0.dtype} {a0.shape}'; A = np.lib.format.open_memmap(out, 'w+', a0.dtype, (len(fs), *a0.shape))
    def rd(i): A[i] = read(fs[i])
    with ThreadPoolExecutor(threads) as ex: list(ex.map(rd, range(len(fs)), chunksize=32))
    A.flush(); return len(fs), a0.shape
def textfile(path):                         # settings written by the capture program: for a file only a text file with the same beginning of the name (another capture's would give a wrong exposure), for a folder the one inside
    b = os.path.splitext(path)[0]; c = [path + '.txt', b + '.CameraSettings.txt', b + '.txt', *(sorted(glob.glob(os.path.join(glob.escape(path), '*ettings*.txt'))) if os.path.isdir(path) else sorted(glob.glob(glob.escape(b) + '*ettings*.txt')))]; f = next((q for q in c if os.path.exists(q)), None); return {} if f is None else dict({k.strip(): v.strip() for k, v in (l.split('=', 1) for l in open(f, errors='replace') if '=' in l)}, **{'[file]': f, '[camera]': next((l.strip()[1:-1] for l in open(f, errors='replace') if re.match(r'\[.+\]\s*$', l)), '')})
def middle(path):                           # UTC time of the middle of a capture: from the capture program's text file or the time stamps of a SER file ('' if there is none)
    import datetime as dt; t = textfile(path); p = [dt.datetime.fromisoformat(t[k][:19]) for k in ('StartCapture', 'EndCapture') if k in t]
    if p: return (p[0] + (p[-1] - p[0])/2).isoformat(timespec='seconds')
    if stamps(path) is None: return ''
    h = header(path); q = np.fromfile(path, '<i8', offset=178 + h['N']*h['H']*h['W']*h['bytes'], count=h['N']); return (dt.datetime(1, 1, 1) + dt.timedelta(microseconds=int(q[len(q)//2])//10)).isoformat(timespec='seconds')
def settings(path):                         # path: capture file or folder; looks for the text file next to it (SharpCap, FireCapture) and for time stamps in the file
    t = {k: re.sub(r'^([-+]?\d+),(\d+)', r'\1.\2', v) if k in ('Exposure', 'Shutter', 'Gain', 'Resolution', 'ActualFrameRate', 'FPS (avg.)', 'Duration') else v for k, v in textfile(path).items()}; num = lambda k: float(re.match(r'[-+0-9.]+', t[k]).group()) if k in t and re.match(r'[-+0-9.]*[0-9]', t[k]) else None; g = lambda *k: next((v for v in map(num, k) if v is not None), None); o = {}
    if t.get('[camera]') or t.get('Camera'): o['camera'] = t.get('[camera]') or t['Camera']
    if g('Gain') is not None: o['setting'] = g('Gain')
    e = next((k for k in ('Exposure', 'Shutter') if num(k) is not None), None)
    if e: v = g(e); o['texp'] = v*(1e-3 if 'us' in t[e] or 'µs' in t[e] else 1 if 'ms' in t[e] else 1e3)
    if g('White Bal (R)') and g('White Bal (B)'): o['wb'] = g('White Bal (G)') or 128; o['wbs'] = {'0': g('White Bal (R)'), '2': g('White Bal (B)')}          # colour factors x 128, applied by the camera
    if t.get('Filter'): o['filter'] = t['Filter']
    if g('Resolution') and '"' in t['Resolution']: o['pix'] = g('Resolution')
    if g('ActualFrameRate', 'FPS (avg.)'): o['dt'] = 1000/g('ActualFrameRate', 'FPS (avg.)')
    elif g('Duration') and g('FrameCount', 'Frames captured'): o['dt'] = 1000*g('Duration')/g('FrameCount', 'Frames captured')
    if 'StartCapture' in t: m = re.search(r'T(\d+):(\d+):([\d.]+)', t['StartCapture']); o['start'] = int(m[1])*3600 + int(m[2])*60 + float(m[3]) if m else 0.0
    s = None if os.path.isdir(path) else stamps(path)
    if path.lower().endswith('.ser') and os.path.isfile(path):          # notes of the capture program inside the SER file (Player One: exp=10.86 gain=312, ms)
        n = notes(path); m = re.search(r'(?<![A-Za-z])exp(?:osure)?\s*[=:]\s*([\d.]+)\s*(us|µs|ms|s)?', n, re.I); every = (s[-1] - s[0])*1e3/(len(s) - 1) if s is not None else None
        if m and 'texp' not in o: v = float(m[1])*{'us': 1e-3, 'µs': 1e-3, 's': 1e3}.get((m[2] or 'ms').lower(), 1); o.update(texp=v) if v > 0 and (every is None or v < 1.05*every) else None
        m = re.search(r'(?<![A-Za-z])gain\s*[=:]\s*([\d.]+)', n, re.I); o.setdefault('setting', float(m[1])) if m else None
    if s is not None:                       # time stamps: the usual interval counts, not the mean (dropped frames)
        d = np.diff(s)*1e3; o['dt'] = float(np.median(d)); o.setdefault('start', float(s[0])); w = ticks(s)
        if w: k = min(max(20, int(40*w/max(d.mean(), 1e-9))), len(s)//3); o['dt'] = float(np.median(s[k:] - s[:-k]))*1e3/k; d = d - w          # clock of the computer with coarse ticks (Windows: 15.6 ms): the interval comes from many frames together; only gaps larger than a tick are seen
        late = float((d > 1.5*o['dt']).mean()); o.update(gaps=round(late, 3)) if late > .02 else None
    return o
def displacement(a, b):          # (dy, dx, correlation): where the target of picture a lies in picture b (same size).  Only structure of 6-60 px counts: a brightness gradient over the field (terminator of the Moon) must not decide
    import torch
    a, b = [torch.as_tensor(np.asarray(v, np.float32), device='cuda' if torch.cuda.is_available() else 'cpu') if not torch.is_tensor(v) else v.float() for v in (a, b)]; H, W = a.shape; ky = torch.fft.fftfreq(H, device=a.device)[:, None]; kx = torch.fft.rfftfreq(W, device=a.device)[None]; k2 = ky**2 + kx**2
    bp = torch.exp(-k2/(2*0.04**2))*(1 - torch.exp(-k2/(2*0.012**2))); w = torch.hann_window(H, device=a.device)[:, None].clamp(min=0)**.25*torch.hann_window(W, device=a.device)[None].clamp(min=0)**.25
    F, G = [torch.fft.rfft2((v - v.median())*w)*bp for v in (a, b)]; cc = torch.fft.irfft2(G*torch.conj(F), s=(H, W)); i = int(cc.argmax()); dy, dx = i//W, i % W; n = lambda q: float((torch.fft.irfft2(q, s=(H, W))**2).sum())**.5
    return dy - H if dy > H//2 else dy, dx - W if dx > W//2 else dx, float(cc.max())/(n(F)*n(G))
def track(path, i0, n=1024, q=4, jump=10, threads=8):          # coarse position (y, x: px, relative to frame i0; error about q px) of the target in every frame from the WHOLE frames: cannot lose the target when the mount is pushed.  n frames first, then every frame where neighbours differ
    import torch
    A = open_raw(path); N, FH, FW = A.shape; h, w = len(range(0, FH, q)), len(range(0, FW, q)); fd = os.open(path, os.O_RDONLY); dev = 'cuda'; ky = torch.fft.fftfreq(h, device=dev)[:, None]; kx = torch.fft.rfftfreq(w, device=dev)[None]; k2 = (ky**2 + kx**2)/q**2; bp = torch.exp(-k2/(2*0.03**2))*(1 - torch.exp(-k2/(2*0.012**2))); t = torch.hann_window(h, device=dev)[:, None]**.25*torch.hann_window(w, device=dev)[None]**.25; pos = {}
    def rd(i): b = np.empty(FH*FW, np.uint8); fill(fd, b, A.offset + int(i)*FH*FW); return b.reshape(FH, FW)[::q, ::q].copy()
    def spec(ix):
        with ThreadPoolExecutor(threads) as ex: v = torch.as_tensor(np.stack(list(ex.map(rd, ix)))).to(dev).float()
        return torch.fft.rfft2((v - v.mean((1, 2), keepdim=True))*t)*bp
    R = spec([i0])[0]
    def go(ix):
        import memory; m_ = memory.lots(64, 40*h*w, 8*FH*FW/64 + 5*h*w, least=4)
        for a in range(0, len(ix), m_): C = torch.fft.irfft2(spec(ix[a:a + m_])*torch.conj(R), s=(h, w)).flatten(1).argmax(1).cpu().numpy(); pos.update({int(i): (((c//w + h//2) % h - h//2)*q, ((c % w + w//2) % w - w//2)*q) for i, c in zip(ix[a:a + m_], C)})
    go(np.unique(np.linspace(0, N - 1, min(n, N)).astype(int)))
    k = np.array(sorted(pos)); p = np.array([pos[i] for i in k]); more = [np.arange(a + 1, b) for a, b, d in zip(k[:-1], k[1:], np.abs(np.diff(p, axis=0)).max(1)) if d > jump and b > a + 1]
    if more: go(np.concatenate(more))
    os.close(fd); k = np.array(sorted(pos)); p = np.array([pos[i] for i in k], float); return np.stack([np.interp(np.arange(N), k, p[:, j]) for j in (0, 1)], 1), len(k)
def register(path, out=None, crop=None, bayer=None, nref=1024, kmax=0.10, its=4, log=print):
    """crop (y0, x0, H, W): use only this part of the sensor (extended objects).  -> shift (N, 2 green lattices, (x, y)) in px, relative to the mean position"""
    import torch
    dev = 'cuda'; t0 = time.time(); A = open_raw(path); N, FH, FW = A.shape; assert A.dtype == np.uint8, f'{path}: 8-bit codes expected (newtarget.py makes them)'; b_ = bayer or pattern(path); G = [(i//2, i % 2) for i, c in enumerate(b_) if c == 'G'] or [(0, 0), (1, 1)]; y0, x0, H, W = crop or (0, 0, FH, FW); y0, x0, H, W = [2*(v//2) for v in (y0, x0, H, W)]; h, w = H//2, W//2
    ky = torch.fft.fftfreq(h, device=dev)[:, None]/2; kx = torch.fft.rfftfreq(w, device=dev)[None]/2; kr = torch.sqrt(ky**2 + kx**2); sel = torch.nonzero((kr < kmax) & (kr > 0.7/min(H, W))); iy, ix = sel[:, 0], sel[:, 1]; KY, KX = ky[iy, 0], kx[0, ix]; wt = torch.where(ix > 0, 2.0, 1.0)
    ty = torch.hann_window(h//4*2, periodic=False, device=dev); tx = torch.hann_window(w//4*2, periodic=False, device=dev); wy = torch.ones(h, device=dev); wx = torch.ones(w, device=dev); wy[:h//4], wy[-(h//4):] = ty[:h//4], ty[-(h//4):]; wx[:w//4], wx[-(w//4):] = tx[:w//4], tx[-(w//4):]
    import memory; K_ = len(iy); one = 48*h*w + 60*K_; fd = os.open(path, os.O_RDONLY); off = A.offset          # one: bytes on the card per frame, spectra included
    def load(idx, sh=None):                 # spectra (n, 2, K) of both green lattices at the low frequencies; sh: even integer window offsets (n, 2: y, x) already known
        n = len(idx); buf = np.empty((n, H, FW), np.uint8); oy = np.zeros(n, int) if sh is None else np.clip(sh[:, 0], -(y0//2*2), (FH - H - y0)//2*2).astype(int); ox = np.zeros(n, int) if sh is None else np.clip(sh[:, 1], -(x0//2*2), (FW - W - x0)//2*2).astype(int)
        def rd(j): fill(fd, buf[j], off + (int(idx[j])*FH + y0 + int(oy[j]))*FW)
        with ThreadPoolExecutor(8) as ex: list(ex.map(rd, range(n), chunksize=16))
        t = torch.as_tensor(buf).pin_memory().to(dev, non_blocking=True); o = []
        for a, b in G: cols = (x0 + b + 2*torch.arange(w, device=dev))[None] + torch.as_tensor(ox, device=dev)[:, None]; q = torch.gather(t[:, a::2], 2, cols[:, None].expand(-1, h, -1)).float(); q = q - (q[:, ::4, ::4].flatten(1).median(1).values if crop is None else q.mean((1, 2)))[:, None, None]; F = torch.fft.rfft2(q if crop is None else q*wy[:, None]*wx[None]); o.append(F[:, iy, ix]*torch.exp(-2j*math.pi*(KY*a + KX*b)))
        return torch.stack(o, 1), torch.as_tensor(np.stack([oy, ox], 1), device=dev, dtype=torch.float32)
    def first(F, R, o=0.0, n=31):           # coarse shift of every frame, both greens together.  Faint targets: a frame far away from its neighbours in time is searched again near them
        c = torch.zeros(len(F), h, w//2 + 1, dtype=torch.complex64, device=dev); c[:, iy, ix] = F*torch.conj(R)*wt; c = torch.fft.irfft2(c, s=(h, w)); g = lambda c: (lambda j: torch.stack([(j//w + h//2) % h - h//2, (j % w + w//2) % w - w//2], 1).float()*2)(c.flatten(1).argmax(1)); d = g(c)
        if len(F) < n: return d, 0
        from scipy.ndimage import median_filter
        q = (d + o).cpu().numpy(); m = np.stack([median_filter(q[:, i], n, mode='nearest') for i in (0, 1)], 1); e = np.abs(q - m).max(1); lim = 12 + 4*float(np.median(e)); b = np.where(e > lim)[0]
        for k in range(0, len(b), 256):
            j = torch.as_tensor(b[k:k + 256], device=dev); u = torch.as_tensor(m[b[k:k + 256]], device=dev, dtype=torch.float32) - (o[j] if torch.is_tensor(o) else o); y = 2*((torch.arange(h, device=dev) + h//2) % h - h//2)[None] - u[:, :1]; x = 2*((torch.arange(w, device=dev) + w//2) % w - w//2)[None] - u[:, 1:]; H_, W_ = 2*h, 2*w
            y, x = (y + H_//2) % H_ - H_//2, (x + W_//2) % W_ - W_//2; d[j] = g(torch.where((y.abs() < lim)[:, :, None] & (x.abs() < lim)[:, None], c[j], torch.full_like(c[j], -1e30)))
        return d, len(b)
    def match(F, R, d=None, coarse=True):   # in portions that fit
        m = memory.lots(len(F), 24*h*w + 60*K_); return torch.cat([match_(F[a:a + m], R, None if d is None else d[a:a + m], coarse) for a in range(0, len(F), m)])
    def match_(F, R, d, coarse):            # shift d (n, 2: y, x) that maximises the correlation of the frames with the reference spectrum R
        C = F*torch.conj(R)*wt
        if coarse: q = torch.zeros(len(C), h, w//2 + 1, dtype=torch.complex64, device=dev); q[:, iy, ix] = C; c = torch.fft.irfft2(q, s=(h, w)).flatten(1).argmax(1); d = torch.stack([(c//w + h//2) % h - h//2, (c % w + w//2) % w - w//2], 1).float()*2
        for _ in range(6):
            p = C*torch.exp(2j*math.pi*(d[:, :1]*KY + d[:, 1:]*KX)); u, v = p.imag, p.real; gy, gx = -(u*KY).sum(1), -(u*KX).sum(1); a, b, c = -(v*KY**2).sum(1), -(v*KY*KX).sum(1), -(v*KX**2).sum(1); det = a*c - b*b; s = torch.stack([-(c*gy - b*gx)/det, -(a*gx - b*gy)/det], 1)/(2*math.pi); ok = (a < 0) & (det > 0); d = d + torch.where(ok[:, None], s, torch.zeros_like(s)).clamp(-1, 1)
        return d
    bs = memory.lots(N, one + H*FW, 2.2*H*FW, most=4e8/(H*FW), least=4); nref = memory.lots(nref, 8*K_, share=.2, least=48); ir = np.unique(np.linspace(0, N - 1, min(nref, N)).astype(int)); R = None; d = None
    far = None
    if crop is not None: far, k_ = track(path, int(ir[len(ir)//2])); log(f'coarse track from {k_} whole frames: y {far[:, 0].min():+.0f} to {far[:, 0].max():+.0f}, x {far[:, 1].min():+.0f} to {far[:, 1].max():+.0f} px   [{time.time() - t0:.0f}s]')
    parts = [load(ir[a:a + bs], None if far is None else 2*np.round(far[ir[a:a + bs]]/2))[0].mean(1) for a in range(0, len(ir), bs)]; F = torch.cat(parts); R = F[len(F)//2]
    for it in range(its): d = match(F, R); R = (F*torch.exp(2j*math.pi*((d - d.mean(0))[:, :1]*KY + (d - d.mean(0))[:, 1:]*KX))).mean(0)
    S = np.zeros((N, 2, 2), np.float32); big = float(d.std(0).max()) > 0.02*min(H, W) or crop is not None; near = None
    if far is not None: near = far
    elif big: near = np.stack([np.interp(np.arange(N), ir, d[:, i].cpu().numpy()) for i in (0, 1)], 1)         # extended objects: the window follows the target
    lost = 0
    for pas in range(2 if big else 1):
        if big: R2 = 0; m = 0
        for a in range(0, N, bs):
            idx = np.arange(a, min(a + bs, N)); f, o = load(idx, None if near is None else 2*np.round(near[idx]/2))
            d0, b_ = first(f.mean(1), R, o); lost += b_*(pas == 0); d0 = match(f.mean(1), R, d0, False)
            for k in range(2): dk = match(f[:, k], R, d0, False); far_ = (dk - d0).abs().amax(1) > 6; dk = torch.where(far_[:, None], d0, dk) + o; S[idx, k] = dk.cpu().numpy()[:, ::-1]          # one green alone has lost the target: position from both
            if big and pas == 0: e = torch.as_tensor(S[idx].mean(1)[:, ::-1].copy(), device=dev) - o; R2 = R2 + (f.mean(1)*torch.exp(2j*math.pi*(e[:, :1]*KY + e[:, 1:]*KX))).sum(0); m += len(idx)
        if far is not None: c_ = S.mean(1)[:, ::-1] - far; c_ = c_ - np.median(c_, 0); bad = (np.abs(c_).max(1) > 16) | (np.abs(S[:, 0] - S[:, 1]).max(1) > 4); S[bad] = (far[bad] + np.median(S.mean(1)[:, ::-1] - far, 0))[:, None, ::-1]; log(f'   {int(bad.sum())} frames without a clear match: position from the whole frame')
        if big and pas == 0: R = R2/m; near = S.mean(1)[:, ::-1].astype(float)
    os.close(fd); S -= S.mean((0, 1)); e = (S[:, 0] - S[:, 1]).std(0)/2; log(f'registration of {N} frames in {time.time() - t0:.0f}s: motion rms x {S[..., 0].std():.2f} y {S[..., 1].std():.2f} px, noise of a position x {e[0]:.3f} y {e[1]:.3f} px' + (f'; {lost} frames searched again near their neighbours' if lost else ''))
    if out: np.savez(out, shift=S)
    return S
if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    if sys.argv[1] == 'convert': print(convert(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == 'register': register(sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else None)
    elif sys.argv[1] == 'settings': print(settings(sys.argv[2]))
