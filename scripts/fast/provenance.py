"""provenance: a result may contain measured data only.  This module makes that checkable instead of a promise.
guard(files) installs a Python audit hook before any data is read.  From then on the process can read, inside the project and on the data drives, only
  - program code (but not the test tools that hold or use synthetic planets),
  - the files named in the call: the configuration, the raw captures and their registration files,
  - files it has written itself.
The process also cannot open a network connection, start another program, or rename or link files.
Opening anything else (synthetic images and their 'truth' files, BlurXTerminator images, older results, saved solver states without a clean record) stops the program.
record() lists everything that was read, with a fingerprint per file; solve.py and render.py store it inside every result, so the origin of a finished image can be checked later:
  provenance.py file.npz|file.fits ...     prints the stored record and compares the fingerprints with the files on disk"""
import sys, os, json, hashlib, time
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); CODE = ('.py', '.pyc', '.so', '.cu', '.h')
TESTS = {'planet', 'truth', 'synphys', 'synth', 'synth2', 'saturn_render', 'edgecal', 'psf_synth', 'calib', 'twin', 'fitstatic'}         # tools that contain or use synthetic planets: never in a result
S = dict(on=False, allowed={}, read={}, code=set(), wrote=set(), kind='', config=None)
PROGRAMS = tuple({os.path.realpath(v) + '/' for v in (sys.prefix, sys.base_prefix, os.path.join(ROOT, '.venv'))})          # Python and its libraries, wherever they are installed
def _mine(p): return p in S['allowed'] or not p.startswith(PROGRAMS) and (p.startswith((ROOT + '/', '/mnt/', '/media/', '/run/media/', '/srv/', os.path.expanduser('~') + '/')) and '/.cache/' not in p or '/scratchpad/' in p)
OUTSIDE = {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr', 'socket.sendto', 'socket.sendmsg', 'socket.bind', 'http.client.connect', 'urllib.Request', 'ftplib.connect',
           'webbrowser.open', 'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn', 'os.fork', 'os.forkpty', 'pty.spawn', 'shutil.copyfile', 'os.link', 'os.symlink', 'os.rename'}          # network, other programs, renaming of files
def _hook(ev, args):
    if not S['on']: return
    if ev == 'os.exec' and os.fsdecode(args[0]) == sys.executable and [os.fsdecode(v) for v in args[1]] == [sys.executable, *sys.orig_argv[1:]]: return          # the same program with the same words once more, in smaller portions (memory.restart): it sets up this guard again
    if ev in OUTSIDE: raise RuntimeError(f'provenance guard: a result must not use the network, start other programs or rename files ({ev})')
    if ev != 'open' or not isinstance(args[0], (str, bytes)): return
    p = os.path.realpath(os.fsdecode(args[0])); mode, flags = args[1], args[2]
    if not _mine(p) or os.path.isdir(p): return
    if (mode and any(c in mode for c in 'wax')) or (flags & os.O_ACCMODE) == os.O_WRONLY or flags & os.O_TRUNC or (flags & os.O_CREAT and not os.path.exists(p)): S['wrote'].add(p); return          # the last: temporary files on disks without nameless ones
    b, e = os.path.splitext(os.path.basename(p)); b = b.split('.')[0]
    if e in CODE:
        if b in TESTS: raise RuntimeError(f'provenance guard: {p} works with synthetic images and must not be part of a result')
        if e != '.pyc': S['code'].add(p)
        return
    if p in S['wrote']: return
    if p not in S['allowed']: raise RuntimeError(f'provenance guard: {p} is not one of the measured files of this run')
    S['read'][p] = S['allowed'][p]
def guard(files, config=None, synthetic=False):      # files: {path: role}
    S['allowed'].update({os.path.realpath(k): v for k, v in files.items()}); S['config'] = config or S['config']; S['kind'] = 'SYNTHETIC TEST, not a result' if synthetic else 'measured frames only'
    try: import matplotlib.font_manager          # the first use of matplotlib on a computer asks another program for the fonts and stores the list: now, while that is allowed
    except Exception as e: print(f'   (no plots: {type(e).__name__}: {e})', flush=True)
    sys.dont_write_bytecode = True          # Python would store the compiled form of a module imported from here on under a temporary name and rename it: forbidden below, and it is only a cache
    if not S['on']: sys.addaudithook(_hook); S['on'] = True
    for m in list(sys.modules):
        if m in TESTS: raise RuntimeError(f'provenance guard: module {m} is already loaded')
def captures(caps, cfgfile=None, seen=None):       # files of a run; a capture with a 'truth' file is a simulated one
    f = {cfgfile: 'configuration'} if cfgfile else {}; syn = []; f.update({f'data/reg_{seen["tag"]}.npz': 'image motion of a fast capture of the same night'} if seen else {})
    for c in caps: f[c.get('path', f'data/{c["tag"]}.npy')] = 'raw capture'; f[f'data/reg_{c["tag"]}.npz'] = 'frame positions measured from the capture'; syn.append(os.path.exists(f'data/{c["tag"]}_truth.npz'))
    assert all(syn) or not any(syn), 'measured and simulated captures must not be mixed'; return f, any(syn)
def fingerprint(p, nb=64, bs=65536):              # sha256 of the size and of 64 blocks (whole file when small)
    n = os.path.getsize(p); h = hashlib.sha256(str(n).encode())
    with open(p, 'rb') as f:
        for i in range(nb if n > nb*bs else (n + bs - 1)//bs): f.seek(i*bs if n <= nb*bs else i*(n - bs)//(nb - 1)); h.update(f.read(bs))
    return h.hexdigest()[:24]
def record(extra=None):
    r = [dict(file=os.path.relpath(p, ROOT) if p.startswith(ROOT) else p, role=v, bytes=os.path.getsize(p), sha=fingerprint(p)) for p, v in sorted(S['read'].items())]
    return dict(kind=S['kind'], guarded=S['on'], made=time.strftime('%Y-%m-%d %H:%M'), program=os.path.basename(sys.argv[0]), files=r, code=sorted(os.path.relpath(p, ROOT) for p in S['code']), config=S['config'], **(dict(before=extra) if extra else {}))
def check(rec): return bool(rec) and rec.get('guarded') and rec['kind'] == 'measured frames only' and all(check(q) for q in rec.get('before', []))
def lines(rec): return [f'{rec["program"]} {rec["made"]}: {rec["kind"]}'] + [f'  read {q["file"]} ({q["role"]}, {q["bytes"]/1e6:.1f} MB, {q["sha"]})' for q in rec['files']] + [z for b in rec.get('before', []) for z in lines(b)]
if __name__ == '__main__':
    import numpy as np
    for f in sys.argv[1:]:
        if f.endswith('.npz'): z = np.load(f); rec = json.loads(str(z['inputs'])) if 'inputs' in z.files else None
        elif f.endswith('.json'): rec = json.load(open(f))
        else: from astropy.io import fits; h = fits.getheader(f); rec = json.load(open(os.path.join(ROOT, h['INPUTS']))) if 'INPUTS' in h else None
        if not rec: print(f'{f}: no record'); continue
        print(f'{f}: ' + ('CLEAN, measured frames only' if check(rec) else 'NOT CLEAN: ' + rec['kind'])); print('\n'.join(lines(rec)))
        def disk(r):
            for q in r['files']:
                p = os.path.join(ROOT, q['file'])
                if os.path.exists(p): print(f'  {q["file"]}: ' + ('unchanged on disk' if fingerprint(p) == q['sha'] else 'CHANGED on disk since'))
            [disk(b) for b in r.get('before', [])]
        disk(rec)
