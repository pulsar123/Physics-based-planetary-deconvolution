"""gui: the sliders of post.py as a page in the browser of this computer.   post.py [NAME]      (env PORT, default 8765; stop with Ctrl-C)      The same page is the Finish tab of the application (app.py)
Every slider shows its effect at once on the real picture; "Save" runs the same steps through post.py and writes the same files with a recipe, so a result can be repeated without the window.
Only this computer can open it (127.0.0.1); nothing is sent anywhere.  Order of the steps: colours, contrast, saturation, repairs, display"""
import os, json, time, threading, numpy as np, torch, cv2; from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer; import tone, ringcolor, onefile, outsize; from astropy.io import fits
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'finish.html')          # the page; the application (app.py) shows the same one in its Finish tab
def steps(q):          # sliders -> steps of post.py, in the order in which they are done
    f = lambda k, d=0.: float(q.get(k, d)); z = outsize.args({k: q.get(k) for k in [q.get('sizing')]} if q.get('sizing') in ('pixel', 'percent') else dict(width=q.get('wide'), height=q.get('high')) if q.get('sizing') == 'dims' else {}); o = [('size', z)] if z else []
    if q['color'] in ('start', 'published', 'average', 'camera'): o.append(('color', dict(to=q['color'])))
    if f('detail') > 0: o.append(('detail', dict(amount=f('detail'))))
    if f('saturation', 1) != 1 or f('noise', 1) < 1: o.append(('saturation', dict(amount=f('saturation', 1), noise=f('noise', 1))))
    o += [(n, dict(amount=f(n))) for n in ('ringing', 'halo') if f(n) > 0]; o += [('limb', dict(amount=f('limb'), width=f('width', 1)))]*(f('limb') > 0) + [('edge', dict(amount=f('edge')))]*(f('edge') > 0)
    if f('moons') > 0: o.append(('satellites', dict(level=f('moons'))))
    if q['curve'] in ('gamma', 'linear'): o.append(('gamma', dict(value=f('gamma', 2.2) if q['curve'] == 'gamma' else 1.)))
    if f('grain') > 0: o.append(('dither', dict(amount=f('grain'), size=f('size', .45))))
    import post; return post.linked(o)
BIG = 4e6          # pixels
SEEN = 8e6         # pixels: a larger output size is not shown in the preview, only saved
def free():          # plans of the Fourier transforms stay on the card for every size of picture ever opened, torch does not count them; closed pictures stay until Python's collector runs
    import gc; gc.collect()
    if torch.cuda.is_available(): torch.backends.cuda.cufft_plan_cache.clear(); torch.cuda.empty_cache()
FAST = ('color', 'detail', 'saturation'); REPAIR = ('ringing', 'halo', 'limb', 'edge')
class Engine:          # finished picture + slider values -> picture to look at; used by the page
    """the steps form a chain; the picture after each one is kept, so a slider repeats only what comes after it.  While a slider moves (quick) the repairs are not looked for again: those found last are put on top"""
    def __init__(s, P):
        assert P.dist is not None and len(P.cols) == 3, 'the sliders work for planets in three colours'
        free()
        with torch.no_grad(): s.big = P.v[0].numel() > BIG; s.P = P; P.budget_ = f'{P.budget:g}'; P.keep = True; s.lock = threading.Lock(); s.base = (P.v.cpu(), P.half.cpu()) if s.big else (P.v.clone(), P.half.clone()); s.C = {}; s.last = {}; s.found = len(tone.places(P)) + len(tone.far(P))
    def state(s): P = s.P; return s.away(P.v), s.away(P.half), P.gain, getattr(P, 'deep', None), getattr(P, 'raised', False), getattr(P, 'lift', None), getattr(P, 'ringed', '')
    def away(s, a): a = a.float(); return a.cpu() if s.big else a          # what is kept of a large picture lies in main memory: the card stays free for the work
    def put(s, c): P = s.P; P.v, P.half, P.gain, P.deep, P.raised, P.lift, P.ringed = c[0].to(P.v.device).double(), c[1].to(P.v.device).double(), *c[2:]
    def chain(s, S):          # steps one after the other, from the last one that is still the same
        import post; P = s.P; key = (); t = []; n0 = 0; S = [q for q in S if q[0] in FAST + REPAIR]
        keys = [tuple((n, tuple(a.items())) for n, a in S[:i + 1]) for i in range(len(S))]
        for i, k in enumerate(keys):
            c = s.C.get(S[i][0])
            if c is None or c[0] != k: break
            if c[1] is not None: n0 = i + 1
        if n0: s.put(s.C[S[n0 - 1][0]][1])
        for i, (n, a) in enumerate(S):
            if i >= n0:
                for m in (FAST + REPAIR)[(FAST + REPAIR).index(n):]: s.C.pop(m, None)
                old = P.v; text = post.STEPS[n](P, **a); s.C[n] = (keys[i], None if P.v[0].numel() > BIG and n in ('color', 'detail') else s.state(), text)          # large pictures: these two are quick to repeat
                if n == 'limb': free()
                if n in REPAIR: s.last[n] = (a['amount'], s.away(P.v/old.clamp(min=1e-9) if n == 'limb' else P.v - old))
            t.append(f'{n}: {s.C[n][2]}')
        return t
    def quick(s, S):          # not exact: view() without quick follows when the slider rests
        s.chain([q for q in S if q[0] in FAST]); P = s.P
        for n, a in S:
            if n in REPAIR and n in s.last and not (n == 'halo' and P.raised): r, d = s.last[n]; d = d.to(P.v.device); z = a['amount']/r; P.v = P.v*(1 + z*(d - 1)) if n == 'limb' else P.v + z*d
    def ready(s, q):          # exact picture without waiting?
        S = [q_ for q_ in steps(q) if q_[0] in FAST + REPAIR]; k = tuple((n, tuple(a.items())) for n, a in S); return bool(int(q.get('old', 0))) or not S or (S[-1][0] in s.C and s.C[S[-1][0]][0] == k)
    def clean(s): P = s.P; P.v, P.half = [b.to(P.first_.device, copy=True) for b in s.base]; P.gamma = P.grain_ = P.boost = P.deep = P.lift = None; P.raised = False; P.ringed = ''; P.plan_ = None; tone.step_color(P, to='start')
    def view(s, q, quick=False):          # as view_; should the card ever run full (another program uses it), everything kept is dropped, from then on kept in main memory, and the step repeated
        try: return s.view_(q, quick)
        except RuntimeError as e:
            if 'out of memory' not in str(e): raise
        s.spare(); return s.view_(q, quick)
    def spare(s): s.C.clear(); s.last.clear(); s.big = True; s.base = tuple(b.cpu() for b in s.base); s.P.sep_ = None; s.P.keep = False; free()
    def view_(s, q, quick=False):          # -> 8-bit RGB picture, label with its brightness curve, text of the steps
        P = s.P; old = int(q.get('old', 0))
        with s.lock, torch.no_grad():
            s.clean(); t = []
            if not old: S = steps(q); t = (s.quick(S) or []) if quick else s.chain(S); t += [f'{n}: {tone.STEPS[n](P, **a)}' for n, a in S if n not in FAST + REPAIR]
            if old: [tone.step_size(P, **a) for n, a in steps(q) if n == 'size']
            z = P.plan_; P.plan_ = None if z and z['H']*z['W'] > SEEN else z; p = tone.picture(P); note = 'before - '*bool(old) + ('non-linear brightness (asinh)' if not P.gamma else f'non-linear brightness (gamma {P.gamma:g})' if P.gamma != 1 else 'linear brightness, no stretch' + '; middle tones darkened by the contrast slider'*bool(P.deep)) + (f'; brightness x {1/P.dimmed:.2f}, so that no color is cut off' if P.dimmed > 1.005 else '') + ('; shown in the solved size, saved larger' if z and not P.plan_ else ''); return (255*p + .5).astype(np.uint8), note, '\n'.join(t)
    def info(s): P = s.P; return dict(name=f'{P.name}' + (f' ({P.planet.capitalize()})' if P.planet else ''), level=P.budget_, save=P.name + '_mine', colors=['start'] + ['published']*(P.planet in tone.ALBEDO) + ['average'] + ['camera']*bool(P.white), found=s.found, rings=ringcolor.known(P), frame=dict(zip(('h', 'w'), tone.frame(P)), pix=P.pix, lod=P.lod, raw=P.raw))
    def save(s, q, n, image='png16', over=False):          # -> True: saved, False: not, None: files exist, the user must agree first (over); message
        import post, re; P = s.P
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', n): return False, 'Not saved: use letters, digits, _ and - in the name'
        if image.removesuffix('+fits') not in post.IMAGES: return False, 'Not saved: unknown kind of file'
        try: there = post.existing(P, n); [tone.step_size(P, **a) for m, a in steps(q) if m == 'size']; P.plan_ = None
        except (AssertionError, ValueError) as e: return False, f'Not saved: {e}'
        if there and not over: return None, f'"{n}" already exists ({len(there)} files in {os.path.abspath("out")}). Replace it?'
        with s.lock, torch.no_grad():
            s.clean(); P.image = image
            try:
                try: o = post.run(P, steps(q), n)
                except RuntimeError as e:
                    if 'out of memory' not in str(e): raise
                    o = None
                if o is None: s.spare(); s.clean(); o = post.run(P, steps(q), n)
            finally: s.clean()
        import look; f = f'{os.path.abspath(o)}{tone_tag(q)}.{post.IMAGES[image.removesuffix("+fits")][0]}'; return True, f'Saved: {look.windows(f) or f}' + (', and the linear data (.fits)' if image.endswith('+fits') else '')
def available():          # -> [(name, budget, time, recipe or None)], newest first: finished pictures whose statistics are still there, and what was made from them with the sliders
    import glob; o = {}
    for f in glob.glob('out/s15/*_fine.fits') + glob.glob('out/post_*_recipe.json'):
        t = which(f)
        if t: o[t[0], t[1]] = (t[0], t[1], os.path.getmtime(t[2] or f), t[2])
    return sorted(o.values(), key=lambda t: -t[2])
def refused(f):          # why which() said no
    try: k = onefile.ours(f)
    except ValueError as e: return f'{e}.'
    n = os.path.basename(f); return f'{n} was post-processed already: open the file from before the post-processing.' if k == 'done' else f'{n} is the whole-frame Moon. It has no sliders here: its last step is in the Picture tab.' if k == 'moon' else f'{n} does not hold what the sliders need (the two halves of the frames and the numbers of the run). Open the file ..._linear_before_post.fits of a result folder, or a picture from the list at the top.'
def which(f):          # any file of a result (out/s15/NAME_n0.44_..., out/post_NAME_n0.44_..., out/final_PLANET_NAME_n0.44_...) -> name, budget, recipe (None: finished picture); None: not one that can be opened
    import re
    if f.lower().endswith(('.fits', '.fit')) and os.path.dirname(os.path.abspath(f)) != os.path.abspath('out/s15'):          # one file with everything in it, anywhere
        try: return (os.path.abspath(f), f"{fits.getheader(f)['PD_NOISE']:g}", None) if onefile.ours(f) == 'planet' else None
        except ValueError: return None
    m = re.fullmatch(r'(.+)_n(\d+(?:\.\d+)?)_[^/]*', os.path.basename(f))
    if not m: return None
    n = m[1]
    for c in (n, re.sub(r'^post_', '', n), re.sub(r'^final_', '', n), re.sub(r'^final_[a-z]+_', '', n)):
        r = f'out/post_{c}_n{m[2]}_recipe.json'; has = os.path.exists(r)
        try:
            src = json.load(open(r))['source'] if has else c
            if src.startswith('/') and onefile.ours(src) == 'planet': return c, m[2], r
            p = f'out/s15/{src}_n{m[2]}'
            if os.path.exists(p + '_fine.fits') and onefile.ours(p + '_fine.fits') == 'planet': return c, m[2], r if has else None
            if os.path.exists(p + '_fine.fits') and all(os.path.exists(q['file']) for q in json.load(open(p + '_inputs.json'))['files'] if 'statistics' in q['role']): return c, m[2], r if has else None
        except (OSError, KeyError, ValueError): pass
def sliders(recipe):          # -> source, slider values, what has no slider
    d = json.load(open(recipe)); v = dict(detail=0., ringing=0., halo=0., limb=0., width=1., edge=0., color='start', saturation=1., noise=1., moons=0., curve='asinh', gamma=2.2, grain=0., size=.45, sizing='auto', percent='', pixel='', wide='', high=''); rest = []
    P = dict(detail=dict(amount=('detail', 1)), ringing=dict(amount=('ringing', 1)), halo=dict(amount=('halo', 1)), limb=dict(amount=('limb', 1), width=('width', 1)), edge=dict(amount=('edge', 1)), saturation=dict(amount=('saturation', 2), noise=('noise', 1)), satellites=dict(level=('moons', 1)), gamma=dict(value=('gamma', 2.2)), dither=dict(amount=('grain', .8), size=('size', .45)))
    for s in d['steps']:
        n, a = s['step'], dict(s['parameters'])
        if n == 'size': v.update(sizing=next((k for k in ('percent', 'pixel') if k in a), 'dims'), **{{'width': 'wide', 'height': 'high'}.get(k, k): f'{float(x):.10g}' for k, x in a.items()}); continue
        if n == 'color': t = a.pop('to', 'auto'); v['color'] = {'start': 'start', 'camera': 'camera', 'auto': 'camera' if 'camera' in s['result'] else 'published'}.get(t, 'published'); v['color'] = 'average' if t == 'average' else v['color']; rest += [f'color {t}'] if t in ('planet', 'rings') else []
        elif n not in P: rest.append(n)
        a.pop('rings', None); a.pop('at', None) if n == 'detail' else None
        if n == 'satellites' and 'boost' in a: rest.append(f'satellites boost={a.pop("boost")} (this slider works in another way now)'); a['level'] = 0.
        for k, (to, first) in P.get(n, {}).items(): v[to] = float(a.pop(k, first))
        if n == 'gamma': v['curve'] = 'gamma' if v['gamma'] != 1 else 'linear'; v['gamma'] = v['gamma'] if v['gamma'] != 1 else 2.2
        rest += [f'{n} {k}={x}' for k, x in a.items()]
    return d['source'], v, rest
def tone_tag(q): return f"gamma{float(q['gamma']):g}" if q['curve'] == 'gamma' else 'gamma1' if q['curve'] == 'linear' else 'asinh'
def folders(d=''):          # folders and FITS files in a folder, for the page
    d = os.path.abspath(os.path.expanduser(d or ('External_data' if os.path.isdir('External_data') else '.')))
    if not os.path.isdir(d): raise ValueError(f'{d}: no such folder')
    L = sorted((e for e in os.scandir(d) if not e.name.startswith('.')), key=lambda e: e.name.lower()); return dict(folder=d, up=os.path.dirname(d), folders=[e.name for e in L if e.is_dir()], files=[e.name for e in L if e.is_file() and e.name.lower().endswith(('.fits', '.fit'))])
def serve(P=None, port=None, recipe=None):          # P: picture that is open at the start, recipe: slider values for it; port: asked for by app.py, which ends this process by closing its standard input
    import sys; inside = port is not None; port = port or int(os.environ.get('PORT', 8765)); hosts = (f'127.0.0.1:{port}', f'localhost:{port}'); B = dict(E=Engine(P) if P else None, recipe=recipe, name=os.path.basename(recipe)[5:].rsplit('_n', 1)[0] if recipe else ''); turn = threading.Lock()
    def open_(n, b):          # the picture before is given up first: two do not fit on a small card
        import post
        with turn:
            if (n, b) not in [(a[0], a[1]) for a in available()] and which(n) is None: raise ValueError('This picture is no longer there')
            B['E'] = None; free(); torch.set_grad_enabled(False); B['E'] = Engine(post.Planet(n, float(b)))
    def info():
        if not B['E']: return {}
        i = B['E'].info(); r = B.get('recipe'); return dict(i, of=B['name'] or B['E'].P.name, path=B['E'].P.file if B['E'].P.far and not B['name'] else '', save=B['name'] or i['save'], values=sliders(r)[1] if r else None, left=sliders(r)[2] if r else [])
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(s, *a): pass
        def send(s, code, body, kind, **h):
            s.send_response(code); s.send_header('Content-Type', kind); s.send_header('Content-Length', str(len(body))); s.send_header('Cache-Control', 'no-store'); [s.send_header(k.replace('_', '-'), v) for k, v in h.items()]; s.end_headers(); s.wfile.write(body)
        def say(s, code, t): s.send(code, t.encode(), 'text/plain; charset=utf-8')
        def ok(s): o = s.headers.get('Origin'); return s.headers.get('Host') in hosts and (o is None or o in ['http://' + q for q in hosts])
        def do_GET(s):
            from urllib.parse import urlsplit, parse_qsl, quote; u = urlsplit(s.path); q = dict(parse_qsl(u.query))
            if not s.ok(): return s.say(403, 'only from this computer')
            try:
                if u.path == '/': s.send(200, open(PAGE, 'rb').read(), 'text/html; charset=utf-8')
                elif u.path == '/list': s.send(200, json.dumps([dict(name=n, budget=b, time=t, recipe=bool(r)) for n, b, t, r in available()]).encode(), 'application/json')
                elif u.path == '/browse': s.send(200, json.dumps(folders(q.get('folder', ''))).encode(), 'application/json')
                elif u.path == '/info': s.send(200, json.dumps(info()).encode(), 'application/json')
                elif u.path == '/view':          # quick=1: at once a near picture (JPEG); the page asks for the exact one (PNG, no loss) when the slider rests
                    E = B['E']
                    if not E: return s.say(400, 'No picture is open')
                    quick = q.pop('quick', '') == '1' and not E.ready(q); p, note, t = E.view(q, quick); f, o = ('.jpg', [cv2.IMWRITE_JPEG_QUALITY, 92]) if quick else ('.png', [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    s.send(200, cv2.imencode(f, p[..., ::-1], o)[1].tobytes(), 'image/jpeg' if quick else 'image/png', X_Note=quote(json.dumps(dict(note=note, text=t, exact=not quick))))
                else: s.say(404, 'not found')
            except (BrokenPipeError, ConnectionResetError): s.close_connection = True
            except ValueError as e: s.say(400, str(e))
            except Exception as e: s.say(500, f'{type(e).__name__}: {e}')
        def do_POST(s):
            n = int(s.headers.get('Content-Length') or 0)
            if not s.ok() or n > 10000 or s.headers.get('Content-Type') != 'application/json': s.close_connection = True; return s.say(403, 'refused')
            try:
                q = json.loads(s.rfile.read(n))
                if s.path == '/open':
                    if q.get('path'):          # a file from any folder
                        f = os.path.abspath(str(q['path'])); r = which(f) if os.path.isfile(f) else None
                        if not r: return s.say(400, refused(f) if os.path.isfile(f) else f'{f} is not there')
                        r = (r[0], r[1], 0, r[2])
                    else: r = next((a for a in available() if a[0] == q['name'] and a[1] == q['budget']), None)
                    if not r: return s.say(400, 'This picture is no longer there')
                    src = sliders(r[3])[0] if r[3] else r[0]; B['name'] = r[0] if r[3] else ''; open_(src, r[1]); B['recipe'] = r[3]; s.send(200, json.dumps(info()).encode(), 'application/json')
                elif s.path == '/save' and B['E']: ok, m = B['E'].save(q, q['name'], q.get('image', 'png16'), q.get('over') is True); s.say(200 if ok else 409 if ok is None else 400, m)
                else: s.say(400, 'No picture is open')
            except Exception as e: s.say(500, f'{type(e).__name__}: {e}')
    try: S = ThreadingHTTPServer(('127.0.0.1', port), H)
    except OSError: sys.exit(f'Port {port} is in use: the application (app.py) may be running, then use its Finish tab.  Another port: PORT={port + 1} before the command')
    S.daemon_threads = True
    if inside: threading.Thread(target=lambda: (sys.stdin.buffer.read(), os._exit(0)), daemon=True).start()
    else: print(f'open http://localhost:{port} in the browser   (Ctrl-C ends it)', flush=True)
    try: S.serve_forever()
    except KeyboardInterrupt: print('ended')
if __name__ == '__main__':          # started by app.py:  gui.py PORT
    import sys; len(sys.argv) == 2 and sys.argv[1].isdigit() or sys.exit(__doc__); torch.set_grad_enabled(False); serve(port=int(sys.argv[1]))
