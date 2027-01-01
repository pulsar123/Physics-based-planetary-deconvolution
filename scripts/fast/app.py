"""app: one application for all steps, as a page in the browser of this computer.          app.py [PORT]          then open http://localhost:8765
Tabs: Captures (choose captures, make the settings file: newtarget.py), Orientation (calculated planet over the picture), Solve (start a run, watch it), Picture (noise levels compared; the last step of the Moon), Satellites (map and list), Finish (post-processing) and Report (physics, advice, result folder).  The whole-frame Moon runs from the Captures tab (moonchain.py).  This process only serves the page: runs are started through jobs.py and go on when the application is closed;
the pictures of the Finish tab are calculated by a second process (gui.py), which is ended before a run starts, so that the graphics card is free.
Only this computer can open the page (127.0.0.1, and only under its own address); nothing is sent anywhere.  Standard library only"""
import os, sys, json, time, glob, re, socket, subprocess, threading, http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer; from urllib.parse import urlsplit, parse_qsl
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import jobs, params, look, results
ROOT = jobs.ROOT; PLANETS = ('mercury', 'venus', 'mars', 'jupiter', 'saturn', 'uranus', 'neptune')
def settings():          # settings files whose captures are there
    o = []
    for f in sorted(glob.glob(os.path.join(HERE, '*.json')), key=os.path.getmtime, reverse=True):
        try:
            c = json.load(open(f)); C = c['captures']; d = c.get('derotate') or {}; p = [q.get('path', f'data/{q["tag"]}.npy') for q in C]
            if c.get('extended') or not all(os.path.exists(os.path.join(ROOT, q)) for q in p): continue          # the Moon has a program of its own (moonchain.py)
            planet = str(d.get('planet', '')).lower(); o.append(dict(file=os.path.basename(f), planet=planet if planet in PLANETS else '', utc=d.get('utc') or next((q['middle'] for q in C if q.get('middle')), ''), telescope=c['telescope'], captures=[dict(tag=q['tag'], texp=q.get('texp'), frames=q.get('frames')) for q in C]))
        except (OSError, ValueError, KeyError, TypeError): pass
    return o
def job(q):          # what the page asks for -> job for jobs.py
    run = str(q.get('run', '')); s = next((s for s in settings() if s['file'] == q.get('settings')), None); test = q.get('test') is True
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,50}', run): raise ValueError('Name of the run: use letters, digits, _ and -')
    if not s: raise ValueError('Choose a settings file')
    if os.path.exists(os.path.join(ROOT, 'data', f'fast_{run}.npz')) and q.get('over') is not True: raise FileExistsError(f'A solution named "{run}" already exists. Replace it?')
    return solving(q, run, s['file'], s['planet'], s['utc'], test)
def solving(q, run, file, planet, utc, test=False):          # everything from the settings file to the report
    env, budget = params.check(q.get('values') or {}); env = {**env, **params.TEST} if test else env; f = lambda n: os.path.join(jobs.FAST, n)
    st = [dict(name='solve', title='Solve', args=[f('solve.py'), f(file), run], env=env)]
    if not test:
        if planet and utc: st.append(dict(name='aberr', title='Remaining aberrations', args=[f('aberr.py'), run, run + '_c', planet, utc], optional=True))
        st += [dict(name='render', title='Picture', args=[f('render.py'), '{solution}', budget, run], env={'SATS': env['SATS']} if 'SATS' in env else {})]
        st += [dict(name='final', title='Finished picture' + (f' {b} %' if ',' in budget else ''), args=[f('saturnfinal.py'), f'{run}:{b}'], env={'TARGET': planet} if planet else {}) for b in budget.split(',')] + [dict(name='physics', title='Report', args=[f('physics.py'), run, f(file)], optional=True)]
    return dict(run=run, settings=file, test=test, planet=planet, budgets=budget.split(','), values=q.get('values') or {}, steps=st)
def outputs(i):          # finished pictures made by this job, not by a later run of the same name
    j = jobs.read(jobs.folder(i), 'job.json', {}); s = jobs.state(i)
    if j.get('test') or not j or j.get('kind', 'solve') not in ('solve', 'moon'): return []
    when = lambda i: time.mktime(time.strptime(i[:15], '%Y%m%d-%H%M%S')); later = min((when(k) for k in os.listdir(jobs.DIR) if k > i and k[16:] == j['run'] and (jobs.read(os.path.join(jobs.DIR, k), 'job.json') or {}).get('kind', 'solve') in ('solve', 'moon')), default=1e12)
    end = min(later, 1e12 if s['status'] in ('done', 'starting', 'running') else (s.get('ended') or 0) + 5); return [b for b in j['budgets'] if os.path.exists(final(j, b)) and when(i) <= os.path.getmtime(final(j, b)) <= end]
def final(j, b): return MOON(j['run']) if b == 'moon' else os.path.join(ROOT, 'out', f'final_{j["planet"] + "_" if j["planet"] else ""}{j["run"]}_n{float(b):g}_asinh.png')
MOON = lambda n: os.path.join(ROOT, 'out', f'final_moon_full_{n}_asinh.png')
def moon(q):          # form of the Captures tab, target Moon -> job that runs moonchain.py from the raw frames to the picture; a run that was stopped goes on where it was
    name = str(q.get('name', '')).strip(); C = [look.full(str(p)) for p in q.get('captures') or []]; import rawio
    if not C: raise ValueError('Choose at least one capture')
    if len(set(C)) < len(C): raise ValueError('A capture is in the list twice')
    C = sorted(map(os.path.realpath, C))          # the same names for the same captures, whatever their order in the page
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,40}', name): raise ValueError('Name: letters, digits, _ and -, beginning with a letter')
    D, eps, pix = float(number(q, 'D', 'Aperture in mm', 20, 10000, True))/1000, number(q, 'eps', 'Central obstruction', 0, .9, True), number(q, 'pix', 'Image scale', .005, 5, True); ld = 535e-9/D*206264.8/float(pix)
    if not 4.4 <= ld <= 8.3: raise ValueError(f'The picture has {ld:.1f} pixels per λ/D. The whole-frame Moon works from 4.4 to 8.3')
    for p in C:
        _, A = look.opened(p)
        if os.path.isdir(p) or p.lower().endswith(('.fit', '.fits')): raise ValueError(f'{os.path.basename(p)}: the Moon needs SER or .npy files')
        if str(A.dtype) != 'uint8' or 'M' in rawio.pattern(p).upper(): raise ValueError(f'{os.path.basename(p)}: the Moon needs a colour camera and 8-bit frames')
        if len(A) < 150 or min(A.shape[1:]) < 512: raise ValueError(f'{os.path.basename(p)}: at least 150 frames of 512 rows are needed')
    a = ['--D', f'{D:.8g}', '--eps', eps, '--pix', pix]
    for k, o, w, lo, hi in (('texp', '--texp', 'Exposure', .01, 60000), ('dt', '--dt', 'Time between frames', .01, 60000), ('gain', '--gain', 'Gain', 1e-4, 1e5), ('read', '--read', 'Read noise', 0, 1000)):
        v = number(q, k, w, lo, hi); a += [o, v] if v else []
    T = [chr(65 + i) if i < 26 else f'c{i}' for i in range(len(C))]; d = os.path.join(ROOT, 'data', f'chain_{name}.txt'); begun = open(d).read().split('\n') if os.path.exists(d) else []; same = False
    try: w = json.load(open(os.path.join(ROOT, 'data', f'chain_{name}', 'asked.json'))); same = w['captures'] == [[p, t] for p, t in zip(C, T)] and w['options'] == dict(zip(a[::2], a[1::2]))
    except (OSError, ValueError, KeyError): pass
    whole = os.path.exists(MOON(name)); go = same and not whole
    if (whole or begun and not same or os.path.exists(os.path.join(ROOT, 'data', f'fast_{name}.npz')) and not go) and q.get('over') is not True: raise FileExistsError(f'A run named "{name}" already exists. Replace it?')
    return dict(run=name, kind='moon', settings='', test=False, planet='moon', budgets=['moon'], values=q, steps=[dict(name='moon', title='Moon', args=[os.path.join(jobs.FAST, 'moonchain.py'), name, *a, *([] if go else ['fresh=1']), *[f'{t}={p}' for t, p in zip(T, C)]], env={})])
def number(q, k, what, lo, hi, need=False):          # field of the form -> text for the command line, '' if empty
    v = str(q.get(k) if q.get(k) is not None else '').strip().replace(',', '.')
    if not v and not need: return ''
    try: x = float(v); assert lo <= x <= hi
    except (ValueError, AssertionError): raise ValueError(f'{what}: a number from {lo:g} to {hi:g} is needed')
    return f'{x:.8g}'
def prepare(q, tag=None):          # form of the Captures tab -> job that runs newtarget.py
    name = str(q.get('name', '')).strip(); C = [look.full(str(p)) for p in q.get('captures') or []]; f = os.path.join(HERE, name + '.json')
    if not C: raise ValueError('Choose at least one capture')
    if len(C) > 40 or len(set(C)) < len(C): raise ValueError('A capture is in the list twice')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,40}', name): raise ValueError('Name of the settings: letters, digits, _ and -, beginning with a letter')
    for p in C: look.opened(p)
    a = ['--D', f"{float(number(q, 'D', 'Aperture in mm', 20, 10000, True))/1000:.8g}", '--eps', number(q, 'eps', 'Central obstruction', 0, .9, True)]; planet = str(q.get('planet', '')).lower(); when = str(q.get('utc', '')).strip().replace(' ', 'T').rstrip('Z')
    for k, o, w, lo, hi in (('pix', '--pix', 'Image scale', .005, 5), ('texp', '--texp', 'Exposure', .01, 60000), ('dt', '--dt', 'Time between frames', .01, 60000), ('gain', '--gain', 'Gain', 1e-4, 1e5), ('read', '--read', 'Read noise', 0, 1000)):
        v = number(q, k, w, lo, hi); a += [o, v] if v else []
    if planet:
        if planet not in PLANETS: raise ValueError('Choose the planet from the list')
        if when and not re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?', when): raise ValueError('Date and time (UTC): write them like 2026-03-05 01:04:38')
        if q.get('mirrored') not in ('yes', 'no'): raise ValueError('Is the picture mirrored? Choose yes or no: the frames cannot tell it')
        a += ['--planet', planet + ('@' + when if when else ''), '--mirrored', q['mirrored']]; v = number(q, 'north', 'Direction of north', -360, 360); a += ['--north', v] if v else []
        if q.get('derotate') is False: a += ['--derotate', 'off']
    elif not number(q, 'pix', 'Image scale', .005, 5): raise ValueError('Without a planet the image scale is needed (arcsec per pixel)')
    if q.get('filter'):
        import newtarget
        try: newtarget.band(str(q['filter']))
        except AssertionError as e: raise ValueError(str(e))
        a += ['--filter', str(q['filter']).strip()]
    if q.get('window'):
        if not re.fullmatch(r'\d+(,\d+){3}', str(q['window'])): raise ValueError('Window: four whole numbers, y0,x0,height,width')
        a += ['--window', q['window']]
    if q.get('night'):
        n = os.path.join('data', f'fast_{q["night"]}.npz')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', str(q['night'])) or not os.path.exists(os.path.join(ROOT, n)): raise ValueError('Faster capture of the same night: no solution of this name')
        a += ['--night', n]
    if q.get('hotfilter') is False: a += ['--hotfilter', 'off']
    if os.path.exists(f):
        if q.get('over') is not True: raise FileExistsError(f'Settings named "{name}" already exist. Replace them? A copy of the old ones is kept.')
        look.keep(f)
        if not newer(f, C): os.remove(f)          # for other captures: newtarget.py would refuse
    T = [tag] if tag else [look.tag(p) for p in C]; n = 1
    for i, t in enumerate(T):          # two new captures of the same minute
        while T[i] in T[:i]: n += 1; T[i] = f'{t}_{n}'
    return dict(run=name, kind='prepare', settings=name + '.json', test=False, planet=planet, budgets=[], values=q, steps=[dict(name='prepare', title='Prepare the captures', args=[os.path.join(jobs.FAST, 'newtarget.py'), name, *a, *[f'{t}={p}' for t, p in zip(T, C)]], env={})])
def batch(q):          # form of the Captures tab, every capture for itself -> jobs from the raw frames to the picture
    P = [look.full(str(p)) for p in q.get('captures') or []]; pre = str(q.get('name', '')).strip(); is_moon = str(q.get('planet', '')).lower() == 'moon'; T = []; import rawio
    if len(P) < 2 or len(P) > 40 or len(set(P)) < len(P): raise ValueError('A batch needs 2 to 40 different captures')
    if pre and not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,19}', pre): raise ValueError('Beginning of the names: up to 20 letters, digits, _ and -, beginning with a letter')
    for p in P:
        look.opened(p); t = b = look.tag(p); n = 1; used = T + [v['run'] for v in jobs.waiting()]
        while t in used: n += 1; t = f'{b}_{n}'
        if q.get('planet') and not is_moon and not rawio.middle(p): raise ValueError(f'{os.path.basename(p)}: no date and time found beside the capture. Solve it alone, with the time typed in.')
        T.append(t)
    N = [(f'{pre}_{t}' if pre else t)[:41] for t in T]; b = jobs.busy(); taken = {v['run'] for v in jobs.waiting()} | ({b['run'], b['settings'][:-5]} if b else set()); bad = [n for n in N if n in taken]
    if bad: raise ValueError(f'"{bad[0]}" is running or waiting already')
    if len(set(N)) < len(N): raise ValueError('Two names would be the same: choose a shorter beginning')
    there = [n for n in N if any(os.path.exists(f) for f in (os.path.join(HERE, n + '.json'), os.path.join(ROOT, 'data', f'fast_{n}.npz'), MOON(n)))]
    if there and q.get('over') is not True: raise FileExistsError(f'There are settings or results with these names already: {", ".join(there)}. Replace them? Copies of old settings are kept.')
    if is_moon: return [moon({**q, 'captures': [p], 'name': n}) for p, n in zip(P, N)]
    params.check(q.get('values') or {}); J = []
    for p, n, t in zip(P, N, T):
        a = prepare({**q, 'captures': [p], 'name': n, 'utc': ''}, t); planet = a['planet'] if q.get('derotate') is not False else ''; s = solving(q, n, a['settings'], planet, '{utc}'); J.append({**s, 'steps': a['steps'] + s['steps']})
    return J
def newer(f, C):          # settings file of the same captures?
    try: return [q['tag'] for q in json.load(open(f))['captures']] == [look.tag(p) for p in C]
    except (OSError, ValueError, KeyError, TypeError): return False
def tools():          # telescopes used before, and solutions that can say how the telescope was that night
    T = {}
    for s in settings(): t = s['telescope']; T.setdefault((t['D'], t['eps'], t['pix']), []).append(s['file'][:-5])
    return dict(telescopes=[dict(D=k[0], eps=k[1], pix=k[2], used=v[:3]) for k, v in T.items()], nights=[os.path.basename(f)[5:-4] for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'fast_*.npz')), key=os.path.getmtime, reverse=True)][:60], planets=PLANETS)
class Worker:          # gui.py in a process of its own: its end gives the whole graphics memory back
    p = port = None; lock = threading.Lock()
    def up(s):
        with s.lock:
            if s.p and s.p.poll() is None: return s.port
            k = socket.socket(); k.bind(('127.0.0.1', 0)); s.port = k.getsockname()[1]; k.close(); s.p = subprocess.Popen([sys.executable, '-W', 'ignore', os.path.join(HERE, 'gui.py'), str(s.port)], cwd=ROOT, stdin=subprocess.PIPE)
            for _ in range(240):
                time.sleep(.25)
                if s.p.poll() is not None: break
                try: socket.create_connection(('127.0.0.1', s.port), 1).close(); return s.port
                except OSError: pass
            raise RuntimeError('the post-processing did not start; the terminal of the application says why')
    def down(s):
        with s.lock:
            if s.p and s.p.poll() is None:
                s.p.terminate()
                try: s.p.wait(10)
                except subprocess.TimeoutExpired: s.p.kill(); s.p.wait()
            s.p = None
W = Worker(); GO = threading.Lock()
def more(q):          # further noise levels of a solution -> job
    run = str(q.get('run', '')); f = results.facts(run); planet = str(f['motion'].get('planet') or '').lower(); raw = q.get('raw') is True; have = {n['name']: n for n in results.names()}; name = run + '-raw' if raw else run
    if planet not in PLANETS: raise ValueError('This solution does not know its planet')
    try: L = sorted({f'{float(v):g}' for v in str(q.get('levels', '')).replace(';', ',').split(',') if v.strip()}, key=float); assert L and len(L) <= 8 and all(.1 <= float(v) <= 3 for v in L)
    except (ValueError, AssertionError): raise ValueError('Noise levels: one to eight numbers from 0.1 to 3, separated by commas')
    L = [v for v in L if v not in have.get(name, dict(levels=[]))['levels']]
    if not L: raise ValueError('These pictures are there already')
    c = os.path.exists(os.path.join(ROOT, 'data', f'fast_{run}_c.npz')) and not raw; f = lambda n: os.path.join(jobs.FAST, n)
    return dict(run=name, kind='picture', settings='', test=False, planet=planet, budgets=L, values={}, steps=[dict(name='render', title='Picture', args=[f('render.py'), run + '_c' if c else run, ','.join(L), name], env={})] + [dict(name='final', title=f'Finished picture {b} %', args=[f('saturnfinal.py'), f'{name}:{b}'], env={'TARGET': planet}) for b in L])
def seek(q):          # search for satellites -> job
    run = str(q.get('run', '')); s = results.satellites(run); f = lambda n: os.path.join(jobs.FAST, n); cfg = os.path.join(HERE, s['settings']); clock = number(q, 'clock', 'Clock', -7200, 7200)
    if not s['settings'] or not os.path.exists(cfg) or not s['path']: raise ValueError('The settings file or the capture of this solution is gone')
    a = [f('beside.py'), run, f(s['settings'])] if not s['searched'] else [f('faint.py'), run, '--wide', *(['--clock', clock] if clock else [])] if s['slots'] else [f('faint.py'), run, '--wide-only', '--settings', f(s['settings']), *(['--clock', clock] if clock else [])]
    return dict(run=run, kind='satellites', settings=s['settings'], test=False, planet=s['planet'], budgets=[], values={}, steps=[dict(name='satellites', title='Search for satellites', args=a, env={})])
def moonpost(q):          # contrast of a finished Moon -> job
    n = str(q.get('name', '')); s = results.moonone(n)['source']; new = str(q.get('save', '')).strip(); amount = number(q, 'amount', 'Contrast', 0, 1, True); import outsize; z = outsize.args({k: q.get(k) for k in [q.get('sizing')]} if q.get('sizing') in ('pixel', 'percent') else dict(width=q.get('wide'), height=q.get('high')) if q.get('sizing') == 'dims' else {}); i = results.mooninfo(f'moon:{s}'); outsize.plan(i['height'], i['width'], i['pixscale'], 99., raw=i['pixscale'], **z)
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,50}', new) or new == s: raise ValueError('Name of the result: letters, digits, _ and -, and not the name of the run')
    if os.path.exists(os.path.join(ROOT, 'out', f'post_{new}_recipe.json')) and q.get('over') is not True: raise FileExistsError(f'A result named "{new}" already exists. Replace it?')
    return dict(run=new, kind='picture', settings='', test=False, planet='moon', budgets=[], values={}, steps=[dict(name='post', title='Contrast of the Moon', args=[os.path.join(jobs.FAST, 'post.py'), 'moon', s, os.path.join(jobs.FAST, f'{s}_full.json'), f'contrast:amount={amount}', 'ringing', *(['size:' + ','.join(f'{k}={v}' for k, v in z.items())] if z else []), f'name={new}', 'image=png16+fits', 'overwrite=1'], env={})])
def report(q):          # physics.py and, if its table is missing, advise.py -> job
    run = str(q.get('run', '')); F = results.facts(run); f = lambda n: os.path.join(jobs.FAST, n)
    if not F['settings'] or not os.path.exists(os.path.join(ROOT, F['settings'])): raise ValueError('The settings file of this run is gone')
    return dict(run=run, kind='report', settings=os.path.basename(F['settings']), test=False, planet=str(F['motion'].get('planet') or ''), budgets=[], values={}, steps=[dict(name='advise', title='Advice', args=[f('advise.py'), run, F['settings']], env={})]*(not os.path.exists(os.path.join(ROOT, 'data', f'advice_{run}.json'))) + [dict(name='physics', title='Physics', args=[f('physics.py'), run, F['settings']], env={})])
def folder(q):          # result folder -> job
    r = results.report(str(q.get('run', ''))); p = next((p for p in r['pictures'] if p['id'] == q.get('picture')), None); n = str(q.get('name', '')).strip(); d = look.full(str(q.get('parent', '')).strip() or r['parent']); note = str(q.get('note', ''))[:4000]
    if not p: raise ValueError('Choose a picture')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', n): raise ValueError('Name of the folder: letters, digits, _ - and .')
    if os.path.exists(os.path.join(d, n)): raise ValueError(f'{os.path.join(d, n)} exists already. Choose another name: an existing folder is never changed.')
    if os.path.exists(d) and not os.path.isdir(d): raise ValueError(f'{d} is not a folder')
    return dict(run=re.sub(r'[^A-Za-z0-9_-]', '-', n)[:50], kind='folder', settings='', test=False, planet='', budgets=[], values=dict(out=os.path.join(d, n)), steps=[dict(name='folder', title='Result folder', args=[os.path.join(jobs.FAST, 'folder.py'), p['id'], os.path.join(d, n), 'note=' + note], env={})])
MAKE = {'/api/more': more, '/api/seek': seek, '/api/moon': moon, '/api/moonpost': moonpost, '/api/report': report, '/api/folder': folder}
known = lambda f: any(f == s['file'] for s in settings())
class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(s, *a): pass
    def out(s, code, body, kind='application/json', **h):
        body = json.dumps(body).encode() if not isinstance(body, bytes) else body; s.send_response(code); s.send_header('Content-Type', kind); s.send_header('Content-Length', str(len(body))); s.send_header('Cache-Control', 'no-store'); [s.send_header(k.replace('_', '-'), v) for k, v in h.items()]; s.end_headers(); s.wfile.write(body)
    def allowed(s): h = s.headers.get('Host'); o = s.headers.get('Origin'); return h in s.server.hosts and (o is None or o in ['http://' + q for q in s.server.hosts])
    def file(s, f, kind): s.out(200, open(f, 'rb').read(), kind)
    def handle_one(s, f):
        try: f()
        except (BrokenPipeError, ConnectionResetError): s.close_connection = True
        except FileExistsError as e: s.out(409, str(e).encode(), 'text/plain; charset=utf-8')
        except ValueError as e: s.out(400, str(e).encode(), 'text/plain; charset=utf-8')
        except Exception as e: s.out(500, f'{type(e).__name__}: {e}'.encode(), 'text/plain; charset=utf-8')
    def do_GET(s): s.handle_one(s.get)
    def do_POST(s): s.handle_one(s.post)
    def get(s):
        u = urlsplit(s.path); q = dict(parse_qsl(u.query)); p = u.path
        if not s.allowed(): return s.out(403, b'only from this computer', 'text/plain')
        if p == '/': return s.file(os.path.join(HERE, 'app.html'), 'text/html; charset=utf-8')
        if p == '/finish/': return s.file(os.path.join(HERE, 'finish.html'), 'text/html; charset=utf-8')
        if p.startswith('/finish/'): return s.proxy()
        if p == '/api/start': return s.out(200, dict(settings=settings(), params=params.P, jobs=jobs.all_()[:50]))
        if p == '/api/jobs': return s.out(200, jobs.all_()[:50])
        if p == '/api/busy': w = jobs.waiting(); return s.out(200, {**(jobs.busy() or {}), 'waiting': [dict(number=v['number'], run=v['run']) for v in w]})
        if p == '/api/alike': return s.out(200, results.alike(q.get('name', '')))
        if p in ('/tabs.js', '/gallery.js', '/report.js'): return s.file(os.path.join(HERE, p[1:]), 'text/javascript; charset=utf-8')
        if p == '/api/pictures': return s.out(200, dict(pictures=sorted(results.names() + results.moons(), key=lambda q: -q['time']), runs=results.runs(), moons=[m['name'] for m in results.moons() if m['name'].startswith('moon:')]))
        if p == '/api/picture': return s.out(200, results.info(q.get('name', '')))
        if p == '/api/level': return s.out(200, results.picture(q.get('name', ''), q.get('level', ''), q.get('view', 'all'), q.get('lin') == '1'), 'image/jpeg')
        if p == '/api/moons': return s.out(200, results.satellites(q.get('run', '')))
        if p == '/api/sheet' and re.fullmatch(results.NAME, q.get('run', '')) and os.path.exists(os.path.join(ROOT, 'out', f'faint_{q["run"]}.png')): return s.file(os.path.join(ROOT, 'out', f'faint_{q["run"]}.png'), 'image/png')
        if p == '/api/report': return s.out(200, results.report(q.get('run', '')))
        if p == '/api/physics' and re.fullmatch(results.NAME, q.get('run', '')) and os.path.exists(os.path.join(ROOT, 'out', f'physics_{q["run"]}.png')): return s.file(os.path.join(ROOT, 'out', f'physics_{q["run"]}.png'), 'image/png')
        if p == '/api/browse': return s.out(200, look.browse(look.typed(q.get('folder', ''))))
        if p == '/api/tools': return s.out(200, tools())
        if p == '/api/capture': return s.out(200, look.info(look.typed(q.get('path', ''))))
        if p == '/api/about': return s.out(200, look.about(q.get('path', '')))
        if p == '/api/frame': return s.out(200, look.frame(q.get('path', ''), int(q.get('i', 0)), q.get('lin') == '1'), 'image/jpeg')
        if p == '/api/mean': return s.out(200, look.picture(q.get('path', ''), q.get('faint') == '1', q.get('lin') == '1'), 'image/jpeg')
        if p == '/api/geometry': return s.out(200, look.geometry(q.get('planet', ''), q.get('utc', '')))
        if p == '/api/satellites': return s.out(200, look.satellites(q.get('planet', ''), q.get('utc', '')))
        if p == '/api/orientation' and known(q.get('file')): return s.out(200, look.load(q['file']))
        d = jobs.folder(q.get('id'))
        if d and p == '/api/events': return s.events(q['id'], d)
        if d and p == '/api/file' and re.fullmatch(r'[a-z]+_\d+_\d+\.png', q.get('name', '')) and os.path.exists(os.path.join(d, q['name'])): return s.file(os.path.join(d, q['name']), 'image/png')
        if d and p in ('/api/made', '/api/beside'):          # what folder.py has written
            o = (jobs.read(d, 'job.json', {}).get('values') or {}).get('out', ''); n = os.path.basename(o).removesuffix('_result'); f = os.path.join(o, n + '_before_after.png')
            if p == '/api/beside' and os.path.exists(f): return s.file(f, 'image/png')
            if p == '/api/made' and os.path.exists(os.path.join(o, 'README.txt')): return s.out(200, dict(folder=o, windows=look.windows(o), files=sorted([g, os.path.getsize(os.path.join(o, g))] for g in os.listdir(o)), text=open(os.path.join(o, 'README.txt')).read(), beside=os.path.exists(f)))
        if d and p == '/api/final' and q.get('lin') == '1' and q.get('budget') in outputs(q['id']): r = jobs.read(d, 'job.json')['run']; moon_ = q['budget'] == 'moon'; return s.out(200, results.picture('moon:'*moon_ + r, '0.44' if moon_ else f'{float(q["budget"]):g}', 'all', True), 'image/jpeg')
        if d and p == '/api/final' and q.get('budget') in outputs(q['id']): f = final(jobs.read(d, 'job.json'), q['budget']); return s.out(200, results.moonjpeg(f), 'image/jpeg') if q['budget'] == 'moon' else s.file(f, 'image/png')
        s.out(404, b'not found', 'text/plain')
    def post(s):
        n = int(s.headers.get('Content-Length') or 0); body = s.rfile.read(n) if n <= 100000 else b''
        if not s.allowed() or s.headers.get('Content-Type') != 'application/json' or n > 100000: s.close_connection = True; return s.out(403, b'refused', 'text/plain')
        if s.path.startswith('/finish/'): return s.proxy(body)
        q = json.loads(body or b'{}')
        if s.path == '/api/start':
            with GO: j = job(q); b = jobs.busy(); b or W.down(); i = jobs.add([j])
            return s.out(200, dict(id=i))
        if s.path == '/api/batch':
            with GO: J = batch(q); b = jobs.busy(); b or W.down(); i = jobs.add(J)
            return s.out(200, dict(id=i, runs=[j['run'] for j in J]))
        if s.path == '/api/queue':
            with GO:
                if q.get('do') == 'go': b = jobs.busy(); b or W.down(); jobs.go()
                elif q.get('do') == 'clear': jobs.drop(None)
                elif type(q.get('number')) is int: jobs.drop(q['number'])
            return s.out(200, {})
        if s.path == '/api/prepare':
            with GO: b = jobs.busy(); j = prepare(q) if not b else None; b or W.down(); i = jobs.start(j)
            return s.out(200, dict(id=i))
        if s.path in MAKE:
            with GO: b = jobs.busy(); j = MAKE[s.path](q) if not b else None; b or W.down(); i = jobs.start(j)
            return s.out(200, dict(id=i))
        if s.path == '/api/switch':
            b = jobs.busy()
            if b: raise ValueError(f'"{b["run"]}" is running. Change this when it has ended.')
            return s.out(200, results.switch(str(q.get('run', '')), str(q.get('label', '')), q.get('on') is True))
        if s.path == '/api/fit': g = lambda k: float(q[k]) if q.get(k) not in (None, '') else None; return s.out(200, look.fit(str(q.get('path', '')), str(q.get('planet', '')), str(q.get('utc', '')), -1 if q.get('mirror') == -1 else 1, g('pix'), g('tilt')))
        if s.path == '/api/orientation' and known(q.get('file')):
            b = jobs.busy()
            if b and b['settings'] == q['file']: raise ValueError(f'"{b["run"]}" is running with these settings. Change them when it has ended.')
            return s.out(200, look.save(q['file'], q.get('pix'), q.get('tilt'), q.get('mirror')))
        if s.path == '/api/stop' and jobs.folder(q.get('id')): jobs.stop(q['id']); return s.out(200, {})
        if s.path == '/api/quit': s.out(200, {}); threading.Thread(target=s.server.shutdown).start(); return
        s.out(404, b'not found', 'text/plain')
    def proxy(s, body=None):
        b = jobs.busy(); p = s.path[len('/finish'):]
        if b: return s.out(423, f'"{b["run"]}" is running and needs the whole graphics card. The sliders work again when it has ended.'.encode(), 'text/plain; charset=utf-8')
        c = http.client.HTTPConnection('127.0.0.1', W.up(), timeout=600); c.request(s.command, p, body, {'Host': f'127.0.0.1:{W.port}', **({'Content-Type': 'application/json'} if body is not None else {})}); r = c.getresponse(); d = r.read(); s.out(r.status, d, r.headers.get('Content-Type', 'text/plain'), **({'X_Note': r.headers['X-Note']} if 'X-Note' in r.headers else {})); c.close()
    def events(s, i, d):          # everything the run has said so far, then what it says from now on
        s.send_response(200); s.send_header('Content-Type', 'text/event-stream'); s.send_header('Cache-Control', 'no-store'); s.send_header('Connection', 'close'); s.end_headers(); s.close_connection = True; at = dict(e=0, log=0); was = None; quiet = time.time()
        def tail(kind, name):
            try: f = open(os.path.join(d, name), 'rb')
            except OSError: return b''
            with f: f.seek(at[kind]); b = f.read(400000); k = b.rfind(b'\n') + 1; at[kind] += k; return b[:k]
        while True:
            st = jobs.state(i); m = b''; e = tail('e', 'events.jsonl'); l = tail('log', 'log.txt')          # state first: at the end nothing is lost
            if e: m += b'event: e\ndata: [' + b','.join(e.splitlines()) + b']\n\n'
            if l: m += b'event: log\ndata: ' + json.dumps(l.decode('utf-8', 'replace')).encode() + b'\n\n'
            if st != was and not (e or l): m += b'event: state\ndata: ' + json.dumps(dict(st, outputs=outputs(i))).encode() + b'\n\n'; was = st
            if m or time.time() - quiet > 10: s.wfile.write(m or b': still here\n\n'); s.wfile.flush(); quiet = time.time()
            if not (e or l):
                if st['status'] not in ('starting', 'running'): s.wfile.write(b'event: end\ndata: {}\n\n'); return
                time.sleep(.2)
def main(port=8765):
    os.chdir(ROOT)
    try: S = ThreadingHTTPServer(('127.0.0.1', port), H)
    except OSError as e: sys.exit(f'Port {port} is in use: the application may be running already (http://localhost:{port}).  Another port: app.py {port + 1}')
    S.daemon_threads = True; S.hosts = (f'localhost:{port}', f'127.0.0.1:{port}'); print(f'Open http://localhost:{port} in your browser.   Ctrl-C ends the application; a run that has been started goes on', flush=True)
    try: S.serve_forever()
    except KeyboardInterrupt: pass
    W.down(); print('ended')
if __name__ == '__main__':
    if sys.argv[1:] and not sys.argv[1].isdigit(): sys.exit(__doc__)
    main(int(sys.argv[1]) if sys.argv[1:] else 8765)
