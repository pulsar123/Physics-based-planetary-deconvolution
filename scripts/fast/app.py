"""app: one application for all steps, as a page in the browser of this computer.          app.py [PORT]          then open http://localhost:8765
Tabs so far: Solve (start a run, watch it) and Finish (post-processing).  This process only serves the page: runs are started through jobs.py and go on when the application is closed;
the pictures of the Finish tab are calculated by a second process (gui.py), which is ended before a run starts, so that the graphics card is free.
Only this computer can open the page (127.0.0.1, and only under its own address); nothing is sent anywhere.  Standard library only"""
import os, sys, json, time, glob, re, socket, subprocess, threading, http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer; from urllib.parse import urlsplit, parse_qsl
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import jobs, params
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
    env, budget = params.check(q.get('values') or {}); env = {**env, **params.TEST} if test else env; f = lambda n: os.path.join(jobs.FAST, n)
    st = [dict(name='solve', title='Solve', args=[f('solve.py'), f(s['file']), run], env=env)]
    if not test:
        if s['planet'] and s['utc']: st.append(dict(name='aberr', title='Remaining aberrations', args=[f('aberr.py'), run, run + '_c', s['planet'], s['utc']], optional=True))
        st += [dict(name='render', title='Picture', args=[f('render.py'), '{solution}', budget, run], env={'SATS': env['SATS']} if 'SATS' in env else {})]
        st += [dict(name='final', title='Finished picture' + (f' {b} %' if ',' in budget else ''), args=[f('saturnfinal.py'), f'{run}:{b}'], env={'TARGET': s['planet']} if s['planet'] else {}) for b in budget.split(',')] + [dict(name='physics', title='Report', args=[f('physics.py'), run, f(s['file'])], optional=True)]
    return dict(run=run, settings=s['file'], test=test, planet=s['planet'], budgets=budget.split(','), values=q.get('values') or {}, steps=st)
def outputs(i):          # finished pictures of a job
    j = jobs.read(jobs.folder(i), 'job.json', {}); t = time.mktime(time.strptime(i[:15], '%Y%m%d-%H%M%S')); return [] if j.get('test') or not j else [b for b in j['budgets'] if os.path.exists(final(j, b)) and os.path.getmtime(final(j, b)) >= t]
def final(j, b): return os.path.join(ROOT, 'out', f'final_{j["planet"] + "_" if j["planet"] else ""}{j["run"]}_n{float(b):g}_asinh.png')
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
        if p.startswith('/finish/'): return s.proxy()
        if p == '/api/start': return s.out(200, dict(settings=settings(), params=params.P, jobs=jobs.all_()[:50]))
        if p == '/api/jobs': return s.out(200, jobs.all_()[:50])
        d = jobs.folder(q.get('id'))
        if d and p == '/api/events': return s.events(q['id'], d)
        if d and p == '/api/file' and re.fullmatch(r'[a-z]+_\d+_\d+\.png', q.get('name', '')) and os.path.exists(os.path.join(d, q['name'])): return s.file(os.path.join(d, q['name']), 'image/png')
        if d and p == '/api/final' and q.get('budget') in outputs(q['id']): return s.file(final(jobs.read(d, 'job.json'), q['budget']), 'image/png')
        s.out(404, b'not found', 'text/plain')
    def post(s):
        n = int(s.headers.get('Content-Length') or 0); body = s.rfile.read(n) if n <= 100000 else b''
        if not s.allowed() or s.headers.get('Content-Type') != 'application/json' or n > 100000: s.close_connection = True; return s.out(403, b'refused', 'text/plain')
        if s.path.startswith('/finish/'): return s.proxy(body)
        q = json.loads(body or b'{}')
        if s.path == '/api/start':
            with GO: j = job(q); b = jobs.busy(); b or W.down(); i = jobs.start(j)
            return s.out(200, dict(id=i))
        if s.path == '/api/stop' and jobs.folder(q.get('id')): jobs.stop(q['id']); return s.out(200, {})
        if s.path == '/api/quit': s.out(200, {}); threading.Thread(target=s.server.shutdown).start(); return
        s.out(404, b'not found', 'text/plain')
    def proxy(s, body=None):
        b = jobs.busy(); p = s.path[len('/finish'):]
        if b and p.startswith(('/open', '/view', '/save')): return s.out(409 if p != '/save' else 400, f'"{b["run"]}" is running and needs the whole graphics card. The sliders work again when it has ended.'.encode(), 'text/plain; charset=utf-8')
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
