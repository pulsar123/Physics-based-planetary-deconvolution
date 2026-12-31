"""jobs: runs the programs of one job one after the other, apart from the application, so that a run goes on when the page or the application is closed.          jobs.py run FOLDER
FOLDER/job.json     what to do: {run, settings, steps: [{name, title, args, env, optional}]}; {solution} in args becomes RUN_c if step aberr has written it, else RUN; {utc} the time in the settings file
FOLDER/state.json   where it stands: status running | done | failed | stopped, step, times.  FOLDER/log.txt: everything the programs print.  FOLDER/events.jsonl: report.py
FOLDER/alive        touched every second; older than STALE seconds: the runner is gone.  FOLDER/stop: a file of this name ends the job
Only one job at a time (start() refuses): every program uses the whole GPU.
data/queue.json     jobs that wait (add()): whoever ends a job starts the next one, whether it went well or not, with or without the application.  After a power cut the list stands still until go()"""
import os, sys, json, time, signal, subprocess, re, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); DIR = os.path.join(ROOT, 'data', 'jobs'); FAST = os.path.join('scripts', 'fast'); STALE = 15; WIN = os.name == 'nt'
def write(d, name, v): t = os.path.join(d, name + '.new'); f = open(t, 'w'); json.dump(v, f, indent=1); f.close(); os.replace(t, os.path.join(d, name))
def read(d, name, other=None):
    try: return json.load(open(os.path.join(d, name)))
    except (OSError, ValueError): return other
def folder(i): return os.path.join(DIR, i) if re.fullmatch(r'[0-9]{8}-[0-9]{6}_[A-Za-z0-9_-]{1,60}', i or '') and os.path.isdir(os.path.join(DIR, i)) else None
def state(i):
    d = folder(i); s = read(d, 'state.json', dict(status='starting')) if d else None
    if s and s['status'] in ('starting', 'running'):
        try: old = time.time() - os.path.getmtime(os.path.join(d, 'alive'))
        except OSError: old = time.time() - os.path.getmtime(d)
        if old > STALE: s['status'] = 'failed'; s['why'] = 'the run ended without a message (computer switched off?)'
    return s
def all_():          # newest first
    o = []
    for i in sorted(os.listdir(DIR) if os.path.isdir(DIR) else [], reverse=True):
        j = one(i)
        if j: o.append(j)
    return o
def one(i): j = read(folder(i), 'job.json') if folder(i) else None; return dict(id=i, run=j['run'], settings=j['settings'], kind=j.get('kind', 'solve'), test=j.get('test', False), planet=j.get('planet', ''), budgets=j.get('budgets') or [], **state(i)) if j else None
def busy(): return next((j for j in map(one, sorted(os.listdir(DIR) if os.path.isdir(DIR) else [], reverse=True)[:20]) if j and j['status'] in ('starting', 'running')), None)
@contextlib.contextmanager
def lock():          # one program at a time looks at the list and starts something
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(ROOT, 'data', 'queue.lock'), 'a+') as f:
        if WIN: import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally:
            if WIN: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
def waiting(): return read(os.path.join(ROOT, 'data'), 'queue.json', [])
def keep(q): write(os.path.join(ROOT, 'data'), 'queue.json', q)
def add(J):          # jobs at the end of the list; if nothing is running the first of the list starts at once -> its id, else None
    with lock():
        q = waiting(); b = busy(); names = {k['run'] for k in q} | ({b['run']} if b else set()); twice = [j['run'] for j in J if j['run'] in names]
        if twice: raise ValueError(f'"{twice[0]}" is running or waiting already. Choose another name.')
        n = max([k['number'] for k in q], default=0); q += [{**j, 'number': n + 1 + i} for i, j in enumerate(J)]; i = None if b else make(q.pop(0)); keep(q)
    if i: launch(i)
    return i
def go():          # the list stood still: next job
    with lock(): q = waiting(); i = make(q.pop(0)) if q and not busy() else None; i and keep(q)
    if i: launch(i)
    return i
def drop(n):          # take one job, or all of them (None), off the list
    with lock(): keep([k for k in waiting() if n is not None and k['number'] != n])
def close(d, s):          # end of a job.  The next one is there before this one counts as ended: nobody finds the graphics card free in between
    with lock(): q = waiting(); i = make(q.pop(0)) if q else None; i and keep(q); write(d, 'state.json', s)
    if i: launch(i)
def stop(i): open(os.path.join(folder(i), 'stop'), 'w').close()
def start(job):          # -> id
    with lock():
        b = busy()
        if b: raise ValueError(f'"{b["run"]}" is still running. One run at a time: each uses the whole graphics card.')
        i = make(job)
    launch(i); return i
def make(job):          # folder of a job that is about to start
    i = time.strftime('%Y%m%d-%H%M%S_') + job['run']; d = os.path.join(DIR, i); os.makedirs(d); write(d, 'job.json', job); write(d, 'state.json', dict(status='starting', began=time.time())); open(os.path.join(d, 'alive'), 'w').close(); return i
def launch(i):
    d = os.path.join(DIR, i); kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else dict(start_new_session=True)
    with open(os.path.join(d, 'runner.txt'), 'w') as f: subprocess.Popen([sys.executable, os.path.abspath(__file__), 'run', d], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=f, **kw)
def end(p):          # the program and all that it has started
    if WIN: subprocess.call(['taskkill', '/T', '/F', '/PID', str(p.pid)]); return
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        try: p.wait(8); s == signal.SIGTERM and time.sleep(.5)
        except subprocess.TimeoutExpired: pass
def utc(j): c = read(os.path.join(ROOT, FAST), j['settings'], {}); return (c.get('derotate') or {}).get('utc') or next((q['middle'] for q in c.get('captures', []) if q.get('middle')), '')          # {utc} in args: written by step prepare
def run(d):
    j = read(d, 'job.json'); s = dict(status='running', began=time.time(), step=0, steps=[dict(name=q['name'], title=q['title'], status='waiting') for q in j['steps']]); alive = os.path.join(d, 'alive'); halt = os.path.join(d, 'stop'); log = open(os.path.join(d, 'log.txt'), 'ab', 0)
    for n, q in enumerate(j['steps']):
        s['step'] = n; c = s['steps'][n]; c.update(status='running', began=time.time()); write(d, 'state.json', s)
        sol = j['run'] + '_c' if any(k['name'] == 'aberr' and k['status'] == 'done' for k in s['steps'][:n]) else j['run']; args = [a.replace('{solution}', sol).replace('{utc}', utc(j) if '{utc}' in a else '') for a in q['args']]
        log.write(f'\n=== {q["title"]}: {" ".join(args)}\n'.encode()); kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else dict(start_new_session=True)
        p = subprocess.Popen([sys.executable, '-u', '-W', 'ignore', *args], cwd=ROOT, env={**os.environ, **q.get('env', {}), 'REPORT': d}, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kw)
        while p.poll() is None:
            os.utime(alive); time.sleep(.5)
            if os.path.exists(halt): end(p); c.update(status='stopped', ended=time.time()); s.update(status='stopped', ended=time.time()); return close(d, s)
        ok = p.returncode == 0; c.update(status='done' if ok else 'failed', ended=time.time())
        if not ok and not q.get('optional'): s.update(status='failed', ended=time.time(), why=f'{q["title"]} ended with an error; the last lines of the log say why'); return close(d, s)
    s.update(status='done', ended=time.time()); close(d, s)
if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'run': sys.exit(__doc__)
    run(sys.argv[2])
