"""jobs: runs the programs of one job one after the other, apart from the application, so that a run goes on when the page or the application is closed.          jobs.py run FOLDER
FOLDER/job.json     what to do: {run, settings, steps: [{name, title, args, env, optional}]}; {solution} in args becomes RUN_c if step aberr has written it, else RUN
FOLDER/state.json   where it stands: status running | done | failed | stopped, step, times.  FOLDER/log.txt: everything the programs print.  FOLDER/events.jsonl: report.py
FOLDER/alive        touched every second; older than STALE seconds: the runner is gone.  FOLDER/stop: a file of this name ends the job
Only one job at a time (start() refuses): every program uses the whole GPU."""
import os, sys, json, time, signal, subprocess, re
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
def stop(i): open(os.path.join(folder(i), 'stop'), 'w').close()
def start(job):          # -> id
    b = busy()
    if b: raise ValueError(f'"{b["run"]}" is still running. One run at a time: each uses the whole graphics card.')
    i = time.strftime('%Y%m%d-%H%M%S_') + job['run']; d = os.path.join(DIR, i); os.makedirs(d); write(d, 'job.json', job); write(d, 'state.json', dict(status='starting', began=time.time())); open(os.path.join(d, 'alive'), 'w').close()
    kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else dict(start_new_session=True)
    with open(os.path.join(d, 'runner.txt'), 'w') as f: subprocess.Popen([sys.executable, os.path.abspath(__file__), 'run', d], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=f, **kw)
    return i
def end(p):          # the program and all that it has started
    if WIN: subprocess.call(['taskkill', '/T', '/F', '/PID', str(p.pid)]); return
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        try: p.wait(8); s == signal.SIGTERM and time.sleep(.5)
        except subprocess.TimeoutExpired: pass
def run(d):
    j = read(d, 'job.json'); s = dict(status='running', began=time.time(), step=0, steps=[dict(name=q['name'], title=q['title'], status='waiting') for q in j['steps']]); alive = os.path.join(d, 'alive'); halt = os.path.join(d, 'stop'); log = open(os.path.join(d, 'log.txt'), 'ab', 0)
    for n, q in enumerate(j['steps']):
        s['step'] = n; c = s['steps'][n]; c.update(status='running', began=time.time()); write(d, 'state.json', s)
        sol = j['run'] + '_c' if any(k['name'] == 'aberr' and k['status'] == 'done' for k in s['steps'][:n]) else j['run']; args = [a.replace('{solution}', sol) for a in q['args']]
        log.write(f'\n=== {q["title"]}: {" ".join(args)}\n'.encode()); kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else dict(start_new_session=True)
        p = subprocess.Popen([sys.executable, '-u', '-W', 'ignore', *args], cwd=ROOT, env={**os.environ, **q.get('env', {}), 'REPORT': d}, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kw)
        while p.poll() is None:
            os.utime(alive); time.sleep(.5)
            if os.path.exists(halt): end(p); c.update(status='stopped', ended=time.time()); s.update(status='stopped', ended=time.time()); return write(d, 'state.json', s)
        ok = p.returncode == 0; c.update(status='done' if ok else 'failed', ended=time.time())
        if not ok and not q.get('optional'): s.update(status='failed', ended=time.time(), why=f'{q["title"]} ended with an error; the last lines of the log say why'); return write(d, 'state.json', s)
    s.update(status='done', ended=time.time()); write(d, 'state.json', s)
if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'run': sys.exit(__doc__)
    run(sys.argv[2])
