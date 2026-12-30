"""params: one table of the settings that the application (app.py) shows: name, what it is for, unit, range, default.  Everything else keeps the default written in the program that uses it.
env: the program reads the value from this environment variable (as before in the terminal); arg: it is an argument of the program."""
P = [dict(name='budget', label='Noise allowed in the picture', unit='% of peak', arg=True, kind='number', default=.44, min=.1, max=3, step=.01, group='basic', help='The main choice. 0.44 is a good value; a short capture at a very fine scale can look better with 0.7. Several values, separated by commas, give several pictures.', many=True),
     dict(name='frames', label='Frames per capture, at most', unit='', env='NMAX', kind='number', default='', min=100, max=10000000, step=100, group='expert', help='Empty: all frames.'),
     dict(name='learn', label='Frames for the first picture, per half', unit='', env='SUB', kind='number', default=512, min=64, max=4096, step=64, group='expert', help='More frames make the first stages slower and steadier.'),
     dict(name='rounds', label='Rounds of the sampling stage', unit='', env='POST', kind='number', default=20, min=2, max=100, step=1, group='expert', help='Rounds on the few frames of the first picture, before all frames are used.'),
     dict(name='satellites', label='Look for satellites on the whole sensor', unit='', env='SATS', kind='switch', default=1, group='expert', help='After the solution, about a minute per capture.')]
TEST = dict(NMAX='600', POST='6', BURN='200', SATS='0')          # quick test: every stage, on few frames
def check(v):          # {name: value} from the page -> (environment, budgets as text); wrong values raise ValueError with a sentence for the user
    env = {}; b = '0.44'
    for p in P:
        x = v.get(p['name'], p['default']); x = '' if x is None else str(x).strip()
        if p['kind'] == 'switch': x = '1' if x in ('1', 'True', 'true') else '0'
        elif x or p['name'] == 'budget':
            try: q = [float(k) for k in x.split(',')]; assert all(p['min'] <= k <= p['max'] for k in q) and (p.get('many') or len(q) == 1)
            except (ValueError, AssertionError): raise ValueError(f'{p["label"]}: a number from {p["min"]:g} to {p["max"]:g} is needed')
            x = ','.join(f'{k:g}' for k in q) if p.get('many') else f'{int(q[0])}'
        if p.get('arg'): b = x
        elif x != '' and x != str(p['default']): env[p['env']] = x
    return env, b
