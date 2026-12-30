"""gui: what both slider windows of post.py share (Engine), and the one in the browser of this computer.   post.py NAME browser      (env PORT, default 8765; stop with Ctrl-C)      Desktop window: window.py
Every slider shows its effect at once on the real picture; "Save" runs the same steps through post.py and writes the same files with a recipe, so a result can be repeated without the window.
Only this computer can open it (127.0.0.1); nothing is sent anywhere.  Order of the steps: colours, contrast, saturation, repairs, display"""
import os, json, time, threading, numpy as np, torch, cv2; from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer; import tone, ringcolor, onefile; from astropy.io import fits
PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Post-processing</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:#141414;color:#e6e4df;display:grid;grid-template-columns:320px 1fr;height:100vh}
aside{padding:16px;overflow:auto;border-right:1px solid #333}h1{font-size:16px;margin:0 0 2px}h2{font-size:13px;margin:18px 0 6px;color:#e6e4df}p,output,small{color:#a9a69e;margin:0}label{display:grid;grid-template-columns:1fr auto;margin:8px 0 0}label input[type=range]{grid-column:1/3;width:100%;accent-color:#6ea8e8}
select,button,input[type=text]{font:inherit;color:inherit;background:#242424;border:1px solid #444;border-radius:6px;padding:6px 10px;width:100%}button{cursor:pointer;margin-top:8px}button.main{background:#2a5d96;border-color:#2a5d96}:focus-visible{outline:2px solid #6ea8e8;outline-offset:2px}
main{overflow:auto;background:#000;position:relative}img{display:block;transform-origin:0 0;image-rendering:auto}#note{position:sticky;left:0;top:0;padding:6px 10px;background:#000b;color:#e6e4df;width:max-content;max-width:100%}#msg{white-space:pre-wrap;margin-top:10px;overflow-wrap:anywhere}
@media(max-width:800px){body{grid-template-columns:1fr;grid-template-rows:55vh auto;height:auto}main{order:-1}aside{border:0}}</style>
<aside><h1 id="name"></h1>
<h2>Contrast</h2><label>Contrast, all sizes <output></output><input type="range" id="detail" min="0" max="1.5" step=".05" value="1"></label>
<h2>Color</h2><select id="color" aria-label="Color reference"><option value="start">Colors of the finished picture</option><option value="published">Published color of the planet</option><option value="average">White balance over the averaged planet</option><option value="camera">White of the camera</option></select>
<label>Saturation <output></output><input type="range" id="saturation" min="0" max="5" step=".05" value="2"></label><label>Color noise allowed <output></output><input type="range" id="noise" min=".1" max="2" step=".05" value="1"></label>
<h2>Repairs</h2><label>Remove ringing <output></output><input type="range" id="ringing" min="0" max="1" step=".05" value="1"></label><label>Remove rings around satellites <output></output><input type="range" id="halo" min="0" max="1" step=".05" value="1"></label><label>Rebuild falloff at the limb <output></output><input type="range" id="limb" min="0" max="1" step=".05" value="0"></label><label>Width of the zone at the limb <output></output><input type="range" id="width" min=".4" max="3" step=".1" value="1"></label><label>Soften the edge <output></output><input type="range" id="edge" min="0" max="2" step=".05" value="1"></label>
<h2>Satellites</h2><label>Brightness, evened out <output></output><input type="range" id="moons" min="0" max="1" step=".02" value="0"></label><p id="found"></p>
<h2>Brightness</h2><select id="curve" aria-label="Brightness curve"><option value="asinh">Asinh curve</option><option value="gamma">Gamma</option></select><label>Gamma <output></output><input type="range" id="gamma" min=".5" max="4" step=".05" value="2.2"></label>
<h2>Dithering</h2><label>Grain, % <output></output><input type="range" id="grain" min="0" max="3" step=".05" value="0"></label><label>Grain size, px <output></output><input type="range" id="size" min=".3" max="1.5" step=".05" value=".45"></label>
<h2>View</h2><label>Zoom <output></output><input type="range" id="zoom" min=".5" max="4" step=".25" value="1"></label><button id="before">Hold to see before</button><button id="reset">Reset</button>
<h2>Save</h2><input type="text" id="save" aria-label="Name of the result" maxlength="60"><select id="image" aria-label="File type"><option value="png16">PNG, 16 bit</option><option value="png8">PNG, 8 bit</option><option value="tif16">TIFF, 16 bit</option><option value="png16+fits">PNG, 16 bit, and linear FITS</option><option value="jpg">JPEG 100 %, 8 bit</option></select><button class="main" id="go">Save</button><p id="msg" role="status"></p></aside><main><div id="note"></div><img id="pic" alt="Preview of the picture"></main>
<script>const $=i=>document.getElementById(i),I=["detail","ringing","halo","limb","width","edge","color","saturation","noise","moons","curve","gamma","grain","size"],first={};let busy=false,again=false,old=false;
const val=()=>Object.fromEntries(I.map(i=>[i,$(i).value]));const texts=()=>{document.querySelectorAll("label").forEach(l=>l.querySelector("output").textContent=(i=>(+i.value).toFixed(2))(l.querySelector("input")));$("gamma").disabled=$("curve").value!="gamma";$("width").disabled=+$("limb").value==0};
async function draw(){if(busy){again=true;return}busy=true;try{do{again=false;const r=await fetch("/view?"+new URLSearchParams({...val(),old:old?1:0}));if(!r.ok)throw Error(await r.text());const t=JSON.parse(decodeURIComponent(r.headers.get("X-Note")));const u=URL.createObjectURL(await r.blob()),p=$("pic"),o=p.src;p.onload=()=>{size();if(o)URL.revokeObjectURL(o)};p.src=u;$("note").textContent=t.note;if(!old)$("msg").textContent=t.text}while(again)}catch(e){$("msg").textContent="Preview failed: "+e.message}busy=false}
const size=()=>{const p=$("pic");p.style.width=p.naturalWidth*$("zoom").value+"px"};I.forEach(i=>{first[i]=$(i).value;$(i).addEventListener("input",()=>{texts();draw()})});$("zoom").addEventListener("input",()=>{texts();size()});
const hold=b=>{if(old!=b){old=b;draw()}};$("before").addEventListener("pointerdown",()=>hold(true));["pointerup","pointerleave","pointercancel","blur"].forEach(e=>$("before").addEventListener(e,()=>hold(false)));$("before").addEventListener("keydown",e=>{if(e.key==" "||e.key=="Enter")hold(true)});$("before").addEventListener("keyup",()=>hold(false));
document.querySelectorAll("input[type=range]").forEach(i=>{const d=i.value,f=e=>{e.preventDefault();i.value=d;i.dispatchEvent(new Event("input"))};i.addEventListener("dblclick",f);i.addEventListener("contextmenu",f)});$("reset").onclick=()=>{I.forEach(i=>$(i).value=first[i]);texts();draw()};$("go").onclick=async()=>{$("go").disabled=true;$("msg").textContent="Saving...";try{const send=o=>fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...val(),name:$("save").value,image:$("image").value,over:o})});let r=await send(false);if(r.status==409){if(!confirm(await r.text())){$("msg").textContent="Not saved.";$("go").disabled=false;return}r=await send(true)}$("msg").textContent=await r.text()}catch(e){$("msg").textContent="Not saved: "+e.message}$("go").disabled=false};
fetch("/info").then(r=>r.json()).then(t=>{$("name").textContent=t.name;$("save").value=t.save;if(t.rings)$("color").querySelector('[value=published]').textContent="Published color, globe and rings";$("found").textContent=t.found?t.found+" found":"None found beside the target";$("moons").disabled=!t.found;for(const o of [...$("color").options])if(t.colors.indexOf(o.value)<0)o.remove();if(t.colors.length<2)["color","saturation","noise"].forEach(i=>$(i).disabled=true);texts();draw()})</script></html>'''
def steps(q):          # sliders -> steps of post.py, in the order in which they are done
    f = lambda k, d=0.: float(q.get(k, d)); o = []
    if q['color'] in ('published', 'average', 'camera'): o.append(('color', dict(to=q['color'])))
    if f('detail') > 0: o.append(('detail', dict(amount=f('detail'))))
    if f('saturation', 1) != 1 or f('noise', 1) < 1: o.append(('saturation', dict(amount=f('saturation', 1), noise=f('noise', 1))))
    o += [(n, dict(amount=f(n))) for n in ('ringing', 'halo') if f(n) > 0]; o += [('limb', dict(amount=f('limb'), width=f('width', 1)))]*(f('limb') > 0) + [('edge', dict(amount=f('edge')))]*(f('edge') > 0)
    if f('moons') > 0: o.append(('satellites', dict(level=f('moons'))))
    if q['curve'] == 'gamma': o.append(('gamma', dict(value=f('gamma', 2.2))))
    if f('grain') > 0: o.append(('dither', dict(amount=f('grain'), size=f('size', .45))))
    import post; return post.linked(o)
BIG = 4e6          # pixels
def free():          # plans of the Fourier transforms stay on the card for every size of picture ever opened, torch does not count them; closed pictures stay until Python's collector runs
    import gc; gc.collect()
    if torch.cuda.is_available(): torch.backends.cuda.cufft_plan_cache.clear(); torch.cuda.empty_cache()
FAST = ('color', 'detail', 'saturation'); REPAIR = ('ringing', 'halo', 'limb', 'edge')
class Engine:          # finished picture + slider values -> picture to look at; used by the window and by the browser page
    """the steps form a chain; the picture after each one is kept, so a slider repeats only what comes after it.  While a slider moves (quick) the repairs are not looked for again: those found last are put on top"""
    def __init__(s, P):
        assert P.dist is not None and len(P.cols) == 3, 'the window works for planets in three colours'
        free()
        with torch.no_grad(): s.big = P.v[0].numel() > BIG; s.P = P; P.keep = True; s.lock = threading.Lock(); s.base = (P.v.cpu(), P.half.cpu()) if s.big else (P.v.clone(), P.half.clone()); s.C = {}; s.last = {}; s.found = len(tone.places(P)) + len(tone.far(P))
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
    def clean(s): P = s.P; P.v, P.half = [b.to(P.first_.device, copy=True) for b in s.base]; P.gamma = P.grain_ = P.boost = P.deep = P.lift = None; P.raised = False; P.ringed = ''; tone.step_color(P, to='start')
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
            p = tone.picture(P); note = 'before - '*bool(old) + ('non-linear brightness (asinh)' if not P.gamma else f'non-linear brightness (gamma {P.gamma:g})' if P.gamma != 1 or P.deep else 'linear brightness'); return (255*p + .5).astype(np.uint8), note, '\n'.join(t)
    def info(s): P = s.P; return dict(name=f'{P.name}' + (f' ({P.planet.capitalize()})' if P.planet else ''), save=P.name + '_mine', colors=['start'] + ['published']*(P.planet in tone.ALBEDO) + ['average'] + ['camera']*bool(P.white), found=s.found, rings=ringcolor.known(P))
    def save(s, q, n, image='png16', over=False):          # -> True: saved, False: not, None: files exist, the user must agree first (over); message
        import post, re; P = s.P
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', n): return False, 'Not saved: use letters, digits, _ and - in the name'
        if image.removesuffix('+fits') not in post.IMAGES: return False, 'Not saved: unknown kind of file'
        try: there = post.existing(P, n)
        except AssertionError as e: return False, f'Not saved: {e}'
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
        return True, f'Saved: {os.path.abspath(o)}{tone_tag(q)}.{post.IMAGES[image.removesuffix("+fits")][0]}' + (', and the linear data (.fits)' if image.endswith('+fits') else '')
def available():          # -> [(name, budget, time, recipe or None)], newest first: finished pictures whose statistics are still there, and what was made from them in the window
    import glob; o = {}
    for f in glob.glob('out/s15/*_fine.fits') + glob.glob('out/post_*_recipe.json'):
        t = which(f)
        if t: o[t[0], t[1]] = (t[0], t[1], os.path.getmtime(t[2] or f), t[2])
    return sorted(o.values(), key=lambda t: -t[2])
def refused(f):          # why which() said no
    try: k = onefile.ours(f)
    except ValueError as e: return f'{e}.'
    n = os.path.basename(f); return f'{n} was post-processed already: open the file from before the post-processing.' if k == 'done' else f'{n} is the whole-frame Moon. It has no window; in a terminal:  post.py moon {f} contrast' if k == 'moon' else f'{n} does not hold the data for the post-processing, and the working files of its run are not here. A file written by the present version of render.py holds everything; onefile.py completes an older one in the folder where it was made.'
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
    d = json.load(open(recipe)); v = dict(detail=0., ringing=0., halo=0., limb=0., width=1., edge=0., color='start', saturation=1., noise=1., moons=0., curve='asinh', gamma=2.2, grain=0., size=.45); rest = []
    P = dict(detail=dict(amount=('detail', 1)), ringing=dict(amount=('ringing', 1)), halo=dict(amount=('halo', 1)), limb=dict(amount=('limb', 1), width=('width', 1)), edge=dict(amount=('edge', 1)), saturation=dict(amount=('saturation', 2), noise=('noise', 1)), satellites=dict(level=('moons', 1)), gamma=dict(value=('gamma', 2.2)), dither=dict(amount=('grain', .8), size=('size', .45)))
    for s in d['steps']:
        n, a = s['step'], dict(s['parameters'])
        if n == 'color': t = a.pop('to', 'auto'); v['color'] = {'start': 'start', 'camera': 'camera', 'auto': 'camera' if 'camera' in s['result'] else 'published'}.get(t, 'published'); v['color'] = 'average' if t == 'average' else v['color']; rest += [f'color {t}'] if t in ('planet', 'rings') else []
        elif n not in P: rest.append(n)
        a.pop('rings', None); a.pop('at', None) if n == 'detail' else None
        if n == 'satellites' and 'boost' in a: rest.append(f'satellites boost={a.pop("boost")} (this slider works in another way now)'); a['level'] = 0.
        for k, (to, first) in P.get(n, {}).items(): v[to] = float(a.pop(k, first))
        if n == 'gamma': v['curve'] = 'gamma'
        rest += [f'{n} {k}={x}' for k, x in a.items()]
    return d['source'], v, rest
def tone_tag(q): return f"gamma{float(q['gamma']):g}" if q['curve'] == 'gamma' else 'asinh'
def serve(P):
    E = Engine(P); port = int(os.environ.get('PORT', 8765)); hosts = (f'127.0.0.1:{port}', f'localhost:{port}')
    class H(BaseHTTPRequestHandler):
        def log_message(s, *a): pass
        def send(s, code, body, kind, **h):
            s.send_response(code); s.send_header('Content-Type', kind); s.send_header('Content-Length', str(len(body))); s.send_header('Cache-Control', 'no-store'); [s.send_header(k.replace('_', '-'), v) for k, v in h.items()]; s.end_headers(); s.wfile.write(body)
        def do_GET(s):
            from urllib.parse import urlsplit, parse_qsl, quote; u = urlsplit(s.path); q = dict(parse_qsl(u.query))
            if s.headers.get('Host') not in hosts: return s.send(403, b'only from this computer', 'text/plain')
            try:
                if u.path == '/': s.send(200, PAGE.encode(), 'text/html; charset=utf-8')
                elif u.path == '/info': s.send(200, json.dumps(E.info()).encode(), 'application/json')
                elif u.path == '/view': p, note, t = E.view(q); s.send(200, cv2.imencode('.png', p[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes(), 'image/png', X_Note=quote(json.dumps(dict(note=note, text=t))))
                else: s.send(404, b'not found', 'text/plain')
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as e: s.send(500, f'{type(e).__name__}: {e}'.encode(), 'text/plain; charset=utf-8')
        def do_POST(s):
            if s.headers.get('Host') not in hosts or s.path != '/save' or s.headers.get('Content-Type') != 'application/json': return s.send(403, b'refused', 'text/plain')
            try:
                q = json.loads(s.rfile.read(min(int(s.headers['Content-Length']), 10000))); ok, m = E.save(q, q['name'], q.get('image', 'png16'), q.get('over') is True); s.send(200 if ok else 409 if ok is None else 400, m.encode(), 'text/plain; charset=utf-8')
            except Exception as e: s.send(500, f'Not saved: {type(e).__name__}: {e}'.encode(), 'text/plain; charset=utf-8')
    S = ThreadingHTTPServer(('127.0.0.1', port), H); print(f'open http://127.0.0.1:{port} in the browser   (Ctrl-C ends it)', flush=True)
    try: S.serve_forever()
    except KeyboardInterrupt: print('ended')
