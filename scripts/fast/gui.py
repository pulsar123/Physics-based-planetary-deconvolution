"""gui: window with sliders for post.py, in the browser of this computer.   post.py NAME gui      (env PORT, default 8765; stop with Ctrl-C)
Every slider shows its effect at once on the real picture; "Save" runs the same steps through post.py and writes the same files with a recipe, so a result can be repeated without the window.
Only this computer can open it (127.0.0.1); nothing is sent anywhere.  The heavy steps (contrast, ringing) are calculated once at the start and only mixed in afterwards"""
import os, json, time, threading, numpy as np, torch, cv2; from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer; import tone
PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Post-processing</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:#141414;color:#e6e4df;display:grid;grid-template-columns:320px 1fr;height:100vh}
aside{padding:16px;overflow:auto;border-right:1px solid #333}h1{font-size:16px;margin:0 0 2px}h2{font-size:13px;margin:18px 0 6px;color:#e6e4df}p,output,small{color:#a9a69e;margin:0}label{display:grid;grid-template-columns:1fr auto;margin:8px 0 0}label input[type=range]{grid-column:1/3;width:100%;accent-color:#6ea8e8}
select,button,input[type=text]{font:inherit;color:inherit;background:#242424;border:1px solid #444;border-radius:6px;padding:6px 10px;width:100%}button{cursor:pointer;margin-top:8px}button.main{background:#2a5d96;border-color:#2a5d96}:focus-visible{outline:2px solid #6ea8e8;outline-offset:2px}
main{overflow:auto;background:#000;position:relative}img{display:block;transform-origin:0 0;image-rendering:auto}#note{position:sticky;left:0;top:0;padding:6px 10px;background:#000b;color:#e6e4df;width:max-content;max-width:100%}#msg{white-space:pre-wrap;margin-top:10px;overflow-wrap:anywhere}
@media(max-width:800px){body{grid-template-columns:1fr;grid-template-rows:55vh auto;height:auto}main{order:-1}aside{border:0}}</style>
<aside><h1 id="name"></h1><p>Linear data files stay without color, gamma and grain.</p>
<h2>Detail</h2><label>Contrast boost <output></output><input type="range" id="contrast" min="0" max="1" step=".05" value="1"></label><label>Remove ringing <output></output><input type="range" id="ringing" min="0" max="1" step=".05" value="1"></label><label>Rebuild falloff at the limb <output></output><input type="range" id="limb" min="0" max="1" step=".05" value="0"></label>
<h2>Color</h2><select id="color" aria-label="Color reference"><option value="start">Colors of the finished picture</option><option value="planet">Published color of the planet</option><option value="camera">White of the camera</option></select>
<label>Saturation <output></output><input type="range" id="saturation" min="0" max="3" step=".05" value="1"></label><label>Color noise allowed <output></output><input type="range" id="noise" min=".1" max="2" step=".05" value="1"></label>
<h2>Brightness</h2><select id="curve" aria-label="Brightness curve"><option value="asinh">Asinh curve</option><option value="gamma">Gamma</option></select><label>Gamma <output></output><input type="range" id="gamma" min="1" max="4" step=".05" value="2.2"></label>
<h2>Dithering</h2><label>Grain, % <output></output><input type="range" id="grain" min="0" max="3" step=".05" value="0"></label><label>Grain size, px <output></output><input type="range" id="size" min=".3" max="1.5" step=".05" value=".45"></label>
<h2>View</h2><label>Zoom <output></output><input type="range" id="zoom" min=".5" max="4" step=".25" value="1"></label><button id="before">Hold to see before</button><button id="reset">Reset</button>
<h2>Save</h2><input type="text" id="save" aria-label="Name of the result" maxlength="60"><button class="main" id="go">Save</button><p id="msg" role="status"></p></aside><main><div id="note"></div><img id="pic" alt="Preview of the picture"></main>
<script>const $=i=>document.getElementById(i),I=["contrast","ringing","limb","color","saturation","noise","curve","gamma","grain","size"],first={};let busy=false,again=false,old=false;
const val=()=>Object.fromEntries(I.map(i=>[i,$(i).value]));const texts=()=>{document.querySelectorAll("label").forEach(l=>l.querySelector("output").textContent=(+l.querySelector("input").value).toFixed(2));$("gamma").disabled=$("curve").value!="gamma"};
async function draw(){if(busy){again=true;return}busy=true;try{do{again=false;const r=await fetch("/view?"+new URLSearchParams({...val(),old:old?1:0}));if(!r.ok)throw Error(await r.text());const t=JSON.parse(decodeURIComponent(r.headers.get("X-Note")));const u=URL.createObjectURL(await r.blob()),p=$("pic"),o=p.src;p.onload=()=>{size();if(o)URL.revokeObjectURL(o)};p.src=u;$("note").textContent=t.note;if(!old)$("msg").textContent=t.text}while(again)}catch(e){$("msg").textContent="Preview failed: "+e.message}busy=false}
const size=()=>{const p=$("pic");p.style.width=p.naturalWidth*$("zoom").value+"px"};I.forEach(i=>{first[i]=$(i).value;$(i).addEventListener("input",()=>{texts();draw()})});$("zoom").addEventListener("input",()=>{texts();size()});
const hold=b=>{if(old!=b){old=b;draw()}};$("before").addEventListener("pointerdown",()=>hold(true));["pointerup","pointerleave","pointercancel","blur"].forEach(e=>$("before").addEventListener(e,()=>hold(false)));$("before").addEventListener("keydown",e=>{if(e.key==" "||e.key=="Enter")hold(true)});$("before").addEventListener("keyup",()=>hold(false));
$("reset").onclick=()=>{I.forEach(i=>$(i).value=first[i]);texts();draw()};$("go").onclick=async()=>{$("go").disabled=true;$("msg").textContent="Saving...";try{const r=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...val(),name:$("save").value})});$("msg").textContent=await r.text()}catch(e){$("msg").textContent="Not saved: "+e.message}$("go").disabled=false};
fetch("/info").then(r=>r.json()).then(t=>{$("name").textContent=t.name;$("save").value=t.save;for(const o of [...$("color").options])if(t.colors.indexOf(o.value)<0)o.remove();if(t.colors.length<2)["color","saturation","noise"].forEach(i=>$(i).disabled=true);texts();draw()})</script></html>'''
def steps(q):          # sliders -> steps of post.py
    f = lambda k: float(q[k]); o = []
    if f('contrast') > 0: o.append(('contrast', dict(amount=f('contrast'))))
    if f('ringing') > 0: o.append(('ringing', dict(amount=f('ringing'))))
    if float(q.get('limb', 0)) > 0: o.append(('limb', dict(amount=float(q['limb']))))
    if q['color'] in ('planet', 'camera'): o.append(('color', dict(to=q['color'])))
    if f('saturation') != 1 or f('noise') < 1: o.append(('saturation', dict(amount=f('saturation'), noise=f('noise'))))
    if q['curve'] == 'gamma': o.append(('gamma', dict(value=f('gamma'))))
    if f('grain') > 0: o.append(('dither', dict(amount=f('grain'), size=f('size'))))
    return o
def serve(P):
    import post; assert P.dist is not None and len(P.cols) == 3, 'the window works for planets in three colours'; torch.set_grad_enabled(False); lock = threading.Lock(); port = int(os.environ.get('PORT', 8765)); hosts = (f'127.0.0.1:{port}', f'localhost:{port}')
    base = (P.v.clone(), P.half.clone()); log = [post.step_contrast(P)]; full = (P.v.clone(), P.half.clone()); T, U = {}, {}
    def detail(a, r):          # picture for these two sliders: contrast mixed in, ringing looked for in the mixture (kept: the next slider needs it again)
        if (a, r) not in T:
            mix = [b + a*(f - b) for b, f in zip(base, full)]; P.v, P.half = mix[0].clone(), mix[1].clone(); t = post.step_ringing(P, amount=r) if r > 0 else ''; T.clear(); T[a, r] = (P.v, P.half, t)
        return T[a, r]
    def band(a, r, b):          # third slider: the band is looked for once and then only scaled
        v, h, _ = detail(a, r)
        if not b: return v, h, ''
        if (a, r) not in U: P.v, P.half = v.clone(), h.clone(); t = post.step_limb(P); U.clear(); U[a, r] = (P.v - v, t, P.half - h)
        return v + b*U[a, r][0], h + b*U[a, r][2], 'limb, at full strength: ' + U[a, r][1]
    def clean(): P.v, P.half = base[0].clone(), base[1].clone(); P.sat = P.gamma = P.grain_ = None; P.real = False; tone.step_color(P, to='start')
    def view(q):
        clean(); t = []
        if not int(q.get('old', 0)):
            P.v, P.half, r = band(float(q['contrast']), float(q['ringing']), float(q.get('limb', 0))); S = steps(q); t = [r]*bool(r) + [f'{n}: {tone.STEPS[n](P, **a)}' for n, a in S if n in tone.STEPS]
        p = tone.picture(P); note = (f'before - ' if int(q.get('old', 0)) else '') + ('non-linear brightness (asinh)' if not P.gamma else f'non-linear brightness (gamma {P.gamma:g})' if P.gamma != 1 else 'linear brightness'); return cv2.imencode('.png', (255*p + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes(), dict(note=note, text='\n'.join(t))
    class H(BaseHTTPRequestHandler):
        def log_message(s, *a): pass
        def send(s, code, body, kind, **h):
            s.send_response(code); s.send_header('Content-Type', kind); s.send_header('Content-Length', str(len(body))); s.send_header('Cache-Control', 'no-store'); [s.send_header(k.replace('_', '-'), v) for k, v in h.items()]; s.end_headers(); s.wfile.write(body)
        def do_GET(s):
            from urllib.parse import urlsplit, parse_qsl, quote; u = urlsplit(s.path); q = dict(parse_qsl(u.query))
            if s.headers.get('Host') not in hosts: return s.send(403, b'only from this computer', 'text/plain')
            try:
                if u.path == '/': s.send(200, PAGE.encode(), 'text/html; charset=utf-8')
                elif u.path == '/info': s.send(200, json.dumps(dict(name=f'{P.name}' + (f' ({P.planet.capitalize()})' if P.planet else ''), save=P.name + '_mine', colors=['start'] + ['planet']*(P.planet in tone.ALBEDO) + ['camera']*bool(P.white))).encode(), 'application/json')
                elif u.path == '/view':
                    with lock: b, t = view(q)
                    s.send(200, b, 'image/png', X_Note=quote(json.dumps(t)))
                else: s.send(404, b'not found', 'text/plain')
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as e: s.send(500, f'{type(e).__name__}: {e}'.encode(), 'text/plain; charset=utf-8')
        def do_POST(s):
            if s.headers.get('Host') not in hosts or s.path != '/save' or s.headers.get('Content-Type') != 'application/json': return s.send(403, b'refused', 'text/plain')
            try:
                q = json.loads(s.rfile.read(min(int(s.headers['Content-Length']), 10000))); n = q['name']; import re
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', n): return s.send(400, b'Not saved: use letters, digits, _ and - in the name', 'text/plain')
                if n == P.name or (os.path.exists(f'out/s15/{n}_n{P.budget:g}_fine.fits') and not os.path.exists(f'out/post_{n}_n{P.budget:g}_recipe.json')): return s.send(400, b'Not saved: this name belongs to a finished render, choose another', 'text/plain')
                with lock: clean(); o = post.run(P, steps(q) or [('contrast', dict(amount=0))], n); clean()
                s.send(200, f'Saved: {os.path.abspath(o)}{{asinh or gamma}}.png, linear.tif, linear.fits, recipe.json'.encode(), 'text/plain; charset=utf-8')
            except Exception as e: s.send(500, f'Not saved: {type(e).__name__}: {e}'.encode(), 'text/plain; charset=utf-8')
    S = ThreadingHTTPServer(('127.0.0.1', port), H); print(f'open http://127.0.0.1:{port} in the browser   (Ctrl-C ends it)', flush=True)
    try: S.serve_forever()
    except KeyboardInterrupt: print('ended')
