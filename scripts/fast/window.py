"""window: desktop window with sliders for post.py.   post.py  (choose a picture in the window)   or   post.py NAME      Needs the Ubuntu package python3-tk; on Windows it is shown by WSL itself (WSLg).  Same engine as the browser page (gui.py)
Every slider shows its effect at once on the real picture.  Double click or right click on a slider: its default.  Mouse wheel: zoom; drag: move the picture; button "Before": the picture without any step while it is held.  "Save" runs the same steps through post.py: files with a recipe, repeatable without the window
How it stays quick: the picture is calculated in a second thread, always for the newest slider position (older ones are skipped).  Contrast, ringing and the limb need 1-5 s for the exact picture: while they move a near one is shown (Engine.quick), after REST s without a move the exact one, marked by the end of "refining..."; zoom and moving only cut out another part"""
import os, re, json, time, queue, threading, numpy as np, cv2, tkinter as tk, tkinter.font as tkfont; from tkinter import ttk, messagebox, filedialog; import gui
SLIDERS = (('Detail', (('contrast', 'Contrast boost', 0, 1, 1), ('ringing', 'Remove ringing', 0, 1, 1), ('halo', 'Remove rings around satellites', 0, 1, 1), ('limb', 'Rebuild falloff at the limb', 0, 1, 0))),
           ('Color', (('saturation', 'Saturation', 0, 3, 1), ('noise', 'Color noise allowed', .1, 2, 1))), ('Satellites', (('moons', 'Brightness of the satellites', 0, 2, 0),)), ('Brightness', (('gamma', 'Gamma', .5, 4, 2.2),)), ('Dithering', (('grain', 'Grain, %', 0, 3, 0), ('size', 'Grain size, px', .3, 1.5, .45))))
COLORS = dict(start='As in the finished picture', published='Published color of the planet', camera='White of the camera'); CURVES = dict(asinh='Asinh curve', gamma='Gamma'); KINDS = {'PNG, 16 bit': 'png16', 'TIFF, 16 bit': 'tif16', 'PNG, 16 bit, and linear FITS': 'png16+fits', 'PNG, 8 bit': 'png8', 'JPEG 100 %, 8 bit': 'jpg'}
TEXT = lambda k, v: f'x {10**v:.3g}' if k == 'moons' else f'{v:.2f}'          # satellites: slider in powers of ten
STEP = .05; REST = .35; BG, PANEL, FIELD, INK, DIM, BLUE = '#000000', '#1b1b1b', '#2a2a2a', '#e6e4df', '#a9a69e', '#2a5d96'
KEEP = os.path.expanduser('~/.config/planetary_deconvolution/window.json')          # size of the text chosen with A- A+ (or Ctrl - +)
def size(r):          # how much larger than on an ordinary screen (96 dpi, 1080 lines) text and controls must be: chosen before, else from the resolution that the system reports and the lines of the screen
    try: return float(np.clip(json.load(open(KEEP))['size'], .75, 4))
    except (OSError, ValueError, KeyError, TypeError): h = r.winfo_screenheight(); return max(1., min(max(np.floor(h/1080*4)/4, round(r.winfo_fpixels('1i')/96*4)/4), 3., (h - 80)/760))
def blurred(r):          # what makes the window look coarse although its own size is right -> advice, or ''
    t = []
    try:
        if r.tk.call('::tk::pkgconfig', 'get', 'fontsystem') != 'xft': t.append('This Python draws text with old bitmap fonts. Newer versions have smooth ones: see "Sharp window on a 4K screen" in README.md')
    except tk.TclError: pass
    try: z = re.findall(r'scale:(\d+), client', open('/mnt/wslg/weston.log', errors='ignore').read()); z = int(z[-1]) if z else 1; z > 1 and t.append(f'Windows enlarges this window {z} times, which blurs it: see "Sharp window on a 4K screen" in README.md')
    except OSError: pass
    return '\n'.join(t)
class Window:
    def __init__(s, pick=None):          # pick: (name, budget, recipe) to open at once
        s.E = s.info = None; s.img = None; s.old = False; s.busy = False; s.zoom = None; s.mid = None; s.at = None; s.todo = queue.Queue(); s.done = queue.Queue(); s.var, s.out, s.first = {}, {}, {}
        r = s.root = tk.Tk(className='Post-processing'); r.title('Post-processing'); s.S = size(r); k = s.px; w, h = min(k(1320), r.winfo_screenwidth() - 80), min(k(880), r.winfo_screenheight() - 80); r.geometry(f'{w}x{h}'); s.fonts(); r.configure(bg=PANEL)
        st = ttk.Style(r); st.theme_use('clam'); st.configure('.', background=PANEL, foreground=INK, fieldbackground=FIELD, bordercolor='#444444', lightcolor=PANEL, darkcolor=PANEL, troughcolor='#3a3a3a', font='TkDefaultFont'); st.configure('Dim.TLabel', foreground=DIM); st.configure('H.TLabel', font='WindowHead'); st.configure('TButton', background=FIELD); st.map('TButton', background=[('active', '#3a3a3a')]); st.configure('Main.TButton', background=BLUE); st.map('Main.TButton', background=[('disabled', FIELD), ('active', '#35699f')])
        st.configure('Horizontal.TScale', background='#6ea8e8'); st.map('Horizontal.TScale', background=[('disabled', '#555555'), ('active', '#8fbdf0')]); st.map('TCombobox', fieldbackground=[('readonly', FIELD)], foreground=[('disabled', DIM), ('readonly', INK)]); st.configure('TCombobox', arrowcolor=INK, background=FIELD); st.configure('TEntry', insertcolor=INK); st.configure('Treeview', background=FIELD); st.map('Treeview', background=[('selected', BLUE)], foreground=[('selected', INK)]); st.configure('Treeview.Heading', background=PANEL, foreground=DIM); st.map('Treeview.Heading', background=[('active', PANEL)]); r.option_add('*TCombobox*Listbox.background', FIELD); r.option_add('*TCombobox*Listbox.foreground', INK)
        side = s.side = ttk.Frame(r, padding=k(12)); s.sized(); side.pack(side='left', fill='y'); side.pack_propagate(False); b = ttk.Frame(side); b.pack(fill='x'); s.head = ttk.Label(b, text='No picture open', style='H.TLabel'); s.head.pack(side='left'); s.b_open = ttk.Button(b, text='Open...', command=s.choose, width=8); s.b_open.pack(side='right')
        for head, rows in SLIDERS:
            ttk.Label(side, text=head, style='H.TLabel').pack(anchor='w', pady=(s.px(6), 0))
            if head == 'Color': s.choice(side, 'color', COLORS)
            if head == 'Brightness': s.choice(side, 'curve', CURVES)
            for row in rows: s.slider(side, *row)
        b = ttk.Frame(side); b.pack(fill='x', pady=(s.px(10), 0)); hold = ttk.Button(b, text='Before (hold)'); hold.pack(side='left', expand=True, fill='x', padx=(0, s.px(4))); [hold.bind(e, lambda _, v=v: s.before(v), add='+') for e, v in (('<ButtonPress-1>', True), ('<ButtonRelease-1>', False), ('<FocusOut>', False))]
        ttk.Button(b, text='Reset', command=s.reset).pack(side='left', expand=True, fill='x', padx=s.px(4)); ttk.Button(b, text='Fit', command=s.fit, width=5).pack(side='left', padx=(s.px(4), 0)); s.needs = b.winfo_children()
        b = ttk.Frame(side); b.pack(fill='x', pady=(s.px(8), 0)); s.name = tk.StringVar(); ttk.Entry(b, textvariable=s.name).pack(side='left', expand=True, fill='x', padx=(0, s.px(4))); s.go = ttk.Button(b, text='Save', style='Main.TButton', command=s.save); s.go.pack(side='left'); s.needs.append(s.go); s.kind = ttk.Combobox(side, values=list(KINDS), state='readonly'); s.kind.current(0); s.kind.pack(fill='x', pady=(s.px(4), 0)); s.kind.bind('<<ComboboxSelected>>', lambda e: s.kind.selection_clear())
        s.msg = tk.Text(side, height=5, wrap='word', bg=PANEL, fg=DIM, bd=0, highlightthickness=0, font='WindowSmall'); s.msg.pack(fill='both', expand=True, pady=(s.px(8), 0)); s.msg.configure(state='disabled')
        right = ttk.Frame(r); right.pack(side='left', fill='both', expand=True); b = ttk.Frame(right); b.pack(fill='x'); s.note = ttk.Label(b, text='', style='Dim.TLabel', padding=(k(8), k(4))); s.note.pack(side='left'); [ttk.Button(b, text=t, width=3, command=lambda f=f: s.resize(f)).pack(side='right') for t, f in (('A+', 1), ('A-', -1))]; [r.bind(f'<Control-{q}>', lambda e, f=f: s.resize(f)) for q, f in (('plus', 1), ('equal', 1), ('KP_Add', 1), ('minus', -1), ('KP_Subtract', -1), ('Key-0', 0))]; c = s.canvas = tk.Canvas(right, bg=BG, highlightthickness=0, cursor='fleur'); c.pack(fill='both', expand=True); s.item = c.create_image(0, 0, anchor='nw'); s.photo = None
        c.bind('<Configure>', lambda e: s.show()); c.bind('<ButtonPress-1>', lambda e: setattr(s, 'at', (e.x, e.y))); c.bind('<B1-Motion>', s.drag); c.bind('<Double-Button-1>', lambda e: s.fit())
        for e, f in (('<MouseWheel>', None), ('<Button-4>', 1.25), ('<Button-5>', .8)): c.bind(e, lambda e, f=f: s.wheel(e, f or (1.25 if e.delta > 0 else .8)))
        r.protocol('WM_DELETE_WINDOW', r.destroy); threading.Thread(target=s.work, daemon=True).start(); r.bind('<Control-o>', lambda e: s.choose()); s.able(); r.after(15, s.poll); s.load(*pick) if pick else r.after(200, s.choose)
    def px(s, n): return int(round(n*s.S))
    def fonts(s):          # all text of the window and of its dialogs, in pixels
        for n in tkfont.names(s.root):
            if n.startswith('Tk'): tkfont.nametofont(n, root=s.root).configure(size=-s.px(13))
        for n, h, w in (('WindowHead', 13, 'bold'), ('WindowSmall', 12, 'normal')):
            f = tkfont.nametofont(n, root=s.root) if n in tkfont.names(s.root) else tkfont.Font(root=s.root, name=n, exists=False); s.kept = [*getattr(s, 'kept', []), f]; f.configure(family=tkfont.nametofont('TkDefaultFont', root=s.root).actual('family'), size=-s.px(h), weight=w)
    def sized(s): k = s.px; st = ttk.Style(s.root); s.side.configure(width=k(310)); s.root.minsize(min(k(760), s.root.winfo_screenwidth() - 80), min(k(740), s.root.winfo_screenheight() - 80)); st.configure('TButton', padding=k(4)); st.configure('Treeview', rowheight=k(24)); st.configure('Horizontal.TScale', sliderlength=k(30), arrowsize=k(14)); st.configure('TCombobox', arrowsize=k(14), padding=k(1)); st.configure('TScrollbar', arrowsize=k(14)); st.configure('TEntry', padding=k(1))
    def resize(s, f):          # A+ A-: text and controls larger or smaller, kept for the next time; Ctrl 0: automatic again
        if f == 0:
            if os.path.exists(KEEP): os.remove(KEEP)
            s.S = size(s.root)
        else: s.S = float(np.clip(round(s.S*8 + f)/8, .75, 4)); os.makedirs(os.path.dirname(KEEP), exist_ok=True); json.dump(dict(size=s.S), open(KEEP, 'w'))
        s.fonts(); s.sized()
    def slider(s, box, key, text, lo, hi, v):
        f = ttk.Frame(box); f.pack(fill='x', pady=(s.px(3), 0)); ttk.Label(f, text=text).pack(side='left'); o = s.out[key] = ttk.Label(f, text=TEXT(key, v), style='Dim.TLabel'); o.pack(side='right'); x = s.var[key] = tk.DoubleVar(value=v); s.first[key] = v
        def moved(t):
            t = min(hi, max(lo, round(float(t)/STEP)*STEP)); x.set(t); u = TEXT(key, t)
            if o['text'] != u: o['text'] = u; s.draw()
        w = ttk.Scale(box, from_=lo, to=hi, variable=x, command=moved); w.pack(fill='x'); setattr(s, 'w_' + key, w)
        grip = [None]          # press on the knob: it follows the mouse from where it was held; press beside it: it comes to the mouse
        def press(e):
            if w.instate(['disabled']): return 'break'
            w.focus_set(); t = w.get(e.x, e.y); grip[0] = x.get() - t if 'slider' in w.identify(e.x, e.y) else 0.; moved(t + grip[0]); return 'break'
        def pull(e):
            if grip[0] is not None: moved(w.get(e.x, e.y) + grip[0])
            return 'break'
        def default(e):
            grip[0] = None
            if not w.instate(['disabled']): moved(v)
            return 'break'
        w.bind('<Button-1>', press); w.bind('<B1-Motion>', pull); w.bind('<ButtonRelease-1>', lambda e: grip.__setitem__(0, None), add='+'); [w.bind(k, default) for k in ('<Double-Button-1>', '<Button-3>')]
        [w.bind(k, lambda e, d=d: (moved(x.get() + d), 'break')[1]) for k, d in (('<Left>', -STEP), ('<Right>', STEP))]
    def choice(s, box, key, names):
        w = ttk.Combobox(box, values=list(names.values()), state='readonly'); w.current(0); w.pack(fill='x', pady=(s.px(4), 0)); k0 = next(iter(names)); s.first[key] = k0; x = s.var[key] = tk.StringVar(value=k0); w.names = dict(names)
        def picked(e): x.set(list(w.names)[w.current()]); w.selection_clear(); s.able(); s.draw()
        w.bind('<<ComboboxSelected>>', picked); setattr(s, 'w_' + key, w)
    def able(s):          # which controls make sense now
        on = lambda w, t, yes='!disabled': w.state([yes if t else 'disabled']); have = s.info is not None
        for k in s.var: on(getattr(s, 'w_' + k), have and (k != 'moons' or s.info['found']) and (k != 'gamma' or s.var['curve'].get() == 'gamma'))
        [on(b, have) for b in s.needs]; s.out['moons']['text'] = 'none found' if have and not s.info['found'] else TEXT('moons', s.var['moons'].get())
    def load(s, name, budget, recipe=None):          # recipe: a result of this window is opened again: its source, with the sliders as they were
        src, s.want, rest = gui.sliders(recipe) if recipe else (name, None, []); s.again = (name, rest); s.E = None; s.info = None; s.img = None; s.zoom = s.mid = None; s.canvas.itemconfigure(s.item, image=''); s.head['text'] = name; s.note['text'] = f'Opening {name}...'; s.say(''); s.b_open.state(['disabled']); s.able(); s.todo.put(('open', src, budget))
    def opened(s, E):          # picture ready: controls for it, all at their defaults
        s.E, s.info = E, E.info(); s.head['text'] = s.info['name']; s.root.title(f"Post-processing - {s.info['name']}"); s.name.set(s.info['save']); w = s.w_color; w.names = {k: COLORS[k] if k != 'published' or not s.info['rings'] else 'Published color, globe and rings' for k in s.info['colors']}; w['values'] = list(w.names.values()); s.b_open.state(['!disabled'])
        if s.want: n, rest = s.again; s.head['text'] = n; s.root.title(f"Post-processing - {n}"); s.name.set(n); s.put({k: v if k != 'color' or v in w.names else 'start' for k, v in s.want.items()}); rest and messagebox.showinfo('Settings', 'This result was made in the terminal with settings that have no slider: ' + ', '.join(rest) + '.  They are not used here.', parent=s.root)
        else: s.reset()
    def choose(s):          # list of the finished pictures, newest first; or any file of a result
        if 'disabled' in s.b_open.state() or getattr(s, 'dialog', None) is not None: return
        d = s.dialog = tk.Toplevel(s.root); d.title('Open a finished picture'); d.configure(bg=PANEL); d.transient(s.root); d.geometry(f'{s.px(620)}x{s.px(520)}+{s.root.winfo_rootx() + s.px(160)}+{s.root.winfo_rooty() + s.px(60)}'); F = ttk.Frame(d, padding=s.px(12)); F.pack(fill='both', expand=True); q = tk.StringVar(); L = gui.available()
        def close(): s.dialog = None; d.destroy()
        def take(e=None):
            i = t.selection()
            if i: a = L[int(i[0])]; close(); s.load(a[0], a[1], a[3])
        def browse():
            f = filedialog.askopenfilename(parent=d, title='Open any file of a result', initialdir=os.path.abspath('out/s15'), filetypes=[('Finished pictures', '*_fine.fits'), ('Saved pictures', '*.png *.jpg'), ('All files', '*')])
            if not f: return
            a = gui.which(f)
            if a: close(); s.load(*a)
            else: messagebox.showwarning('Cannot be opened', f'{os.path.basename(f)} does not belong to a finished picture of this program (out/s15), or the statistics of its frames are missing.', parent=d)
        def fill(*_): t.delete(*t.get_children()); w = q.get().lower().split(); [t.insert('', 'end', iid=str(i), values=(a[0], a[1], 'post-processed' if a[3] else 'finished picture', time.strftime('%Y-%m-%d %H:%M', time.localtime(a[2])))) for i, a in enumerate(L) if all(x in a[0].lower() for x in w)]; c = t.get_children(); c and (t.selection_set(c[0]), t.focus(c[0]))
        h = ttk.Frame(F); h.pack(fill='x'); ttk.Label(h, text='Search').pack(side='left', padx=(0, s.px(8))); e = ttk.Entry(h, textvariable=q); e.pack(side='left', fill='x', expand=True); b = ttk.Frame(F); b.pack(side='bottom', fill='x', pady=(s.px(10), 0)); ttk.Button(b, text='Browse files...', command=browse).pack(side='left'); ttk.Button(b, text='Open', style='Main.TButton', command=take).pack(side='right'); ttk.Button(b, text='Cancel', command=close).pack(side='right', padx=s.px(8))
        m = ttk.Frame(F); m.pack(fill='both', expand=True, pady=(s.px(10), 0)); t = ttk.Treeview(m, columns=('n', 'b', 'k', 't'), show='headings', selectmode='browse'); [(t.heading(c, text=x, anchor='w'), t.column(c, width=s.px(w), anchor='w', stretch=c == 'n')) for c, x, w in (('n', 'Name', 220), ('b', 'Noise, %', 70), ('k', 'Kind', 125), ('t', 'Made', 135))]; y = ttk.Scrollbar(m, command=t.yview); t.configure(yscrollcommand=y.set); y.pack(side='right', fill='y'); t.pack(fill='both', expand=True)
        q.trace_add('write', fill); fill(); t.bind('<Double-Button-1>', lambda e: take() if t.identify_row(e.y) else None); [d.bind(k, f) for k, f in (('<Return>', take), ('<Escape>', lambda e: close()))]; e.bind('<Down>', lambda _: t.focus_set()); d.protocol('WM_DELETE_WINDOW', close); e.focus_set(); s.tree, s.query, s.take = t, q, take
    def values(s): return {k: v.get() for k, v in s.var.items()}
    def draw(s):
        if s.info: s.todo.put(('view', dict(s.values(), old=int(s.old))))
    def before(s, on):
        if s.old != on: s.old = on; s.draw()
    def reset(s): s.put(s.first)
    def put(s, values):
        if s.info is None: return
        for k, v in values.items():
            s.var[k].set(v)
            if k in s.out: s.out[k]['text'] = TEXT(k, v)
            else: w = getattr(s, 'w_' + k); w.current(list(w.names).index(v))
        s.able(); s.draw()
    def save(s): s.asked = (s.values(), s.name.get().strip(), KINDS[s.kind.get()]); s.go.state(['disabled']); s.say('Saving...'); s.todo.put(('save', *s.asked, False))
    def say(s, t): s.msg.configure(state='normal'); s.msg.delete('1.0', 'end'); s.msg.insert('1.0', t); s.msg.configure(state='disabled')
    def work(s):          # second thread: never touches the window, answers through the queue
        E = None
        while True:
            jobs = [s.todo.get()]
            while not s.todo.empty(): jobs.append(s.todo.get())
            new = [j for j in jobs if j[0] == 'open']
            if new:
                for j in [j for j in jobs if j[0] == 'save' and E]:          # a save asked for before is not lost
                    try: s.done.put(('save', 0) + E.save(*j[1:]))
                    except Exception as e: s.done.put(('fail', 'save', f'{type(e).__name__}: {e}'))
                E = None
                try: import post, torch; torch.cuda.empty_cache(); torch.set_grad_enabled(False); E = gui.Engine(post.Planet(new[-1][1], float(new[-1][2]))); s.done.put(('open', E))
                except Exception as e: s.done.put(('fail', 'open', str(e) or type(e).__name__))
                continue
            for j in [j for j in jobs if j[0] == 'save'] + [j for j in jobs if j[0] == 'view'][-1:]:
                try:
                    if E is None: continue
                    if j[0] == 'save': s.done.put(('save', 0) + E.save(*j[1:])); continue
                    if E.ends is None:          # first picture; then what the near pictures need is prepared once
                        s.done.put(('view', 0) + E.view(j[1])); E.view(j[1], quick=True); continue
                    if not E.ready(j[1]):          # at once a near picture, the exact one when the slider has rested
                        p, n, _ = E.view(j[1], quick=True); s.done.put(('view', 1, p, n + ' - refining...', '')); t = time.time() + REST
                        while time.time() < t and s.todo.empty(): time.sleep(.01)
                        if not s.todo.empty(): continue
                    s.done.put(('view', j[1].get('old', 0)) + E.view(j[1]))
                except Exception as e: s.done.put(('fail', j[0], f'{type(e).__name__}: {e}'))
    def poll(s):
        while not s.done.empty():
            a = s.done.get()
            if a[0] == 'open': s.opened(a[1])
            elif s.info is None and a[0] == 'view': pass          # late answer for the picture before
            elif a[0] == 'view':
                s.img = a[2]; s.note['text'] = a[3]; s.show()
                if not a[1]: s.say(a[4])
            elif a[0] == 'save' and a[2] is None:          # files exist: only after a yes
                if messagebox.askyesno('Replace files?', a[3], default='no', icon='warning', parent=s.root): s.todo.put(('save', *s.asked, True))
                else: s.go.state(['!disabled']); s.say('Not saved. Choose another name.')
            elif a[0] == 'save': s.go.state(['!disabled']); s.say(a[3])
            elif a[1] == 'open': s.b_open.state(['!disabled']); s.head['text'] = 'No picture open'; s.note['text'] = ''; s.say('Could not be opened: ' + a[2])
            else: s.go.state(['!disabled']); s.say(('Preview failed: ' if a[1] == 'view' else 'Not saved: ') + a[2])
        s.root.after(15, s.poll)
    def least(s): H, W = s.img.shape[:2]; return min(s.canvas.winfo_width()/W, s.canvas.winfo_height()/H)
    def fit(s): s.zoom = s.mid = None; s.show()
    def wheel(s, e, f):          # the point under the mouse stays where it is
        if s.img is None: return
        z = s.zoom or s.least(); n = float(np.clip(z*f, min(.25, s.least()), 8)); cx, cy = s.canvas.winfo_width()/2, s.canvas.winfo_height()/2; my, mx = s.mid or (s.img.shape[0]/2, s.img.shape[1]/2); s.mid = (my + (e.y - cy)*(1/z - 1/n), mx + (e.x - cx)*(1/z - 1/n)); s.zoom = n; s.show()
    def drag(s, e):
        if s.img is None or s.at is None: return
        z = s.zoom or s.least(); my, mx = s.mid or (s.img.shape[0]/2, s.img.shape[1]/2); H, W = s.img.shape[:2]; s.mid = (min(H, max(0, my - (e.y - s.at[1])/z)), min(W, max(0, mx - (e.x - s.at[0])/z))); s.zoom = z; s.at = (e.x, e.y); s.show()
    def show(s):          # part of the picture that the window shows, at its zoom
        w, h = s.canvas.winfo_width(), s.canvas.winfo_height()
        if s.img is None or w < 8 or h < 8: return
        z = s.zoom or s.least(); my, mx = s.mid or (s.img.shape[0]/2, s.img.shape[1]/2); M = np.array([[1/z, 0, mx - .5 + (.5 - w/2)/z], [0, 1/z, my - .5 + (.5 - h/2)/z]]); a = cv2.warpAffine(s.img, M, (w, h), flags=(cv2.INTER_CUBIC if z > 1 else cv2.INTER_LINEAR if z == 1 else cv2.INTER_AREA) | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0)); s.photo = tk.PhotoImage(master=s.root, data=b'P6 %d %d 255\n' % (w, h) + a.tobytes(), format='ppm'); s.canvas.itemconfigure(s.item, image=s.photo)
def open_window(pick=None):
    w = Window(pick); t = blurred(w.root); t and (print(t), w.say(t)); print('window open; close it, or press Ctrl-C here, to end', flush=True)
    try: w.root.mainloop()
    except KeyboardInterrupt: print('ended')
