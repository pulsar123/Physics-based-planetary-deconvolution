"""memory: one plan for the graphics card, for captures of any length and targets of any size.
  1. limit()    never more than the card has free at the start (Windows shares the card): beyond that the driver swaps to main memory without a word and everything takes 2-10 x as long.
  2. fixed      pictures, statistics, one set of numbers per frame: always on the card.
  3. work       what a batch needs is not guessed but measured on this very target (watch(): peak of a stage that does the same steps on few frames) and scaled to the size of the batch.
  4. frames     get everything that is left (plan()).  What does not fit goes to a file that deletes itself (Store) and comes back block by block, just before it is used.  The system keeps this file in the computer's
                memory as far as there is room, so three levels are used by themselves: card, main memory, disk.  Every round goes through the frames in order, so a block is read once or twice per round.
  5. balance()  before every half round: what did the last one really need?  If that is more than what is free, frames give way (block by block into the file).  So a wrong estimate, or something that grows, costs a little time instead of the run.
  6. main()     the same for the computer's memory: portions of raw frames read at once follow what is free there (lots()).
  7. again()    a step that runs out of memory all the same is repeated in smaller portions: a run must never be lost that way.
Nothing here changes a result: the same frames in the same order, only the place where they wait is different."""
import os, sys, gc, math, atexit, functools, traceback, weakref, contextlib, tempfile, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import rawio
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')          # blocks that can grow: otherwise free memory falls into pieces and a request fails although there is room (must be set before the first use of the card)
dev = 'cuda'; CAP = None; NEED = {}; SHARE = [None]; BLOCK = 2048; GAPS = .05; RESERVE = 2.5e8          # GAPS: share kept free, because free memory comes in pieces; RESERVE: kernels, transforms and tables of the driver that torch does not count
def limit():                      # sets the hard limit once per process; bytes that torch may use
    global CAP
    if CAP is None: free, tot = torch.cuda.mem_get_info(); CAP = float(os.environ.get('GPUMEM', 1e3))*1e9; CAP = min(CAP, free + torch.cuda.memory_reserved() - RESERVE); torch.cuda.set_per_process_memory_fraction(min(CAP/tot, 1.0))
    return CAP
TOP = [0]
def peak(): TOP[0] = max(TOP[0], torch.cuda.max_memory_allocated()); return TOP[0]          # highest use so far in this process
def free(): return limit() - torch.cuda.memory_allocated()          # the same without caution (for tables that are thrown away when memory runs out)
def room(): return SQUEEZE[0]*min(limit() - torch.cuda.memory_allocated(), TIGHT[0])          # bytes left
TIGHT = [1e12]          # while a stage is measured (watch): what the parts that adapt to the free memory may think there is.  Otherwise they take most of the empty card and the stage seems to need all that
class Table(dict): __hash__ = object.__hash__; __eq__ = object.__eq__          # can be listed in SPARE without being kept alive by it
SPARE = weakref.WeakSet()          # tables kept only to save time (dicts): thrown away when memory runs out
SQUEEZE = [float(os.environ.get('SQUEEZE', 1.))]          # smaller after a step ran out of memory: all portions shrink by this factor
fit = lambda n, least=1: max(int(n*SQUEEZE[0]), least)          # batch sizes that were planned, not measured
def again(f):
    """decorator, the last line of defence: a step that runs out of memory on the card is repeated in portions half as large, and frames leave the card for it.  Only for steps that may be repeated (pictures: they end with their result; sampling: going on from where the chain is)"""
    @functools.wraps(f)
    def g(*a, **k):
        while True:
            try: return f(*a, **k)
            except torch.OutOfMemoryError as e: q = [t for t in traceback.extract_tb(e.__traceback__) if 'torch' not in t.filename][-1]; msg = '.'.join(str(e).split('.')[1:3]).strip() + f', {os.path.basename(q.filename)}:{q.lineno}, {torch.cuda.memory_allocated()/1e9:.1f} GB in use'; e.__traceback__ = None
            if SQUEEZE[0] < .01: raise MemoryError(f'the graphics card is too small for {f.__name__}, even in the smallest portions.  Close other programs that use the card, or use a smaller window')
            SQUEEZE[0] /= 2; [d.clear() for d in list(SPARE)]; Store.kept.clear(); balance(.25*limit()); print(f'   (memory: {f.__name__} did not fit [{msg}]; repeated in portions {round(1/SQUEEZE[0])} x smaller)', flush=True)
    return g
def portion(n, each, share=.25, least=1): return int(min(max(share*room()/max(each, 1.), least), n))          # how many of n things of `each` bytes to do at once with a share of what is left
@contextlib.contextmanager
def watch(name, count):           # measures what a stage needs beyond what was there before; count: its batch size
    peak(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); a = torch.cuda.memory_reserved(); TIGHT[0] = .3*limit()
    try: yield
    finally: TIGHT[0] = 1e12
    q = NEED.setdefault(name, {}); q[count] = max(q.get(count, 0.), float(torch.cuda.max_memory_reserved() - a))          # with the gaps between the pieces
def need(name, r):                # bytes for a batch of r: a part that is always the same + a part that grows with the batch, from the sizes that were measured
    q = NEED.get(name)
    if not q: return 5e8 + 5e6*r
    x, y = min(q), max(q); b = max((q[y] - q[x])/(y - x), 0.) if y > x else q[x]/x; return 1.1*(q[x] + b*(r - x) if r > x or y > x else q[x])
def perframe(q, n): return sum(v.numel()*v.element_size()/n for w in vars(q).values() for v in (w if isinstance(w, (tuple, list)) else (w,)) if torch.is_tensor(v) and v.dim() and v.shape[0] == n and v.is_cuda)          # bytes per frame that a session keeps besides the raw frames
def plan(n, raw, per, name, fixed=0., sizes=(128, 64, 32, 16, 8, 4)):          # n frames of `raw` bytes, `per` bytes of numbers each; work: name of the measured stage; -> batch size, share of the frames that stays on the card
    SQUEEZE[0] = float(os.environ.get('SQUEEZE', 1.)); left = room() - fixed - n*per - GAPS*limit()          # a new stage begins: full portions again
    if 'SHARE' in os.environ: return sizes[min(1, len(sizes) - 1)], float(os.environ['SHARE'])          # forced, for tests
    for r in sizes:               # larger batches are hardly faster: they shrink before frames have to leave the card
        if left - need(name, r) >= n*raw: return r, 1.0
    r = next((r for r in sizes[1:] if left - need(name, r) > min(.25*n*raw, .1*limit())), sizes[-1]); s = (left - need(name, r) - 2*BLOCK*raw)/(n*raw); left > need(name, r) or print(f'   (memory: tight: {n} frames may need {(fixed + n*per + need(name, r))/1e9:.1f} GB besides the frames themselves, {room()/1e9:.1f} are left: smallest portions)', flush=True)
    return r, float(np.clip(s, 0., 1.))
class Store:
    """(n, ...) uint8 frames in blocks of BLOCK, read like a tensor on the card: [b], [b, k], [:, k].  A share of the blocks stays there, the others wait in a file; the last KEEP blocks fetched are kept (KEEP for all sets of frames together: they are used one after the other)"""
    KEEP = 2; kept = {}; count = 0; all = weakref.WeakSet()
    def __init__(s, n, shape, share):
        s.n, s.each = n, tuple(shape); s.shape = (n, *shape); s.size = int(np.prod(shape)); nb = -(-n//BLOCK); s.G = {i: torch.empty(min(BLOCK, n - i*BLOCK), *shape, dtype=torch.uint8, device=dev) for i in range(int(nb*share) if share < 1 else nb)}; Store.count += 1; s.id = Store.count; s.f = None; s.reads = s.moved = 0; Store.all.add(s)
    def file(s):                  # made when the first block leaves the card; only blocks that are written take room on the disk
        if s.f is None: s.f = tempfile.TemporaryFile(dir=os.environ.get('SPILL', 'data')); os.ftruncate(s.f.fileno(), s.n*s.size); s.pool = ThreadPoolExecutor(8); s.pin = torch.empty(BLOCK, *s.each, dtype=torch.uint8, pin_memory=True)
        return s.f.fileno()
    def _io(s, write, a, m):      # frames a .. a+m of the file from / to the pinned buffer, by 8 threads
        fd = s.file(); v = memoryview(s.pin.numpy().reshape(-1))[:m*s.size]; k = max(1, -(-len(v)//8)); [q.result() for q in [s.pool.submit(os.pwrite, fd, v[i:i + k], a*s.size + i) if write else s.pool.submit(rawio.fill, fd, v[i:i + k], a*s.size + i) for i in range(0, len(v), k)]]
    def put(s, a, D):             # frames a, a+1, ... (on the card), in any portions
        while len(D):
            i = a//BLOCK; m = min((i + 1)*BLOCK - a, len(D))
            if i in s.G: s.G[i][a - i*BLOCK:a - i*BLOCK + m] = D[:m]
            else: s.file(); s.pin[:m].copy_(D[:m]); s._io(True, a, m)
            a, D = a + m, D[m:]
    def leave(s): i = max(s.G); s.file(); m = len(s.G[i]); s.pin[:m].copy_(s.G[i]); s._io(True, i*BLOCK, m); del s.G[i]; s.moved += 1          # the last block on the card goes to the file
    def block(s, i):
        if i in s.G: return s.G[i]
        K = Store.kept; key = (s.id, i)
        if key in K: K[key] = K.pop(key); return K[key]
        while len(K) >= s.KEEP: K.pop(next(iter(K)))
        a = i*BLOCK; m = min(BLOCK, s.n - a); s._io(False, a, m); K[key] = s.pin[:m].to(dev); s.reads += 1; return K[key]
    def take(s, b):
        i = b.cpu().numpy() if torch.is_tensor(b) else np.arange(s.n)[b]; i = np.atleast_1d(np.where(i < 0, i + s.n, i)); w = i//BLOCK; u = np.unique(w); up = lambda v: torch.as_tensor(v, device=dev)
        if len(u) == 1: return s.block(int(u[0]))[up(i - int(u[0])*BLOCK)]
        o = torch.empty(len(i), *s.each, dtype=torch.uint8, device=dev)
        for q in u: j = np.nonzero(w == q)[0]; o[up(j)] = s.block(int(q))[up(i[j] - int(q)*BLOCK)]
        return o
    def __len__(s): return s.n
    def __del__(s): [Store.kept.pop(k, None) for k in list(Store.kept) if k[0] == getattr(s, 'id', None)]
    def __getitem__(s, b): return s.take(b[0])[(slice(None), *b[1:])] if isinstance(b, tuple) else s.take(b)
def frames(n, *shape):            # room for the frames of one session.  SHARE None: a few frames for learning, or a capture so small that it never has to give way
    q = SHARE[0]; return torch.empty(n, *shape, dtype=torch.uint8, device=dev) if q is None or q >= 1 and n*np.prod(shape) < .02*limit() else Store(n, shape, q)
def restart(kind, e, tb):         # last of all, for the programs that finish a picture (they only read files and write their result at the end): out of memory -> the program starts itself again with half the portions
    q = float(os.environ.get('SQUEEZE', 1.))
    if not issubclass(kind, (torch.OutOfMemoryError, MemoryError)): return sys.__excepthook__(kind, e, tb)
    name = os.path.basename(sys.argv[0]); sys.stdout.flush()
    if name == 'solve.py' and GOON[0]: os.environ['RESUME'] = '1'
    if q < .1 or not (name in RESTART or name == 'solve.py' and GOON[0]): sys.__excepthook__(kind, e, tb); print(f'{name}: not enough memory, even in small portions.  Close other programs that use the graphics card' + (', then go on where it stopped: the same command with RESUME=1 in front' if name == 'solve.py' else ', or use a smaller window (--window)'), file=sys.stderr); return
    w = [t for t in traceback.extract_tb(tb) if 'torch' not in t.filename][-1]; print(f'   (memory: {name} did not fit [{os.path.basename(w.filename)}:{w.lineno} {w.name}]; it starts again with portions {round(2/q)} x smaller)', flush=True); os.environ['SQUEEZE'] = str(q/2); sys.stderr.flush(); os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
GOON = [False]          # solve.py: the sampling is done and saved
RESTART = {'render.py', 'aberr.py', 'contrast.py', 'post.py', 'saturnfinal.py', 'faint.py', 'physics.py', 'advise.py', 'colourpsf.py', 'falloff.py', 'newtarget.py'}; sys.excepthook = restart
ANON = [0]                       # highest use of main memory by the program itself.  The system's own number also counts the pages of the capture that it keeps at hand, which it gives back whenever they are needed
def watching():
    import time, threading
    def f():
        while True:
            try: ANON[0] = max(ANON[0], int(next(l for l in open('/proc/self/status') if l.startswith('RssAnon')).split()[1])*1024)
            except (OSError, StopIteration): return
            time.sleep(.2)
    threading.Thread(target=f, daemon=True).start()
watching()
def said():                       # every program tells at its end what it really needed
    if torch.cuda.is_available() and torch.cuda.is_initialized() and torch.cuda.max_memory_allocated() > 1e8: print(f'   memory, highest use: card {max(TOP[0], torch.cuda.max_memory_allocated())/1e9:.1f} of {limit()/1e9:.1f} GB, computer {ANON[0]/1e9:.1f} GB' + (f', portions {round(1/SQUEEZE[0])} x smaller than planned' if SQUEEZE[0] < 1 else ''), flush=True)
atexit.register(said)
START = [0]
def balance(work):                # before a piece of work that needs `work` bytes; -> number of blocks that left the card.  used() afterwards tells what it really needed
    gc.collect(); torch.cuda.empty_cache(); peak(); k = 0
    while limit() - torch.cuda.memory_reserved() < work + GAPS*limit():
        S = [q for q in Store.all if q.G]
        if not S: break
        max(S, key=lambda q: len(q.G)).leave(); torch.cuda.empty_cache(); k += 1
    torch.cuda.reset_peak_memory_stats(); START[0] = torch.cuda.memory_reserved(); return k
def main():                       # bytes of main memory that this process may still take without pushing others (or itself) into the swap file; MAINMEM (GB): a smaller computer, for tests
    try: q = {l.split(':')[0]: int(l.split()[1])*1024 for l in open('/proc/meminfo')}; a = q['MemAvailable']
    except (OSError, KeyError): return 2e9
    if 'MAINMEM' in os.environ: a = min(a, float(os.environ['MAINMEM'])*1e9 - int([l for l in open('/proc/self/status') if l.startswith('RssAnon')][0].split()[1])*1024)
    return max(a - 5e8, 1e8)
def lots(n, card=0., ram=0., share=.4, most=1e9, least=1): return int(min(max(min(share*room()/card if card else 1e9, share*main()/ram if ram else 1e9, most), least), n))          # how many of n things at once, each of `card` bytes on the card and `ram` bytes in main memory
def quiet(): gc.collect(); Store.kept.clear(); torch.cuda.empty_cache()          # work without raw frames begins: the last blocks fetched give way
def used(): return float(torch.cuda.max_memory_reserved() - START[0])
