#!/bin/bash
# cleanroom: runs the solver in a world that contains nothing but the raw captures and the solver.
#   no network (own, empty network namespace); /mnt, /tmp and the home directory are hidden; the project folder shows only the engine's program files, the Python environment (read-only)
#   and the captures named on the command line (read-only) with their frame positions.  No synthetic image, no older result and no internet exists in there, whatever the program tries.
# usage: cleanroom.sh config.json label tag [tag ...]        (environment variables of solve.py are passed on; results appear in data/ of the project afterwards)
#   RENDER="0.44 name"   also makes the final images in there (render.py with this noise budget and name; they appear in out/s15/)
#   ONLYRENDER=1         makes only the images, from the statistics data/fast_LABEL.npz of an earlier run (name no tags)
set -e; P=$(cd "$(dirname "$0")/../.." && pwd); CFG=$(realpath "$1"); LABEL=$2; shift 2; TAGS="$*"; ROOM=$P/room_$LABEL; rm -rf "$ROOM"; mkdir -p "$ROOM"/{scripts/fast,data,out,.venv}
# program files: solve.py, render.py and whatever they import or start, found in the programs themselves
"$P/.venv/bin/python" - "$P" "$ROOM" <<'PY'
import ast, os, shutil, sys
P, room = sys.argv[1:]; todo, seen = ['solve', 'render'], set(); path = lambda m: next((f for f in (f'scripts/fast/{m}.py', f'scripts/{m}.py') if os.path.exists(os.path.join(P, f))), None)
while todo:
    m = todo.pop(); f = path(m)
    if not f or m in seen: continue
    seen.add(m); shutil.copyfile(os.path.join(P, f), os.path.join(room, f))
    for n in ast.walk(ast.parse(open(os.path.join(P, f), encoding='utf-8').read())):
        if isinstance(n, ast.Import): todo += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module: todo.append(n.module)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith('.py'): todo.append(os.path.basename(n.value)[:-3])          # a program started by name
PY
cp "$P"/scripts/fast/*.so "$ROOM/scripts/fast/"
# captures lie at their own places (SER files on a data drive, .npy in data/): in the room each one is data/TAG.EXTENSION
FILES=$("$P/.venv/bin/python" - "$CFG" "$ROOM/config.json" "$P" $TAGS <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1])); tags = sys.argv[4:]
for q in c['captures']:
    f = q.get('path') or f"data/{q['tag']}.npy"
    if q['tag'] in tags: q['path'] = f"data/{q['tag']}{os.path.splitext(f)[1]}"; print(os.path.realpath(os.path.join(sys.argv[3], f)), q['path'], sep='\t')
json.dump(c, open(sys.argv[2], 'w'), indent=1)
PY
)
while IFS=$'\t' read -r src dst; do [ -z "$src" ] || touch "$ROOM/$dst"; done <<< "$FILES"; for t in $TAGS; do touch "$ROOM/data/reg_$t.npz"; done
if [ -n "$ONLYRENDER" ]; then cp "$P/data/fast_$LABEL.npz" "$ROOM/data/"; fi
export P ROOM LABEL TAGS RENDER ONLYRENDER FILES; PY=$(readlink -f "$P/.venv/bin/python"); export PY
unshare -rnm bash -c '
  set -e; while IFS=$(printf "\t") read -r src dst; do if [ -n "$src" ]; then mount --bind "$src" "$ROOM/$dst"; mount -o remount,ro,bind "$ROOM/$dst"; fi; done <<< "$FILES"; for t in $TAGS; do mount --bind "$P/data/reg_$t.npz" "$ROOM/data/reg_$t.npz"; done
  mount --bind "$P/.venv" "$ROOM/.venv"; H=$(mktemp -d); mkdir -p "$H/pyroot"
  exec 9<"$ROOM"; mkdir -p /tmp/keep_$$; mount --rbind "$ROOM" /tmp/keep_$$; case "$PY" in /home/*) B=$(echo "$PY" | sed -E "s#(/home/[^/]+/.*/[^/]*python[^/]*)/bin/.*#\1#"); mkdir -p /tmp/py_$$; mount --bind "$B" /tmp/py_$$;; *) B="";; esac
  mount -t tmpfs none /mnt; U=$(echo "$P" | cut -d/ -f1-3); mount -t tmpfs none "$U"; mkdir -p "$P"; mount --rbind /tmp/keep_$$ "$P"; if [ -n "$B" ]; then mkdir -p "$B"; mount --bind /tmp/py_$$ "$B"; fi
  mount -t tmpfs none /tmp; cd "$P"; export HOME=/tmp
  echo "clean room: network: $( (exec 3<>/dev/tcp/1.1.1.1/443) 2>&1 | grep -o "Network is unreachable" | head -1 || echo OPEN)"
  echo "every file of the project, the data drives and the temporary folders that exist in here:"; (find "$P" /mnt /tmp /home /root -path "*/.venv" -prune -o -type f -printf "   %p  %s bytes\n" 2>/dev/null || true) | sort -u
  echo "picture or array files anywhere else on this system (outside installed packages):"; (find / \( -path /proc -o -path /sys -o -path /usr -o -path "$P" -o -path /snap -o -path /var/lib \) -prune -o -type f \( -name "*.fits" -o -name "*.fit" -o -name "*.tif*" -o -name "*.np[yz]" -o -name "*.pt" -o -name "*.png" \) -print 2>/dev/null || true) | head -20; echo "   (end of list)"
  '"${CLEAN_CMD:-if [ -z \"\$ONLYRENDER\" ]; then .venv/bin/python -u scripts/fast/solve.py config.json \"\$LABEL\"; fi; if [ -n \"\$RENDER\" ]; then .venv/bin/python -u scripts/fast/render.py \"\$LABEL\" \$RENDER; fi}"'
' || echo "clean room: the program stopped with an error"; mkdir -p "$P/out/s15"; mv "$ROOM"/out/s15/* "$P/out/s15/" 2>/dev/null || true; mv "$ROOM"/out/contrast_* "$P/out/" 2>/dev/null || true; mv "$ROOM"/out/advice_* "$P/out/" 2>/dev/null || true; mv "$ROOM"/data/advice_* "$P/data/" 2>/dev/null || true; mv "$ROOM"/data/render_*.npy "$P/data/" 2>/dev/null || true; [ -n "$ONLYRENDER" ] && rm -f "$ROOM"/data/fast_*.npz; mv "$ROOM"/data/fast_*.npz "$P/data/" 2>/dev/null || true; mv "$ROOM"/data/*.pt "$P/data/" 2>/dev/null || true; rm -rf "$ROOM"
