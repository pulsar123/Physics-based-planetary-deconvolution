#!/bin/bash
# moonchain.sh NAME REFCONFIG FULLCONFIG STREAM_B STREAM_A R0A,R0B [mosaic options]: raw frames of the full-frame Moon -> finished picture out/final_moon_full_NAME_{asinh.png,linear.tif,linear.fits}; one step after another, time of every step in data/chain_NAME.txt
# Known beforehand: the telescope's aberrations (first solution of a reference patch, data/fast_moon4m.npz, made once), seeing of the two captures in cm.
# Everything else is measured from the raw frames.   at=68,-257: position of the target's grid in the stack (fixed by the first capture's reference frame).
set -e; cd "$(dirname "$0")/../.."; export PATH=$PATH:/usr/local/cuda/bin PYTHONPATH=scripts/fast; N=$1; REF=$2; FULL=$3; B=$4; A=$5; R0=$6; shift 6; read TA TB WIN < <(.venv/bin/python -c "import json; c = json.load(open('$REF')); print(*[q['tag'] for q in c['captures']], ','.join(str(v) for v in c['crop']))"); OPT=${*:-share=.4 rounds=2}; PY=".venv/bin/python -u"; T=data/chain_$N.txt; D=data/chain_$N; mkdir -p $D; touch $T          # started again after a stop: finished steps are skipped (their times stay in the list); delete the list to start afresh
step() { local n=$1; shift; grep -q "^$n " $T && return; L=$(date +%s); "$@" > $D/$n.log 2>&1 || { echo "STOPPED at $n, see $D/$n.log"; exit 1; }; echo "$n $(($(date +%s)-L)) s" | tee -a $T; }
step stack $PY -c "
import torch, stack
s = stack.Stack('$B'); s.build(); s.save('data/stack_moon${N}B.npz'); ref = (s.acc[:, 0, 1].sum(0)/s.acc[:, 0, 4].sum(0).clamp(min=1e-3)).cpu().numpy(); del s; torch.cuda.empty_cache()
s = stack.Stack('$A'); s.build(ref=ref); s.save('data/stack_moon${N}A.npz')"
step blurfit $PY scripts/fast/fitall.py ${N}B 0
step blurfit2 $PY scripts/fast/fitall.py ${N}A 0 sharp ${N}B
step whole $PY scripts/fast/whole.py $N ${N}B,${N}A
step register $PY scripts/fast/newtarget.py ${N}_ref ${TA}=$A ${TB}=$B --window $WIN --pix 0.1052
step reference $PY scripts/fast/refrun.py $REF $N $R0 4096
step windows $PY scripts/fast/mosaic.py $FULL data/state_$N.pt $N pic=data/scratch_s15/whole_$N.npz at=68,-257 area=102,304,1840,3332 size=192,192 extra=1 $OPT
step join $PY scripts/fast/moonfinal.py $N $N base=data/scratch_s15/whole_$N.npz at=68,-257
step finish $PY scripts/fast/finish.py data/scratch_s16/moon_$N.npz final_moon_full_$N budget=9 crop=0,0,1840,3332
awk '{t+=$2} END {printf "all steps: %d s = %.1f min\n", t, t/60}' $T
