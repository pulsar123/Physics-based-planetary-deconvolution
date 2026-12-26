# Change log

## 2026-12-26

### Added
- `aberr.py`: measures what is left of the telescope's aberrations (nm), of the seeing and of the motion from the ringing in the empty sky beside a
  planet's limb, with the same numbers for all colours, and takes it out of a solution. `edgering.py`, `limbsmooth.py` and `framepower.py` belong to it (edge drawing,
  geometry, writing). Simulated Saturn with a known error: errors found to about 2 nm, ringing in the sky 1.0 -> 0.2 %.
- `fade.py`: how a picture ends at the finest scales, set automatically. What the smoothing rule took away is put back from the frames up to the noise
  budget, and the final beam is the finest one whose edges do not ring. One solution serves several budgets at once (`render.py RUN 0.44,1`).
- Full-frame Moon from raw frames to picture in one script, `moonchain.sh` (28 min on an RTX 4060): `mosaic.py` and `patches.py` (286 small windows, each
  with its own wavefronts), `refrun.py` (reference piece), `joint.py` and `moonfinal.py` (joining, contrast from the power of the frames). Settings: `moon_ref.json`,
  `moon_full.json`.

### Changed
- `solve.py`, `fmfbd.py`: what one wavefront per frame cannot describe now counts as noise in the wavefront fit (`MODELERR=1`, new default; `0`: as before).
  Simulated Moon: agreement with the truth at 0.76" .81 -> .94.
- `render.py`: uses `fade.py` for planets (`FADE=1`, new default; `0`: as before). The smoothing rule is set for every budget separately and is as weak as the budget
  allows (`QUIET=0.6`).
- `finish.py`: also accepts the files of `moonfinal.py`.
- `cleanroom.sh`: brings `fade.py` along.
- README: new Saturn picture, its measurements, and the new steps.

### Saturn, first version -> this version (0.44 % noise)
- Better: ring edge 9.2 -> 8.5 px, right limb 18.9 -> 17.7 px, difference to the computed globe on the left 1.4 -> 1.2 %.
- Worse: depth of the Cassini division .67 -> .57 (right) and .67 -> .59 (left), waviness of the globe's outline .11 -> .13 px. The share of detail beyond the telescope's
  limit, which comes from the smoothing rule and not from the frames, rose from 0.01 to 2 %.
- The picture comes from the same solution of the raw frames as before (made without `MODELERR`), with `aberr.py` and the new `render.py`.

### Known problems
- Saturn looks painted: very sharp edges beside smooth areas.
- A dark ring about 1 % deep inside Saturn's right limb is not explained.
- Uranus and Neptune do not gain from `FADE=1` (Neptune gets a purple fringe); use `FADE=0`. `aberr.py` has not been tried on them.

## 2026-12-25

First version: solver, picture step, settings, README and Saturn example.
