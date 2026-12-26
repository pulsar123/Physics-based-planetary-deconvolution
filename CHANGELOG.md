# Change log

## 2026-12-26, third version

### Changed
- Finding the basics is 7 times faster (Saturn, four captures: telescope aberrations and seeing 263 -> 38 s), with the same result. `speckle.py` runs all random starts of a
  capture in one batch, `solve.py` refines all candidates together and counts equal ones once, `turb.py` and `aniso.py` compute their tables on the GPU.
- New CUDA kernels: derivatives of the blur (`pk_jac` in `pupil.cu`) and a batched L-BFGS step (`lbfgs.cu`), equal to the old code to 3e-7. `FASTK=0` uses the old code.
- `solve.py` uses the CUDA kernels of `image.py` for its picture steps instead of code compiled at every start (`OLDPIC=1`: as before), and looks for the smoothing strength only near the
  last one.
- Whole Saturn solution: 22.7 -> 18.4 minutes (start 4.8 -> 1.1, learning and sampling 4.0 -> 2.9, red and blue 2.7 -> 2.3).

### Added
- Cameras with a raised black level: `solve.py` notices that the dark sky is not clipped at zero and reads its level. `newtarget.py --hotfilter off`: the hot-pixel removal of the
  camera was off. White-balance factors are read from SharpCap's text file.
- `rawio.py`: the position of a faint target is searched with both green pixels together, and once more near its neighbours in time when a frame disagrees with them.

### Saturn, previous version -> this version
- The same picture: solutions differ by 0.4 % rms, the two halves of the frames by 1.2 %. Aberrations agree to 2-5 nm. The finished
  pictures differ by 0.15 % rms, a third of the noise budget.
- The stage with all frames did not get faster (11.2 and 12.1 minutes in one run each); the GPU was already busy there.

## 2026-12-26, second version

### Added
- Grain for the eye, optional and off by default: `GRAIN=1 render.py ...` writes a second picture, `..._asinh_grain.png`, with fine random grain, 1 % of full brightness in the
  bright areas and less in dark ones (`show.dither`). FITS and TIFF files never contain it.
- `render.py` writes the non-linear picture to look at, `..._asinh.png` (16 bit).

### Changed
- `fade.py`, `render.py`: edges are drawn no sharper than the telescope allows. The final beam is widened until the smoothing rule alone adds at most 0.5 % of the detail
  finer than 50 px (`BEYOND=0.5`, new default; `BEYOND=inf`: as before). Very sharp edges beside smooth areas had made Saturn look painted.
- `cleanroom.sh`: brings `show.py` along.
- README: new Saturn picture (with grain) and its measurements.

### Saturn, previous version -> this version (0.44 % noise)
- Better: waviness of the outline .13 -> .11 px (globe) and .17 -> .16 px (rings); detail that comes from the smoothing rule instead of the frames 2.1 -> 0.5 %.
- Worse, as intended: ring edge 8.5 -> 8.8 px, right limb 17.7 -> 18.2 px, depth of the Cassini division .57 -> .56 (right) and .59 -> .57 (left).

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
