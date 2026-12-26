# Physics based planetary deconvolution

Sharp images of planets from raw video frames, by modelling everything that blurs them.

![Saturn, this code](images/saturn_best.png)

*Saturn on 2026-11-20 with a 200 mm telescope, made by this code from 95 000 raw frames. Non-linear brightness (asinh), with the optional fine
grain (`GRAIN=1`), which is made by the computer.*

## Purpose

Lucky-imaging programs stack the best frames and then sharpen the stack with an estimated blur. This code works on
the raw frames instead. It estimates the blur of every single frame from a physical model of the telescope, the air,
the mount and the camera, and solves for the one object that explains all frames at once (multi-frame blind
deconvolution).

- **Only one choice is left to the user:** how much noise the picture may have. 0.44 % of the peak brightness is a good value.
- **No invented detail.** There is no picture of the planet and no trained network in the solver. A guard
  (`provenance.py`) stops the program if it opens anything but the raw captures, and every result lists the files it was made from.
  Detail beyond the telescope's resolution limit can only come from the two rules of the image step (see below), not from the frames.
  `render.py` prints its share for every picture and keeps what the rules alone draw below 0.5 % (`BEYOND`).
- **Meant to be general:** other planets, the Moon, other telescopes and cameras. So far it has been tested on one
  night, one telescope and one camera only.

## Installation

You need:

- Linux or WSL2 with an NVIDIA GPU with 8 GB of memory. Developed on a laptop RTX 4060 under Ubuntu 26.04 (WSL2).
- The CUDA toolkit (for `nvcc`; used: 13.5) and a C++ compiler.
- Python (used: 3.14) with PyTorch (CUDA build), NumPy, SciPy, Astropy and OpenCV.

Run these commands in the main folder of the repository. [`uv`](https://docs.astral.sh/uv/) is used here; `python3 -m venv` and `pip` work as well.

```bash
uv venv .venv
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy astropy opencv-python-headless
export PATH=$PATH:/usr/local/cuda/bin
bash scripts/fast/build.sh
mkdir -p data/scratch_s15 data/scratch_s16 out/s15
```

### Use

Captures are 8-bit raw Bayer frames: a SER file, or a folder of single PNG or TIFF frames, with the settings file
written by SharpCap next to them. Always start the programs from the main folder, and run one at a time (each fills the GPU).

```bash
# 1. settings file, and the position of the target in every frame
.venv/bin/python scripts/fast/newtarget.py TARGET --D 0.2 --eps 0.465 --pix 0.1054 TAG=CAPTURE
# 2. solve: wavefronts of all frames and the object
.venv/bin/python scripts/fast/solve.py scripts/fast/TARGET.json RUN
# 3. planets: measure what is left of the telescope's aberrations from the ringing beside the limb, and take it out
.venv/bin/python scripts/fast/aberr.py RUN RUN_c saturn 2026-11-21T01:06:00
# 4. picture for a noise budget of 0.44 %, written to out/s15/
.venv/bin/python scripts/fast/render.py RUN_c 0.44 PICTURE
```

`solve.py` reads the camera's dark level from the frames, also when a raised black level keeps the dark sky above zero (better for faint planets).
If the hot-pixel removal of the camera was off, add `--hotfilter off` to the first command.

The picture to look at is `PICTURE_n0.44_asinh.png` (16 bit, non-linear brightness). The FITS and TIFF files are linear.

`--D` is the aperture in m, `--eps` the central obstruction as a fraction of it, `--pix` the image scale in arcsec per pixel.
Step 3 needs the name of the planet and the middle of the captures in UTC. It uses the computed outline of globe and rings (geometry only) to fit 16 numbers of the blur. It has been tried on Saturn only; without it, give RUN to step 4.
Several captures of the same target can be given, each with its own tag. `cleanroom.sh` runs steps 2 and 4 without
network and with nothing but the raw frames in sight. The settings of the Saturn run are in `scripts/fast/saturn.json`.

- **Grain (optional):** with `GRAIN=1` in front of step 4, a second picture `..._asinh_grain.png` is written. It has fine random grain, 1 % of full
  brightness in the bright areas and less in dark ones (any other number works too). An enlarged picture has no texture below the telescope's limit, and without grain it can look painted.
  The grain is made by the computer and carries no information. It is never added to the FITS and TIFF files.
- **Natural colours:** `white.py` measures the colour of moonlight in a Moon capture. Put its two numbers into the settings file as `"white"`.
- **Small planets with slow exposures** (Uranus, Neptune at 200 ms): add `--planet uranus --north ANGLE` in step 1. The
  blur is then calibrated on the known apparent size of the planet. Leave out step 3. The way the picture ends at the finest scales (`FADE=1`)
  did not help these two: use `FADE=0`.
- **Targets larger than the sensor** (Moon): `moonchain.sh` goes from the raw frames to the finished picture of the whole frame. It solves the
  frame in 286 small windows, each with its own wavefronts, and starts from the picture of the stack. It needs the telescope's aberrations from an
  earlier solution of one piece (`newtarget.py --window y0,x0,H,W`, then `solve.py`). `moon_ref.json` and `moon_full.json` are the settings of the one
  data set it was written for.

The first lines of every program describe what it does and its options. "FINDINGS" in the comments refers to
laboratory notes that are not part of this repository. Changes between versions: [CHANGELOG.md](CHANGELOG.md).

## Physical effects modelled

| Where | Effect |
|---|---|
| Telescope | diffraction by the real pupil (aperture and central obstruction) over each colour band; fixed aberrations (focus, astigmatism, coma, trefoil, spherical and higher), measured from the frames; what is left of them (a few nm) from the ringing beside a planet's limb |
| Air | wavefront of every frame in 54 statistically independent modes (Karhunen-Loève modes of von Kármán turbulence on the real pupil), smooth in time |
| Air | finer turbulence that these modes leave out, as a computed correction |
| Air | turbulence that changes during the exposure or differs across the target (partially coherent pupil) |
| Air | different wavefronts in different directions: large targets are solved in small windows, each with its own wavefronts |
| Air | image distortion by a distant layer, different at every point of the target |
| Air | refraction that spreads the colours inside each colour band (what the dispersion corrector leaves) |
| Mount | image motion and 16 Hz vibration within the exposure |
| Camera | photon noise, gain, read noise with a tail of noisier reads, black level, clipping at zero, white-balance factors, 8-bit rounding |
| Camera | the hot-pixel filter inside the camera, which changes about 15 % of all pixels |
| Camera | Bayer mosaic and pixel size: every raw pixel is used where it is, without colour interpolation |

Not modelled: the rotation of the planet during the captures.

## Numerical methods and tricks

- **Exact compression.** All that a frame says about its blur fits into about 2600 numbers and one matrix shared by all frames.
  A wavefront is then fitted without touching an image, in a few microseconds per frame and step.
- **Start without knowing the object.** The spectrum of one frame divided by the mean spectrum does not contain the object.
  The statistics of these ratios give the aberrations and the seeing, by a global search from many random starts, all of them in one batch on the GPU.
- **Draws instead of best fits.** Best-fit wavefronts absorb noise and make the object soft. Wavefronts, distortions and motion are
  drawn from their probability instead (Hamiltonian Monte Carlo inside a stochastic EM iteration).
- **Accelerated convergence.** Image and blur trade sharpness very slowly. The expected speed of each such direction is known, and
  its step is lengthened accordingly.
- **Exact pixel likelihood.** Clipped pixels and pixels changed by the hot-pixel filter count as what they are, not as measured values.
- **Image step (ADMM).** Red, green and blue are solved together on a grid twice as fine as the camera's. Two rules only: light is never
  negative, and neighbouring *slopes* are similar except at edges.
- **Weak smoothing, then back to the frames** (`fade.py`). The rule is as weak as the noise budget allows, at its weakest what lets one half of the frames
  predict the other half best. What it took away is then put back from the frames, frequency by frequency, until the budget is full.
- **Edges no sharper than the rest** (`fade.py`). The smoothing rule can draw an edge finer than the telescope resolves, while texture that fine is
  missing. Such a picture looks painted. The final beam is therefore widened until the rule alone adds at most 0.5 % of the fine detail.
- **Ringing removed by its cause** (`aberr.py`). A leftover aberration of a few nm repeats every sharp edge as faint lines beside it. Its pattern is known
  from physics for every colour. 16 numbers, the same for all colours, are fitted in the empty sky beside the limb.
- **Model error counts as noise.** What one wavefront per frame cannot describe is measured by scale and added to the noise of the wavefront fit.
- **Honest noise.** Two independent halves of the frames go through the whole solution. Their difference gives the noise.
- **CUDA kernels** for the pupil transform and its derivatives, the wavefront fit (batched L-BFGS), the distortion (Kaiser-Bessel interpolation), the pixel likelihood, the image step and the
  stacking. All in one process and in single precision where the error was measured to be harmless.

## Success case: Saturn

Four captures of one evening (7.5 to 30 ms, 95 000 frames) with a 200 mm f/8 Ritchey-Chrétien telescope and an SVBONY SV705C camera.
The comparison is the usual way: the best 25 % of one capture (20 ms, 25 000 frames) stacked with AutoStakkert!4, then BlurXTerminator (BXT)
with its PSF size set to 8 px by hand.

**AutoStakkert!4 + BlurXTerminator**

![Saturn, AutoStakkert!4 and BlurXTerminator](images/saturn_as4_bxt.png)

**This code, 0.44 % noise**

![Saturn, this code](images/saturn_best.png)

*Both pictures are shown with the same non-linear brightness curve (asinh), colour reference (moonlight) and scale (0.053" per pixel; the BXT
picture was enlarged twice). The second one has the optional grain. The numbers below were measured without it.*

Measured on the linear green images, in camera pixels of 0.105". The last column is a Saturn computed for that moment. It was used for checks only, never in the solution.

| | AS!4 + BXT | This code | Computed Saturn |
|---|---|---|---|
| Depth of the Cassini division, right / left | .17 / .23 | **.56 / .57** | .75 / .76 |
| Width of the ring edge | 13.0 px | **8.8 px** | 8.6 px |
| Width of the globe's limb, left / right (10-90 %) | 39.0 / 32.1 px | **31.4 / 18.2 px** | 27.1 / 15.4 px |
| Difference to the computed globe, left / right (rms) | 6.4 / 11.2 % | **1.3 / 1.8 %** | 0 |
| Waviness of the outline, globe / rings (rms) | .14 / .89 px | **.11 / .16 px** | |

To keep in mind:

- The two results do not start from the same data: this code used all four captures, BXT one of them.
- BXT needs about 30 seconds. This code needs about 21 minutes on the laptop GPU: 1 for the positions of the target, 18.4 for the solution, the rest for
  correction and picture. The basics (telescope, seeing, vibration, camera, refraction) are the first minute of the solution.
- With Photoshop's Shake Reduction on top, BXT gets a darker Cassini division (.79 / 1.00) and a sharper ring edge (8.8 px) than this
  code, but with ripples next to the edges.

## Remaining challenges

- **Contrast of Saturn's finest detail.** Two checks disagree at 0.7": the power of the frames asks for about 1.4 times more contrast (`framepower.py`),
  the sky beside the limb for none. The picture above is without that factor. Its Cassini division is less deep than in the first version (.56 against .67).
- **Painted look.** Much weaker than before, now that edges are no sharper than the telescope allows. The grain hides the rest; it does not add detail.
- **Dark ring inside the right limb** of Saturn, about 1 % deep. It is not an error of the telescope; the cause is unknown. Faint lines above the ring shadow
  are at least partly ringing.
- **Faint glow and echo.** 1-3 % of extra light lies next to the outer edges of globe and rings, and the outermost edges are about 1 px too far out.
  Image and wavefronts have not fully converged there.
- **Slow exposures.** At 200 ms (Uranus, Neptune) the frames alone cannot fix the blur. It has to be calibrated on the planet's known size, so the
  round outline is partly put in. Both captures also show a one-sided tail of light of unknown origin.
  On simulated Neptune frames of 25 ms with a raised black level, the code finds blur and aberrations from the planet alone.
- **Moon.** Detail is reliable to about 0.7" (simulated Moon with known truth), not to the telescope's limit of 0.55". Below 1.0" the picture has about 80 % of
  the contrast of BXT followed by Shake Reduction, above that more.
- **Generality.** Only one night, telescope and camera so far. Other cameras need their own noise numbers and hot-pixel rule, and only 8-bit raw frames can be read.
- **Speed.** The stage with all frames takes 12.1 of the 18.4 minutes. The GPU is fully busy there: only fewer rounds or a cheaper wavefront transform would shorten it.
- **Memory.** About 95 000 frames of Saturn fill the 8 GB of the GPU. More have to be thinned out (`NMAX`).
- **Rotation of the planet** is not modelled. Saturn turns by about 15° during the four captures. Its bands hardly show it, Jupiter and Mars would.
