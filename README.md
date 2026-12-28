# Physics based planetary deconvolution

Sharp images of planets from raw video frames, by modelling everything that blurs them.

![Saturn, this code](images/saturn_best.png)

*Saturn on 2026-11-20 with a 200 mm telescope, made by this code (version of 2026-12-28) from 95 000 raw frames, with
derotation and post-processing (`contrast ringing limb`). Non-linear brightness (asinh), with the optional fine grain, which is made by the computer. The dot at the lower right is a satellite.*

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
- **Meant to be general:** other planets, the Moon, other telescopes and cameras. Telescope scale, camera, exposure and the
  orientation of the planet are measured or calculated, not built in. Tested on real captures of two telescopes (200 mm Ritchey-Chrétien, 279 mm
  Schmidt-Cassegrain) and two cameras, and on simulated ones from 8 to 40 cm.

## Installation

You need:

- Linux or WSL2 with an NVIDIA GPU with 8 GB of memory. Developed on a laptop RTX 4060 under Ubuntu 26.04 (WSL2).
- The CUDA toolkit (for `nvcc`; used: 13.5) and a C++ compiler.
- Python (used: 3.14) with PyTorch (CUDA build), NumPy, SciPy, Astropy and OpenCV; Matplotlib for the plots.

Run these commands in the main folder of the repository. [`uv`](https://docs.astral.sh/uv/) is used here; `python3 -m venv` and `pip` work as well.

```bash
uv venv .venv
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy astropy opencv-python-headless matplotlib
export PATH=$PATH:/usr/local/cuda/bin
bash scripts/fast/build.sh
mkdir -p data/scratch_s15 data/scratch_s16 out/s15
```

### Use

Captures are raw frames, 8 to 16 bit, colour (Bayer) or mono: a SER file, a `.npy` file, or a folder of single frames. Exposure and times come from the
time stamps or the capture program's text file; what cannot be found is asked for. Always start the programs from the main folder, and run one at a
time (each uses the whole GPU).

```bash
# 1. settings file, camera, and the position of the target in every frame
.venv/bin/python scripts/fast/newtarget.py TARGET --planet jupiter --D 0.2794 --eps 0.34 TAG=CAPTURE
# 2. solve: wavefronts of all frames and the object, turned back to one moment (derotation); writes advice for the next night
.venv/bin/python scripts/fast/solve.py scripts/fast/TARGET.json RUN
# 3. planets: what is left of the telescope's aberrations, from the ringing beside the limb; refuses if it would not help
.venv/bin/python scripts/fast/aberr.py RUN RUN_c jupiter 2026-03-05T01:04:38
# 4. picture for a noise budget of 0.44 % (out/s15/) and the plot of its measured contrast (out/contrast_PICTURE_n0.44.png)
.venv/bin/python scripts/fast/render.py RUN_c 0.44 PICTURE
# 5. final files: asinh picture, linear TIFF and FITS
TARGET=jupiter .venv/bin/python scripts/fast/saturnfinal.py PICTURE
# 6. optional: report on telescope, air, mount, refraction and camera
.venv/bin/python scripts/fast/physics.py RUN scripts/fast/TARGET.json
# 7. optional: post-processing, with sliders in the browser (http://127.0.0.1:8765) or as a chain of steps
.venv/bin/python scripts/fast/post.py PICTURE gui
.venv/bin/python scripts/fast/post.py PICTURE contrast ringing color saturation:amount=1.5 name=NEW
```

`--D` is the aperture in m, `--eps` the central obstruction as a fraction of it. The image scale is measured on the planet's disk, or given with
`--pix` (arcsec per pixel). `--filter` names the filter of a mono camera. If the hot-pixel removal of the camera was off, add `--hotfilter off`.
Step 3 needs the name of the planet and the middle of the captures in UTC. It uses the computed outline of globe and rings (geometry only).

**Orientation for the derotation.** No satellite and no rings are needed. The program uses `--north ANGLE` if it is given, then the shape of the disk, rings
and shadows, then the motion of the planet's own detail between the frames. The rotation is used only if it predicts frames that were
not used better than a planet that stands still. If nothing shows, a message asks for `--north`.

**Measured contrast** (`contrast.py`, last output of step 4). For every size of detail in arcsec: the share of the true contrast that the picture
shows, the same for a plain stack and for a perfect telescope, and the real detail against the noise. The true contrast comes from the product of
two independent halves of the frames, in which the noise drops out. An error of the blur common to both halves cannot be seen this way.

**Post-processing** (`post.py`, step 7). Independent steps, each with an amount. Results: `out/post_NEW_*` with a recipe and a contrast plot before and after.

| Step | What it does |
|---|---|
| `contrast` | puts back contrast that the smoothing of the solver took away, only where real detail is clearly stronger than the noise |
| `ringing` | takes out leftover waves beside the outline. Cleans the sky; on the disk it does little |
| `limb` | rebuilds the brightness towards the limb from the scattering law and the geometry of the date; takes out wide bands along Saturn's limb. Only when asked for: on a simulated Saturn full of storms it did harm. Refuses where the law does not fit (Jupiter) |
| `color` | published colour of the planet (Mallama et al. 2017), or the camera's white from moonlight |
| `saturation` | stronger colours, brightness unchanged, colour noise kept at its level |
| `gamma`, `dither` | other brightness curve; fine grain. For the picture to look at only |

Without a list of steps, `contrast ringing` is used. The FITS file never contains colour, gamma or grain. The window opens on this computer only and
works for planets in three colours. Whole-frame Moon: `post.py moon NAME SETTINGS.json`.

Several captures of the same target can be given, each with its own tag. `cleanroom.sh` runs steps 2 and 4 without
network and with nothing but the raw frames in sight. The settings of the Saturn run are in `scripts/fast/saturn.json` (without derotation) and `saturn_turn.json` (with).

- **Grain (optional):** with `GRAIN=1` in front of step 4, a second picture `..._asinh_grain.png` is written. It has fine random grain, 1 % of full
  brightness in the bright areas and less in dark ones (any other number works too). An enlarged picture has no texture below the telescope's limit, and without grain it can look painted.
  The grain is made by the computer and carries no information. It is never added to the FITS and TIFF files.
- **Natural colours:** `white.py` measures the colour of moonlight in a Moon capture. Put its two numbers into the settings file as `"white"`.
- **Small planets with slow exposures** (Uranus, Neptune at 200 ms): add `--planet uranus --north ANGLE` in step 1. The
  blur is then calibrated on the known apparent size of the planet. Leave out step 3. The way the picture ends at the finest scales (`FADE=1`)
  did not help these two: use `FADE=0`.
- **Targets larger than the sensor** (Moon): `moonchain.py NAME [ref=data/fast_EARLIER.npz] TAG=CAPTURE ...` goes from the raw frames to the finished picture of
  the whole frame (27 min with `ref`, the telescope's aberrations from an earlier solution). It solves the frame in small windows, each with its own
  wavefronts. It needs 8-bit frames of a colour camera and λ/D between 4.4 and 8.3 pixels.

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
| Target | rotation of the globe during the captures, with the jets of Jupiter and Saturn; motion of satellites |

Not modelled: satellites and their shadows in front of the disk, and the field rotation of an alt-azimuth mount.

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

**This code, 0.44 % noise, post-processed**

![Saturn, this code](images/saturn_best.png)

*Both pictures are shown with the same non-linear brightness curve (asinh), colour reference (moonlight) and scale (0.053" per pixel; the BXT
picture was enlarged twice). The second one has the optional grain. The numbers below were measured without it.*

Measured on the linear green images, in camera pixels of 0.105". "Solver" is the picture of step 4, "post-processed" the one shown (`post.py PICTURE contrast ringing limb`).
The last column is a Saturn computed for that moment. It was used for checks only, never in the solution. The step `limb` uses the computed position of the
globe and a scattering law fitted to the picture, not the computed Saturn.

| | AS!4 + BXT | This code, solver | This code, post-processed | Computed Saturn |
|---|---|---|---|---|
| Depth of the Cassini division, right / left | .17 / .23 | **.54 / .53** | **.55 / .54** | .75 / .76 |
| Width of the ring edge | 13.0 px | **9.1 px** | **9.1 px** | 8.6 px |
| Width of the globe's limb, left / right (10-90 %) | 39.0 / 32.1 px | **30.1 / 17.7 px** | **30.2 / 19.3 px** | 27.1 / 15.4 px |
| Difference to the computed globe, left / right (rms) | 6.4 / 11.2 % | **1.2 / 1.8 %** | **1.6 / 2.0 %** | 0 |
| Bands near the limb, finer than 12 px, left / right (rms) | 1.37 / 1.30 % | **.54 / .54 %** | **.44 / .24 %** | 0 |
| Waviness of the outline, globe / rings (rms) | .14 / .89 px | **.13 / .15 px** | **.13 / .17 px** | |

To keep in mind:

- The two results do not start from the same data: this code used all four captures, BXT one of them.
- Post-processing weakens the bands near the limb. In return the right limb gets wider (19.3 against 17.7 px) and the globe is slightly further from the computed one.
- Against the version of 2026-12-26 (no derotation), the satellite is a point instead of a streak, and the limb in the solver's picture is a little sharper. The Cassini division is slightly less
  deep (.54 against .56) and the ring edge slightly wider (9.1 against 8.8 px).
- BXT needs about 30 seconds. This code needs about 30 minutes on the laptop GPU: 1 for the positions of the target, 27 for the solution, the rest for
  correction and picture. Without derotation the solution takes 18.4 minutes. The basics (telescope, seeing, vibration, camera, refraction) are the first minute of the solution.
- With Photoshop's Shake Reduction on top, BXT gets a darker Cassini division (.79 / 1.00) and a sharper ring edge (8.8 px) than this
  code, but with ripples next to the edges.

## Remaining challenges

- **Dark band inside Saturn's right limb** (about 1 % deep, 6-9 px from the edge, all colours and captures). About a fifth of it is a one-sided error of the blur, the rest is
  not explained. The step `limb` of `post.py` takes it out of the picture, not out of the solution.
- **Contrast of Saturn's finest detail.** Two checks disagree at 0.7": the power of the frames asks for about 1.4 times more contrast (`framepower.py`),
  the sky beside the limb for none. The picture above is without that factor. Its Cassini division is less deep than in the first version (.54 against .67).
- **Painted look.** Much weaker than before, now that edges are no sharper than the telescope allows. The grain hides the rest; it does not add detail.
- **Faint lines above Saturn's ring shadow** are at least partly ringing.
- **Faint glow and echo.** 1-3 % of extra light lies next to the outer edges of globe and rings, and the outermost edges are about 1 px too far out.
  Image and wavefronts have not fully converged there.
- **Slow exposures.** At 200 ms (Uranus, Neptune) the frames alone cannot fix the blur. It has to be calibrated on the planet's known size, so the
  round outline is partly put in. Both captures also show a one-sided tail of light of unknown origin.
  On simulated Neptune frames of 25 ms with a raised black level, the code finds blur and aberrations from the planet alone.
- **Moon.** Detail is reliable to about 0.7" (simulated Moon with known truth), not to the telescope's limit of 0.55". Below 1.0" the picture has about 80 % of
  the contrast of BXT followed by Shake Reduction, above that more.
- **Generality.** Two telescopes and cameras so far. Exposures of 60 ms and more make the finest detail too strong, and below about 20 photons per pixel contrast is lost.
  From a single focus position the sign of the spherical aberration can stay open.
- **Speed.** With derotation the solution takes 27 minutes for Saturn (95 000 frames) and 37 for Jupiter (11 500 frames, larger disk) on the laptop GPU.
- **Derotation.** On three minutes of Jupiter it hardly shows. On Saturn the rotation is recognised in green only; red and blue are solved without it.
- **Jupiter's limb.** A faint glow stays just outside one limb.
