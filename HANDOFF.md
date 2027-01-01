# HANDOFF: start here if you change the code

For people and for AI coding agents who want to make a branch. It holds what the code itself does not tell: where things are, which rules must not be broken, how to test, and what is still open.
Give it to your agent first ("Read HANDOFF.md, then ..."). State: 2027-01-01.

**Read in this order**
1. This file.
2. [README.md](README.md): installation, use, files, limits, and the commands for the terminal.
3. [paper/white_paper.pdf](paper/white_paper.pdf): **the white paper**, with the physics, the mathematics, the algorithms, the tests and every constant chosen by hand. Read the section that belongs to the part you change (table below).
4. The first lines (docstring) of the program you change. Every program has them. "FINDINGS", "Session 15" or "#109" in comments refer to laboratory notes that are not public.
5. The top of [CHANGELOG.md](CHANGELOG.md): what changed last, and why.

## What the program does

Raw video frames of a planet or the Moon go in, one sharp picture comes out. Nothing is stacked and sharpened: a physical model explains every single raw frame, and the picture is the one that fits all of them (multi-frame blind deconvolution).

    raw frame i = camera( color mosaic( distortion_i( object * blur_i ) ) ) + noise

Only the object is common to all frames. The main choice of the user is the noise allowed in the picture, in percent of its brightest place (default 0.44).

## Rules that must hold

1. **Only measured data in a result.** No trained network, no picture of the planet, no synthetic image and no older result may add anything. Numbers are allowed (size of the disk, direction of north, published overall color). `provenance.py` enforces this: once `guard()` is on, `solve.py` and `render.py` can read only the named raw captures, and cannot use the network, start programs or rename files. Do not weaken it. If a library needs such an action, let it happen before the guard is switched on.
2. **General and automatic.** No patch for one object, telescope or camera. Look for the physical cause and model it. A constant chosen by hand needs a reason beside it.
3. **Honest noise.** Even and odd frames are solved separately; the noise is half their difference. Never report noise measured on one smoothed picture.
4. **Test on simulated frames with known truth first**, then on real captures. Simulated data never enter a result.
5. **Never run out of memory.** Every stage asks `memory.py` what is free and works in portions (`portion`, `lots`, `plan`); a step that fails is repeated in smaller ones (`again`). Test with a large picture, for example 1300 x 1450 pixels.
6. **One process on the graphics card at a time.** `jobs.py` takes care of this for the application. Put related work into one process.
7. **No brightness cut off.** Every picture, shown or saved, takes its white from `show.fit()` or `show.white()`; `show.warn()` checks the written file. FITS files stay linear and are never scaled.
8. **Every picture says what kind of brightness it shows** (asinh, gamma, linear). The switch *Stretch* in the application chooses; new views have to follow it (`LIN()`, `EYE()`, `REDRAW` in `app.html`).
9. **The user's captures are never changed**, and nothing is sent out except the numbers of the bodies and the time, to JPL Horizons, for the places of satellites.

## Where things are

Everything runs from the main folder with `.venv/bin/python`. The programs are in `scripts/fast/`, three older modules (`ephem.py`, `mfbd.py`, `psfmodel.py`) in `scripts/`.

### From raw frames to the picture

| Step | Program | Writes |
|---|---|---|
| Settings, camera, place of the target in every frame | `newtarget.py` (`rawio`, `camera`, `orient`, `disksize`, `ringsize`, `transits`) | `scripts/fast/NAME.json`, `data/reg_TAG.npz` |
| Solution | `solve.py`, engine `fmfbd.py` | `data/fast_RUN.npz` |
| Satellites, started by `solve.py` | `beside.py`, `faint.py`, `satellites.py` | solutions of their own |
| Remaining aberrations | `aberr.py` (`edgering.py`) | `data/fast_RUN_c.npz` |
| Picture for a noise level | `render.py` (`image.py`, `fade.py`) | `out/s15/NAME_n0.44_*` |
| Finished picture | `saturnfinal.py` (all planets, in spite of its name) | `out/final_PLANET_NAME_n0.44_asinh.png` |
| Reports | `advise.py`, `physics.py`, `contrast.py` | `out/advice_*`, `out/physics_*`, `out/contrast_*` |
| Post-processing | `post.py`, sliders `gui.py`, output size `outsize.py` (`CAMPIX` in the finished files is the working grid; the camera's own scale is `RAWPIX`, read with `onefile.rawscale`), steps in `tone.py`, `detail.py`, `waves.py`, `halo.py`, `edgesoft.py`, `falloff.py` | `out/post_*` and a recipe |
| Result folder | `folder.py` | `results/` |
| Whole-frame Moon, all steps | `moonchain.py` (`stack`, `mosaic`, `patches`, `joint`, `moonfinal`, `finish`) | `out/final_moon_full_*` |

`solve.py` works in stages: `startup` (telescope and air from the fluctuations of the spectrum, global search), `learn` (a few hundred frames), `sample` (wavefronts drawn from their probability), `whole` (all frames, green), `colours` (red and blue).

### Physics, code and paper

| Physics | Code | White paper |
|---|---|---|
| Telescope, wavefront | `fmfbd.Optics` | 2.2 |
| Turbulence | `turb.py`, `fmfbd.py` | 2.3 |
| Change during the exposure | `Optics.exposed`, `airerror.py` | 2.4, 5.6 |
| Distortion by distant layers | `aniso.py` | 2.5 |
| Image motion, vibration | `motion.py` | 2.6 |
| Atmospheric refraction | `refraction.py` | 2.7 |
| Camera: photons, read noise, offset, clipping at 0, hot-pixel filter, white balance | `camera.py`, `detector.py`, `pixel.h` | 2.8 |
| Global search without the object | `speckle.py` | 4 |
| Object and wavefronts | `solve.py`, `exchange.py`, `image.py` | 5 |
| Noise budget, final picture | `render.py`, `fade.py` | 6 |
| Rotation of the planet, satellites | `derotate.py`, `transits.py`, `satellites.py` | 7.1 |
| The Moon | `moonchain.py`, `patches.py`, `joint.py` | 7.2, 9 |

New physics: give it a module of its own, measure its strength from the frames, add it to the forward model, and show on simulated frames that it is found when it is there and stays near zero when it is not.

### The application

`app.py` is a small web server for this computer only (Python standard library, no framework). Pages: `app.html` (tab Solve and all common parts), `tabs.js` (Captures, Orientation), `gallery.js` (Picture, Satellites), `report.js` (Report), `finish.html` (Finish, in a frame, served by `gui.py`).
`look.py` and `results.py` make the pictures without the graphics card. `jobs.py` runs programs apart from the application, with a queue (`data/queue.json`); each job has a folder in `data/jobs/`. Programs report their progress through `report.py`, which never influences a result. A new setting goes into `params.py`, and its field appears by itself.

### Code for the graphics card

PyTorch, plus CUDA kernels in `*.cu`, built by `build.sh` into `libfk.so`. Build again after every change of a `.cu` or `.h` file.

## How to test

There is no automatic test suite, and no capture comes with the repository. What has worked:

1. **Syntax and start:** `.venv/bin/python -m compileall -q scripts`, then open the application and every tab you touched. Look at the error console of the browser.
2. **Quick run** on a planet, 3 to 10 minutes: button *Quick test*, or `NMAX=600 POST=6 BURN=200` in front of `solve.py`. Then `render.py` and `saturnfinal.py`.
3. **Like a new user.** Some faults appear only on a fresh installation, because caches hide them. Clone into a new folder, and start with an empty home folder and no compiled files:
   `env -u PYTHONDONTWRITEBYTECODE HOME=/tmp/newhome PYTHONPYCACHEPREFIX=/tmp/newcache .venv/bin/python scripts/fast/solve.py ...`
4. **Nothing else went in:** `cleanroom.sh` runs the solver and the picture without network, with only the raw frames in sight.
5. **Same capture before and after the change:** compare noise, contrast by size (`out/contrast_*.csv`), ringing beside the limb, and the pictures at 100 % with the same brightness curve. The last digits differ between runs on different cards. A change that only makes a picture look sharper is not an improvement: check that both halves of the frames show the new detail (tab Picture, *Show*).

## Conventions

- Long lines, short names, few blank lines; comments follow the code after ten spaces and say why, not what. Keep to the style of the file you are in.
- Arrays are (y, x) with y downwards. Colors are in the order red, green, blue, with green as the reference. Settings use metres, milliseconds, and arcsec per pixel.
- 32-bit floats on the card in the solver, 64 bits where the picture is made.
- Text on the page: plain words and short sentences.
- Commit no captures, results, or settings with private paths. `.gitignore` covers `data/` and `out/`; the settings files that are in the repository are examples.
- Changed behaviour goes into `CHANGELOG.md`, and into `README.md` if users see it. If the method changes, say so in the pull request: the white paper then needs an update too (only its PDF is in the repository).

## State and open work

Everything described in the README works. It was tried on real captures of Jupiter, Saturn, Mars, Uranus, Neptune and the Moon, from telescopes of 130 to 600 mm. Only one graphics card was tested (RTX 4060 Laptop, 8 GB).

Open, roughly in order of use:
- **Faint glow beside sharp edges** (1-3 % just outside the limb and at the outer edges of Saturn's rings). Simulated frames show it too: picture and wavefronts have not fully converged along the slowest directions. More rounds alone do not help.
- **Targets that fill the sensor:** the start stage alone can find wrong aberrations. Until the cause is known, take the telescope from a planet of the same night (`turned.py`, `ref=` of `moonchain.py`).
- **Rotation test** (`Solve.sense`): on a one-minute Jupiter it said "does not show", although the raw frames show the rotation clearly. Forcing it gave slightly more contrast but a slightly worse fit. The cause is not known; a pattern fixed to the sensor is one guess.
- **The Moon** is reliable to about 0.7" with 200 mm, not quite to the limit of 0.55".
- **Slow exposures** of Uranus and Neptune need the known size of the disk.
- **Not modelled:** field rotation of alt-azimuth mounts, focus or dispersion corrector changed during a capture. The latter was left out on purpose: it would add much complexity for a case that should not occur.
- **Not tried on real captures:** Venus, Mercury, monochrome cameras, native Linux, other graphics cards. Reports are welcome.
- **Speed:** most of the time goes into the stage with all frames. A second graphics card is not used.
- **Missing for the paper:** an equal comparison with the usual processing for Saturn, a test that leaves out one piece of physics after the other, and other telescopes.

## Keep this file up to date

Change it in the same commit as the code when a program is added or renamed, a rule changes, or an open point is solved or found. Keep it short: what happened belongs in the changelog, what is true now belongs here.
