# Physics based planetary deconvolution

Sharp images of planets from raw video frames, by modelling everything that blurs them.

![Saturn, this code](images/saturn_best.png)

*Saturn on 2026-11-20 with a 200 mm telescope, made by this code (version of 2026-12-28) from 95 000 raw frames, with
derotation and post-processing (`contrast ringing limb`). Non-linear brightness (asinh), with the optional fine grain, which is made by the computer. The dot at the lower right is a satellite.*

![Saturn with Enceladus and Tethys](images/saturn_satellites.png)

*The same captures solved again on 2026-12-29, with both satellites followed on their calculated ways: Enceladus (magnitude 11.7) and Tethys (10.2). Prepared for looking at (`detail saturation:amount=1.5 ringing halo limb satellites:level=1`): contrast raised, and **both satellites shown much brighter than they are and nearly equal**
(Tethys 8 x; Enceladus, in truth 5 x fainter than Tethys, about 30 x). Enceladus is so faint that its yellow colour is not reliable. Non-linear brightness (asinh), without fine grain.*

## Purpose

Lucky-imaging programs stack the best frames and then sharpen the stack with an estimated blur. This code works on
the raw frames instead. It estimates the blur of every single frame from a physical model of the telescope, the air,
the mount and the camera, and solves for the one object that explains all frames at once (multi-frame blind
deconvolution).

- **Only one choice is left to the user:** how much noise the picture may have. 0.44 % of the peak brightness is a good value. A short capture at a very fine scale can look better with 0.7 %.
- **No invented detail.** There is no picture of the planet and no trained network in the solver. A guard
  (`provenance.py`) stops the program if it opens anything but the raw captures, and every result lists the files it was made from.
  Detail beyond the telescope's resolution limit can only come from the two rules of the image step (see below), not from the frames.
  `render.py` prints its share for every picture and keeps what the rules alone draw below 0.5 % (`BEYOND`).
- **Meant to be general:** other planets, the Moon, other telescopes and cameras. Telescope scale, camera, exposure and the
  orientation of the planet are measured or calculated, not built in. Tested on real captures of two telescopes (200 mm Ritchey-Chrétien, 279 mm
  Schmidt-Cassegrain) and two cameras, and on simulated ones from 8 to 40 cm.

## Supported hardware

| | Needed | Tested |
|---|---|---|
| GPU | NVIDIA, Turing generation (2018) or newer: GTX 16, RTX 20, 30, 40, 50 and the workstation cards of the same generations | **only an RTX 4060 Laptop (Ada, RTX 40)**. For the others it was only checked that the CUDA code compiles and that PyTorch supports them |
| GPU memory | 8 GB recommended. The program measures what is free, works in portions that fit, and moves frames that do not fit to main memory or disk. A step that fails all the same is repeated in smaller portions | 8 GB. With a limit of 5.2 GB a Jupiter run of 1000 frames passed. A small planet (Neptune, 600 frames) needed 1.9 GB. The post-processing window needs about 2.5 GB for Saturn |
| Main memory | 8 GB | 8 GB |
| Disk | 15 GB for the software (PyTorch 7 GB, CUDA toolkit 6 GB), plus the captures (95 000 frames of Saturn: 43 GB). Folders of single frames are converted once and then take the space twice; 16-bit captures get an 8-bit copy, half their size. Frames that fit nowhere else go to temporary files | |
| System | Linux on x86-64, or Windows 11 with WSL2 | Ubuntu 26.04 in WSL2. Native Linux should work but was not tried |

Not supported: GTX 10 and older (Pascal, Maxwell; dropped by CUDA 13 and by this PyTorch build), AMD and Intel GPUs, Apple computers, and computers
without a GPU. More GPU memory helps with long captures; a second GPU is not used.

## Installation

You need:

- An NVIDIA driver, version 580 or newer. With WSL2, install it in Windows only, never inside Linux.
- The [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) for `nvcc` (used: 13.5; for WSL2 choose the "WSL-Ubuntu" version, which has no driver).
- [`uv`](https://docs.astral.sh/uv/). It brings its own Python, so the version that comes with your Linux does not matter (Ubuntu 22.04 has 3.10, too old: 3.12 or newer is needed; used for the results: 3.14).
- A C++ compiler.

```bash
sudo apt install build-essential
```

Then, in the main folder of the repository:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
export PATH=$PATH:/usr/local/cuda/bin
bash scripts/fast/build.sh
mkdir -p data/scratch_s15 data/scratch_s16 out/s15
```

`uv venv` downloads Python 3.12 if it is missing. `source` makes the two `uv pip` lines install into it. Run them all in the main folder and
keep the name `.venv`, with the dot: the commands below use it. If they still report an old Python, `.venv` was made with it: make it again with `uv venv --clear --python 3.12 .venv`. (With the Python of the system instead, 3.12 or
newer, use `--python /usr/bin/python3`.) `build.sh` compiles for the GPU in the computer; for another one
set for example `CUDA_ARCH=sm_86`.

### The application

```bash
.venv/bin/python scripts/fast/app.py
```

Open `http://localhost:8765` in your browser. With WSL2 that is the browser of Windows; nothing has to be installed for it. Only the same computer can open the page, and nothing is sent anywhere.
The tabs, from left to right:

- **Captures** makes the settings file (step 1 below; the whole-frame Moon runs from here to its finished picture, 20 to 40 minutes). Choose the captures (or type a path; Windows paths work too); the page shows their mean picture, single frames, exposure, time and light level. Fill in the telescope and whether the picture is mirrored,
  press *Prepare*, and check the list of numbers that appears.
- **Orientation** draws the calculated planet over the mean picture: outline, night side, rings, shadow of the globe on the rings, north, and satellites. Turn it with the mouse until it fits, or let the page measure scale and axis;
  *Save* writes both to the settings file and keeps a copy of the old one in `data/settings_old/`. Only needed if something looks wrong, or if the program could not find north.
- **Solve** starts the steps 2 to 6 below with one button, and shows them while they run: every start of the global search with its misfit over time, all its parameters (start value and present value),
  the wavefront of the telescope, the blur of a few frames, and the picture so far. A line at the top says how many starts agree and whether the misfit is still falling. *Quick test* runs the solution with 600 frames, usually in 3 to 10 minutes.
- **Picture** compares finished pictures. A slider goes through the noise levels already calculated, all with the same brightness curve; more levels can be calculated from here. A divider lays two pictures over each other
  (for example with and without the last correction of the telescope, step 3), or a picture over the plain average of its frames. You can look at the two halves of the frames separately, and at their difference, which is the noise. Below: measured noise, finest edge, and the contrast kept for each size of detail.
  For the Moon, its last step (contrast) is done here.
- **Satellites** shows the whole sensor with every known satellite at its predicted place, and a list: magnitude, signal to noise, found or too faint, and the faintest magnitude that would have been seen. The search can be started from here
  (positions come from JPL Horizons). A satellite with a sharp picture of its own can be switched off and on in the finished pictures.
- **Finish** is the post-processing: sliders, and a divider with *before* on the left and *after* on the right.
- **Report** shows what the frames say about telescope, air, mount and camera, and what to change for the next recording. It also makes a result folder to keep or to give away: picture (PNG, TIFF, JPEG), linear data, the average of
  the frames beside the result, reports, and a text that explains the files (`folder.py`). An existing folder is never changed.

Every view of a picture has buttons for zoom, *Whole picture*, *100 %* and *Planet*; double click changes between the whole picture and 100 %. A run chosen in one tab is chosen in the others too.

A run goes on when the page or the application is closed; start the application again to watch it. What is running stands at the top of every tab, with a *Stop* button. Only one run at a time, and the sliders rest while it uses the graphics card; they keep their positions. The logs are in `data/jobs/`.
A run of the Moon that was stopped goes on where it was when it is started again with the same name and captures.
Every step also works in the terminal, as before:

### Use

Captures are raw frames, 8 to 16 bit, colour (Bayer) or mono: a SER file, a `.npy` file, a FITS cube, or a folder of single frames (PNG, TIFF, FITS). AVI and
other video files are not read. Always start the programs from the main folder, and run one at a time (each uses the whole GPU).
No captures come with this repository, see [Reproducing the results](#reproducing-the-results).

In the commands, replace the words in capitals: `TARGET` (name of the settings file), `TAG` (short name of a capture; **use a new one for every capture**), `CAPTURE` (your file or folder),
`RUN` (name of the solution), `PICTURE` (name of the picture).

```bash
# 1. settings file, camera, and the position of the target in every frame
.venv/bin/python scripts/fast/newtarget.py TARGET --planet jupiter --D 0.2794 --eps 0.34 --mirrored no TAG=CAPTURE
# 2. solve: wavefronts of all frames and the object, turned back to one moment (derotation); writes advice for the next night
.venv/bin/python scripts/fast/solve.py scripts/fast/TARGET.json RUN
#    then by itself: search for satellites on the whole sensor; those outside the planet's window get a solution of their own
# 3. large planets: what is left of the telescope's aberrations, from the ringing beside the limb; refuses if it would not help
.venv/bin/python scripts/fast/aberr.py RUN RUN_c jupiter 2026-03-05T01:04:38
# 4. picture for a noise budget of 0.44 % (out/s15/) and the plot of its measured contrast (out/contrast_PICTURE_n0.44.png)
.venv/bin/python scripts/fast/render.py RUN_c 0.44 PICTURE
# 5. final picture, non-linear brightness (asinh), PNG 16 bit (out/)
TARGET=jupiter .venv/bin/python scripts/fast/saturnfinal.py PICTURE
# 6. optional: report on telescope, air, mount, refraction and camera
.venv/bin/python scripts/fast/physics.py RUN scripts/fast/TARGET.json
# 7. optional: post-processing, with sliders in the browser or as a chain of steps
.venv/bin/python scripts/fast/post.py
.venv/bin/python scripts/fast/post.py PICTURE detail ringing halo color saturation:amount=2 name=NEW
```

Results: step 2 writes `data/fast_RUN.npz` and `out/advice_RUN.txt` (what to do better next time), step 4 `out/s15/PICTURE_n0.44_asinh.png` and the contrast plot, step 5 `out/final_jupiter_PICTURE_n0.44_asinh.png`,
step 6 `out/physics_RUN.md`. Without step 3, use `RUN` instead of `RUN_c` in step 4.

If step 2 is interrupted after its sampling stage, the same command with `RESUME=1` in front goes on from there (`data/state_RUN.pt`, removed when the run is complete).

Options of step 1:

| Option | Meaning |
|---|---|
| `--D`, `--eps` | aperture in m, and central obstruction as a fraction of it (0 for a refractor). Always needed |
| `--pix` | image scale in arcsec per pixel (206265 x pixel size / focal length). **Needed for Uranus, Neptune and the Moon.** For the other planets it is measured if it is left out: on the disk, for Saturn on the rings (`ringsize.py`). This first value can be wrong by 1-2 %, and that costs sharpness: watch for the warnings about the scale in the logs of step 2 and of `beside.py`. The globe is measured again on the sharp picture during step 2 |
| `--planet` | name of the planet; `--planet jupiter@2026-03-05T01:04:38` if the capture has no start time (UTC) |
| `--texp`, `--dt` | exposure and time between two frames in ms. Read from the capture program's text file (SharpCap, FireCapture; same name as the capture) and from the time stamps. Without a text file, give `--texp` |
| `--filter` | mono cameras: the filter (`L`, `R`, `IR685`, `CH4` ... or centre,width in nm) |
| `--mirrored yes` or `no` | **always needed with `--planet`**. `no`: Newton, or SCT and refractor without a diagonal. `yes`: an odd number of mirrors (SCT or refractor with a star diagonal), or a picture that was flipped. The frames cannot tell this safely |
| `--north` | rough direction of celestial north in the picture, degrees clockwise from up (0 up, 90 right, 180 down). **Only if the program asks for it.** 30 degrees are good enough, step 2 tunes it |
| `--hotfilter off` | the hot-pixel removal of the camera was off |

`newtarget.py --help` lists all of them. At the end, step 1 prints a short list, `PLEASE CHECK`: every number the result rests on, where it came from, and what looks odd. Text files beside a capture can be wrong.

Step 3 needs the name of the planet and the middle of the captures in UTC. It uses the computed outline of globe and rings (geometry only).

**Orientation for the derotation.** No satellite and no rings are needed. Step 1 finds the rough direction of the planet's north pole (`orient.py`): from the drift of the
planet's own detail (its speed must fit the known rotation), from the rings or the flattened disk (they give the axis exactly; then the motion only has to say which end is north, which works for captures of about a minute), and, if these are not clear, from bright satellites on the sensor (this asks JPL Horizons once,
sending only the bodies' numbers and the time). If nothing is clear and the planet turns enough to matter, the program stops and asks for `--north`. Step 2 then fine-tunes the
direction on frames that were not used for the picture, and warns if they prefer the opposite of `--mirrored`. The rotation is used only if it predicts those frames better than a planet that stands still.

**Measured contrast** (`contrast.py`, last output of step 4). For every size of detail in arcsec: the share of the true contrast that the picture
shows, the same for a plain stack and for a perfect telescope, and the real detail against the noise. The true contrast comes from the product of
two independent halves of the frames, in which the noise drops out. An error of the blur common to both halves cannot be seen this way.

**`out/s15/PICTURE_n0.44_fine.fits` is complete in itself.** It can be copied, renamed and opened on any computer: *Open a file from another folder* in the Finish tab, or `post.py FILE.fits`. Numbers (telescope, pixel scale, colours, orientation) are
header keywords; the arrays that the sliders need are further blocks of the file, because a header can only hold numbers and texts. The first block is the plain linear picture for every other program.
For pictures made before 2026-12-29: `.venv/bin/python scripts/fast/onefile.py out/s15/PICTURE_n0.44_fine.fits NEW.fits` (Moon: `onefile.py moon NAME SETTINGS.json NEW.fits`).

Finished pictures are PNG or JPEG. The FITS files in `out/s15/` and the statistics in `data/fast_RUN*.npz` are the solver's own linear data. Post-processing
reads them, so keep them.

Several captures of the same target can be given, each with its own tag. `cleanroom.sh` runs steps 2 and 4 without
network and with nothing but the raw frames in sight: `RENDER="0.44 PICTURE" bash scripts/fast/cleanroom.sh scripts/fast/TARGET.json RUN TAG` (without the contrast plot). The settings of the Saturn run are in `scripts/fast/saturn.json` (without derotation) and `saturn_turn.json` (with).

- **Grain (optional):** with `GRAIN=1` in front of step 4, a second picture `..._asinh_grain.png` is written. It has fine random grain, 1 % of full
  brightness in the bright areas and less in dark ones (any other number works too). An enlarged picture has no texture below the telescope's limit, and without grain it can look painted.
  The grain is made by the computer and carries no information.
- **Natural colours:** `white.py` measures the colour of moonlight in a Moon capture (only 8-bit captures of the SVBONY SV705C). Put its two numbers into the settings file as `"white"`.
- **Small planets with slow exposures** (Uranus, Neptune at 200 ms): add `--planet uranus --mirrored no --pix SCALE` in step 1 (and `--north ANGLE` if you know it). The
  blur is then calibrated on the known apparent size of the planet. Leave out step 3. The way the picture ends at the finest scales (`FADE=1`)
  did not help these two: write `FADE=0` in front of step 4.
- **Targets larger than the sensor** (Moon): `moonchain.py NAME --D 0.2 --eps 0.465 --pix 0.105 [ref=data/fast_EARLIER.npz] TAG=CAPTURE ...` (with your telescope's numbers) goes from the raw frames to the finished picture of
  the whole frame (about half an hour; less with `ref`, the telescope's aberrations from an earlier solution). It solves the frame in small windows, each with its own
  wavefronts. It needs 8-bit SER or `.npy` captures of a colour camera (at least 512 rows, 150 frames) and λ/D between 4.4 and 8.3 pixels.

## Post-processing

### The sliders

They are the Finish tab of the application. The same page opens on its own with:

```bash
.venv/bin/python scripts/fast/post.py            # choose the picture in the page
.venv/bin/python scripts/fast/post.py PICTURE    # open this one at once
```

Then open `http://localhost:8765` in the browser. (Until December 2026 there was a separate window as well; the page does all that it did.)

![The post-processing page](images/finish.png)

*The Finish tab with the Saturn above: before on the left, after on the right. Non-linear brightness (asinh).*

1. Choose a picture from the list, or a file under **Open a file from another folder**. The list has every picture of step 4 and everything saved here.
   A saved picture opens with its source and its slider positions, so you can go on where you stopped.
2. Move the sliders. The picture follows at once with a quick preview. When you stop, the exact picture replaces it after 1 to 6 seconds.
3. Enter a name, choose the file type and press **Save**. The picture and `..._recipe.json` (all settings) are written to `out/`. An existing file is only replaced after a question.

It works for planets in three colours. For the Moon use the Picture tab or the terminal (below).

| Control | Range, default | Meaning |
|---|---|---|
| **Contrast, all sizes** | 0-1.5, 1 | raises the contrast of clouds and belts on all sizes at once and darkens the middle tones, as published pictures do. 0: as it is. 1: about the contrast of the best amateur pictures and of Hubble's. 1.5: stronger still. Raised less where the noise is as strong as the detail; not raised on hard edges (limb, ring gaps), so they get no bright seams. Every colour gets the same factor. Only what both halves of the frames show is raised, tested for each direction, so noise lying on a strong belt stays low. Satellites in front of the planet and shadows get stronger too, without rings. A planet that the telescope hardly resolves (Uranus, Neptune with 200 mm) is left as it is |
| **Remove ringing** | 0-1, 1 | takes out faint waves that run beside the outline of globe and rings. Cleans the sky; on the disk it does little |
| **Remove rings around satellites** | 0-1, 1 | takes out the false dark or bright rings (ringing at the telescope's limit) around satellites, also in front of the planet, and around their shadows on it. The spot itself and all detail that is not a ring around it stay. Does nothing if no satellite is known |
| **Rebuild falloff at the limb** | 0-1, 0 | rebuilds how the globe gets darker towards its edge, from the law of light scattering and the position of Sun and Earth. Takes out wide false bands along Saturn's limb. Storms close to the limb can suffer. Where the wide correction does not hold (Jupiter), it only takes out a narrow bright rim just inside the sunlit limb, if there is one. Does nothing where the law does not fit the limb |
| **Width of the zone at the limb** | 0.4-3, 1 | how far in from the limb the rebuilding reaches. Wider if a band is left inside the limb, narrower if storms close to the limb suffer |
| **Soften the edge** | 0-2, 1 | makes the outline of the disk no sharper than its detail. The solver can place an outline against a dark sky much more sharply than it can show a cloud, which looks cut out. The width of the edge is measured at every place and only what is missing is blurred. 1: as wide as the smallest spots. Saturn's rings are left alone |
| **Color** (list) | published color of the planet | *As in the finished picture*: the colours of step 5. *Published color of the planet*: the planet gets the mean colour measured by astronomers. For Saturn, *globe and rings*: the mean of the corrections for the globe and for the B ring. *White balance over the averaged planet*: the average of the whole planet, rings included, becomes neutral grey. *White of the camera*: colours as in sunlight, from a measurement of moonlight; only if the settings file has `"white"` |
| **Saturation** | 0-5, 2 | how far the colours differ from the average colour of the planet (globe and rings). The average colour and the brightness stay exactly as they are. 0: one colour everywhere, 1: unchanged. Jupiter needs 2-3 to look like most published pictures |
| **Color noise allowed** | 0.1-2, 1 | how much colour noise may remain, compared with the finished picture. Lower: smoother colours. Matters most with strong saturation |
| **Brightness, evened out** (satellites) | 0-1, 0 | 0: satellites beside the planet have their measured ratios (contrast makes them all brighter by one factor). To the right they get brighter and their ratios smaller. 1: the brightest is just below white and the others come close (one of 1 % of its light is shown at 63 %). Each satellite is multiplied by one number; its picture is not bent. Grey if none was found |
| **Brightness** (list) | asinh curve | how brightness is shown. *Asinh curve*: lifts dark areas and keeps bright ones from burning out. *Gamma*: the usual power law |
| **Gamma** | 0.5-4, 2.2 | only with *Gamma*: shown brightness = brightness^(1/gamma). 1: linear, higher: dark areas brighter |
| **Grain, %** | 0-3, 0 | fine random grain made by the computer: full strength in the bright parts, less in darker ones, none on the sky. 1.6 suits a strongly enlarged Jupiter. Hides that an enlarged picture has no texture below the telescope's limit. Carries no information |
| **Grain size, px** | 0.3-1.5, 0.45 | width of the grains |
| **Compare** (above the picture) | off | divider in the picture: before on the left, after on the right. Drag it |
| **Hold: before** (above the picture) | | shows the picture without any step while held |
| **Whole picture**, **100 %** (above the picture) | | fits the picture into the page; one pixel of the picture on one pixel of the screen |
| **Undo** | | takes back the last change of a control (also Ctrl + Z) |
| **Reset sliders** | | all controls back to their defaults |
| File type | PNG 16 bit | PNG or TIFF with 16 bit (best for further editing), PNG 8 bit, JPEG 8 bit at quality 100. *And linear FITS*: also the data with linear brightness, after contrast, saturation and repairs. **For measuring**, use the file from before the post-processing, or set contrast to 0 and saturation to 1 |

- **One slider back to its default:** double click or right click on it. Arrow keys move the slider used last. Text too small or too large: Ctrl + and Ctrl - of the browser.
- **In the picture:** mouse wheel zooms, dragging moves, double click changes between the whole picture and 100 %. Keys: + and -, 0, 1, arrows.
- A note below a slider says when it has no effect on this picture, and why. The text below all sliders (*What the steps did*) says what every step did, with numbers.
- The steps run in this order: color, contrast, saturation, repairs, satellites, brightness, grain. So the repairs also clean what the first ones made visible.
- Contrast, color, saturation, satellites, brightness and grain are for the eye. Do not measure on such a picture.

### In the terminal

```bash
.venv/bin/python scripts/fast/post.py PICTURE color:to=average detail saturation:amount=2 ringing halo edge name=NEW image=jpg
.venv/bin/python scripts/fast/post.py moon NAME SETTINGS.json contrast name=NEW
```

The steps are those of the sliders: `detail` (contrast on all sizes, `amount` 0-1.5), `contrast` (only here: puts back contrast that the smoothing of the solver took away, from the frames; the honest step for measuring, and the only one of the two for the Moon), `ringing`, `halo` (rings around satellites), `limb`, `color` (`to=published`, `average`, `camera`, `start`), `saturation` (`amount`, `noise`), `satellites` (`boost`),
`gamma` (`value`), `dither` (`amount`, `size`). `halo:at=X/Y` also cleans around a place that you give, in px from the upper left corner (`X/Y+X/Y` for several), for a satellite or shadow that the program does not know.
`image` is `png16`, `tif16`, `png8` or `jpg`; `image=tif16+fits` also writes the linear data. Without a value: detail 1, saturation 2, satellites level 1, gamma 2.2, grain 0.8 %, and without a `color` step the planet gets its published colour (`color:to=start`: the colours of the finished picture).
The Moon's settings file is `scripts/fast/NAME_full.json`, written by `moonchain.py`. Besides picture and recipe, this writes a plot of the measured contrast before and after.

## Satellites

**Bright ones, anywhere on the sensor.** The planet is solved in a window around it. After every solution, `beside.py` searches the whole frames (synthetic tracking: the frames are added along every possible straight way, up to
0.4 arcsec per minute; signal/noise 8 in the sum, alike in both halves). It runs by itself in step 2 and needs no names or directions. A satellite outside the window is treated like this:

- With 2000 electrons per frame or more it gets a small window of its own, registered on itself. That removes its motion beside the planet and the wobble of the air at its place, which differs from the planet's.
- The fixed errors of the telescope (focus, coma, ...) are those that the planet has shown. Only the wavefront of every single frame is its own.
- Step 4 draws it with the same noise budget and stores it in the planet's `_fine.fits`. Step 5 and the post-processing put it at its place for the middle of the capture; the picture grows to include it. The sky between the
  windows is not solved; it is filled with the sky level at the edge of the planet's window. The *Detail* sliders do not act on such a satellite.
- Fainter ones are listed with place, speed and brightness, not drawn. `SATS=0` in front of steps 2 and 4 switches all this off.

Satellites in the shadow of their planet are known to be dark and are not looked for. If the planet is named and there is internet, the satellites get their names. The list is in `data/beside_RUN.json`.

**Faint ones.** Step 2 also finds satellites inside the window by itself (signal/noise 8). `faint.py` goes deeper: it looks only where the known satellites must be. After a run with derotation it starts by itself, too:

```bash
# near the planet, after a run with derotation; --wide also searches the whole sensor in the raw frames
.venv/bin/python scripts/fast/faint.py RUN --wide
# without derotation: whole sensor only
.venv/bin/python scripts/fast/faint.py RUN --settings scripts/fast/TARGET.json
```

- All frames are added along the predicted way of each satellite. Nothing has to be visible in a single frame. Signal/noise 5 in the sum, in both halves of the frames, counts as found.
- For every satellite the program prints its magnitude in the tables, the measured one, and the **limit**: the faintest satellite that would have been found at that place.
- It needs the internet once per capture: the places come from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). Only the satellite's number and the time are sent. The answers are kept in `data/moons_*.json`.
- It needs the direction of north: from the settings, from the derotation, or `--north ANGLE` (`--mirror` for a mirrored picture). With `--wide` it warns if another direction fits better. That happens when the telescope was turned over at the meridian.
- A bright satellite beside its predicted place shows an error of the capture computer's clock. `--clock SECONDS` corrects it.
- `--inject MAGNITUDE` tests the search: artificial moons are added to the data in memory and looked for. No picture is changed.

Results: a table, `out/faint_RUN.png` (every predicted place, in units of the noise) and `data/faint_RUN.json`.

## Reproducing the results

**The numbers and pictures below cannot be reproduced exactly from this repository alone**, because the raw captures (43 GB for Saturn) are not in it.
The method can be tried on any raw planetary capture. What it needs:

- **Raw frames.** No stacking, no colour conversion, no sharpening, no lossy compression. Colour cameras: save the Bayer mosaic (RAW8 or RAW16).
- **Short exposures**, 5 to 30 ms, and many frames: 10 000 or more for Jupiter or Saturn. A few captures of the same evening can be combined.
- **A fine enough scale:** here 3.6 and 5.2 camera pixels per λ/D in green light, which is a focal ratio of about 7 to 10 times the pixel size in µm. The whole-frame Moon needs 4.4 to 8.3 pixels.
- **The telescope's numbers:** aperture and central obstruction. Start times in UTC, for the derotation. Keep the capture program's text file.
- Camera's own hot-pixel removal: tell the program if it was off (`--hotfilter off`).

**Settings file.** `newtarget.py` writes `scripts/fast/TARGET.json`. The settings files that come with the code belong to the author's captures and are examples only. The main entries:

| Entry | Meaning |
|---|---|
| `telescope`: `D`, `eps`, `pix` (`band`) | aperture (m), obstruction, arcsec per pixel (centre and width of the filter, nm) |
| `crop` | part of the sensor that is used: first row, first column, rows, columns |
| `captures`: `tag`, `path`, `frames`, `bayer` | name, file, number of frames, colour pattern (`MMMM`: mono) |
| `captures`: `texp`, `dt`, `start`, `middle` | exposure and frame interval (ms), start in seconds of the UTC day, middle of the capture (UTC). Several captures of a planet all need `start` |
| `captures`: `cam`, or `setting`, `wb`, `wbs` | camera as measured on the frames, or gain setting and white-balance factors (SV705C) |
| `derotate`: `planet`, `utc`, `mirror`, `tilt`, `about` | derotation: mirrored (-1) or not (1), direction of the planet's north pole and how far it may be off (degrees; 0: exact, not tuned). Leave the entry out to switch it off |
| `disk`, `night` | small planets: computed size of the disk; numbers from another capture of the same night |
| `white` | colour of a white source in this camera: red/green, blue/green |
| `J`, `r0`, `extended` | wavefront modes per frame, first guess of the seeing (m), object larger than the sensor |

The solver draws random numbers with a fixed start. A different GPU, driver or PyTorch version still changes the last digits, and so the noise, a little.

**First test:** `NMAX=600 POST=6 BURN=200` in front of step 2 makes a short run of a few minutes on 600 frames. The picture will be poor, but every step is tried.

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
| Target | rotation of the globe during the captures, with the jets of Jupiter and Saturn; motion of satellites beside the planet and in front of it, and of their shadows on the globe |

**Satellites and shadows in front of the disk** move differently from the clouds under them. Step 1 calculates their ways (`transits.py`): places in space from JPL Horizons (asked once,
sending only the bodies' numbers and the time), the shadow from the line Sun - satellite and the shape of the globe. Step 2 follows each of them only if frames that were not used for the
picture agree better with that. How bright or dark they are comes from the frames alone.

A small bright satellite in front of the globe gets a faint dark ring (about 3-6 % of the globe's brightness), and a dark shadow a bright one: ringing at the telescope's resolution limit, not an effect
of the derotation (a solution from one minute without it shows the same ring). The step `halo` of the post-processing takes it out.

Not modelled: shadows of satellites on the rings, satellites behind the rings, and the field rotation of an alt-azimuth mount.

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
- **Generality.** Three telescopes and cameras so far. Exposures of 60 ms and more make the finest detail too strong, and below about 20 photons per pixel contrast is lost.
  From a single focus position the sign of the spherical aberration can stay open.
- **Speed.** With derotation the solution takes 27 minutes for Saturn (95 000 frames) and 37 for Jupiter (11 500 frames, larger disk) on the laptop GPU.
- **Derotation.** On three minutes of Jupiter the picture without derotation looks a little stronger in contrast. On simulated frames with known truth that extra contrast
  is not real: without derotation the blur comes out too large and the finest detail is boosted. With derotation the picture is nearer to the truth. On Saturn the rotation is recognised in green only; red and blue are solved without it.
- **Jupiter's limb.** A faint glow can stay just outside one limb. With the globe measured on the sharp picture it is about half as bright (simulation). A capture from a 600 mm telescope also shows a bright rim, about
  4 camera pixels wide, just inside the sunlit limb. Its cause is not known. The step `limb` takes it out of the picture, not out of the solution.

## Acknowledgements

All the coding was done by Claude, the AI model of Anthropic, working in Claude Code. Sergey Mashchenko directed and supervised the work and tested the results.

## License

[MIT](LICENSE)
