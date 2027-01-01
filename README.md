# Physics based planetary deconvolution

Turns raw video frames of a planet or the Moon into a sharp picture, by modelling everything that blurs them. It runs on an NVIDIA graphics card and is used through a page in your browser.

![Saturn with Enceladus and Tethys](images/saturn_satellites.png)

*Saturn with its satellites Enceladus and Tethys, 200 mm telescope. Non-linear brightness (asinh, a curve that lifts dark areas); contrast raised, and both satellites shown much brighter than they are.*

**Contents:** [What it does](#what-it-does) · [What you need](#what-you-need) · [Recording good captures](#recording-good-captures) · [Installation](#installation) · [Quick start](#quick-start) · [The application, tab by tab](#the-application-tab-by-tab) · [The sliders](#the-sliders-of-the-finish-tab) ·
[Your files](#where-your-files-are) · [How it works](#how-it-works) · [Example](#example-saturn) · [Limits](#known-limits) · [Problems](#if-something-goes-wrong) · [Terminal](#using-the-terminal) · [White paper](paper/white_paper.pdf) · [For developers](HANDOFF.md)

## What it does

The usual way is to stack the best frames and to sharpen the stack with an estimated blur. This program keeps the raw frames. It works out the blur of **every single frame** from a physical model of telescope, air, mount and camera,
and finds the one picture that explains all frames at once (multi-frame blind deconvolution).

**The picture**
- One main choice: how much noise the picture may have, in percent of its brightest place. The program goes as fine as that noise allows.
- No invented detail: no trained network, and no picture of the planet, takes part (one exception: at slow exposures of Uranus and Neptune the known size of the planet is used, see [Known limits](#known-limits)). Published values set only the overall color, in the Finish tab. The noise is measured honestly: two halves of the frames are solved separately, and what only one of them shows is noise.
- The rotation of the planet during the captures is taken out (derotation). Satellites and their shadows in front of the planet are followed on their own paths.
- Several captures of one evening can be combined.
- The Moon can be solved over the whole frame.

**Found out by itself**
- Focus error, collimation and other errors of the telescope, seeing, vibration, and colors spread by the air.
- Gain, noise and black level of the camera, image scale (Jupiter, Saturn, large Mars), and the direction of north.
- Satellites, on the whole sensor, even ones that no single frame shows.

**The application**
- Every step from choosing the captures to the finished folder, without typing commands.
- You can watch the solution while it runs.
- Post-processing with sliders and immediate preview: contrast, color, saturation, repairs, satellites, grain.
- A report that says what cost you sharpness, and what to change for the next recording.
- A result folder to keep or to give away, with an explanation of every file.

**Tried on real captures of** Jupiter, Saturn, Mars, Uranus, Neptune and the Moon, from telescopes of 130 to 600 mm and seven color cameras. Venus, Mercury and monochrome cameras are supported, but have not been tried on real captures.

## What you need

| | |
|---|---|
| Graphics card | NVIDIA, GTX 16, RTX 20 or newer, 8 GB of memory recommended. Only an RTX 4060 Laptop was tested. Smaller cards may work: the program measures the free memory and works in portions. **Not supported:** GTX 10 and older, AMD, Intel, Apple |
| System | Windows 11 with WSL2 (Linux inside Windows), tested with Ubuntu; or Linux on x86-64, which should work but was not tried |
| Main memory | 8 GB for Linux. WSL2 gives Linux half of the computer's memory unless you change it, so 16 GB in the computer |
| Disk | 15 GB for the software, plus your captures. Folders of single frames and 16-bit captures are converted once and take extra space |
| Your telescope | aperture, central obstruction, and whether the picture is mirrored |
| Your captures | **raw** frames: SER files (also FITS, `.npy`, or a folder of single frames). **AVI and other video, and frames already turned into color, cannot be used.** In SharpCap or FireCapture choose SER and RAW8 or RAW16. None come with this repository |

A run takes about 10 to 40 minutes on the laptop card, depending on the number of frames and the size of the planet. Internet is needed for the installation. Later it is used only to ask for the places of satellites, see [Satellites](#satellites).

## Recording good captures

- **Raw frames:** SER, FITS cube, `.npy`, or a folder of single PNG, TIFF or FITS frames, 8 to 16 bit. For a color camera save the raw Bayer frames (RAW8 or RAW16). No AVI or other video, no debayering, stacking or sharpening.
- **Many short exposures:** 5 to 30 ms, 10 000 frames or more for Jupiter and Saturn. A few thousand work too, with more noise or less detail.
- **Fine image scale:** best 4 to 6 pixels per λ/D (the page shows this number), which is a focal ratio of about 7.5 to 11 times the pixel size in µm (f/22 to f/32 for 2.9 µm pixels). Coarser captures, down to about 3 pixels, work too but lose some detail.
- **The whole-frame Moon** needs 4.4 to 8.3 pixels per λ/D (about 8.3 to 15 times), and SER or `.npy` files with 8-bit frames of a color camera, at least 150 frames of 512 rows.
- **Keep the text file** of the capture program (SharpCap, FireCapture) beside the capture, with the same name. The exposure is read from it, and with SharpCap the time too. SER files usually carry the time themselves. If none is found, enter the middle of the capture in the Captures tab.
- **Set the clock** of the computer. The time (UTC) is needed for rotation and satellites.
- Keep the whole planet in the frame. It may wander over the sensor.
- If you switched off the hot-pixel removal in the camera, say so under *Expert settings*.

## Installation

About half an hour, most of it downloads.

**1. Windows only: WSL2.** Skip this on Linux. Open PowerShell as administrator, run the line below, restart the computer, and open *Ubuntu* from the Start menu. It asks for a new user name and password.

```powershell
wsl --install
```

Everything that follows is typed in this Ubuntu window. To paste into it, click the right mouse button or press Ctrl+Shift+V.

**2. Graphics driver**, version 580 or newer, from [NVIDIA](https://www.nvidia.com/drivers). **With WSL2 install it in Windows, never inside Ubuntu.** To check, run this in the Linux window. It must show your card:

```bash
nvidia-smi
```

**3. Basic tools.** `sudo` asks for your Ubuntu password; nothing is shown while you type it.

```bash
sudo apt update && sudo apt install -y build-essential git curl
```

**4. CUDA toolkit** (the compiler `nvcc`). Open [NVIDIA's download page](https://developer.nvidia.com/cuda-downloads), choose *Linux*, *x86_64*, then **WSL-Ubuntu** (or your Linux), and *deb (network)*. Run the commands of the box *CUDA Toolkit Installer*. Leave out the driver commands below it. Version 13.5 was used here.

**5. [uv](https://docs.astral.sh/uv/)**, which installs Python and its packages. Close the window afterwards and open a new one, so that it is found.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**6. This program.** Press the green button *Code* at the top of this page on GitHub and copy the HTTPS address. Then, with your address in place of `ADDRESS`:

```bash
git clone ADDRESS planets
```

```bash
cd planets
```

Keep the program inside Linux (your home folder), not under `/mnt/c`, which is much slower. This concerns the program only: your captures can stay on a Windows drive.

**7. Python packages** (about 3 GB to download):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

**8. Compile the part for the graphics card.** The last line must begin with `built`:

```bash
bash scripts/fast/build.sh
```

**To check the installation** (it must print `True`):

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

**To update later**, press *Quit* in the application, then run this in the main folder. Your captures, settings and results stay:

```bash
git pull
source .venv/bin/activate
uv pip install -r requirements.txt
bash scripts/fast/build.sh
```

## Quick start

Open the Ubuntu (Linux) window, go to the main folder of the program, and start the application. Leave the window open while you use it. (λ/D, which the page mentions, is the smallest detail a telescope can show: about 0.55″ for 200 mm.)

```bash
cd ~/planets
.venv/bin/python scripts/fast/app.py
```

Open **http://localhost:8765** in your browser. With WSL2 that is your normal browser in Windows. Then:

1. **Captures:** the list first shows the program's own folder. Type or paste the folder of your captures, for example `D:\Jupiter`, into the field above it and press Enter. Click a capture. Choose the planet (or *Moon, whole frame*), say whether the picture is mirrored, enter aperture and obstruction, and press *Prepare* (about a minute).
2. **Check the list of numbers** that appears: aperture, obstruction, image scale, exposure, mirrored or not, direction of north. The result rests on them. Lines marked as odd need your attention. If something is wrong, the *Orientation* tab shows the calculated planet over your picture.
3. **Solve:** press *Quick test* first if this is a new telescope or camera. It usually takes 3 to 10 minutes and shows a rough picture in green light on the same tab, only to see whether the settings are right. Then press *Start full run*. If the program asks whether to replace the solution of the quick test, answer *OK*.
4. **Finish:** move the sliders until you like the picture, and press *Save*.
5. **Report:** read what to change next time, and press *Make the folder* to get everything in one place.

To end the application, press *Quit* in the page. A run goes on without it; start the application again to watch it. Keep the Ubuntu window open until the run has ended, and switch off the sleep mode of the computer meanwhile.

## The application, tab by tab

What is running stands at the top of every tab, with a *Stop* button. A planet run that is stopped begins again from the start; a Moon run goes on where it was. One run at a time: each needs the whole graphics card, so the sliders of the Finish tab rest meanwhile and keep their positions. A run started while another one is busy waits in a queue.

**Stretch**, the switch at the top right, sets how all pictures on all tabs are shown. On (the default): a non-linear curve (asinh) that lifts dark parts, so that limb, shadows and rings are seen. Off: linear brightness, with the contrast that the camera recorded. Solutions and finished files do not change, but the Finish tab saves what it shows. The text below each picture names the kind of brightness. Your choice is remembered.

Only your own computer can open the page. Nothing is sent anywhere, except the questions about satellites described [below](#satellites).

### Captures

Choose one or more captures of one target from one night. The page shows their mean picture, single frames, exposure, time, camera and light level, and warns if they do not fit together.

- **Is the picture mirrored?** *No* for a Newton, or for a Schmidt-Cassegrain or refractor without a diagonal. *Yes* for an odd number of mirrors (a Schmidt-Cassegrain or refractor with a star diagonal), or if the picture was flipped. The frames cannot tell this safely. A test: compare with a planetarium program. If the picture only has to be turned to match, the answer is *No*; if it must be flipped, *Yes*.
- **Obstruction** is the diameter of the secondary mirror divided by the aperture: 0 for a refractor, about 0.34 for a Schmidt-Cassegrain.
- **Image scale** can stay empty for Jupiter and Saturn, and for Mars when it is large and almost fully lit (with a 200 mm telescope: a disk above about 8.5″): it is measured. Enter it for a small Mars, Venus, Mercury, Uranus, Neptune and the Moon: 206 × pixel size in µm / focal length in mm, Barlow included.
- **Filter** is needed only for a camera without color filters.
- *Used before* fills in a telescope from earlier settings. *Expert settings* holds what is rarely needed, such as exposure (if no text file tells it), a window on the sensor (*Draw it* with the mouse), the direction of north, or a *faster capture of the same night*, which helps with the slow exposures of Uranus and Neptune.

*Prepare* measures the camera and the position of the target in every frame, and writes a settings file. For the **Moon** the button starts the whole way to the finished picture instead (20 to 40 minutes). To continue a stopped Moon run, start it again with the same name and captures.

#### Batch: many captures, a result from each

Choose the captures (*+ all captures here* takes a whole folder), select *Batch: a result from each* at the top of the form, and press *Start the batch*. Every capture then goes by itself from the raw frames to the finished picture and the report, one after the other, also when the page is closed.

- One form is used for all: same planet, telescope, camera position and mirroring. The date and time come from each capture. For another planet or telescope, start a second batch: it joins the queue.
- A batch does not stop for the check of the numbers. Prepare one of the captures alone first, and look at them.
- Noise level and expert settings are taken from the *Solve* tab.
- If a capture fails, the batch goes on with the next one. *Waiting* in the *Solve* tab shows what is still to come; the cross takes a run off the list. *Stop* ends only the present run, and the next one starts. After a power cut press *Go on with the queue* there.
- Captures of the same target from one night usually give more *together* than one by one, because more frames mean less noise. A batch is for different nights, for comparing captures, or for a series in time.

### Orientation

![Orientation tab](images/tab_orientation.png)

The calculated outline, night side, rings, north and satellites, drawn over the mean picture. Drag the *N* until it fits, or press *Measure scale and axis on the picture*, then save. You need this tab only if something looks wrong or the program asks for the direction.

### Solve

![Solve tab](images/tab_solve.png)

*Start full run* does everything up to the finished picture and the report. If something is running already, the button reads *Add to the queue*. While it works you see:

- **Goodness of fit**, with three views. *Global search*: every random start is a falling line; many lines ending at the same lowest level mean a reliable solution. *A few frames* and *All frames*: the later rounds, one line for each half of the frames; they fall, then stay level with small ups and downs.
  A sentence at the top sums it up. "A clear minimum for 0 of 4 captures" is not an error: the raw frames then decide between the candidates.
- **Parameters:** the numbers shared by all frames (errors of the telescope, seeing), with start value and present value.
- **Wavefront of the telescope**, the **blur of single frames**, and the **picture so far**.

**Noise allowed in the picture** is the main choice. 0.44 % of the brightest place is a good value; a short capture at a very fine scale can look better with 0.7 %. Several values, separated by commas, give several pictures.

### Picture

![Picture tab](images/tab_picture.png)

Look at finished pictures and compare them. A divider lays one over another, or over the plain average of the frames. Under *Show* you find the two halves of the frames, and their difference, which is the noise. Below are the measured noise and the contrast kept for each size of detail.
More noise levels can be calculated here without solving again. For the Moon, the last step (contrast) is here.

### Satellites

![Satellites tab](images/tab_satellites.png)

The whole sensor, with every known satellite at its predicted place, and a list: magnitude, signal to noise, found or too faint, and the faintest magnitude that would have been seen.

- After every full run the whole frames are searched automatically: they are added up along every possible path, so a satellite need not be visible in any single frame.
- A bright enough satellite outside the planet's window gets a sharp picture of its own and is put at its place. You can switch it off here. Fainter ones are listed only.
- Known satellites are also looked for at their predicted places, which goes deeper. Their places come from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). Only the numbers of the bodies and the time are sent; *Prepare* asks there too. Without internet everything else works, but a satellite or shadow that crosses the planet is then blurred.
- If all satellites sit beside their places, the clock of the capture computer was wrong. Enter by how many seconds it was slow (negative if it was fast) and search again.

### Finish

![Finish tab](images/finish.png)

*Before on the left, after on the right.*

Post-processing with sliders, for planets taken in color. The picture follows at once with a preview, and the exact one replaces it after a few seconds. *Compare* shows the divider, *Hold: before* the original while you press it. *Save* writes the picture and the slider positions; choose it in the list later to go on where you stopped. *Undo* takes back the last change, *Reset sliders* all of them.
You can also open a `_fine.fits` or `_linear_before_post.fits` file that somebody gave you. All sliders are explained [below](#the-sliders-of-the-finish-tab).

### Report

- **What to change for the next recording**, most rewarding first, with what each fault cost: focus, collimation, dispersion corrector, exposure, focal length, camera settings.
- **What the frames say** about telescope, air, mount and camera.
- **Result folder:** picture (PNG, TIFF, JPEG), linear data (FITS), average of the frames beside the result, reports, and a text that explains the files, with your own remarks at the top. An existing folder is never changed.
- For the Moon this tab makes only the result folder.

### In every picture

The mouse wheel zooms, dragging moves, double click changes between the whole picture and 100 %. Keys: `+` `-` `0` (whole) `1` (100 %) and arrows. For larger text use Ctrl and + in the browser.

## The sliders of the Finish tab

The default positions are a good start. Double click on a slider sets it back.

| Control | Range, default | What it does |
|---|---|---|
| **Contrast, all sizes** | 0-1.5, 1 | raises the contrast of clouds and belts on all sizes at once and darkens the middle tones. 1 is about the contrast of the best amateur pictures. Only what both halves of the frames show is raised, so noise stays low |
| **Color** | published color of the planet | *Published color of the planet* (Saturn: *globe and rings*): the mean color measured by astronomers. *Colors of the finished picture:* no change. *White balance over the averaged planet:* the average becomes grey. *White of the camera:* colors as in sunlight, only if your settings file has a measured white |
| **Saturation** | 0-5, 2 | difference from the planet's average color. 1: unchanged. Jupiter needs 2-3 to look like most published pictures |
| **Color noise allowed** | 0.1-2, 1 | lower: smoother colors |
| **Remove ringing** | 0-1, 1 | takes out faint waves beside the outline of globe and rings |
| **Remove rings around satellites** | 0-1, 1 | takes out false rings around satellites close to the planet or in front of it, and around their shadows |
| **Rebuild falloff at the limb** | 0-1, 0 | rebuilds how the globe gets darker towards its edge, from the law of light scattering. Takes out false bands along the limb. Storms close to it can suffer |
| **Width of the zone at the limb** | 0.4-3, 1 | how far in from the limb the rebuilding reaches |
| **Soften the edge** | 0-2, 1 | makes the outline no sharper than the detail inside, so that the disk does not look cut out |
| **Brightness, evened out** (satellites) | 0-1, 0 | 0: true ratios between the satellites. To the right: brighter and more alike |
| **Brightness** | asinh curve | *Asinh curve:* lifts dark areas, keeps bright ones from burning out. *Linear:* no stretch; saved files end in `gamma1`. For strictly linear brightness also set *Contrast* to 0, because it darkens the middle tones. *Gamma:* the usual power law, with a slider of its own (0.5-4, 2.2) |
| **Grain, %** and **Grain size, px** | 0-3, 0 and 0.3-1.5, 0.45 | fine random grain, made by the computer. Hides that an enlarged picture has no texture below the telescope's limit. Carries no information; try 1.6 for a large Jupiter |
| **Picture size** | as solved | *As solved* is the size that suits the telescope (see below). *Percent of the raw image scale:* pixels per arcsec compared with the raw frames; 200 gives two pixels for each pixel of the camera, in each direction. *Choose the size of a pixel:* arcsec per pixel, for example to match another picture. *Choose width and height:* one number is enough, the other follows. With both, the planet is never stretched or cut: the rest is filled with sky. At most 40 million pixels |
| **File type** | PNG 16 bit | PNG or TIFF with 16 bit, PNG or JPEG with 8 bit. *And linear FITS* also saves the data with linear brightness |

**Size as solved:** the program works on a grid on which the telescope's resolution limit spans about 5 pixels, whatever the camera, and draws planets twice as fine (the Moon is not doubled). The line below the choice shows how many percent of the raw scale that is, often 200 to 500 %, so 200 % can be a smaller picture than *As solved*. The window holds the planet and a margin for the spread light. Another size changes neither the solution nor the colors, and a larger picture shows no more detail. The linear FITS file saved with the picture gets the same size. For the Moon the same choice is in the *Picture* tab.

No color is cut off at white: if saturation or contrast push a color beyond the range of the file, the whole picture is made a little darker, and the line below the picture says by how much.

A note below a slider says when it has no effect on this picture. *What the steps did*, below the sliders, lists every step with numbers. These steps are for the eye: **for measuring, use the file from before the post-processing.**

## Where your files are

Everything stays in the main folder of the program. `RUN` is the name you gave to the run.

| Place | What |
|---|---|
| `out/final_PLANET_RUN_n0.44_asinh.png` | finished picture, before the Finish tab (Moon: `final_moon_full_RUN_asinh.png`) |
| `out/post_NAME_n0.44_asinh.png` | pictures saved in the Finish tab, with `..._recipe.json` (slider positions) |
| `out/s15/RUN_n0.44_fine.fits` | linear picture with all that the sliders need. Complete in itself: it can be copied and opened on another computer |
| `out/advice_RUN.txt`, `out/physics_RUN.md` | the reports |
| `scripts/fast/NAME.json` | settings files. Those that come with the program belong to the author's captures and are examples |
| `data/` | solutions (`fast_RUN.npz`, needed by the later steps), positions, logs (`jobs/`) |
| `results/` | the result folders. If your capture lies inside the program folder, the result folder is made beside it instead. The *Report* tab shows the place under *Where*, and you can change it there |

Your captures are only read, never changed. With WSL2 you find the main folder in the Windows Explorer under *Linux*, *Ubuntu*, *home*, then your user name and `planets`. Or type `explorer.exe out` in the main folder to open the pictures. After *Save* in the Finish tab, *Copy this path* gives the place of the file.

## How it works

The physics, the equations and the numerical methods, with references and two worked examples (Saturn and the Moon), are in the white paper: **[paper/white_paper.pdf](paper/white_paper.pdf)**. In short:

1. **Prepare:** measure the camera, the position of the target in every frame, scale and orientation.
2. **Global search:** aberrations of the telescope and seeing, from many random starts at once. The picture need not be known for this.
3. **Solution:** wavefront of every frame and the picture, in turns, first on some frames, then on all; separately for two halves of the frames. Green first, then red and blue.
4. **Picture:** on a grid finer than the camera's, with two rules: light is never negative, and neighbouring slopes are alike except at edges. On a turning globe the finest scales are also damped a little where the noise is stronger than the detail expected there. As much detail as the allowed noise permits is then put back from the frames.

A guard stops the solver and the renderer if they open anything but the raw captures and their own data; it does not cover the remaining-aberrations step, the post-processing and the Moon. The Moon's brightness on large scales (above about 11″), its outer border and its color come from the sharpened stack of the same frames. Detail finer than the telescope's limit can only come from the two rules, not from the frames; its share is measured and kept small.

<details>
<summary><b>Physical effects in the model</b></summary>

| Where | Effect |
|---|---|
| Telescope | diffraction by the real pupil (aperture and central obstruction) over each color band; fixed aberrations (focus, astigmatism, coma, trefoil, spherical and higher), measured from the frames; what is left of them (a few nm) from the ringing beside a planet's limb |
| Air | wavefront of every frame in 54 to 104 (depending on the aperture) statistically independent modes (Karhunen-Loève modes of von Kármán turbulence on the real pupil), smooth in time |
| Air | finer turbulence that these modes leave out, as a computed correction |
| Air | turbulence that changes during the exposure or differs across the target (partially coherent pupil) |
| Air | different wavefronts in different directions: large targets are solved in small windows, each with its own wavefronts |
| Air | image distortion by a distant layer, different at every point of the target |
| Air | refraction that spreads the colors inside each color band (what the dispersion corrector leaves) |
| Mount | image motion and vibration within the exposure; the frequencies are measured |
| Camera | photon noise, gain, read noise with a tail of noisier reads, black level, clipping at zero, white-balance factors, 8-bit rounding |
| Camera | the hot-pixel filter inside the camera, which changes about 15 % of all pixels |
| Camera | Bayer mosaic and pixel size: every raw pixel is used where it is, without color interpolation |
| Target | rotation of the globe during the captures, with the jets of Jupiter and Saturn; motion of satellites beside the planet and in front of it, and of their shadows on the globe |

Not in the model: shadows of satellites on the rings, satellites behind the rings, and field rotation (see [Known limits](#known-limits)).

</details>

## Example: Saturn

The same evening, a 200 mm telescope. Above: one capture, the best 25 % of 25 000 frames stacked with AutoStakkert!4 and sharpened with BlurXTerminator. Below: this program, all four captures (95 000 frames), post-processed: contrast restored, waves beside edges removed, falloff at the limb rebuilt from the law of light scattering (up to 5 %), and artificial grain (about 1 %).

![Saturn, AutoStakkert!4 and BlurXTerminator](images/saturn_as4_bxt.png)

![Saturn, this program](images/saturn_best.png)

*Same non-linear brightness curve (asinh), color reference and scale.* The Cassini division is more than twice as deep, and the edges of rings and globe are sharper. The comparison is not quite equal: this program used more frames, and took about 30 minutes instead of about 30 seconds.

## Known limits

- **Slow exposures** (Uranus and Neptune at 200 ms): the frames alone cannot fix the blur. It is calibrated on the planet's known size, so the round outline is partly put in.
- **Above 60 ms** the finest detail comes out too strong; below about 20 photons per pixel and frame contrast is lost.
- **Faint bands or a faint glow** (about 1-3 %) can remain just inside or outside the limb of a planet and at the outer edges of Saturn's rings.
- **Strongly enlarged pictures** can look painted, because there is no real texture below the telescope's limit. Grain hides this but adds no information.
- **Moon:** detail is reliable to about 0.7" with a 200 mm telescope, not quite to its limit of 0.55".
- **One focus position** cannot tell to which side the focus was off. The advice says so and tells you how to find out.
- **Alt-azimuth mounts:** the field rotation is not modelled. Keep captures short.
- **A second graphics card** is not used.
- The last digits of a result, and so its noise, differ a little between graphics cards and versions.

## If something goes wrong

| What you see | What to do |
|---|---|
| `wsl --install` reports that virtualization is off | switch on virtualization (Intel VT-x or AMD SVM) in the BIOS/UEFI of the computer |
| `D:\...: no such folder` | the drive was probably plugged in after Ubuntu had started. Quit the application, run `wsl --shutdown` in PowerShell, open Ubuntu and start again |
| `nvidia-smi` does not show the card | driver missing or too old. With WSL2 install it in Windows, then run `wsl --shutdown` in PowerShell and open Ubuntu again |
| `nvcc not found` | the CUDA toolkit (step 4) is missing, or is not in `/usr/local/cuda/bin`; then add its folder to `PATH` |
| `torch.cuda.is_available()` prints `False` | driver older than 580, or PyTorch was installed without the address in step 7 |
| `uv: command not found` | open a new terminal window |
| An old Python is reported | make the environment again: `uv venv --clear --python 3.12 .venv`, then repeat step 7 |
| `Port 8765 is in use` | the application is probably running already: open the page. Or start it with another number: `app.py 8766` |
| The page does not open in Windows | use `http://localhost:8765`, not `https`; the Ubuntu window must stay open |
| *Prepare* asks for the direction of north | give a rough one under *Expert settings*, *Direction of celestial north*; 30 degrees are good enough |
| The picture looks doubled or has a wrong outline | wrong scale, orientation or mirroring: check the *Orientation* tab, prepare again |
| A color is flat in the brightest parts of the picture | that color was overexposed in the capture. The *Captures* tab warns about it. Lower the gain or the exposure next time; the lost light cannot be brought back |
| A run failed | the reason stands at the top of the *Solve* tab, the details under *Log* and in `data/jobs/` |

## Using the terminal

Every step also works without the page. Start the programs from the main folder, one at a time.

<details>
<summary><b>Commands from raw frames to the picture</b></summary>

Replace the words in capitals: `SETTINGS` (name of the settings), `TAG` (short name of a capture, a new one for each), `CAPTURE` (file or folder), `RUN` (name of the solution), `PICTURE` (name of the picture).

```bash
# 1. settings file, camera, and the position of the target in every frame
.venv/bin/python scripts/fast/newtarget.py SETTINGS --planet jupiter --D 0.2794 --eps 0.34 --mirrored no TAG=CAPTURE
# 2. solution, search for satellites, and advice for the next night
.venv/bin/python scripts/fast/solve.py scripts/fast/SETTINGS.json RUN
# 3. remaining aberrations, from the ringing beside the limb (planet and middle of the captures in UTC); not for Uranus and Neptune
.venv/bin/python scripts/fast/aberr.py RUN RUN_c jupiter 2026-03-05T01:04:38
# 4. picture for a noise of 0.44 %; use RUN instead of RUN_c if step 3 was left out or refused
.venv/bin/python scripts/fast/render.py RUN_c 0.44 PICTURE
# 5. finished picture in out/ (here TARGET= stays as it is written; put your planet behind it)
TARGET=jupiter .venv/bin/python scripts/fast/saturnfinal.py PICTURE
# 6. report
.venv/bin/python scripts/fast/physics.py RUN scripts/fast/SETTINGS.json
# 7. post-processing as a chain of steps
.venv/bin/python scripts/fast/post.py PICTURE detail ringing halo edge saturation:amount=2 name=NEW image=tif16
```

Many captures, a result from each. Put your folder and telescope into the first lines; `N` becomes the name of settings and result:

```bash
PY=.venv/bin/python; PLANET=jupiter
for F in /mnt/d/Jupiter/*.ser; do
  N=$(basename "$F" .ser | tr -c 'A-Za-z0-9\n' _); S=scripts/fast/$N.json
  $PY scripts/fast/newtarget.py $N --planet $PLANET --D 0.2794 --eps 0.34 --mirrored no "$N=$F" || continue
  $PY scripts/fast/solve.py $S $N || continue
  UTC=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['derotate']['utc'])" $S)
  $PY scripts/fast/aberr.py $N ${N}_c $PLANET $UTC && L=${N}_c || L=$N
  $PY scripts/fast/render.py $L 0.44 $N && TARGET=$PLANET $PY scripts/fast/saturnfinal.py $N && $PY scripts/fast/physics.py $N $S
done
```

- Here `--D` is in **metres**. `newtarget.py --help` lists all options.
- `NMAX=600 POST=6 BURN=200` in front of step 2 makes a quick test. `RESUME=1` continues a run that was interrupted after its sampling stage. `SATS=0` in front of steps 2 and 4 leaves the satellites out. `FADE=0` in front of step 4 is better for Uranus and Neptune at slow exposures.
- Steps of `post.py`: `detail` (contrast on all sizes), `contrast` (puts back only what the smoothing took away; for the Moon and for measuring), `ringing`, `halo`, `limb`, `edge`, `color:to=published|average|camera|start`, `saturation`, `satellites`, `gamma`, `dither` (grain), `size` (`size:percent=200`, `size:pixel=0.05`, `size:width=1920` or `size:width=1920,height=1080`; without it: as solved).
- `faint.py RUN --wide` searches for faint satellites on the whole sensor; `--inject MAGNITUDE` tests the search with artificial moons.
- Whole-frame Moon: `moonchain.py NAME --D 0.2 --eps 0.465 --pix 0.105 TAG=CAPTURE`, then `post.py moon NAME scripts/fast/NAME_full.json contrast name=NEW`. If you recorded a planet with the same telescope on the same night, use its telescope: the Moon alone can give wrong aberrations. `turned.py data/fast_PLANET.npz ANGLE data/fast_NAME.npz data/fast_TEL.npz` takes the aberrations from the planet and the seeing from a first Moon run `NAME`; ANGLE is how far celestial north moved clockwise in the picture from the planet to the Moon (0 if the camera was not turned). Then run `moonchain.py NEW` with `ref=data/fast_TEL.npz` added.
- `cleanroom.sh` runs steps 2 and 4 without network and with nothing but the raw frames in sight, as a proof that nothing else went in.

The first lines of every program describe it. "FINDINGS" in the comments means laboratory notes that are not part of this repository.

</details>

<details>
<summary><b>Main entries of a settings file</b></summary>

| Entry | Meaning |
|---|---|
| `telescope`: `D`, `eps`, `pix` (`band`) | aperture (m), obstruction, arcsec per pixel (centre and width of the filter, nm) |
| `crop` | part of the sensor that is used: first row, first column, rows, columns |
| `captures`: `tag`, `path`, `frames`, `bayer` | name, file, number of frames, color pattern (`MMMM`: mono) |
| `captures`: `texp`, `dt`, `start`, `middle` | exposure and frame interval (ms), start in seconds of the UTC day, middle of the capture (UTC). Several captures of a planet all need `start` |
| `captures`: `cam`, or `setting`, `wb`, `wbs` | camera as measured on the frames, or gain setting and white-balance factors (SV705C) |
| `derotate`: `planet`, `utc`, `mirror`, `tilt`, `about` | derotation: mirrored (-1) or not (1), direction of the planet's north pole and how far it may be off (degrees; 0: exact, not tuned). Leave the entry out to switch it off |
| `disk`, `night` | small planets: computed size of the disk; numbers from another capture of the same night |
| `white` | color of a white source in this camera: red/green, blue/green |
| `J`, `r0`, `extended` | wavefront modes per frame, first guess of the seeing (m), object larger than the sensor |

</details>

Changes between versions: [CHANGELOG.md](CHANGELOG.md). To change the program, also with an AI coding agent, start with [HANDOFF.md](HANDOFF.md).

## Acknowledgements

All the coding was done by Claude, the AI model of Anthropic, working in Claude Code. Sergey Mashchenko directed and supervised the work and tested the results.

## License

[MIT](LICENSE)
