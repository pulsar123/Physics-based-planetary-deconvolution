# Change log

## 2027-01-01

### Added
- **Switch *Stretch*** at the top of the application: off shows all pictures with linear brightness, from the raw frames to the finished picture, also while a run goes on. The *Finish* tab has *Linear, no stretch* as a brightness curve.
- **Picture size by choice:** in the *Finish* tab (for the Moon in the *Picture* tab) and in the terminal (`size`), as a percentage of the raw image scale (200 %: twice as many pixels per arcsec), as the size of a pixel in arcsec, or as width and height. The default stays: as solved. New module `outsize.py`. Finished files now also hold the scale of the raw frames (`RAWPIX`).
- **Warning about overexposed captures, color by color**, also when the camera or the capture program stopped counting below the upper limit of the file. In the *Captures* tab and in the list of numbers to check.
- `HANDOFF.md`: where things are, rules, tests and open work, for people and AI agents who want to change the program.

### Fixed
- **Colors cut off at white.** White was set from all colors together, so a strong color, mostly red, could go beyond it on up to 1 % of the disk. White now always lies above the brightest place of every color, in every picture shown or saved. The picture can be a few percent darker than before; where only a few small spots are far brighter than the rest, as on the Moon, these spots are compressed instead; the Finish tab says by how much. Every saved picture is checked, and a warning is given if something is cut off after all.
- Result folders from linear pictures are described as linear.

## 2026-12-31

### Added
- **Batch mode** in the application: with two or more captures chosen, the *Captures* tab offers *Batch: a result from each*, from the raw frames to the finished picture and the report. *+ all captures here* takes a whole folder.
- **Queue:** a run started while another one is busy waits for its turn (list *Waiting* in the *Solve* tab). The next run starts by itself, also when the page or the application is closed, and also after a run that failed.
- README: a loop for the terminal that does the same.
- `turned.py`: the telescope's aberrations as a planet showed them, turned by the angle of the camera, for a Moon recorded on the same night (`ref=` of `moonchain.py`).

### Fixed
- **Quick test stopped with "provenance guard: a result must not use the network, start other programs or rename files (os.rename)"** on a new installation, for planets with satellites. Python stores the compiled form of a module when it is first imported, and renames a file to do so; the guard took that for a forbidden action. The guard now switches this storing off for the programs it watches. What it forbids is unchanged.
- **The contrast plot was missing on a new installation** ("no contrast plot: ... subprocess.Popen"): matplotlib asks another program for the list of fonts when it is used for the first time. This now happens before the guard is switched on.
- `cleanroom.sh` stopped at the start because program files were missing in the room. It now finds the files itself, from what the programs import, and keeps the advice for the next night as well.

### Changed
- White paper: the Moon solved again with the telescope found from Saturn, turned by the angle of the camera. It fits the raw frames better than both searches on the Moon alone; the inconsistency named before is explained. New table of the comparison; all numbers and pictures of the Moon renewed.
- White paper: Claude is the first author, Sergey Mashchenko the second, as supervisor.
- White paper corrected after an independent review: post-processing described (new section 6.5), what the Moon takes from the stack and the size of its contrast factor, the spectral prior for turning globes, the definition of the noise, the different aberrations found on the Moon and on Saturn, tables of the solutions and of all constants chosen by hand, 17 more references, and more careful claims.
- README: the same disclosures in short.

## 2026-12-30, eleventh part: white paper

### Added
- `paper/white_paper.pdf`: the physics, the mathematics and the algorithms of the program, with tests, Saturn and the Moon as examples, and references. It replaces the section on numerical methods in the README.

### Changed
- README corrected after a second independent reading: where results are put, when the image scale must be typed in, what to do with AVI files, more help for problems, advice on recording placed earlier.

### Fixed
- **Captures** tab: the hint beside the image scale says for Venus, Mercury and Mars when it cannot be measured on the target.

## 2026-12-30, tenth part: first full-size test of the application

### Changed
- New README: the application and its features first, new installation steps, help for common problems. Terminal commands and methods are shorter and folded.
- `build.sh` makes the folders the programs need, and finds the CUDA compiler in its usual place without a change of `PATH`.

### Fixed
- The pixel size of Player One cameras named after planets (Uranus-C, Neptune-C, Neptune-C II, Mars-C, Saturn-C) is known now, so f-ratio and focus error in mm appear in the reports.
- Reports show the plain name of the camera, without maker and temperature.
- **Captures** tab: the numbers to check come into view when the settings are ready.
- **Report** tab: another place chosen for a result folder is remembered only for captures from the same folder. Before, it was used for every later target.

## 2026-12-30, ninth part: the application after an independent review

### Added
- What is running stands at the top of every tab, with a *Stop* button, also after the page was loaded again.
- **Picture** tab: a picture can be laid over the plain average of its frames.
- All pictures have buttons for zoom, whole picture, 100 % and planet, and can be moved with the keys.
- **Finish** tab: *Undo*, a filter for the list of pictures, and a note below a slider that has no effect on this picture.
- **Captures** tab: a field for the path (Windows paths too), and warnings for captures of different targets, nights or cameras.
- The address of the page remembers the tab.

### Changed
- Larger text, larger still on big screens. Buttons and messages that matter stay visible in small windows.
- The sliders of the Finish tab keep their positions while a run uses the graphics card. The page asks before it drops sliders or an orientation that were not saved.
- A run chosen in one tab is chosen in the others too.

### Fixed
- A failed or stopped run showed the finished picture of a later run of the same name, and did not say at which step it had ended.
- **Picture** tab: the views of half the frames were moved and had another size when satellites had windows of their own.
- The list of pictures to compare offered some that could not be compared.

## 2026-12-30, eighth part: wandering planets, real colors

### Added
- **A planet that wanders over the sensor** (no or poor tracking): the search for satellites works on a canvas as large as the sky that was seen, and the window of a satellite goes along with it. Tested with a Jupiter that drifted by 986 pixels.

### Changed
- **The planet's own published color is now the default of the post-processing**, in the Finish tab and in `post.py`. `color:to=start` gives the colors of the finished picture. Saved results open as they were saved.
- The blind search for satellites goes much deeper: it no longer drops everything below 50 electrons per frame. With planted moons in that Jupiter capture, all of magnitude 12.5 are found (before: about 9.4 was the limit).
- Grain follows the brightness, so it fades towards the shaded edge of a planet.
- Satellites get a picture of their own from 500 electrons per frame on (before: 2000).

### Fixed
- The light of a bright satellite was measured in a circle that was too small for small telescopes.
- False spots at the rim of the searched sky.
- A Moon run from scratch stopped at the pieces of the frame, because the solver had removed a file they need.

## 2026-12-30, seventh part: Moon and reports in the application, one place for the sliders

### Added
- The whole-frame **Moon** runs from the Captures tab, from the raw frames to the finished picture; its last step (contrast) is in the Picture tab. A stopped run is continued.
- Tab **Report**: physics, advice for the next recording, and a **result folder** to keep or to give away (`folder.py`, also in the terminal).
- The Finish page opens a finished FITS file from any folder.

### Changed
- `post.py` without steps opens the page with the sliders in the browser. `moonchain.py` refuses to continue a run that was begun with other captures or options.

### Fixed
- `post.py ... image=png16+fits` wrote no linear FITS file, and said nothing, when neither contrast (`detail`), saturation nor edge softening was among the steps; so never for the Moon.

### Removed
- The separate desktop window (`window.py`) and with it the need for Tk.

## 2026-12-30, sixth part: pictures and satellites in the application

### Added
- Tab **Picture**: slider between noise levels, comparison of two pictures, the two halves of the frames and their difference, contrast curve, and a button that calculates more noise levels (`results.py`, `gallery.js`; runs without the graphics card, except for new levels).
- Tab **Satellites**: map of the whole sensor, list with magnitudes and limits, search, and single satellites switched on and off in the finished pictures.

## 2026-12-30, fifth part: settings and orientation in the application

### Added
- Tab **Captures**: choose captures, look at them, and make the settings file without the terminal.
- Tab **Orientation**: the calculated planet, rings, shadow and satellites over the picture. Direction, scale and "mirrored" can be corrected by hand or measured (`look.py`, runs without the graphics card).

### Fixed
- `newtarget.py --planet NAME@TIME` without `--pix` stopped with an error: the time was not understood.

## 2026-12-30, fourth part: one application

### Added
- **`app.py`**, a page in the browser with the tabs *Solve* and *Finish* (first part; settings, orientation, satellites and report will follow).
- Solver runs can be watched while they work (`report.py`). Results do not change: with and without it they differ as much as two equal runs.
- `jobs.py`: a run is independent of the page and can be stopped from it.

### Changed
- The browser page of `post.py` is new (`finish.html`): choice of the picture, quick preview while a slider moves, zoom and drag with the mouse, before/after divider.

## 2026-12-30, third part: edge of the disk

### Added
- **Soften the edge** (`edgesoft.py`, step `edge`, on by default for planets): the outline of the disk is no sharper than the detail inside.

## 2026-12-30, second part: small telescopes, satellites, limb

### Added
- **Width of the zone at the limb** (`limb:width=`).
- Contrast works on satellites in front of the planet, on shadows and on satellites beside it. Their false rings are taken out before the contrast is raised, so they cannot grow.

### Changed
- **Contrast** raises only what both halves of the frames show, tested in eight directions: no more beads on the belts of a small Saturn. It is held back on planets that are hardly resolved.
- **Satellites:** the slider evens out the ratios of their total light and never reaches white (`satellites:level=0..1`). It replaces `satellites:boost=`.
- **Limb:** where a bright rim is taken out, its colour (a thin bluish line on Jupiter) is evened as well.

### Fixed
- Pieces of a ghost ring along the limb were taken for satellites. A bright satellite close to the planet was taken for a part of it.
- Graphics memory filled up when several pictures were opened one after the other. If memory runs short anyway, the step is repeated from main memory.

## 2026-12-30, pictures for the public: contrast on all sizes, new saturation

### Added
- **Contrast, all sizes** (`detail.py`, step `detail`), one slider from "as it is" over "like the best published pictures" (1) to stronger (1.5). It replaces *Contrast boost* in the window; that step stays in the terminal as `contrast`. The strength
  for each size was measured on three amateur pictures and three of Hubble; nothing else of them is used.
- **White balance over the averaged planet** (`color:to=average`).

### Changed
- **Saturation** raises the differences from the average colour of globe and rings; that average stays fixed. Before, everything moved away from grey. The slider goes to 5.
- **Order of the steps:** color, contrast and saturation first, then the repairs (ringing, rings around satellites, limb), then the display. The order of the call no longer matters.
- The window starts with contrast 1 and saturation 2. Results of earlier versions open, but their old *Contrast boost* is named as not used.
- `linear.fits` after `detail` or `saturation` carries the mark `PD_EYE`: not for measuring.
- Limb rebuilding on large pictures is about 2.5 times quicker.

## 2026-12-29, lessons of three more captures (Saturn 2022, Jupiter 2022 and 2023)

### Added
- **The image scale of Saturn is measured on its rings** (`ringsize.py`) when `--pix` is left out, and again on the sharp picture in step 2. On three captures of known scale: 1-2 % error at first, 0.3-0.7 % on the sharp picture.
- **Two known satellites check the image scale.** `beside.py` compares their distance on the sensor with the calculated one (0.1 % exact) and says which `--pix` to use if the scale is off.
- **Warning about the scale in step 2**: if the edge of the globe in the sharp picture and the choice of the unused frames differ by more than 0.7 %, the log names the other `--pix` to try. On one Jupiter the edge was right:
  with its scale, 1.3 % larger, the ringing on the globe fell from 7.6 to 2.7 %.
- **Eclipses.** A satellite in the shadow of its planet is marked and not looked for. (Ganymede should have been beside Jupiter on 2022-09-10, and the frames show nothing there.)

### Changed
- **Direction of north from shorter captures.** When rings or flattening show the axis, the motion of the clouds only decides between its two ends. A 75 s capture that ended with the question *WHICH WAY IS NORTH?* now passes. In
  27 short pieces of flattened planets the wrong end was never chosen.
- `faint.py` no longer suspects a wrong direction of north because of one weak spot.

### Fixed
- No advice was written for captures with pixels too coarse for every focal length on the list (`advise.py`). It now recommends the longest one.
- Step 1 crashed on a small Saturn with open rings (no free part of the globe to measure motion on).
- Step 3 (`aberr.py`) refused noisy captures: the outline of the globe is now looked for on a picture as smooth as its noise demands.
- Step 3 drew Saturn's rings behind the globe where they pass in front of it, and the reverse, and without the globe's shadow on them. The corrections of earlier results change by about 1 nm at most.

## 2026-12-29, satellites on the whole sensor, self-contained FITS files

### Added
- **The whole sensor is searched for satellites after every solution** (`beside.py`), by synthetic tracking, without knowing where they are. Satellites outside the planet's window were only listed before, and only on request.
  They now get a window and a solution of their own, with the telescope's errors measured on the planet, and appear in the finished picture at their place. Tested on a simulated satellite with known truth
  (diameter right to 1 %, spots of 10 % at the right places) and on Europa beside Jupiter.
- **The linear FITS file of a finished picture holds everything the post-processing needs** (`onefile.py`). It can be moved, renamed and opened anywhere. Files made earlier can be converted.
- `post.py FILE.fits` and *Browse files...* in the window for such files.

### Changed
- Step `limb` (*Rebuild falloff at the limb*) is much faster on large planets, with the same result.

## 2026-12-29, rings around satellites, sharper window

### Added
- Post-processing step `halo` and slider **Remove rings around satellites** (`halo.py`), on by default: false rings around satellites, in the sky or in front of the planet, and around their shadows.
- 16-bit TIFF and linear FITS files from the window and from `post.py` (`image=tif16`, `image=png16+fits`).
- The window follows the resolution of the screen (4K); **A-**, **A+** change the size of its text. It says when an old Python or Windows blurs it.

## 2026-12-29, satellites and shadows in front of the planet

### Added
- **Satellites in front of the disk and their shadows on it are derotated on their own ways** (`transits.py`), at the same time as the clouds under them. Tested on a simulated Saturn with known truth and on a real
  Saturn with Tethys and its shadow. Settings files made before do not have the ways: do step 1 again.
- Known satellites beside the planet are looked for on their calculated ways, so fainter ones are found (signal/noise 5 instead of 8).
- Picture of Saturn with Enceladus and Tethys (`images/saturn_satellites.png`).

## 2026-12-29, lessons of three captures from other observers

### Changed (needs your attention)
- **`--mirrored yes` or `no` must now be given with `--planet`.** Whether a picture is mirrored was guessed from the frames before. The evidence is too weak, and it was once wrong.
  Settings files written earlier still work; they count as not mirrored.

### Added
- **North is estimated before the solution** (`orient.py`, under a minute): from the drift of the planet's detail, checked against the known speed of the rotation, from rings or the flattened disk, and from bright satellites.
  If nothing is clear and it matters, step 1 stops and asks for a rough `--north`. Step 2 tunes the direction on frames that were not used for the picture, and warns if they contradict `--mirrored`.
- **`PLEASE CHECK` list** at the end of step 1: all numbers the result rests on, where they came from, and what looks odd.
- **Main memory is planned like the graphics memory.** Portions of raw frames follow what is free in the computer. Every program prints its highest use of both at the end.
- **A program that still runs out of memory starts itself again with half the portions** (steps 1 and 3 to 7). Step 2 does so once its sampling stage is saved, and goes on from there.

### Fixed
- Installation: the README forced the Python of the system, which is too old on Ubuntu 22.04. `uv` now brings Python 3.12.
- Out of memory while registering frames of large sensors (12 megapixels on an 8 GB card, full HD on a small one). The positions are unchanged.
- Fixed batch sizes in the search for satellites, the refraction measurement, the camera model and `faint.py --wide`.
- `render.py` says so when the card is too small to draw the picture at double size.
- The direction of north from the raw frames now leads. The solution could prefer a wrong one: on a capture of Mars it was 27 degrees off (the picture hardly changed, the stated north did).
- The set-up of 12-megapixel captures needed more than 4 GB of graphics memory in the camera measurement.
- The turbulence model follows the free graphics memory.
- The guard against foreign inputs no longer blocks a program that starts itself again after running out of memory. It allows exactly that and nothing else.

## 2026-12-29, Mars with a wide camera range and 8-bit files

Tested on a Mars capture from another telescope and camera (280 mm, disk of 112 pixels, 32 000 frames, 8 bit).

### Fixed
- **Contour lines in one colour.** For cameras that hold more than 5000 electrons and have low read noise, the table of brightness probabilities was too coarse. At some brightnesses it pushed the picture by up to 1.5 %
  (red on Mars), which drew lines like those of a map. The push is now below .001 %, and the table is made in .5 to 2.5 s instead of 1 to 27 s. The author's other captures checked were not affected.
- **Hard stripes along one limb.** Step 3 (`aberr.py`) is made for small leftover errors of the telescope. On Mars, with a bright cloud at the limb, it found large errors that do not exist and applied them. It now checks that
  the picture does not need more detail finer than the telescope's limit after the correction than before, and leaves the solution unchanged otherwise. Saturn's correction is applied as before.
- `render.py`: when the best strength of the smoothing rule lay at the end of the list, the list was moved and could lose the strength that the noise limit needs. The list grows now.
- The check of the globe's size with the sharp picture could make a small planet too small (.65 % on Mars). Frames that were not used for the picture now decide between both sizes.

### Added
- **8-bit files with uneven steps.** White balance in the camera software makes some numbers cover more light than others. `newtarget.py` finds the pattern in each colour and the detector model uses it.
- `render.py` puts back only detail on which the two halves of the frames agree (`TRUST=1`, default; `0`: as before).

## 2026-12-28, large pictures and faint satellites

Tested on a Jupiter capture from another telescope and camera (600 mm, disk of 600 pixels, solved on a grid of 1296 x 1456).

### Added
- **Search for faint known satellites** (`faint.py`): places and brightness from JPL Horizons, all frames added along each satellite's predicted way. It also gives the faintest satellite that would have been found,
  checks the direction of north, and tests itself with artificial moons (`--inject`).
- **No more stops when the graphics card is full.** All large steps work in portions that fit the free memory. A step that fails all the same is repeated in smaller portions.
- **Size of the globe from the sharp picture.** The image scale measured on the blurred mean picture was .6 and 1.1 % too large on two real Jupiters. The limb was then turned along with the clouds, which left a glow
  outside it. The solver now measures the size again as soon as its picture is sharp and corrects the globe. On a simulated Jupiter drawn 1.10 % too large it found 1.07 %.
- **Step `limb` works on Jupiter**: where the wide correction does not hold, only a narrow bright rim just inside the sunlit limb is taken out. It still refuses if the law does not describe the limb, or if there is no such rim.
- `RESUME=1` in front of step 2: a run that was interrupted goes on after its sampling stage.
- The turning globe has its own CUDA kernel (`turn.cu`): 2.5 to 3 times faster and a twentieth of the memory for its tables.

### Changed
- The picture steps stop when the picture no longer changes, instead of after a fixed number of steps.
- The search for the start values also tries weaker air. Before, none of 48 starts found the right solution for this telescope.
- With a large picture the derotation uses fewer stretches of time: as many as the rotation of the globe needs.

### Fixed
- A picture was called mirrored on too little evidence. On Jupiter upright and mirrored turn the clouds almost alike, only the satellites need to know. Now upright is kept unless the other way is clearly better.
- `render.py` with several noise limits and a large picture ran out of graphics memory; the step `limb` used several GB of main memory.
- Globes that were no longer needed stayed in main memory during the search for the orientation, up to 0.8 GB each with a large picture. They are freed at once now.
- Exposure and frame interval were wrong for SER files whose time stamps have coarse steps. Exposure and gain are now also read from the header text.

## 2026-12-28, window and first public documentation

### Added
- **Window with sliders** (`window.py`, needs `python3-tk`): `post.py` without arguments opens it. List of all pictures with search, live preview, file types PNG 16 bit, PNG 8 bit and JPEG,
  question before a file is replaced. Double or right click on a slider: its default. A saved picture opens again with its slider positions.
- **Brightness of the satellites** (`points.py`): found automatically, made up to 100 times brighter for the eye.
- **Published colour of Saturn** uses globe and B ring together (`ringcolor.py`).
- README: supported hardware, prerequisites, meaning of every control, what is needed to reproduce the results. `requirements.txt` with exact versions.
- MIT license.

### Changed
- Finished pictures are PNG or JPEG only, without copies in TIFF and FITS. The solver's working data stay as FITS in `out/s15/`.
- The exact picture in the window is calculated as it is saved, also at partial contrast (before: up to 6 of 255 apart).
- `post.py`: a result cannot replace the finished Moon picture it was made from.

### Fixed
- Derotation with few frames (a trial run of 600) stopped with `linalg.inv: singular`. The step size of the picture now has a certain upper limit, used when the quick estimate fails. Runs in which it does not fail give the same result as before.
- `newtarget.py` and `moonchain.py` no longer fall back to the author's telescope: `--D` and `--eps` are required. The exposure is never taken from another capture's text file.
  A tag or settings name that belongs to other captures is refused.
- `cleanroom.sh` works with SER and 16-bit captures. `physics.py` works when the orientation of the planet was not found. `white.py` refuses cameras it does not know.
- Clear messages for a missing CUDA library, a missing GPU, missing arguments and AVI files.

### Known limits
- Tested on one GPU only (RTX 4060 Laptop, WSL2). The window does not open pictures of the Moon.

## 2026-12-28, post-processing

### Added
- **Post-processing** (`post.py`): contrast from the frames themselves, leftover ringing (`waves.py`), fall-off at the limb (`falloff.py`), colour, saturation, gamma and grain (`tone.py`),
  every step with an amount, a recipe and a contrast plot before and after. **Window with sliders** in the browser (`gui.py`), this computer only, nothing to install.
- Known truth: fall-off at the limb of a computed Saturn with a band put in: error 1.19 -> .60 %; without a band .35 -> .38 %. On a simulated Saturn full of storms .66 -> .98 %: only when asked for.
- Colours twice as strong: colour noise stays within .01 of its level on Saturn, Jupiter and Uranus.

### Changed
- `contrast.py` hands the orientation of the planet on, and lets `post.py` use its windows on the Moon.

### Results
- README: Saturn picture and table are now those of 2026-12-28 (derotation, post-processing), measured as before; the solver's picture and the post-processed one have their own columns.

### Known limits
- Ringing on the disk itself is hardly corrected. No window for the Moon.

## 2026-12-28, derotation

### Added
- **Derotation** (`derotate.py`, `satellites.py`): globe and satellites are turned back to one moment inside the solution; no frame is resampled. Orientation from `--north`, from the
  shape of disk, rings and shadows, or from the planet's own motion. Used only if it predicts unused frames better than a planet that stands still, for every colour separately.
  Simulated Saturn: error of the spots .98 -> .51 %.
- **Measured contrast** (`contrast.py`): last output of `render.py` and `moonchain.py`, a plot and a table of contrast against the size of the detail in arcsec. Tests with known truth: the share
  of the contrast is right to .5 points down to .48" in Jupiter's conditions (4 points at the last size), and to 2 points on a simulated Saturn.
- **Advice for the next night** (`advise.py`): what cost how much recording time (focus, collimation, exposure, refraction, vibration ...). **Physics report** (`physics.py`).
- **Any camera** (`camera.py`): gain, read noise and zero level measured on the frames; 8 to 16 bit, any Bayer pattern, mono, filters. **Image scale** from the planet's disk (`disksize.py`).
- **Memory plan** (`memory.py`): captures of any length; frames that do not fit wait in a file. A run limited to 5.2 GB passed.
- `airerror.py`: the error of the blur is calculated from the air. Cures the drift of the aberrations on small planets with short exposures.
- `moonchain.py`: whole-frame Moon with one command (27 min); `bigfinish.py`: its finish. `saturnfinal.py`: final files of any planet.

### Changed
- About 60 numbers that belonged to one telescope, camera, exposure or planet are measured, calculated from the settings, or refused with a message.
- Picture steps run until they are equally close to the best picture (`solve.settle`), whatever the target. Leaps of the accelerator that the wavefronts cannot follow are undone (`exchange.py`).
- `aberr.py` refuses a correction that makes the globe worse. `solve.py` also saves the plain stack.
- README: new steps, orientation, limits.

### Removed
- `moonchain.sh`, replaced by `moonchain.py`.

### Results
- Jupiter of another observer (279 mm, f/13.5, ASI676MC, 3 minutes): half of the true contrast is left at .44" in green, real detail equals the noise at .47" (telescope's limit .39").
- Saturn: detail within 2 % of the solution without derotation; its satellite is a point instead of a 26 px streak.
- Known limits are in the README.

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
