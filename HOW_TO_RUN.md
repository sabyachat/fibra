# fibra — How to Run & Parameter Reference

This guide explains how to run the pipeline end to end and documents **every
parameter** in the YAML config: what it does, its type and allowed values, its
default, and when/how to change it.

The config is the single source of truth. Interactive tuners (`fibra tune`)
*write* parameters into it; the batch runner (`fibra run`) *reads* them. You
can also edit the YAML by hand in any text editor — that is fully supported and
often the fastest way to set parameters you already know.

---

> **Companion references** (in [`docs/manuals/`](docs/manuals), listed in
> [`docs/README.md`](docs/README.md)): the illustrated **Beginner's Guide**
> (step-by-step with real window captures, which-knob-by-how-much recipes and
> end-to-end scenarios), the **User Manual** (what every stage computes, with
> its equations and measured consequences of each parameter), the **Practice
> Manual** and the interactive **Reduction Studio** (a guided reduction of a
> real SMI-300 data set in the browser). In the GUI, the **Help tab** is an
> IRAF-style topic browser documenting **every button and every parameter** of
> every tab, window and stage.

## 0. Complete beginner? Start here

Never reduced IFU data before? This is the whole workflow in plain words; the
rest of the document is the reference you'll grow into.

**What FIBRA does.** A fiber-fed IFU records one spectrum per optical fiber,
all stacked on one detector image. FIBRA takes those raw telescope files and
turns them, step by step, into a **data cube** — a 3-D file with two sky
directions and one wavelength direction, viewable in ds9.

**What you need before starting** (three things): a folder of raw FITS files
from the telescope (your science exposures, plus calibrations: bias, flat,
arc lamp), an empty folder for the results, and the **fiber map** — a CSV
table from the instrument team that says where every fiber sits on the sky
and which fibers look at blank sky.

**The ten steps** (all in the GUI; start it with `fibra gui`):

1. On the **Project** tab press **New…**, pick your instrument, and save the
   config file (this file remembers every choice you make).
2. Set the **input** folder (raw files), the **output** folder (results), and
   the **fiber map** CSV.
3. Press **Detect frame types** — FIBRA sorts your files into
   bias / dark / flat / arc / science automatically.
4. Go to **Stages & Files** and tick **All** (a full reduction). In the right
   panel, fill any empty box — usually the arc line list and, if you observed
   one, the standard star and its catalog.
5. Go to **Run**, set **sample** to `1`, and press **Run selected stage(s)** —
   this tests the whole chain on a single file. Watch the **Log** at the
   bottom.
6. If something fails, the Log says which step and why; the matching page on
   the **Parameters** tab starts with a WHEN / NEEDS / OUTPUT / ISSUES / TIPS
   note telling you what that step wants.
7. When the test file works, clear **sample** and Run again — every science
   file is processed. `…_cube.fits` files appear in your output folder: one
   cube per exposure. Open one in ds9; the slider shows wavelength.
8. Took dithered exposures of the same target? On the Parameters tab open
   **Frame Combination** and press **Combine frames** — pick your frames, type
   (or accept) the offsets, and FIBRA writes `combined_rss.fits`.
9. Open **Cube Construction** and press **Build cube(s) from RSS…** — select
   `combined_rss.fits` (and any individual frames you also want) and one cube
   is built per selection.
10. The **Status** and **QA** tabs show progress and simple quality numbers;
    anything marked OUTLIER deserves a second look.

**Words you'll meet.** *Frame*: one telescope exposure file. *RSS*
(row-stacked spectra): the file where each row is one fiber's spectrum — the
pipeline's working format after extraction. *Product*: any file a step writes
(each step appends its own suffix, e.g. `_ss` for sky-subtracted). *Master*: a
combined calibration (many biases → one master bias; build them with
`fibra masters`). *Spaxel*: one spatial pixel of the cube.

Defaults are sensible — a first reduction usually needs nothing beyond the
steps above. When you do want control, every parameter is documented below and
tunable live through the Preview buttons.

---

## 1. Install

**Prerequisites:** Python **3.10 or newer** and `pip`. Everything fibra needs is
installed by pip from the commands below — there are no non-Python system
dependencies.

```bash
cd fibra
pip install -e .                 # core: numpy, scipy, astropy, pyyaml
pip install -e ".[gui]"          # + matplotlib   (the interactive `tune`/`gui` windows)
pip install -e ".[progress]"     # + progress      (cube-build progress bar)
pip install -e ".[auto]"         # + photutils     (combine method=auto dither registration)

# ...or grab core + every optional extra in one go:
pip install -e ".[gui,progress,auto]"
```

What each dependency is for:

| Package | Bundle | Needed for |
|---|---|---|
| numpy, scipy, astropy, pyyaml | core (always) | all reduction stages and the headless `run` |
| matplotlib | `[gui]` | the interactive tuners (`fibra tune`) and the config GUI (`fibra gui`) |
| progress | `[progress]` | the progress bar shown while `cube` builds the datacube |
| photutils | `[auto]` | automatic dither registration in `combine` (method `auto`) |

The extras are optional: a headless `run` needs only the core four. Install
`[gui]` before using `fibra tune` or `fibra gui`, and `[progress]` to get the
cube-generation progress bar (without it the cube still builds, just without the
bar).

---

## 2. What you need before running

| Input | Required for | Format |
|---|---|---|
| **Raw 2-D frames** (`*.fits`) | everything | one detector image per file in `paths.input_dir` |
| **Fiber map** (CSV) | extract, skysub, stdcor, cube, combine | see §2.1 |
| **Arc frame** processed to an RSS | wavecal | pass with `--arc`; same fiber layout as science |
| **Arc line list** (text) | wavecal | one wavelength per line, optional 2nd intensity column; set `wavecal.linelist` |
| **Standard-star 1-D spectrum** (FITS) | fluxcal | pass with `--std`; produced by the `stdcor` stage |
| **Flux standard catalog** (text) | fluxcal | columns: wavelength, F_λ × 10⁻¹⁷; set `fluxcal.catalog` |
| **Extinction table** (text, optional) | fluxcal | columns: wavelength, mag/airmass; set `fluxcal.extinction` |

### 2.1 Fiber map CSV

One row per fiber. Column names are case-insensitive. Recognised columns:

| Column | Required | Meaning |
|---|---|---|
| `trace` | **yes** | 1-based fiber id (IRAF convention); aligns the fiber to its RSS row |
| `sky_x` (or `x`) | **yes** | focal-plane X, arcsec |
| `sky_y` (or `y`) | **yes** | focal-plane Y, arcsec |
| `is_sky` | no | boolean sky-fiber flag; if absent, the instrument's `sky_fibers` list is used |
| `illum_correction_factor` | no | per-fiber throughput (used by `illum` when `source: fibermap`) |
| `zone_coord` | no | integer zone id per fiber for `skysub.zoning: database` |
| any other column | no | carried through verbatim and available to stages |

Point the pipeline at it with `paths.fibermap`, or leave that blank and set the
instrument's `default_fibermap`.

`trace` *t* is the fiber on RSS row *t* − 1, counted from the bottom of the
detector (lowest row) upward. If the map was made counting from the other end,
renumber it (`trace` → N + 1 − `trace`, N the number of fibers); the sky flags
landing on the faintest-continuum rows of a science RSS is a quick check.

The map's content is part of every product's provenance key from `extract`
on: after editing or swapping it, a run with "reuse cached" re-runs extract and
everything after it (detproc and cosrem stay cached). A cube built from a
product combined fiber by fiber (mean, median, ...) uses the configured map;
an appended product uses its embedded super-sampled map.

---

## 3. The commands

```bash
fibra init        <config.yaml> [--instrument SMI]
fibra setup       <raw_dir> [config.yaml] --instrument NAME    # frame typing (§10)
fibra instruments                                              # list instruments (§10)
fibra masters     <config.yaml> --type {bias|dark|flat|arc} [--frames ...]   # build masters (§3.1)
fibra tune        <config.yaml> --stage <name> [--flat F | --arc A | --rss R | --std S] [--ext N]
#                  (inputs OPTIONAL: resolved from the config/manifest/products; flags override)
fibra contam      <config.yaml> [--flat F] [--slit-sections 4] [--lambda-sections 3]
                  [--threshold 5] [--auto] [--apply] [--fit ee|window] [--deblend] [--out DIR]   # contamination map (§3.2)
fibra run         <config.yaml> [--stage s1,...] [--arc A] [--std S]
                  [--from STAGE] [--only STAGE] [--reuse] [--force] [--sample N]   # resume (§11)
fibra qa          <config.yaml>                                # print last QA report (§11)
fibra gui         <config.yaml>                                # interactive workflow GUI (§11)
```

**`init`** writes a fresh config populated with defaults for the chosen
instrument. Edit it (by hand or via `tune`) before running.

**`tune`** opens the interactive matplotlib tuner for one stage, previews the
result live, and on **Accept & Save** writes that stage's parameters back into
the config. Interactive stages: `cosrem`, `extract`, `wavecal` (needs `--arc`),
`flatnorm` (`--rss`), `skysub` (`--rss`). `--ext` selects the FITS extension to
read (default 0). The `fluxcal` sensitivity tuner is launched from within a
`run` once the standard points exist, not via `tune`.

**`run`** processes every science frame through `stages` in order, threading
flux + variance + mask, and writes multi-extension FITS at each step (`FLUX`
primary, `IVAR`, `MASK`, `WAVE`, `FIBERMAP`). Use `--stage` to run a subset, or
the resume flags in §11 to reuse cached products and start in the middle. Any
stage whose extra input is missing (arc, catalog/std, fiber map) is **skipped
with a message**, so partial runs still complete.

### 3.1 Building master calibrations (`masters`)

Calibration assembly is separate from the science chain: `masters` combines many
raw frames of one type into a single master, which the chain then *consumes*. The
chain never builds these itself — it reads them through `detproc.bias_path`,
`detproc.dark_path`, `flatnorm.flat_path`, and `paths.arc`.

```bash
# combine the flats listed in the typing manifest into output/master_flat.fits,
# rescaling each to a common level (recommended for flats), and write the path
# into the config so `flatfield` picks it up:
fibra masters smi.yaml --type flat --scale median --update-config

# or give frames explicitly and a custom output:
fibra masters smi.yaml --type arc --frames arc1.fits arc2.fits arc3.fits --out cal/master_arc.fits

# build a master bias, then a master dark / flat that are first bias+dark-subtracted:
fibra masters smi.yaml --type bias  --update-config
fibra masters smi.yaml --type flat  --detproc --scale median --update-config
```

Options: `--method median|mean|wmean|sum|sigma_clip|minmax|std|mad` (default
`median`), `--reject none|sigclip|minmax` (default `sigclip`; clips against the
per-pixel noise model when variances exist, else a MAD estimate — robust to
single cosmic-ray hits), `--sigma-low/-high`, `--maxiters`, `--center
median|mean`, `--clip-scale auto|noise|mad|std`, `--clip-combine
mean|wmean|median|sum` (for `--method sigma_clip|minmax`), `--nlow/--nhigh`
(minmax), `--min-keep`, `--ddof`, `--no-sum-rescale`,
`--scale none|mean|median` (level-match frames before combining), `--detproc`
(bias/dark/bpm-subtract each frame first, using the config paths), and
`--update-config` (write the master's path into the matching config field).
Frames come from `--frames` or, if omitted, the typing manifest (§10) by type.
`--method std` or `mad` writes the per-pixel scatter across the frames instead
of a master (for example a read-noise map from biases: `fibra masters smi.yaml
--type bias --method std --out cal/bias_rms.fits`); `--update-config` then
leaves the config alone. The methods are those of `combine.mode` below
(`fibra.core.stack`).

The `extract` stage now also extracts the flat and arc with the same trace,
writing `flat_rss.fits` and `arc_rss.fits` into the output dir; `flatfield` then
*normalises* the extracted flat, and `wavecal` reuses the extracted arc (it only
boxcar-extracts the raw flat/arc as a fallback when no extracted product exists).
`masters` only assembles the combined flat **image**.

### 3.2 Contamination map and section apertures (`contam`)

The contamination map shows, for every fiber and every cross-cut of the trace
flat, the fraction of the light inside the extraction aperture that comes from
the neighbouring fibers. It is drawn over slit position (arcsec from the slit
centre) and dispersion column. The slit and the column range are split into
sections, and each section gets one aperture, set in one of two ways:

* **set half-width**: choose the half-width; the map shows the contamination
  it gives at every fiber and wavelength;
* **set contamination**: choose the contamination; the section gets the
  largest half-width whose median contamination stays below it (at most
  `max half-width`, default 0.6 × the trace pitch), and the map shows the
  half-width every fiber and wavelength needs. With **per-fiber widths**
  every fiber gets its own half-width in each wavelength section.

```bash
# map with the current apertures (printed per section, written as tables + PNG)
fibra contam smi.yaml
# set half-width: 6.5 px everywhere, report the contamination per section
fibra contam smi.yaml --width 6.5
# set contamination: largest half-width with median contamination below 5 %
fibra contam smi.yaml --contamination 5 [--per-fiber] [--max-width 8.5]
# same, and write the widths as per-fiber apertures (<out>/apertures_contam.csv,
# set as extract.aperture_file; an existing apertures.csv is not touched)
fibra contam smi.yaml --contamination 5 --apply --slit-sections 4 --lambda-sections 3
```

When the extraction subtracts a background (`extract.background: fit` or
`surface`), the flat is measured after the same subtraction: the 2D surface is
removed from the frame, or each fiber's apall polynomial is evaluated from its
`b_sample` rows and removed inside that fiber's window. The contamination
changes little (the fitted constant takes up a smooth background either way);
the enclosed light changes, because the light in the cut that is not in the
fibers' cores is then mostly removed.

How it is measured: `--cuts` cross-cuts (default 15), each the median of 41
columns. With `extract.contam_fit: ee` (the default, `--fit ee`) the background
of a cut is taken from the rows with no fibre light (farther than
`contam_free_dist`, 0 = 0.8 × the pitch, from every trace: block gaps and the
rows beyond the slit ends), a median per segment joined by a shape-preserving
curve (PCHIP) and held at or above zero; a Gaussian is fitted to every trace's
core (±pitch/4, no constant), and all Gaussians of a block are refitted
together, so the light between fibres is shared by the neighbours' own models
and the Gaussian area is the fibre's 100 % EE. A trace is accepted where
|log10(data/model)| stays below `contam_accept` (0.1) in every row within
±pitch/2 (model = Gaussians + background); the log gives the largest value,
the Gaussian and background shares of the light and the count above the
limit (flag 4). With `--fit window` (SMI Paper II) every trace is fitted with
a Gaussian plus a constant within ±pitch/2. A fit more than 1.4 times wider than the cut's median is refitted
with a straight-line background (fibers beside a gap or at a slit end). The
contamination is the Gaussian flux of the three neighbours on each side inside
the aperture over all Gaussian flux inside it, a lower bound because the
neighbours' extended wings are not modelled; with `--fit window`, `--deblend`
refits after subtracting the neighbours' cores. The
enclosed light is the fiber's Gaussian flux inside the aperture times the
cut's core fraction (`--core-only` drops that factor). Slit sections pool both
halves of the slit by default (S1 at the centre); `--no-fold` runs them from
one end to the other.

Products in the output folder: `contamination_fits.npz` (the fits),
`contamination_table.csv` (per fiber and cut: centre, width, flux, background,
half-width, contamination, enclosed light, fit flag), `contamination_cumulative.csv`
(median and percentiles against half-width), `contamination_sections.csv`
and `contamination_map.png`.

The same map is interactive in the extraction tuner (`fibra tune smi.yaml
--stage extract`): **Contamination map…** opens it on the traced flat. Click a
section and move **half-width (px)** or **contamination (%)** (moving either
switches to that way of setting); **Same for all sections** copies the
selected section's value to the others. **Close** saves the products, applies
the apertures to the extraction window, writes its aperture table
(`apertures.csv`, set as `extract.aperture_file`) and saves the config;
**Cancel** closes without applying.

### Output file suffixes

`*_proc.fits` (detproc) · `*_cr.fits` (cosrem) · `*_rss.fits` (extract; plus the
shared calibration products `flat_rss.fits` and `arc_rss.fits` — the extracted
flat and arc) · `*_ff.fits` (flatfield; plus a shared `master_flat.fits`) ·
`*_wcal.fits` (wavecal) ·
`*_flex.fits` (flexure) · `*_ss.fits` (skysub) · `*_std1d.fits` (stdcor) ·
`*_fluxcal.fits` (fluxcal) · `*_tell.fits` (telluric) · `*_cube.fits` (cube) ·
`combined_cube.fits` (combine). All land in `paths.output_dir`, alongside
`_store.json` (the product/provenance index) and `qa_report.json`.

---

## 4. Typical end-to-end workflow

```bash
# 1. Create a config for your instrument
fibra init smi.yaml --instrument SMI

# 2. Set file paths and the line list / catalog (edit smi.yaml, or use tune)
#    paths.input_dir, paths.output_dir, paths.fibermap
#    wavecal.linelist, fluxcal.catalog

# 3. Tune the stages that benefit from a human eye (each writes back to smi.yaml).
#    After `fibra setup`, the flat/arc/RSS are resolved from the config + manifest,
#    so the --flat/--arc/--rss flags below are OPTIONAL overrides -- you do NOT
#    have to re-select the same supporting files for every stage:
fibra tune smi.yaml --stage cosrem       # defaults to the first science frame
fibra tune smi.yaml --stage extract      # trace flat from extract.trace_flat / flatnorm.flat_path / manifest
fibra tune smi.yaml --stage wavecal      # arc: paths.arc, else the extract step's arc_rss.fits, else raw arc_raw (boxcar-extracted)
fibra tune smi.yaml --stage flatnorm     # latest *_wcal/_ff/_rss product in the output dir
fibra tune smi.yaml --stage skysub       # latest wavelength-calibrated product
fibra tune smi.yaml --stage stdcor       # latest sky-subtracted standard RSS   (n_bins / aperture)
fibra tune smi.yaml --stage fluxcal      # standard 1-D spectrum from fluxcal.standard / *_std1d.fits
#    (pass --flat/--arc/--rss/--std only to override the resolved input.)
#    Tip: set wavecal.cdelt close to your real dispersion (Å/px) before Auto-ID;
#    a few-percent error can stop the line identification from locking on.

# 4. Make the 1-D standard spectrum first (stdcor on the standard exposure),
#    then run the whole chain on the science frames
fibra run smi.yaml --stage cosrem,extract,wavecal,stdcor   # -> *_std1d.fits
fibra run smi.yaml --arc arc_rss.fits --std product/STD_std1d.fits
```

To process only part of the chain:

## Separate calibrations for science vs standard (reduction "targets")

If the standard star was observed on a different night, it has its own flat, arc,
and very likely its own reduction parameters. Rather than keep two near-identical
configs, pick a **reduction target** inside one config. There are exactly two:
**science** and **standard**. Each one is a complete saved profile: its
directories (`input_dir`, `output_dir`), its calibrations (the raw flat
`flatnorm.flat_path`, the raw arc `wavecal.arc_raw`), the 1-D standard spectrum
(`fluxcal.standard`) and extinction table (`fluxcal.extinction`), **and every
reduction parameter** (extraction method, wavecal order, sky zones, fluxcal fit,
...). Selecting a target restores all of it; the active target's snapshot is kept
in step with the live config automatically, so edits aren't lost when you switch,
and **reselecting a target returns to exactly the choices it last held**. Note
the flip side: parameters are now per-target, so a change you want in both must be
made (or re-saved) under each. Two more rules:

* **each target uses its own `output_dir`** -> each is an independent product
  store, so switching never recomputes or invalidates the other; and
* **selecting a target shows only its relevant scripts** -- `science` drops the
  standard-star Moffat extraction (`stdcor`); `standard` reduces only as far as
  the 1-D standard spectrum (through `stdcor`, no fluxcal/telluric/cube).

In the GUI (Project tab, "Reduction target" row): choose `standard` from the
dropdown, set its input/output dirs, its flat/arc, and any parameters it needs,
then click **Save current inputs as this target**; choose `science`, set its
dirs/flat/arc and parameters, and on the Files tab point it at the extinction
table and the 1-D standard spectrum (the `*_std1d.fits` the standard run produced)
-- both have Browse buttons there -- and Save. Switching the dropdown restores the
chosen target's directories, parameters, and scripts and rebinds its store, all in
the same window. (Saving is optional for not losing edits -- the active target is
captured on every change -- but it's the explicit way to stamp "this is the
target's state".)

On the CLI, `--target` selects a saved bundle (and runs only that kind's stages);
`--in/--flat/--arc/--out/--std` override single fields for one run. For the
file's `active_target` the top-level values are used, as in the GUI (since
0.2.4; before, the snapshot replaced them, so a top-level edit had no effect
with `--target`); any snapshot value that differs is listed in the run log. Any
other target runs with its own saved values:

```bash
fibra run smi.yaml --target standard
#   -> reduce/standard/<std>_std1d.fits   (standard night's flat+arc; stops at stdcor)
fibra run smi.yaml --target science --std reduce/standard/<std>_std1d.fits
#   -> reduce/science/...                 (science night's flat+arc; no stdcor)
```

The `targets:` block in the YAML records each bundle; `active_target` is the
current selection. A config with no target selected runs the full chain exactly
as before.

To process only part of the chain:

```bash
fibra run smi.yaml --stage cosrem,extract,cube
```

---

## 5. Running stages separately

You don't have to run the whole chain at once. There are three ways to run
stages on their own — for inspecting intermediate products, re-running a single
step after re-tuning, or debugging.

### 5.1 How chaining works (read this first)

`fibra run` processes each raw frame by starting from the **2-D detector image**
and chaining stages **in memory** within that one invocation. It writes a
product after each stage (see the suffix table in §3) but it does **not** reload
those saved products to resume. The practical consequence:

> A `run` with `--stage` executes the listed stages in order from the raw frame.
> Any stage that consumes the row-stacked spectrum (everything after `extract`)
> must be **preceded by `extract` in the same `--stage` list**, because the RSS
> it needs lives in memory, not on disk between invocations.

So "running wavecal separately" from the command line means running the short
prefix that builds its input in the same call, e.g. `--stage cosrem,extract,wavecal`.

#### Wavelength calibration: line identification and the 3-stage tuner

Headless `run` identifies lines on a reference fiber, propagates the solution to
every fiber (reidentify), then rectifies (dispcor). The reference-fiber identifier
is set by `wavecal.identify_method`:

* `rascal` (default) — a Hough linear seed plus polynomial RANSAC. It needs no
  zero-point guess, tolerates curvature, and typically matches **far more lines**
  than the spacing vote (on synthetic arcs ~3x the lines at ~20x lower RMS). It
  falls back to `spacing` automatically if it cannot reach a consensus.
* `spacing` — the lighter intensity-weighted spacing vote (the previous default).

Give it an approximate `wavecal.cdelt` (Å/pixel from the grating) and a search
half-width `wavecal.cdsearch`; tighten with `wavecal.wmin`/`wmax` if the catalogue
is dense.

For interactive work, `fibra tune <cfg> --stage wavecal --arc <arc_rss.fits>`
opens the **3-stage tuner**, one window per stage, chained:

1. **IDENTIFY** (reference aperture). Auto-ID with RANSAC/RASCAL or the spacing
   vote; or mark lines by hand and type their wavelengths (**left click** marks
   the pixel under the pointer; **right click** marks the nearest detected peak,
   the red dots, or the local maximum within two FWHM when none is detected,
   refined by the Auto-ID centroid; on macOS control-click also counts as a
   right click), **Add**, **Fit**, then
   **Find rest** to seed the auto-matcher from your anchors. **Undo** (keys
   `u`, ctrl+z, cmd+z) puts the marked lines back as they were before the last
   Add, Delete, Find rest, Auto-ID, Adopt, mask or Load sol, step by step, and
   refits if a fit existed. A residual
   panel shows dW(λ). **Auto-ID is self-recovering**: it tries your chosen method
   first, then the other, and if neither gives a clean lock it retries both with
   the `cdsearch` window widened ×3 and ×10 and *both* dispersion directions, so a
   somewhat-off `cdelt` guess or a wrongly pinned +/− cannot kill it (the status
   line says when the widened search was used — take that as a hint to fix
   `cdelt`). A lock must also pass an RMS quality gate — matched-line count alone
   is not trusted, so a wrong `cdelt` can no longer "succeed" on a handful of
   misidentified lines; if only poor locks exist, the best one is shown flagged
   **low confidence**. Every problem (missing/unreadable linelist, zero lines
   parsed, any internal error) is reported in the window's status line rather
   than dying silently in the terminal. Line lists are one `wavelength
   [intensity]` per line; species names after the wavelength, `#` comments, and
   comma/semicolon separators are all tolerated. **Accept & Next** writes the
   tuned `kind`/`order`/`cdelt`/`cdsearch`/`identify_method` back to the config
   and chains on.
2. **REIDENTIFY** (all apertures). **Run** propagates the solution; the plot shows
   per-fiber RMS (blue) and incremental shift (green), with high-loss fibers
   flagged. Choose `refit`/`shift` mode and whether to trace fiber-to-fiber.
3. **DISPCOR** (rectify). Preview a `linear`, `log`, or `native` (per-pixel
   wavelength map, no resampling) output; pick flux-conserving rebinning or an
   interpolation kernel; **Save** writes the rectified RSS FITS.

If you only have a raw 2-D arc, set `wavecal.arc_raw`; the tuner boxcar-extracts
it before opening. But once the `extract` stage (a full or part run) has produced
`arc_rss.fits` in the output dir, the wavecal tuner — and a wavecal run — reuse
that extracted arc automatically; the raw arc is only the fallback when no
extracted arc (and no `paths.arc`) is present.

To run a single stage on an **already-saved** product without redoing the
prefix, use the Python API in §5.3.

What each stage needs upstream **in the same invocation**:

| Stage | Needs in memory | Extra inputs |
|---|---|---|
| `cosrem` | raw frame | — |
| `extract` | the (raw or cosrem'd) image | fiber map (for RSS metadata) |
| `wavecal` | RSS (so `extract` first) | `--arc`, `wavecal.linelist` |
| `flatfield`, `skysub` | RSS | `flatfield` reads a flat frame (`flatnorm.flat_path`/`extract.trace_flat`); skysub needs the fiber map |
| `stdcor` | RSS | fiber map |
| `fluxcal` | RSS | `--std`, `fluxcal.catalog` |
| `cube` | RSS | fiber map |
| `combine` | the RSS products of all frames in the run | fiber map |

### 5.2 Run a subset from the command line

```bash
# Just detector cleaning + extraction; stop and inspect the RSS
fibra run smi.yaml --stage cosrem,extract
#   -> product/<name>_cr.fits, product/<name>_rss.fits

# Add wavelength calibration to the same prefix
fibra run smi.yaml --stage cosrem,extract,wavecal --arc arc_rss.fits
#   -> ... product/<name>_wcal.fits

# Only build cubes (still needs extract in the list to make the RSS)
fibra run smi.yaml --stage cosrem,extract,cube
```

Because a product is written at each stage, you can run a prefix, inspect the
output, adjust parameters (by hand or with `tune`), and run again.

### 5.3 Run one stage standalone on a saved product (Python API)

To re-run a single core on an existing intermediate FITS — without repeating the
prefix — call the stage's pure core directly. It reads the same tuned parameters
from your config, so results match a full `run`.

```python
from fibra.config import ReductionConfig
from fibra.containers import RSS
from fibra.core import flatnorm

cfg = ReductionConfig.load("smi.yaml")
rss = RSS.read("product/IMG001_rss.fits")        # a saved intermediate product

p = cfg.flatnorm
out = flatnorm.normalise_flat(
    rss, method=p.method, order=p.order, sigma=p.sigma, iters=p.iters,
    edge_cut=p.edge_cut, apply_throughput=p.apply_throughput)
out.write("product/IMG001_flat.fits")
```

Stages that also need the instrument and fiber map (e.g. sky subtraction) take
them explicitly:

```python
from fibra.instrument import get_spectrograph
from fibra.containers import FiberMap
from fibra.core import skysub

cfg  = ReductionConfig.load("smi.yaml")
spec = get_spectrograph(cfg.instrument)
fm   = FiberMap.from_csv(cfg.paths.fibermap)
rss  = RSS.read("product/IMG001_wcal.fits")

p = cfg.skysub
out = skysub.subtract_sky(
    rss, fibermap=fm, spectrograph=spec, zoning=p.zoning, num_zones=p.num_zones,
    continuum_order=p.continuum_order, continuum_type=p.continuum_type,
    continuum_sigma=p.continuum_sigma, skyline_order=p.skyline_order,
    skyline_use_all=p.skyline_use_all, master_iterations=p.master_iterations,
    master_sigma=p.master_sigma, min_sky_per_zone=p.min_sky_per_zone)
out.write("product/IMG001_ss.fits")
```

Wavelength calibration takes the arc and science RSS:

```python
from fibra.core import wavecal
arc = RSS.read("product/ARC_rss.fits")
sci = RSS.read("product/IMG001_rss.fits")
p = cfg.wavecal
out = wavecal.calibrate(arc, sci, linelist=p.linelist, kind=p.kind, order=p.order,
                        cdelt=p.cdelt, cdsearch=p.cdsearch, min_snr=p.min_snr,
                        fwhm=p.fwhm, reidentify_mode=p.reidentify_mode,
                        flux_conserve=p.flux_conserve, interp=p.interp,
                        wmin=p.wmin, wmax=p.wmax)
out.write("product/IMG001_wcal.fits")
```

The same pattern works for every stage — each `fibra.core.<stage>` function takes
a container in and returns a container out, with variance and mask threaded
through.

### 5.4 Tune one stage in isolation

`tune` already runs a single stage's interactive shell on a file you provide,
writing the tuned parameters back to the config — no other stage runs:

```bash
fibra tune smi.yaml --stage flatnorm --rss product/IMG001_rss.fits
fibra tune smi.yaml --stage skysub   --rss product/IMG001_wcal.fits
fibra tune smi.yaml --stage wavecal  --arc product/ARC_rss.fits
```

After tuning, re-apply just that stage with the §5.3 snippet, or re-run the
relevant prefix with §5.2.

## 6. Parameter reference

The config has top-level keys plus one block per stage. Edit values directly or
via `tune`. Types: *str*, *int*, *float*, *bool* (`true`/`false` in YAML).

### 6.0 Three ways to set a parameter (and how they interact)

Every parameter lives in one place — the config YAML — and there are three ways
to change it. They all end up writing the same field:

1. **Edit the YAML by hand.** Fastest when you already know the value. The file
   is safe-loaded and type-checked: `order: 3` is an int, `flux_conserve: true`
   a bool, `cdelt: 0.49` a float. A value that can't be coerced to the field's
   type is rejected; unknown keys are ignored.
2. **GUI → Parameters tab.** Select the stages you want on the *Stages & Files*
   tab; their parameters become editable on the *Parameters* tab (params of
   *unselected* stages are shown read-only by design). Edits are flushed to the
   YAML when you Save, launch a preview, or toggle stages — see the pitfalls.
3. **Interactive tuner** (`fibra tune <cfg> --stage <name> …`, or the *Preview …
   (live)* button). The window opens **pre-filled from the config** and writes
   your choices **back to the config** on Accept/Close. So a tuner is just a
   visual editor for the same fields.

Because all three target the same file, the rule is: **don't hand-edit the YAML
while a tuner or the GUI is open** — the tool's write-back on close can overwrite
your edit. Pick one editor at a time. A headless `fibra run` always reads the
final YAML, so whatever you set last (by any route) is what runs.

### Top level

| Key | Type / values | Default | Description & how to change |
|---|---|---|---|
| `instrument` | str | `SMI` | Selects the `Spectrograph` (gain, read noise, plate scale, sky fibers, non-telecentricity). Change to another registered instrument name; unknown names fall back to `GENERIC`. |
| `stages` | list of str | full chain | Stages to run, **in order**. Remove a stage to skip it entirely (e.g. drop `illum`); reorder only if you understand the dependencies (extract must precede everything downstream; wavecal before fluxcal). |

### `paths`

| Parameter | Type | Default | Description & how to change |
|---|---|---|---|
| `input_dir` | str | `.` | Folder scanned for `*.fits` raw frames. Set to your raw directory. |
| `output_dir` | str | `./product` | Where all products are written; created if absent. |
| `fibermap` | str | `""` | Path to the fiber map CSV (§2.1). Leave blank to use the instrument's `default_fibermap`. |

### `detproc` — detector pre-processing (Tier 3; originates variance)

Runs first, in front of `cosrem`. Converts a raw frame to electrons and builds the
variance map (Poisson + read noise) at the pixel level. Every field is optional — with all
blank/`null` it is effectively a gain-and-variance step.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `overscan_region` | `[y0,y1,x0,x1]` \| `null` | `null` | Overscan region (end-exclusive). `null` skips overscan. |
| `overscan_axis` | `1` \| `0` | `1` | `1`: overscan columns → one level per row. `0`: overscan rows → one level per column. |
| `trim_region` | `[y0,y1,x0,x1]` \| `null` | `null` | Science region to keep after overscan. `null` keeps the full frame. |
| `bias_path` | str | `""` | Master bias frame to subtract; blank = none. |
| `dark_path` | str | `""` | Master dark frame to subtract; blank = none. |
| `dark_exptime` | float | `0.0` | Exposure time of the dark, for scaling to the science EXPTIME. `0` = no scaling. |
| `bpm_path` | str | `""` | Bad-pixel mask (nonzero = bad); blank = none. |
| `apply_gain` | bool | `true` | Convert ADU → electrons (recommended; the variance model assumes electrons). |
| `chip_gaps` | blank \| `none` \| `auto` \| `lo-hi,lo-hi` | blank | Chip gaps of a mosaic detector, masked in the raw frame. Blank = the instrument description (`chip_gaps`, `chip_gap_axis`, `chip_gap_pad`; SMI: `auto`); `auto` = runs of zero-filled columns of a mosaicked frame; a list = unbinned raw-frame pixels (divided by the `CCDSUM` binning). The mask goes through extraction, moves with each fiber's wavelength solution at wavecal, and is honoured by the flat normalisation, the sky continuum and cross-fiber line fits, the sensitivity, the telluric continuum and the cube resampling. |
| `chip_gap_pad` | int | `-1` | Pixels added on each side of every gap; -1 = the instrument description (SMI: 2). |
| `orient` | `none` \| `transpose` \| `flipx` \| `flipy` \| `rot90` \| `rot180` \| `rot270` | `none` | Reorient the raw frame into the pipeline's canonical layout — **dispersion along columns (x), fibers stacked along rows (y)**. The rest of the pipeline (tracing, extraction) assumes that layout, so instruments whose detector is transposed or flipped set this to match. Combine ops left-to-right with `+` (e.g. `transpose+flipx`). Applied **after** overscan/trim/bias/dark, so those regions are always given in native (raw-frame) detector coordinates. |

### `cosrem` — cosmic-ray rejection (refines mask; originates variance if detproc didn't)

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `method` | `lacosmic` \| `temporal` | `lacosmic` | `lacosmic`: single-frame Laplacian edge detection (use for one exposure). `temporal`: MAD clipping across repeated exposures (use when you have several frames of the same field). |
| `sigclip` | float | `5.0` | Detection threshold in robust σ. **Lower** (e.g. 4) flags more (catches faint CRs but risks clipping sharp lines); **raise** (6–8) to be conservative. |
| `fiber_width` | int | `3` | Spatial width (px) of a fiber, used to build the fiber-aware background so real fiber signal is not mistaken for a CR. Set to roughly your fiber FWHM in pixels. |
| `contrast` | float | `3.0` | Fine-structure contrast: a candidate must exceed the local fine-structure image by this factor. **Raise** to avoid clipping line cores; **lower** to be more aggressive. |
| `sigma_high` | float | `3.5` | Upper clip threshold for `temporal` mode only. Ignored by `lacosmic`. |
| `grow` | int | `2` | Mask dilation iterations around each flagged pixel. **Increase** to also mask CR wings; `0` masks only the hit pixel. |

### `traceflex` — trace flexure, before extraction

Science frames are taken hours from their flat; the traces move (flexure) and
the profile can broaden (defocus). Neither is modelled in the extraction. This
stage, between `cosrem` and `extract`, measures both on every on-sky frame from
the night-sky lines, which every fibre carries: at a sky-line column, with the
continuum along the dispersion removed, the cut shows the traces as they sit in
this frame.

* *Offset*: a rigid offset of all traces, fitted with the profile model of the
  flat (`joint_glprofile.npz`, built once from the trace flat, for every
  extraction method) at each of the `nlines` brightest lines; the median and
  its error are reported.
* *Rotation*: a straight line through the offsets of the individual lines,
  `a + theta (x - x0)` about the middle column `x0`, by least squares with
  iterative 3-sigma clipping; its error comes from the scatter of the lines
  about the line. It is significant above 3 times its error with at least
  five lines. A significant rotation is corrected together with the offset
  (the traces move by the fitted line); with `auto` the decision then uses
  the larger offset at the frame ends. A rotation also moves the spectra
  along the dispersion, by up to the rotation times half the slit length
  (`TRREGDXS`); that shift is reported, not corrected here. The offset at
  every line and the fitted line are in `<frame>_tracereg_lines.csv`.
* *Expected cross-talk*: a unit trace of the flat profile, moved by that
  offset, is extracted with the unmoved profiles by the configured method; the
  change of the light found in the neighbours and of the trace's own flux is
  reported. This uses the flat model, not the science.
* *Decision* (`apply`): ask / auto / yes / no. The correction moves the science
  traces that `extract` uses; the image is not resampled (no interpolation of
  the data), and the flat keeps its own traces.
* *Width*: each fibre's core width refitted at the same lines, against the same
  estimator applied to the flat (so what the model leaves out cancels), as the
  ratio of Gaussian-equivalent widths. The tolerable width change is the one
  whose effect, from the flat model, reaches `width_tolerance`. The width's
  error comes from its scatter over the line columns (fibres measured at
  fewer than three columns are not judged), and fibres beyond the tolerable
  change by more than twice that error are listed; the table
  `<frame>_tracereg.csv` gives `fiber, width_ratio, width_err, flagged`. Mitigation: exclude them (`fiber, exclude`) or shrink their
  apertures in `extract.aperture_file`.
* *Record*: header cards `TRREGOFF`, `TRREGERR`, `TRREGN`, `TRREGXT`,
  `TRREGAPP`, `TRREGHOW`, the rotation cards `TRREGA0`, `TRREGROT`,
  `TRREGRER`, `TRREGRX0`, `TRREGRSG`, `TRREGRAP`, `TRREGRXT`, `TRREGDXS`, and
  `TRWIDMED`, `TRWIDTOL`, `TRWIDNFL`, `TRWIDFL` on the
  `<frame>_tflex.fits` image (carried into every later product); a history
  line; `<frame>_tracereg.csv` (width ratio and flag per fibre); the QA table
  picks up the offset, the decision and the flagged count.

Frames without sky lines (flats, very short exposures) report "no sky lines"
and pass unchanged. The wavelength flexure (a shift along the dispersion) is
the separate `flexure` stage after `wavecal`.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `enable` | bool | `true` | Measure the trace flexure of every on-sky frame. |
| `apply` | `ask` \| `auto` \| `yes` \| `no` | `ask` | `ask`: report the offset and the expected cross-talk, then ask at the terminal (without a terminal: as `auto`). `auto`: correct when the expected change exceeds `threshold`. `yes`/`no`: always / never correct (still measured and reported). |
| `threshold` | float | `0.005` | `auto`: correct when the offset changes the light in a neighbour, or the fiber's own flux, by more than this fraction (from the flat model). |
| `nlines` | int | `10` | Brightest sky lines used for the offset and the widths. |
| `width_tolerance` | float | `0.01` | Fibers whose width change has an effect above this fraction on the flux or the cross-talk (from the flat model), by more than twice the width's measurement error, are flagged. |

### `extract` — trace + extraction to an RSS (propagates variance)

**Per-fiber apertures.** Every fiber starts on the slider aperture
(`lower`/`upper`, the same at every wavelength). The extract tuner refines that
per fiber, and the batch run reads the result from `extract.aperture_file`:

1. *Click and drag.* `Edit apertures` turns the cross-section panel into an
   editor. Click an aperture to select it (it turns red, its values appear in
   the status box). Drag its **lower** or **upper** edge to change that side
   only, so an aperture can be asymmetric; drag its **middle** to move the
   centre off the trace. `symmetric` mirrors the dragged edge on the other
   side. `Delete` removes the knot at the inspected column, `r` returns the
   fiber to the slider aperture, `Reset aperture(s)` does that for the selected
   fiber or for all.
2. *A table.* `Load table…` reads a CSV with one row per fiber (or per knot):
   `fiber, col, centre, lower, upper` — `col = -1` means all wavelengths,
   `centre` is the offset from the trace in pixels, `lower < 0 < upper` are the
   bounds from that centre. The symmetric form is `fiber, col, centre, half`.
   Fibers absent from the table keep the slider aperture.
   `fibra apertures <config>` writes a template listing every fiber
   (`--symmetric` for the 4-column form, `--set` to point the config at it).
3. *Editing a loaded table.* `Edit table…` opens the current apertures as text;
   `Apply` updates the window (errors are reported line by line), `Save as…`
   writes the CSV. `Fill template (all fibers)` lists every fiber first.
4. *Wavelength-dependent widths.* With `per-λ knots` on, each edit is stored
   as a knot at the inspected column (move `inspect col` and edit again; the
   selected fiber's knots are marked on its trace in the image panel). Up to
   50 knots per fiber; the extraction interpolates the centre and both bounds
   linearly between knots and holds them constant beyond the first and last.
   `Same aperture at all λ` removes the wavelength dependence with one click:
   the selected fiber (or, with none selected, every fiber) keeps one
   aperture, its values at the inspected column. Unlike `Reset aperture(s)`,
   which returns to the slider aperture, it keeps each fiber's own width and
   centre.

`Extract RSS`, `Close` and the window-manager close write the apertures to
`apertures.csv` in the output directory and set `extract.aperture_file`, so a
headless `fibra run` reproduces the tuned apertures. `clip_neighbours` is
evaluated column by column, so a widened aperture is still cut at the midpoint
to its neighbour. Apertures apply to `boxcar` and `optimal`; `joint` fits
profiles without an aperture.

**Joint extraction** (`extract.method: joint`, `extract.joint_model: gl`). Each
trace's cross-dispersion profile is a Gaussian core plus a Lorentzian near wing,
`exp(-y²/2σ²) + f_l / (1 + (y/γ)²)`, integrated over each pixel (SMI Paper II,
Eq. 1 without the halo term). The model is built once per flat and cached as
`joint_glprofile.npz` with a QA plot `joint_glprofile_qa.png`
(`fibra glprofile <config>` builds it on its own and also writes a per-trace
table):

* *Cores* are fitted on the trace flat: at `joint_ncuts` columns the traces are
  fitted in groups of `joint_segment` as a comb with a constant (Paper II §4.4),
  giving every trace its own width and centre, then smoothed along the
  dispersion. Broad traces (e.g. SMI-300 trace 244) get their own width.
* *Wings from the flat* (`joint_wings: flat`, the default). In a regular comb the Lorentzian wings of all traces add up to a
  pedestal that a free constant per group would swallow; across the whole slit,
  though, that pedestal follows the traces' amplitudes and falls off at the slit
  ends, gaps and dead fibres over ~γ rows, while the halo varies over ~γ_m rows
  and a constant not at all. Each cut is therefore fitted with a forward model
  of the entire slit -- Paper II Eq. 1 for every trace (core, Lorentzian wing,
  Moffat halo) sharing the trace's amplitude, and one constant: block steps
  (wings + halo over the slit, then every group's cores inside that model),
  then a joint Levenberg-Marquardt fit of all amplitudes, centres, widths, the
  slit polynomials of f_l and log γ, the halo and the constant, started from
  several halo widths. The QA plot shows the whole-slit model and its residual
  at the middle cut. About 25 s per cut for 250 traces. The wing is constrained
  where the summed-wing pedestal is not constant: the slit ends, the gaps
  between slit blocks and the fibres next to dead fibres (the log lists how many
  of each the slit has).
* *Flat-topped core* (`joint_core`). The image of a uniformly lit fibre face is
  a disc; its chord profile 2√(r_d² − y²) convolved with a Gaussian of width σ
  is flat-topped. A Gaussian core fitted to such a profile leaves the shoulders
  to the wing and drives f_l toward zero. `disc` fits the disc radius r_d along
  the slit (Legendre, `joint_slit_order`) and σ per trace; `auto` (default) fits
  both cores at the middle cut and takes the disc when it lowers the
  residual rms by more than 20 %. On real SMI-300 flats the disc core leaves
  0.6–1.2 % residuals where a Gaussian core leaves ±5 %.
* *Disc radius per trace* (`joint_trace_disc`, `joint_disc_cuts`,
  `joint_disc_prior`). After the whole-slit fit of a cut, the disc radius of
  every trace is fitted together with its centre offset and core width over
  `joint_disc_cuts` adjacent cuts of the same width (amplitudes free per cut;
  wings, halo and constant of the whole-slit fit held), in groups of
  `joint_segment` traces, in two passes with the group edges shifted by half
  a group. In a single cut the radius and the core width trade off; several
  cuts share them. A fibre whose face images smaller or larger than its
  neighbours, at a slit end for instance, then has its own radius instead of
  a residual its centre and width cannot absorb. A Gaussian pull of
  `joint_disc_prior` rows toward the whole-slit radius and width holds a trace
  the flat does not constrain near those values (counted in the log as "held
  near it"). The per-trace values are smoothed along the dispersion with the
  other per-trace parameters. About 4 s per cut for 244 traces.
* *Flat-residual flag* (`joint_flag_resid`). The residual rms of the flat
  model around every trace (rows within half a pitch, fraction of the cut's
  peak, median over the cuts) is compared with `joint_flag_resid`; traces
  above it are listed in the log and in the headers JNTFLAG, JNTFLAGS of the
  extracted frames. A symmetric profile does not follow a fibre image that is
  extended toward a single side: exclude such a fibre or give it a small
  aperture in `aperture_file`.
* `profile: flat+wings` (optimal, legacy joint) takes each fiber's wing from
  the same whole-slit fit of the flat. The instrument description's wing
  (`wing_fl`, `wing_gamma`; SMI Paper II measured f_l 0.03, γ 13 rows for
  SMI-300 as a demonstration) is used only with `joint_wings: fixed`, or as
  the fallback of `flat+wings` when no flat can be fitted. Pinhole data are
  never used for the profile.
* *Extraction*: every column is solved group by group, each group with enough
  neighbours on either side to cover the wing reach; only the group's own
  traces are kept. Weights use the CCD variance of the full model, and the
  variance reported is the diagonal of the inverse normal matrix (the
  neighbours' uncertainty included). The correlation of every trace with the
  next one up the slit is written as `<frame>_jointcorr.fits`.
* *Background*: by default measured on the trace-free rows (slit gaps and
  ends) from the residual of the traces model, so wing light in the gaps is not
  taken for background; the scattered-light halo of Paper II (~20 % of the light,
  scale ~140 rows) is carried by this background.
* *Kernel model* (`joint_model: kernel`): no parametric profile. At
  `joint_ncuts` columns the flat cut is modelled as the trace positions (a
  delta of free amplitude at each trace) convolved with a sampled kernel
  (`joint_kernel_oversample` samples per row over ±`joint_kernel_reach`
  rows, 0 = a pitch) that varies along the slit as a Legendre series
  (`joint_kernel_slit_order`), plus a background polynomial
  (`joint_kernel_bg_order`); amplitudes, kernel and a centre offset per trace
  are solved in turn, the kernel kept smooth by a second-difference penalty
  (`joint_kernel_smooth`). The kernels follow any fibre image, a shoulder on a
  single side included. They are stored as `joint_kernel.npz` (QA:
  `joint_kernel_qa.png`) and used for the science and the flat: the
  amplitudes are the only free parameters of the joint solve, with the same
  backgrounds and variances as `gl`. With `joint_kernel_per_trace` (default
  true) the kernels of all traces are then fitted together at each cut in a
  single linear solve (amplitudes held, three rounds), each the series kernel
  plus its own correction, smoothed and pulled toward the series with weight
  `joint_kernel_trace_pull` (1.0); without the pull the flat cannot assign
  the light between neighbours. The traceflex stage keeps measuring the
  trace offset with the G+L model of the flat. On the SMI-300 flat the series
  alone leaves 0.6–0.9 % of the peak (trace 244: 2.6 %, flagged); with a
  kernel per trace 0.17–0.29 % (trace 244: 0.65 %), about 2 s for 5 cuts; the
  extraction takes about 7 s per 1000 columns.
* The flat is extracted with the same joint fit as the science (never boxcar,
  also for `joint_model: legacy`), so the flat field divides out the same
  profile, and the boxcar cross-talk correction is not applied after a joint
  extraction (it would remove the neighbours' light twice).

On synthetic SMI-300-like frames (pitch 14, gaps, the Paper II halo, a broad
trace) the joint fit with wings from the flat leaves 0.2–0.35 % of an emission
line in the three neighbours on either side (true profile: 0.13–0.19 %; boxcar
±5.8 rows: 3.6 % in the first neighbour; Gaussian-only joint: 2.4 %);
flat-fielded relative fluxes are good to ~0.5 % rms,
and the variances match the scatter (pull σ 1.00–1.03). It
takes about a minute for a 250-trace, 6144-column frame. The fit cannot remove
light that arrives with the traces displaced from the flat (trace flexure):
`joint_shift: frame` corrects a rigid offset, flats taken next to the science
remain the cure.

**Aperture-loss correction** (`extract.aploss_correct`). An aperture collects
only the part of the fiber's cross-dispersion profile inside it, and that
fraction changes with the aperture, with the position along the slit and with
wavelength. The correction applies to boxcar extraction (optimal and joint are
left uncorrected, flat and standard included, so the chain stays consistent).

*Flat profile.* Without a pinhole frame the profile comes from the flat: the
fits the contamination map makes (`contamination_fits.npz`, every fiber's
Gaussian centre and width in each cross-cut, after the extraction's
background subtraction). Closing the contamination map makes them the
profile; ticking `aperture-loss corr` with no profile measures them;
`extract.aploss_profile: flat` (or blank with no pinhole) makes the batch run
measure the trace flat and cache the fits as `aploss_flat_fits.npz`. The
fraction is the part of the fiber's Gaussian core inside its aperture, per
column, with the core centre taken relative to the trace, so off-centre
apertures, wavelength knots and neighbour clipping are all included. The
total light is the Gaussian core; the standard star corrected the same way
carries the difference into the sensitivity function, so science and standard
must use the same profile source (`APLOSDEF` in the header records it).

*Order.* After a boxcar extraction the cross-talk correction (when
`crosstalk.pinhole` is set) runs first, on the extracted fluxes and with the
apertures actually used, and the aperture-loss division follows. The flat is
extracted with the science's neighbour clipping and goes through the same
sequence, so the flat field and the sensitivity function see the science's
apertures.

*What it does not remove.* A wider aperture also collects more of the
neighbours' light. Where the width changes between wavelength sections, that
change in contamination stays in the spectrum until the cross-talk correction
removes it (on the SMI-300 flat a change from 7.05 to 7.65 px half-width
leaves about +1.8 %, as predicted by the contamination map), and in a science
frame any light between the fibers that the background subtraction did not
remove adds to it. One wavelength section per slit section avoids these
wavelength steps.

*Pinhole profile.* A pinhole exposure gives the fiber profile free of
neighbour blending, wings included: `Pinhole profile…` (or
`extract.aploss_profile`) takes the pinhole frame (FITS) or the saved profile
model (`.npz`, the same model the cross-talk correction builds and caches as
`crosstalk_model.npz`); blank falls back to `crosstalk.pinhole`. The pinhole
traces define slit zones; each fiber uses the profile of its zone, located by
its own trace. The profile is normalised and its central `aploss_ee` (98 %)
defines the fiber's total light; the fraction of that total inside the
fiber's aperture is computed from the aperture bounds, and the extracted flux
is divided by it (variance by its square). When a fiber's aperture varies with
wavelength the fraction is evaluated per wavelength, with the per-bin
profiles; otherwise one fraction per fiber is applied everywhere
(`aploss_wavelength: auto`; `always`/`never` force either). The correction is
applied at extraction to every product cut with these apertures — science,
standard, flat and arc — so the flat divides out throughput alone and the
standard and science enter the sensitivity function on the same footing. The
header carries `APLOSS`, `APLOSSEE`, `APLOSMED/MIN/MAX`, `APLOSWAV`,
`APLOSSRC`; the fractions used are written as `<frame>_apfrac.fits`.

The extract tuner offers the two background routes as separate buttons:
**Background: apall...** and **Background: dense...**. Use apall when the
fibers are well separated, so the sampled rows sit on genuinely empty detector;
use dense when the gaps are only a few pixels wide and an apall sample would
land on the neighbouring fibers instead.

**In-aperture background** (`extract.background: fit`), the apall route, has
its own window. The sampled rows are given as OFFSETS from each trace centre
(`b_sample`, e.g. `-12:-8,8:12`), so one setting applies to every fiber -- and
the window's x axis IS that offset, so a window picked on one fiber is
meaningful for all of them.

The window shows the profile around the selected fiber with the aperture in
green, the sampled windows in orange, the neighbouring traces as dotted red
lines (so you can see whether a window sits on one), the fitted background
curve, the rows it kept and rejected, and a residual panel underneath. The
status line reports the background under the aperture in counts/px and what it
would become at 5% throughput, which is the number that matters. Controls:
**Pick window** (two clicks), **Clear windows**, the `sample` text box, a fit
family radio (`extract.b_function`: chebyshev | legendre | polynomial), and
`bg order`, `reject iters`, `low reject`, `high reject` sliders. **Accept**
writes all seven parameters back to the config.

**2D scattered-light surface** (`extract.background: surface`), the dense
route, opened from **Background: dense...** (or from the apall window's own
button). On a densely packed
slit the gaps are only a few pixels wide, so no clean background sits under
every aperture and the per-aperture fit is easily pulled up by a neighbour's
wing. The surface model instead samples the true inter-fiber floor at a few
wavelengths and interpolates.

The window shows ONE wavelength at a time, filling the panel, so a gap a few
pixels wide is actually resolvable by eye; step through the sampled columns
with `wavelength #` (`bg2d_ncol` sets how many there are, 5-7 is usually
enough since scattered light varies slowly with wavelength). Each shows that
column's slit profile on a log scale with its anchors marked and the fitted
curve drawn through them, and the title tracks how many wavelengths are
anchored so far. Left-click adds an anchor **snapped to the
local minimum** (`bg2d_snap`: a click lands near a gap, not in it), right-click
removes the nearest, `c` clears the wavelength on screen, and **Re-seed**
refills every panel automatically. Picking per column matters: a gap that is
clean in the blue can be filled by a bright neighbour in the red, and dropping
that anchor is a local decision. The bottom panel previews the interpolated
surface and reports its median as a fraction of the frame, plus what it would
become at 5% fiber throughput.

The slit-direction fit is `bg2d_slit_method` (`spline3` follows structure
between widely spaced anchors; the polynomial families are steadier when the
anchors are sparse or noisy) with `bg2d_slit_order`. **Accept** stores the
anchors in `bg2d_anchors` and sets `background: surface`; extraction then
subtracts the surface from the frame once, before summing the apertures. With
`background: surface` and no anchors stored, extraction says so and proceeds
unchanged rather than silently skipping the correction. The families are equivalent in exact arithmetic, but the orthogonal
ones stay well conditioned as the order rises or when the windows sit
asymmetrically about the trace -- at order 3 on `-12:-8,8:12` the condition
number is 3 for Chebyshev against 4277 for the plain power series, which is
why chebyshev is the default; choose `polynomial` to match classic IRAF.

This matters most for low-throughput fibers: the flat divides by their small
throughput, so any additive light left in the aperture (scattered light, wings
of a bright neighbour) is amplified by 1/throughput and shows up as a raised
continuum with no sky lines in it.
| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `method` | `boxcar` \| `optimal` \| `joint` | `boxcar` | `boxcar`: sub-pixel aperture sum. `optimal`: Horne profile-weighted (down-weights noisy pixels/wings; needs a sensible `fwhm`). `joint`: all traces of a group fitted together per column with Gaussian + Lorentzian profiles (SMI Paper II), which **deconvolves adjacent-fiber cross-talk** (best for dense fibers; slower; see *Joint extraction* below and the `joint_*` rows). |
| `lower` | float | `-5.0` | Lower aperture edge offset from the trace centre, in pixels (negative). Widen (more negative) to capture more flux; narrow to reduce neighbour contamination. (boxcar/optimal) |
| `upper` | float | `5.0` | Upper aperture edge offset (positive). Keep `upper - lower` close to the fiber profile width. (boxcar/optimal) |
| `trace_order` | int | `3` | Polynomial order of the fiber trace vs dispersion. **Raise** (4–5) if traces are curved; keep low to avoid wiggly fits on short frames. |
| `nsum` | int | `5` | Number of dispersion columns summed when locating/tracking each trace. **Increase** for faint flats (more S/N per step); decrease if traces drift quickly. |
| `clip_neighbours` | bool | `true` | If true, apertures are clipped at the midpoint to the neighbouring fiber to limit cross-talk. Set `false` only for widely spaced fibers. (boxcar/optimal) |
| `fwhm` | float | `3.0` | Fiber spatial profile FWHM (px) for `optimal` and the legacy joint. Set to your measured fiber FWHM. |
| `joint_kernel_reach`, `joint_kernel_oversample`, `joint_kernel_slit_order`, `joint_kernel_smooth`, `joint_kernel_bg_order` | float, int, int, float, int | `0`, `2`, `4`, `0.1`, `2` | `joint_model: kernel`: kernel half-extent (rows; 0 = a pitch), samples per row, Legendre order along the slit, smoothing weight, background order across the flat cut. |
| `joint_kernel_per_trace`, `joint_kernel_trace_pull` | bool, float | `true`, `1.0` | `joint_model: kernel`: a kernel for every trace, all fitted together at each cut and pulled toward the slit series with this weight (0 = no pull). |
| `neighbours` | int | `3` | Legacy joint only (`joint_model: legacy`): adjacent fibers coupled on each side in the banded solve. Couplings beyond are left out of the normal matrix; the SMI Lorentzian wing reaches the third neighbour, so keep 3 for SMI. |
| `joint_model` | `gl` \| `kernel` \| `legacy` | `gl` | `gl`: Gaussian core + Lorentzian wing per trace, calibrated on the trace flat (SMI Paper II). `kernel`: a sampled convolution kernel fitted on the trace flat and stored, the amplitudes alone free on the science. `legacy`: the 0.2.6 joint (Gaussian of `fwhm`, or `profile`), now with the full-inverse variance and no cross-talk correction on top. |
| `joint_wings` | `auto` \| `flat` \| `fixed` \| `none` | `auto` | Source of the Lorentzian wing. `flat`: from the flat itself, with a forward model of the whole slit at every cut (see below). `fixed`: the wing of the instrument description (`wing_fl`, `wing_gamma`). `none`: Gaussian only. `auto`: `flat`. Pinhole data are never used. |
| `joint_slit_order`, `joint_halo`, `joint_halo_q` | int, bool, float | `2`, `true`, `0.53` | Wings `flat`: Legendre order of f_l, log γ (and r_d) along the slit; include the Paper II scattered-light halo (Moffat, power-law index `joint_halo_q`) in the whole-slit model, so it is not absorbed into the wing. |
| `joint_core` | `auto` \| `gaussian` \| `disc` | `auto` | Core of every trace (wings `flat`): `gaussian` as in Paper II; `disc` = flat-topped, the fibre-face disc (radius r_d) convolved with a Gaussian; `auto` = the one that fits the flat better at the middle cut (disc when it lowers the residual rms by more than 20 %). |
| `joint_trace_disc`, `joint_disc_cuts`, `joint_disc_prior` | bool, int, float | `true`, `5`, `0.5` | Disc core: fit the disc radius of every trace, with its centre and core width, over `joint_disc_cuts` adjacent flat cuts inside the whole-slit model; Gaussian pull (rows) toward the whole-slit radius and width for traces the flat does not constrain (0 = no pull). `false` = the radius along the slit for every trace. |
| `joint_flag_resid` | float | `0.025` | Flag traces whose flat residual around the trace (median over the cuts) exceeds this fraction of the peak (log, model, headers JNTFLAG/JNTFLAGS). |
| `profile` | `gaussian` \| `flat` \| `flat+wings` | `gaussian` | Cross-dispersion profile of `optimal` and the legacy joint: a Gaussian of `fwhm`; each fiber's Gaussian core per column from the trace flat; or that core plus each fiber's Lorentzian wing fitted on the same flat (whole-slit model; the instrument's `wing_fl`, `wing_gamma` only with `joint_wings: fixed` or when no flat can be fitted). Never measured on a pinhole. |
| `wing_fl` | float | `0` | Fixed Lorentzian wing peak / core peak (SMI Paper II f_l = η/(1−η)) for `joint_wings: fixed` (and the `flat+wings` fallback); 0 = the instrument description (SMI: 0.03). |
| `wing_gamma` | float | `0` | Lorentzian wing half width (rows), same use; 0 = the instrument description (SMI-300: 13). Paper II gives 11 rows for SMI-200: set `wing_gamma: 11` in the SMI-200 configuration. |
| `joint_segment` | int | `16` | Traces per group, for the calibration comb fit and the extraction solve (Paper II: 16). |
| `joint_ncuts`, `joint_cut_half`, `joint_order` | int | `9`, `10`, `3` | Calibration: flat cuts, columns median-combined either side of a cut, Legendre order of the profile parameters along the dispersion. |
| `joint_reach`, `joint_wing_floor` | float | `0`, `0.002` | Profile extent in rows (the extracted flux is the light within ± reach); 0 = where the profile falls below `joint_wing_floor` of the core peak (capped at 80 rows). |
| `joint_background` | `gaps` \| `surface` \| `none` \| `constant` \| `linear` \| `quadratic` | `gaps` | `gaps`: smooth 2D background measured on trace-free rows (slit gaps and ends) from the residual of the traces model, iterated `joint_bg_iter` times. `surface`: subtract the `bg2d_anchors` surface first. `constant`/`linear`/`quadratic`: a polynomial per group in the solve — in a packed comb these trade off with a common offset or trend of the amplitudes; only for groups that contain gaps. |
| `joint_shift`, `joint_shift_range` | `none` \| `frame`, float | `none`, `4` | `frame`: fit one rigid offset of all traces against the frame before the solve (trace flexure between flat and science, Paper II App. B). |
| `joint_clip` | float | `0` | Reject pixels more than this many sigma from the model and solve again (0 = off). |
| `aperture_file` | path | `""` | Per-fiber apertures on top of `lower`/`upper`: a CSV with `fiber, col, centre, lower, upper` (col `-1` = all wavelengths; up to 50 wavelength knots per fiber, interpolated between them) or the symmetric `fiber, col, centre, half`. A row `fiber, exclude` masks that fiber in the extracted spectra (all methods; a joint extraction keeps it in the model). Excluding a fiber or shrinking its aperture is the mitigation for a fiber flagged by the width check. The extract tuner writes it as `apertures.csv` (click-and-drag editing, table editor, one-click "Same aperture at all λ", contamination map); `fibra apertures <config>` writes a template. (boxcar/optimal) |
| `aploss_correct` | bool | `false` | Aperture-loss correction: every extracted spectrum (science, standard, flat and arc, so the chain stays consistent) is divided by the fraction of the fiber's light its aperture enclosed, computed from the pinhole cross-dispersion profile of the fiber's slit zone. |
| `aploss_profile` | path | `""` | Profile for `aploss_correct`: a pinhole exposure (FITS) or saved pinhole model (`.npz`, the model the cross-talk correction builds), the flat fits of the contamination map (`contamination_fits.npz`), or `flat` (fit the trace flat, cached as `aploss_flat_fits.npz`). Blank falls back to `crosstalk.pinhole` or the cached `crosstalk_model.npz`, then to `flat`. |
| `aploss_ee` | float | `0.98` | Enclosed-energy fraction of the pinhole profile that defines the fiber's total light (equal tails of 1% are excluded). |
| `aploss_wavelength` | `auto` \| `always` \| `never` | `auto` | `auto`: per-wavelength fractions (bin-wise profiles, per-column bounds) only for fibers whose aperture varies with wavelength, one fraction per fiber otherwise; `always`/`never` force either. The fractions used are written as `<frame>_apfrac.fits`; the header carries `APLOSS*`. |

### `wavecal` — wavelength solution (rebins variance with the flux)

The Identify window is organised in four columns: **General** (arc/linelist paths, Load arc, Save/Load sol, pixel masks), **Manual fit** (function, order, wavelength, Add/Fit/Delete/Find rest), **Auto-ID** (method and its parameters), and **Template align** (Shift/Stretch/Adopt). The dispersion direction is now a config parameter, `wavecal.cddir` (0 = try both, +1, -1), set on the parameters tab. In the interactive Identify window you can **Save sol** at any point: the current dispersion solution (fit, marked lines and pixel masks) is written to `identify_solution.json` in the output directory. When a saved solution exists the Identify window re-opens with it applied automatically, and **Load sol** re-applies it at any time — after clearing marks, changing parameters, or in a later session on the same arc. **Pixel masking**: type a range in the *mask px* box (`lo:hi`, comma-separate several) or press **Mask range** and click the left and right edges on the spectrum; masked ranges (grey) are ignored by peak detection, Auto-ID, Find rest from marks and Add — use them for chip gaps or contaminated regions. **Clear masks** removes them; masks are saved and restored with the solution. **Template alignment** (third method, ideal at high resolution where the dispersion is nearly constant): press **Shift** to overlay a synthetic arc built from the linelist (green, intensities log-scaled to the data, each peak labelled with its wavelength; the template is confined to the supplied wmin–wmax window) and drag left/right to set the zero point; press **Stretch** and drag to rescale the dispersion about the grab point; for curved solutions press **Warp** and drag one of the purple handles to bend the template locally — the warp is a smooth monotone curve through all handles (the *handles* box sets how many, default 4 = cubic freedom; changing it resamples without moving the template). When the green lines sit on the data, press **Adopt** — every aligned line landing on a detected peak becomes a (pixel, wavelength) mark (blended doubles are skipped and counted) and the solution is fitted immediately. Refine with Fit/Find rest, then Accept or Save sol as usual.

**Your identifications are the solution.** When you *Accept & Next* in the
interactive Identify window, the marked (pixel, wavelength) pairs are written
to `identify_lines.txt` in the output directory and `wavecal.identify_lines`
is pointed at it. From then on the batch pipeline fits the reference solution
from **exactly those user-identified lines** — no automatic identification
runs — and reidentify propagates only them to every fiber (the product's
provenance log records `identify=user(N lines)`). Clear
`wavecal.identify_lines` to return to Auto-ID.

Needs `--arc <arc_rss.fits>` at run time and a `linelist`.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `linelist` | str (path) | `""` | Arc line list: one wavelength per line, optional second column = relative intensity. **Required** for wavecal; if blank the stage is skipped. |
| `kind` | `legendre` \| `chebyshev` \| `poly` \| `spline3` | `legendre` | Functional form of w(pixel). `legendre`/`chebyshev` are stable for smooth dispersions; `spline3` for awkward, non-polynomial solutions. |
| `order` | int | `3` | Polynomial order (or spline knot count). **Raise** for curved dispersions, but keep well below the number of identified lines to avoid overfitting. |
| `cdelt` | float | `0.5` | **Approximate** dispersion in Å/pixel — the seed for the autoidentify search. Set this to your instrument's nominal Å/px; it does not need to be exact. |
| `cdsearch` | float | `0.1` | ± range (Å/px) searched around `cdelt`. Widen if `cdelt` is uncertain; narrow to speed up and avoid false matches. |
| `min_snr` | float | `5.0` | Minimum S/N for an arc line to be detected. **Lower** to use fainter lines (denser solution); raise if noise peaks are being picked up. |
| `fwhm` | float | `4.0` | Expected arc-line FWHM (px); sets the minimum peak separation. Match to your arc-line widths. |
| `reidentify_mode` | `refit` \| `shift` | `refit` | How neighbouring fibers inherit the reference solution. `refit`: re-fit each fiber (best, follows slit curvature). `shift`: apply the reference rigidly shifted (faster, use if per-fiber lines are too sparse to refit). |
| `reidentify_window` | int | `5` | Recentring window (px) used to refine each line's position per fiber before the per-fiber fit. Match to your arc-line width; too small misses the line, too large picks up neighbours. |
| `reidentify_max_shift` | int | `60` | Maximum cross-correlation shift (px) searched between adjacent fibers when seeding each fiber from its neighbour. Raise for strongly curved slits; lower to avoid locking onto the wrong line family. |
| `reidentify_nlost` | int | `-1` | Allowed number of lost lines per fiber before that fiber is flagged in QA. `-1` = auto (derive from the reference line count). Set a fixed number to make the flag stricter/looser. |
| `reidentify_trace` | bool | `true` | `true`: step outward fiber-by-fiber from the reference (IRAF-like; robust to slit curvature). `false`: reference every fiber directly to the central aperture (faster, only safe for near-straight slits). |
| `flux_conserve` | bool | `true` | `true`: cumulative flux-conserving rebin (preserves total counts — correct for spectrophotometry). `false`: interpolate the flux density with `interp`. |
| `interp` | `linear` \| `poly3` \| `poly5` \| `spline3` \| `sinc` | `linear` | Reconstruction kernel used **only** when `flux_conserve: false` (ignored otherwise). Higher orders are smoother but can ring near sharp lines; `sinc` is band-limited (see `nsinc`). |
| `output_sampling` | `linear` \| `log` \| `native` | `linear` | Output wavelength grid. `linear`/`log`: rectify every fiber onto a common grid. `native`: **do not resample** — keep the pixel grid and attach a per-pixel wavelength map. See the pitfall about `native` below. |
| `output_w1` | float | `0.0` | Output start wavelength (Å). `0` = auto from the solutions (min across fibers). Set to pin the blue edge of the common grid. |
| `output_w2` | float | `0.0` | Output end wavelength (Å). `0` = auto (max across fibers). |
| `output_dw` | float | `0.0` | Output dispersion (Å/pixel for `linear`, Δlog for `log`). `0` = auto (median of the solutions). Set to force a specific sampling. |
| `output_nw` | int | `0` | Output pixel count. `0` = auto (spans `w1..w2` at `dw`). Set to force a fixed array length. |
| `nsinc` | int | `21` | Sinc interpolation kernel half-width (px); used **only** when `interp: sinc`. Larger = closer to ideal band-limited interpolation but slower. |
| `save_wave_ext` | bool | `false` | Also write a per-pixel `WAVELENGTH` extension alongside the rectified flux (in addition to the linear/log WCS in the header). Useful for non-linear grids or downstream tools that read an explicit wavelength array. |
| `wmin` | float | `0.0` | Lower wavelength bound (Å) to restrict the line list; `0` = unset. Set to your blue cutoff to stop the matcher locking onto the wrong catalogue region. |
| `wmax` | float | `0.0` | Upper wavelength bound (Å); `0` = unset. |

The interactive `tune wavecal` window runs three sub-stages and each reads the
config and writes the user's choices back to it:
**IDENTIFY** (reference fiber) uses `linelist`, `kind`, `order`, `cdelt`,
`cdsearch`, `min_snr`, `wmin`, `wmax`, `identify_method`;
**REIDENTIFY** (all fibers) uses `reidentify_mode`, `reidentify_window`,
`reidentify_max_shift`, `reidentify_nlost`, `reidentify_trace`;
**DISPCOR** (rectify/output) uses `output_sampling`, `output_w1/w2/dw/nw`,
`flux_conserve`, `interp`, `nsinc`, `save_wave_ext`. Set any of them on the
Parameters tab (or in the YAML) and the corresponding window opens pre-filled.
A headless `fibra run … --stage …,wavecal` honours exactly the same fields.

**The wavelength-calibrated arc** (`wavecal.save_arc`, on by default). The arc
is rectified through the SAME solutions and the SAME dispcor settings as the
science and written to `<out>/arc_rss_wcal.fits`, so its grid and its
CRVAL1/CDELT1/CRPIX1/CTYPE1 cards are identical to the science product's, not
merely similar. That makes the arc a first-class product you can push through
the rest of the pipeline: combine N copies (or N arc exposures) with the same
offsets you use for the science, cube the result, and the arc cube's `WAVE`
extension and axis-3 WCS are the science cube's by construction. Two uses
follow -- verifying the wavelength axis end to end (the arc cube's lines should
sit at their catalogue wavelengths in every spaxel), and measuring the
the arc spectrum of every spaxel from the `ARC` extension (see the cube
section), which is what you fit line widths on. Set `save_arc: false` to skip the extra product.

### `flexure` — sky-line wavelength zero-point check (Tier 3)

Runs after `wavecal`. Centroids known night-sky lines and removes the median offset from
their catalog wavelengths. No resampling, so the variance array is untouched. Writes
`FLEXSHFT`/`FLEXNLIN` to the header.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `enable` | bool | `true` | Measure and remove the flexure zero point. Set `false` to skip entirely. |
| `max_shift` | float | `5.0` | Reject sky-line matches that fall more than this many Å from catalog (guards against mis-IDs). |
| `search` | float | `4.0` | ± window (Å) to locate each reference sky line. Widen if your zero point is far off. |
| `use_sky_only` | bool | `true` | Measure on sky fibers only (needs an `is_sky` fiber map). `false` uses all fibers. |
| `sky_lines` | list of float | `[]` | Night-sky emission lines used as the flexure ruler (Å), e.g. `[5577.3, 6300.3, 6863.9]`. Empty = a built-in bright **optical** set. **Set this for UV/NIR instruments** or a custom sky-line list. |

### `flatfield` — fiber flat-fielding (one stage; runs BEFORE wavecal, in pixel space)

> In the standard `target: flat` mode, a frame recognised as a FLAT (by the manifest, or because it is the configured flat path) is never processed past this stage — lamp exposures are calibrations, not reduction targets.

`flatfield` is a **single stage** that performs proper fiber flat-fielding: build a
**master flat** from the flat frame (normalise it, then illumination-correct it) and
**divide the science by it**. It produces **one** object product — the flat-fielded
science (`*_ff.fits`) — and writes the master flat once per run as a shared
diagnostic, `master_flat.fits` (never one per object). The stage reads two config
sections, `flatnorm` (how the flat is normalised) and `illum` (the illumination
correction applied to the flat). On the GUI those appear as two Parameters sub-tabs
and are editable when the `flatfield` stage is ticked.

It happens in detector-pixel space, so in the canonical chain `flatfield` runs
*before* `wavecal` (the science and the freshly extracted flat share the detector
grid; `wavecal` rectifies the flat-fielded science afterwards). The flat-field
cannot run after `wavecal` — the science would be on a wavelength grid while the
flat is in pixels — and the stage guards against that with a clear error.

The three internal steps:
1. extract the flat frame with the science trace and normalise it per fiber
   (continuum removed) → the normalised master flat (`flatnorm` section);
2. illumination-correct the master flat (`illum` section);
3. divide the science by the master flat (`flux /= flat`, `var /= flat²`;
   dead/near-zero flat pixels are guarded and left untouched) → `*_ff.fits`.

All the illumination noise fixes are OPTIONAL and off by default: the stock
`illum.model: pointwise` reproduces the legacy per-fiber divide exactly, and
`flatnorm.propagate_flat_var: false` restores the legacy flat-field variance.
Edge-fiber noise from a strong throughput gradient: set `illum.model: smooth`
(with `illum.flat_path`) to divide by a fitted factorised surface
`t = a_f * g(x) * V(slit, x)` instead of a per-fiber/per-pixel measurement —
the correction's own noise collapses while the true gradient is preserved, and
its residual scatter is propagated into the variance. `illum.min_throughput`
FLAGS fibers below a relative floor instead of boosting them;
`illum.shrinkage: true` uses the Wiener form `t/(t^2+sigma_t^2)` (bounded
variance, small book-kept bias); `illum.gray_from_sky: true` measures per-fiber
gray factors on the brightest sky lines of each science frame and divides the
frame by them before the sky is subtracted (skysub stage, after wavecal and
flexure; factors in `<frame>_skygray.csv` and the SKYG* header cards). The
flat-fielding division also propagates the master flat's own variance, so edge
fibers carry honest errors and downstream inverse-variance weighting
de-weights them automatically.

> Legacy note: configs that listed the old `flatnorm` and `illum` *chain* stages
> are migrated automatically on load to a single `flatfield` stage placed before
> `wavecal` (the YAML is rewritten). `flatnorm`/`illum` remain only as config
> sections.

**`flatnorm` section** — normalise the FLAT (var /= fit²)

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `target` | `flat` \| `science` | `flat` | `flat`: build a master flat from the flat frame and divide the science by it (correct fiber flat-fielding → `*_ff.fits`). `science`: legacy — self-normalise the science in place (no separate flat; `*_ff.fits` is then the self-normalised science). |
| `flat_path` | str (path) | `""` | Raw 2-D flat frame used to build the master flat (extracted with the science trace). Blank ⇒ use `extract.trace_flat`. Only used when `target: flat`. |
| `method` | `polynomial` \| `chebyshev` \| `legendre` \| `cubicspline` | `chebyshev` | Continuum basis fit per fiber of the flat. `chebyshev`/`legendre` for smooth lamp shapes; `cubicspline` for wiggly responses. |
| `order` | int | `5` | Polynomial degree or spline knot count. **Raise** to follow structured lamp spectra; keep modest to avoid absorbing real features. |
| `sigma` | float | `3.0` | MAD-based rejection threshold while fitting the continuum. Lower to reject more; raise to keep more points. |
| `iters` | int | `5` | Max sigma-clip iterations. |
| `edge_cut` | int | `100` | Pixels masked at **each** end before fitting (shields the fit from detector roll-off). |
| `apply_throughput` | bool | `true` | Re-impose relative fiber throughput (max-of-means, ceiling 1.0) into the master flat. If you let the `illum` section handle throughput, consider `false` here to avoid double-counting. |

**`illum` section** — illumination correction applied to the master flat (var /= factor²)

See also §7 for switching this off. In flat-field mode the factor is applied to the
**master flat** (then the science is divided by it). In legacy
`flatnorm.target: science` mode it is applied directly to the science.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `source` | `fibermap` \| `flat` \| `flat_sky` \| `none` | `fibermap` | Where the per-fiber factor comes from. `fibermap`: a CSV column. `flat`: per-fiber flat mean. `flat_sky`: Tier-0 flat/sky ratio. `none`: no illumination step (the science is still divided by the normalised flat). |
| `csv_column` | str | `illum_correction_factor` | Fiber-map column read when `source: fibermap`. |
| `flat_path` | str | `""` | Flat-frame RSS used when `source: flat`/`flat_sky` to derive the factor. |
| `sky_path` | str | `""` | Sky-emission RSS used when `source: flat_sky`. |

The flat-field stage performs BOTH corrections, in this order:

1. **illumination correction of the extracted flat** (`illum.source`) -- the
   dome/lamp does not illuminate the fibers the way the sky does, so the raw
   flat's fiber-to-fiber (and, for `model: smooth` / `flat_sky`, wavelength-
   dependent) levels are corrected first;
2. **flat normalisation** -- each fiber of the corrected flat is divided by its
   own smooth continuum (which keeps the lamp's spectral shape out of your
   science) and the relative throughput is re-imposed -> the master flat;
3. the science is divided by that master flat -> the `_ff` product.

Order matters. `normalise_flat` derives its throughput profile from the
per-fiber continuum fits, so those fits must see illumination-corrected data.
For a pure per-fiber scalar the two orders nearly commute, but for any
wavelength-dependent correction they do not: on a synthetic dome with a colour
tilt across the slit, correcting first leaves a 0.19% residual red/blue
gradient versus 11.9% the other way round.

`flatnorm.throughput_reference` sets what the re-imposed throughput profile is
normalised by: `median` (new default) anchors on the typical fiber, so
flat-fielding preserves the frame's count scale; `max` is the legacy
ceiling-1.0 behaviour, which anchors on a single fiber and multiplies every
count by 1/median(profile) -- the reason flat-fielded frames came out
uniformly brighter (x1.29 on the SMI-300 data). The fiber-to-fiber correction
is IDENTICAL in both; only the overall scale differs.

The `_ff` product now records what the master flat contained: its
`illum`/`flatnorm` history lines are copied in prefixed `[master flat]`, and a
flat built WITHOUT an illumination correction stamps
`NO illumination correction applied`. Two header cards summarise it --
`FFPROFHI` (the flat's per-fiber throughput max/min) and `FFSCALE` (the median
count scaling applied). Check these first when a flat-fielded frame looks
wrong: previously the illum log lived only on master_flat.fits, so the science
product gave no way to tell whether the correction had run.

If `illum.source` is set but its input is unavailable (no CSV column, no flat
path), the stage now prints a loud WARNING and continues with the bare
normalised flat -- previously this was a silent skip, which left fiber-to-fiber
throughput only partly corrected with no indication in the log. The extracted
flat often carries no fiber map of its own; the stage falls back to the run's
configured `paths.fibermap` so `source: fibermap` works on the flat.

### `crosstalk` — wing cross-talk correction (within extract)

The correction is entirely OPTIONAL: it stays off while `crosstalk.pinhole`
is blank (the default), and `crosstalk.enabled: false` switches it off even
with a pinhole configured. Set `crosstalk.pinhole` to a raw pinhole-mask frame and extraction is followed
by a wing cross-talk correction. Each of the `n_traces` pinhole traces defines
one slit zone (assignment is nearest-pinhole in y, i.e. symmetric about every
trace); its cross-dispersion profile is recorded out to `halfwidth` px in
`nxbins` dispersion bins. Fiber locations come from the same trace the
extraction uses; integrating a source fiber's zone profile over its
neighbours' apertures gives the contamination fraction as a function of
separation, scaling linearly with the source's measured flux. The correction
reaches `max_dist` px from each trace centre (0 = automatic: where the
strongest wing drops below `wing_floor` of its peak) and solves
`(I+C) F_true = F_meas` per column (`mode: solve`; `subtract` is the
first-order single pass). Pick `halfwidth` to cover the reach you want; the
frame background is taken from the pinhole exposure's empty inter-trace rows
so heavy wings are measured without bias. The model is cached as
`crosstalk_model.npz` in the output dir and rebuilt when the pinhole file is
newer.

### `skysub` — zoned fiber-domain sky subtraction

`skysub.split_nt_sign: true` treats the two DIRECTIONS of non-telecentricity
as separate zone families: the requested `num_zones` is divided between the
negative and the positive side (4 => 2 + 2; an odd count gives the extra zone
to the side with more object fibers), a hard boundary sits at NT = 0 so no
zone ever straddles it, and zones are numbered most-negative first. Off
(default) keeps the classic behaviour of binning on |NT|, where each zone
mixes both signs. The Step-1 zoning window has a "split +/- NT" checkbox next
to Re-zone.

Two statistical upgrades are on by default. `skysub.subtract_model` restricts
the spatial sky-line fit to columns where the sky fibers actually show line
flux (above `line_threshold` x the column noise, widened by `line_grow` px):
at every other wavelength the line model is exactly zero, so object fibers no
longer inherit a fresh noise realisation (~sigma * sqrt((order+1)/N_sky)) at
every pixel — the classic "sky subtraction stays noisy whatever the order"
leak. `skysub.ivar_weight` makes the continuum fits, the per-column spatial
line fits and the master-sky combination inverse-variance weighted, so noisy
fibers and pixels stop steering the sky model (this is where the honest
variance from the illumination work pays off). Set either to `false` for the
exact legacy behaviour; note the spatial fit interpolates (weights can't
help) when `skyline_order` reaches `N_sky - 1`, so keep the order a couple
below your sky-fiber count.

Like the order lists, the sky/all-fiber choice is per-zone:
`skysub.skyline_use_all_by_zone` overrides `skyline_use_all` zone by zone
(index = zone as numbered in Step-1; `null` entries fall back to the scalar;
`[]` = scalar everywhere). The Step-3 window's "Sky Fibers Only / All Fibers"
radio now seeds from and persists to this list per zone, exactly like the
spatial order slider.

**Zones from the fiber database** (`zoning: database`, selectable in the
tuner's Step-1 radio: auto | none | database): put a `zone_coord` column in
the fiber-database CSV holding each fiber's zone id (integers; e.g. slit-block
zones — SMI-300: four blocks of 61 fibers, each halved into two zones of
31 + 30). The ids are used VERBATIM: one zone per distinct id, dense-ranked
ascending, with no quantile binning, no `num_zones` target, and no capping by
`min_sky_per_zone` — though zones holding fewer sky fibers than
`min_sky_per_zone` still build their master sky continuum from the global sky
pool, as always. With few sky fibers per zone, pair this with
`skyline_use_all: true` so the line fits stay well populated. If `zone_coord`
looks continuous (more than max(16, n_fibers/4) distinct values) the mode
refuses rather than creating one zone per fiber.

The old `fibermap` mode — which quantile-binned `zone_coord` into `num_zones`
bins — has been REMOVED. On a column holding discrete ids the quantile edges
collide, so some zones came out empty and others merged (SMI-300's 8 slit
zones collapsed to 6, counts 61/61/31/30/31/30) while the tuner still
reported 8. `fibermap` and `labels` in an existing config are accepted as
legacy aliases for `database`, with a printed note.

The per-column spatial sky-line fit uses each fiber's ACTUAL row as the
independent variable, not its index among the fitted fibers. This matters for
sky-fibers-only fitting: sky fibers are unevenly spaced, so index space is a
nonlinear stretch of slit space, and a polynomial fitted in the index and read
off at uniformly spread points is a different function of slit position -- worst
where the sky spacing is most uneven, which is usually the slit ends. In row
space the fit is equivalent to IRAF `fit1d(axis=2, sample=...)`, which fits
against aperture number. All-fiber fitting was unaffected either way, since
there index and row coincide.

**Matching an IRAF ms_ss script exactly.** Two settings beyond the fit1d
recipe below are needed, both added for this purpose:
`continuum_iters` (the script's `nit=10` on the per-fiber `axis=1` fit; fibra's
default is 5) and `subtract_sky_continuum: false` (the script's
`sub_skycont=no`). The second matters more than it looks: fibra subtracts the
master sky CONTINUUM by default, the script's product keeps it, and that single
switch is a near-constant offset between the two outputs -- on SMI-200 data it
measured +23.9 counts with a row-to-row scatter of 0.19. Also set
`skysub.mask` to exclude the columns outside the script's `x1:x2` range, since
a per-column spatial fit that includes the unexposed edges is distorted there.

**Matching the classic IRAF fit1d sky-line recipe** (e.g. the HexPak
`hexpak_ms_ss.cl` script, `fit1d(axis=2, sample=all, order=4, high=2, low=3,
nit=10)`): set `zoning: none`, `skyline_use_all: true`, `skyline_order: 4`
(fit1d order 4 = cubic-quartic-class slit shape), and leave the new clip
defaults (`line_high_sigma: 2.0`, `line_low_sigma: 3.0`, `line_clip_iter: 5`;
raise to 10 for the exact script). The asymmetric clip is what makes fitting
on ALL fibers safe: object emission is strictly positive and is rejected at
2 sigma, while sky-line flux — common to every fiber — survives; ~all fibers
per column then makes the fit noise negligible (adds in quadrature as
sqrt((order+1)/N_fibers)) and samples the slit-shape densely instead of
interpolating between sparse sky fibers. The clip only engages when the fit
has at least max(8, 2*(order+2)) fibers, so sky-only configurations are
bit-identical to before. The per-fiber continuum fit (`continuum_order: 3`)
already matches the script's `fit1d(axis=1, order=cfito)`.

Every skysub run now prints a per-zone noise AUDIT using the sky fibers as
ground truth (their post-subtraction residual should be pure photon noise):
`continuum residual N.NNx photon, sky-line residual M.MMx photon`. Read it as:
~1x everywhere = you are at the photon limit and no skysub knob can help
further (the remaining noise is the data's); >>1 at LINES only = LSF /
wavelength mismatch between fibers (a systematic, not statistics — resolution
varies along the slit); >>1 at CONTINUUM = the variance chain or the sky
model is off (check flat/illum variance settings).

Wavelength masking: `skysub.mask` takes ranges `lo:hi[,lo:hi]` in Angstrom (chip gaps, detector defects, strong object emission). Masked ranges are excluded from the continuum and sky-line fits and pass through the line model unaltered. In the interactive step-2 window: `Mask range` (two clicks on the spectrum), the `mask A` box, or `Clear masks`; the grey spans appear on steps 2-4 and the set persists to the config.

Wavelength masking: set `skysub.mask` to ranges like `6270:6292,6860:6890` (Angstrom) or use the step-2 window's Mask range / Clear masks buttons and the `mask A` box, exactly like Identify's pixel masks. Grey bands appear on steps 2-4; masked ranges are excluded from every continuum fit and the per-column sky-line model skips them, so the data there passes through unaltered — meant for chip gaps, detector defects, and strong object emission the sky model must not eat.

If a skysub run reports `skipped`, the log now states why (missing input product, zoning constraint, …). The interactive preview falls back to the configured `paths.fibermap` CSV when the RSS product carries no FIBERMAP extension. With `cosrem.method: temporal`, the object stack is built lazily — only when a frame actually executes the cosrem stage, never during, e.g., a skysub-only run.

See also §7 for the non-telecentricity behaviour.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `zoning` | `auto` \| `none` \| `database` | `auto` | **How** the zones are made. `auto`: the `zone_by` quantity is binned into zones. `none`: one global sky. `database`: the fiber map's `zone_coord` column used VERBATIM as zone ids (ignores `zone_by`, `num_zones`, `min_sky_per_zone`). (Legacy values: `instrument` → `auto`; `fibermap`/`labels` → `database`; `radius`, `throughput`, `flux`, `slit`, `column` → `auto` with that `zone_by`.) |
| `zone_by` | `nt` \| `radius` \| `throughput` \| `flux` \| `slit` \| `column` | `nt` | **What** `auto` bins into zones. `nt`: the instrument's non-telecentricity, i.e. the input angle of the light at each fiber (`input_angle` is accepted as a name for it); the zone count is capped so each zone holds `min_sky_per_zone` sky fibers, and a telecentric instrument or a frame without sky fibers gets one global sky. `radius`: on-sky distance from `zone_center`. `throughput`: relative fiber throughput — `zone_column` if set, else the extracted flat (`flat_rss.fits` in the output folder), else a `corrected_relative_throughput` / `relative_throughput` / `throughput` column. `flux`: each fiber's median flux in the frame itself (`zone_flux_window`), so zones can differ between exposures. `slit`: position along the slit (trace number). `column`: any numeric fiber-map column named by `zone_column`. For all but `nt` the boundaries are `zone_edges` if given, else `num_zones` zones of equal object-fiber count, and `min_sky_per_zone` does not cap the count. |
| `zone_column` | str | `""` | `zone_by: column`: the fiber-map column to bin on. `zone_by: throughput`: an optional column to use instead of the extracted flat. |
| `zone_center` | `"x,y"` | `""` | `zone_by: radius`: centre in arcsec (fiber-map `sky_x`, `sky_y`); blank = median position of the object fibers. |
| `zone_edges` | list | `[]` | Explicit zone boundaries in the units of the `zone_by` quantity, e.g. `[2.5, 5, 7.5]` (radius in arcsec) → 4 zones. `[]` = equal object-fiber populations. |
| `zone_flux_window` | `lo:hi[,lo:hi]` Å | `""` | `zone_by: flux`: wavelengths over which each fiber's median flux is taken (e.g. a line-free band); blank = all. |
| `zone_sky_assign` | `auto` \| `own` \| `spread` | `auto` | How sky fibers join zones made by `radius`, `throughput`, `flux`, `slit` or `column`. `own`: by their own value. `spread`: ranked by value and spread evenly over the zones, so each zone has sky fibers even when the quantity means little for sky fibers parked away from the field. `auto` = `spread` for `radius`, `own` otherwise. |
| `num_zones` | int | `4` | **Target** number of sky zones. The effective count is capped so it does not exceed `n_sky // min_sky_per_zone`: `effective = min(num_zones, n_sky // min_sky_per_zone)`. `1` (or `zoning: none`) = a single global sky. Zone edges are **object-fiber percentiles**, so each zone holds a similar number of *object* fibers (concentric non-telecentricity rings of roughly equal population). Sky fibers fall into whichever zone their own NT lands in. |
| `continuum_order` | int | `3` | Order of the per-fiber continuum fit (to isolate sky lines). Raise for structured continua. |
| `continuum_type` | `Chebyshev` \| `Legendre` \| `Spline3` | `Chebyshev` | Basis for the per-fiber continuum fit. |
| `continuum_sigma` | float | `3.0` | Sigma-clip threshold for the continuum fit (rejects emission peaks). |
| `skyline_order` | int | `2` | Order of the **spatial** Chebyshev that models how each sky line varies across fibers in a zone. Raise if the sky line strength varies non-linearly across the field. |
| `skyline_use_all` | bool | `false` | If true, fit the spatial sky-line model on **all** fibers in a zone; if false, on **sky fibers only** (default, avoids absorbing object flux). |
| `sky_combine` | `mean` \| `wmean` \| `median` \| `sigma_clip` \| `minmax` | `sigma_clip` | How fiber spectra are averaged into the sky: the master sky continuum, and the sky lines when `skyline_model: average`. `wmean` weights by inverse variance. `sigma_clip` iterates `master_iterations` times, rejecting values beyond `master_sigma` × `sky_clip_scale` from `sky_clip_center`, then combines the rest with `sky_clip_combine`. `minmax` drops the `sky_nlow` lowest and `sky_nhigh` highest values per pixel. The default (sigma_clip, mean centre, std scale, auto combine) is the sigma-clipped mean of earlier versions, unchanged. |
| `sky_clip_center` | `mean` \| `median` | `mean` | Centre of the sigma clip. `median` resists object light in the fibers being averaged. |
| `sky_clip_scale` | `std` \| `mad` | `std` | Width of the sigma clip. A mean-centred std clip cannot reject a single outlier among N fibers beyond (N−1)/√N σ; `median` + `mad` can (needs ≥ 5 fibers). |
| `sky_clip_combine` | `auto` \| `mean` \| `wmean` \| `median` | `auto` | How the values that survive `sigma_clip` or `minmax` are combined; `auto` = `wmean` with `ivar_weight` on, else `mean`. |
| `sky_nlow`, `sky_nhigh` | int | `1`, `1` | `minmax`: values dropped at each pixel. |
| `master_source` | `zone_sky` \| `zone_all` \| `global_sky` \| `global_all` | `zone_sky` | Fibers averaged into the master sky continuum: the zone's sky fibers (all sky fibers when the zone has fewer than `min_sky_per_zone`), every fiber of the zone, every sky fiber, or every fiber of the frame. `*_all` takes in object light, so pair it with `median` or a median-centred clip. |
| `skyline_model` | `fit` \| `average` | `fit` | `fit`: a spatial polynomial of `skyline_order` across the fitting fibers, so each line can change across the zone. `average`: a single line spectrum per zone, the `sky_combine` average of the fitting fibers (sky fibers, or all fibers with `skyline_use_all`). |
| `master_iterations` | int | `5` | `sigma_clip`: clipping iterations. |
| `master_sigma` | float | `3.0` | `sigma_clip`: clip threshold in units of `sky_clip_scale`. |
| `min_sky_per_zone` | int | `6` | Two roles. (1) It caps the zone count: `effective zones = min(num_zones, n_sky // min_sky_per_zone)`, so raising it gives fewer zones. (2) It is the per-zone sky-pooling threshold: because the edges are object-driven, a zone can end up sky-poor, so any zone holding fewer than this many sky fibers builds its master sky continuum from **all** sky fibers (a global pool) instead of just its own. Ignored when there are no sky fibers. |
| `nt_per_arcsec` | float | `0.0` | Non-telecentricity per arcsec of radial offset — the radius→arcsec calibration for the zone coordinate. `0` = use the instrument's built-in `nt_scale`. Editable in the main **Parameters** tab (its value is read live by the skysub Step-1 GUI). Scaling is constant across fibers, so it rescales the non-telecentricity axis without on its own changing which fibers land in which zone. |
| `use_sky_fibers` | bool | `true` | Whether the fiber map's sky fibers (`Type='sky'`) are used for zoning. `false` = ignore them and build **one global sky** model (equivalent to `zoning: none`). Set from the **sky fibers? (Yes/No)** radio in the skysub Step-1 GUI, or here. |
| `n_sky_groups` | int | `0` | Number of sky-fiber groups (the offset bundles the sky fibers form on the focal plane). `0` = detect automatically with friends-of-friends; a positive value forces **exactly** that many groups (single-linkage agglomeration). The grouping drives both the Step-1 preview windows and the per-cluster offset that remaps each bundle onto the object non-telecentricity range. Set from the **# sky groups (0=auto)** slider in the skysub Step-1 GUI, or here. |

**Per-zone orders (advanced).** When `zoning` is not `none`, you can give each
non-telecentricity zone its **own** continuum and sky-line order. The natural way
is the interactive tuner — it already walks zone by zone (Step 2 continuum, Step 3
sky lines), so just set the order on each zone and Accept; your choices are saved
as `continuum_order_by_zone` / `skyline_order_by_zone` (lists indexed by zone).
They also appear in the **Parameters** tab and can be edited in the YAML, e.g.
`continuum_order_by_zone: [3, 5, 4]`. An empty list (the default) means "use the
scalar `continuum_order` / `skyline_order` for every zone", and any missing/short
entry falls back to that scalar. They have no effect with `zoning: none`.

**Per-zone sky choices.** In the same way, `sky_combine_by_zone`,
`master_source_by_zone` and `skyline_model_by_zone` set the averaging method, the
fibers averaged into the master sky and the line model zone by zone, alongside
`skyline_use_all_by_zone` (sky or all fibers for the lines) and the two order
lists. Each is a list indexed by zone; `null` or a missing entry uses the scalar.
For example, a zone near the galaxy centre can model its lines on sky fibers only
with a spatial fit, while an outer zone averages all of its fibers with a median:

```yaml
skysub:
  zoning: auto
  zone_by: radius                   # or nt (input angle), throughput, flux, slit, column
  zone_edges: [3.0, 6.0]            # 0-3", 3-6", beyond 6"
  skyline_use_all_by_zone: [false, false, true]
  skyline_model_by_zone: [fit, fit, average]
  skyline_order_by_zone: [1, 2, 1]
  sky_combine_by_zone: [sigma_clip, sigma_clip, median]
  master_source_by_zone: [zone_sky, zone_sky, zone_all]
```

The tuner sets all of these as it walks the zones: Step 1 has a **zoning** list
(`auto`/`none`/`database`) and a **zone by (auto)** list (`nt (input angle)`,
`radius`, `throughput`, `flux`, `slit`, `column`), with boxes for the column,
centre, edges, flux window and how sky fibers join; Step 3 has the **line model** and its **average**; Step 4
has the **average** and **fibers averaged** for the master sky. Each sky-subtracted
product records the zoning in `SKYZONE` (e.g. `auto by radius`)/`SKYNZONE` and, per zone,
`SKYZ<n> = average/fibers/line model/number of fibers averaged`.

### `stdcor` — standard-star extraction (2-D Moffat over fibers → 1-D spectrum)

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `n_bins` | int | `30` | Wavelength bins in which the 2-D Moffat centroid/width is fit before splining across λ (captures ADR + seeing). **More** bins track chromatic effects better but need S/N per bin; fewer for faint standards. |
| `radius_pitch_factor` | float | `4.0` | Star aperture radius = factor × median fiber pitch — which fibers are included in the fit. **Raise** for large seeing / wide PSF wings; lower to exclude neighbours. |
| `moffat_beta` | float | `2.0` | Moffat PSF power index (β/q) for the 2-D star fit. `2.0` suits most seeing-limited data; **raise** for a more Gaussian core, **lower** for heavier wings, to match your instrument+site PSF. Also sets the α→FWHM conversion reported in the header. |
| `fix_fwhm` | bool | `False` | Freeze the Moffat width across wavelength to the white-light fit — one seeing FWHM for the whole spectrum (ADR centroids still per-bin). `False` keeps the width free per bin, following chromatic seeing. Toggle in the tuner ("Moffat width" radio) and press *Re-extract*. |

`stdcor.flux_estimator` selects how the per-column flux is measured.
`aperture` (default) sums the background-subtracted data over the star fibers
and applies a model aperture correction; the background comes from the outer
ring of star fibers, so the fitted width only enters through a few-percent
tail term — a 50% width error moves the flux by ~15%, not 60%. `model` is
the analytic Moffat integral pi*A*alpha^2/(beta-1): exact when the PSF is
truly the fitted Moffat, but its error is unbounded when the free width
drifts. The stdcor log prints the white-light vs per-bin alpha ratio and the
median aperture correction — if that ratio sits far from 1, the two
estimators will disagree and `aperture` is the one to trust. The recommended
combination is `fix_fwhm: false` with `flux_estimator: aperture`.

If an existing `_std1d` file states the wrong wavelength range — stale
`CRVAL1`/`CDELT1` inherited from the parent frame's header — repair it in
place with `fibra fixwcs <file>_std1d.fits`: the header is restamped from the
file's own WAVE extension (log-rectified grids get the `CTYPE1=LOG`
convention) and the leftover spatial axis-2 cards are removed. Files without
a WAVE extension are skipped unless you supply the truth via
`--crval`/`--cdelt`. Reading such files inside fibra is already safe: the
WAVE extension always wins and the stale cards are corrected on load.

### `fluxcal` — absolute flux calibration (var ×= factor²)

Catalog, extinction and standard-spectrum paths are cleaned of stray whitespace/quotes/non-breaking spaces before use (the classic “file is present but not found”), and a genuinely missing file now reports the path's repr plus the closest names in that directory.

The interactive tuner also opens a **Catalog & Observation** window (Tier-0's diagnostic panels): observed F_ν raw + extinction-corrected, the catalog F_λ profile, and the catalog F_ν on a log scale, with the sampled band points marked in red — the catalog values behind every sensitivity point, visible while you fit.

Needs `--std` and a `catalog` at run time.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `catalog` | str (path) | `""` | Standard-star catalog: columns wavelength, F_λ × 10⁻¹⁷ erg/s/cm²/Å. **Required**; if blank, fluxcal is skipped. |
| `extinction` | str (path) | `""` | Atmospheric extinction table (wavelength, mag/airmass). Blank = no extinction term. |
| `telescope_diameter_m` | float | `2.0` | Primary mirror diameter (m); sets the collecting area in the counts→flux conversion. **Set to your telescope.** |
| `function` | `spline3` \| `legendre` \| `chebyshev` | `spline3` | Basis for the sensitivity-curve fit (in log-F_ν). `spline3` follows structured response; polynomials for smooth ones. |
| `order` | int | `6` | Sensitivity-fit order (or spline knots). Raise to follow a wiggly system response; keep modest to avoid fitting noise. |
| `low_reject` | float | `2.5` | Lower sigma-rejection on the sensitivity points (drops bad/telluric-contaminated bands). |
| `high_reject` | float | `2.5` | Upper sigma-rejection on the sensitivity points. |
| `niter` | int | `5` | Sensitivity-fit rejection iterations. |
| `band_width` | float | `30.0` | Width (Å) of the band averaged around each catalog wavelength when sampling the observed standard. Widen for noisy standards; narrow near sharp catalog features. |

Absolute flux needs EXPTIME and AIRMASS in the headers of BOTH the standard
and the science. MEF products (e.g. SALT) keep these in the PRIMARY header
while the data live in an extension; fibra now inherits them automatically at
the raw read (along with RA/DEC/OBJECT, which also enables the cube's
celestial WCS). If either card is missing, fluxcal warns loudly and assumes
1.0 — the calibrated flux is then wrong by exactly t_science/t_standard. For
already-reduced products, set the cards by hand (astropy:
`fits.setval(path, "EXPTIME", value=..., ext=0)`) on the standard's _std1d
and the science's pre-fluxcal product, then re-run fluxcal only.

`fluxcal.catalog_scale` converts the catalog's flux column to erg/cm2/s/A:
IRAF onedstds / calspec-style tables are in 1e-17 (the default); ESO
spectrophotometric `f*.dat` standards are in 1e-16 -- set `catalog_scale:
1e-16` for those. A wrong scale is INVISIBLE in the sensitivity fit (any
constant is absorbed by the fit) and makes every calibrated science flux
uniformly wrong by the same factor, so check your table's units once; the
fluxcal log now prints the scale in use.

### `telluric` — telluric-absorption correction (Tier 3; var /= T²)

Runs after `fluxcal`. Either derives the transmission from the standard star or reads it
from a file, then divides the science by it. With `source: standard` it reuses the same
`--std` 1-D spectrum used by `fluxcal`.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `source` | `standard` \| `file` \| `none` | `standard` | `standard`: derive T from the standard (band-free Chebyshev continuum / observed). `file`: read `transmission_path`. `none`: switch off (no-op). |
| `transmission_path` | str | `""` | Two-column table (wavelength, transmission) when `source: file`. |
| `fit_order` | int | `5` | Order of the standard-continuum fit when `source: standard`. Raise for structured standards. |
| `floor` | float | `0.02` | Minimum transmission used when dividing (prevents blow-ups in deep band cores). |
| `bands` | list of [lo,hi] | `[]` | Telluric absorption band windows (Å), e.g. `[[6860,6960],[7590,7710]]`. Empty = a built-in **optical/NIR** O₂/H₂O set. **Set this to match your wavelength coverage.** |
| `airmass_scaling` | bool | `true` | Scale the transmission to the science airmass, band by band: T_sci = T_std^((X_sci/X_std)^β). Unsaturated bands scale linearly with airmass (β = 1); saturated line cores grow more slowly (β ≈ 0.5–0.6). |
| `beta_o2`, `beta_h2o` | float | `0.55`, `0.60` | Airmass power β of the O₂ bands (γ, B, A) and of the H₂O bands (every window that is not an O₂ band). |
| `fit_water` | bool | `false` | Also fit a scale of the water exponent on the science: water vapour changes in time and direction independently of airmass. The scale that leaves the median science spectrum smoothest across each water band is taken. |
| `airmass_keyword` | str | `AIRMASS` | Header keyword of the airmass (falls back to `AIRMASS`, `SECZ`). |
| `file_airmass` | float | `0` | `source: file`: airmass at which the transmission file applies (0 = used unscaled). |

The exponents applied are recorded as `TELEXO2`, `TELEXH2O` (with `TELXSCI`,
`TELXREF`, `TELBO2`, `TELBH2O` and, with `fit_water`, `TELWSCL`).

`telluric.sky_bridge` (default on): when the transmission is derived from
the standard, it is bridged across the sky-line wavelength ranges skysub
detected (carried on the SKYLINES header card of every sky-subtracted
product). Negative sky residuals in the standard would otherwise masquerade
as narrow absorption, and dividing the science by them ADDS the sky lines
back into every fiber. Genuine broad telluric bands are untouched by the
bridge. `false` restores the legacy behaviour. Sky-line DETECTION (and the
SKYLINES card) now runs in every skysub mode — including the exact-IRAF
`subtract_model: false` recipe — and never changes the subtraction itself;
the bridge is a quadratic fit through the flanking transmission, so it stays
accurate even for sky lines deep inside a curving telluric band. Products
from before this version have no SKYLINES card, so re-run their skysub once
to gain it.

### `cube` — reconstruct a datacube (threads inverse-variance)

You don't need the whole chain to make a cube: the *Build cube(s) from RSS…*
button on the Cube page opens a picker that **detects the reduced RSS frames
in the product folder** — `combined_rss.fits` first, then each science frame's
most-reduced product — and builds **one cube per selected frame**, so
selecting an individual frame *and* the combined frame gives you both cubes in
one go (*Add files…* brings in anything not detected). The CLI equivalent is
`fibra cube <config.yaml> <rss1> [<rss2> …]`. Each output is
`<rss>_cube.fits` beside its input, honouring `objects_only`, the `x/y`
limits and `pixel_shape` like every cube build. Fiber-map precedence: the
configured `paths.fibermap` wins when it covers every RSS row (by trace id),
otherwise the map embedded in the product is used (a note says which).

**Cubes are per-frame and individual by design**: in a run, every science frame
gets its own `<frame>_cube.fits`; combining exposures is a *separate, opt-in*
step (the Frame Combination checkbox / dialog) and never replaces the
individual cubes. `fibra run --only cube` builds just the cubes, seeding each
frame from its **nearest** reduced product — a reduction that stopped at
`_ss.fits` works directly (the log notes the stages skipped over, e.g. "seeding
'cube' from 'skysub': no product for 'stdcor', 'fluxcal', 'telluric'"); it only
refuses when no upstream product exists at all.

**Every cube carries a full 3-axis WCS**, so ds9's cube slider (and QFitsView,
astropy) shows the **wavelength** of each plane instead of a bare channel
number: axis 3 is `AWAV` in Angstrom (`CRVAL3` = first channel, `CDELT3` = the
median step, with a header comment when the wavelength grid is non-linear), and
axes 1/2 are linear arcsec offsets in the fiber-map frame. With
`celestial_wcs: true` (and RA/DEC available) axes 1/2 become RA/Dec(TAN)
instead — the wavelength axis stays either way.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `method` | `gaussian` \| `drizzle` | `gaussian` | Resampling kernel. `gaussian`: Shepard/MaNGA-style Gaussian weighting (smooth). `drizzle`: inverse-drizzle area overlap (sharper, preserves resolution). |
| `out_arcsec_per_pixel` | float | `0.5` | Output spaxel size (arcsec). Smaller = finer cube (more spaxels, lower S/N each); match to your sampling. |
| `core_diameter_arcsec` | float | `1.0` | Fiber core diameter projected on sky (arcsec) — the footprint each fiber drizzles into. Set to your fiber's on-sky size. |
| `gaussian_sigma_arcsec` | float | `0.7` | Gaussian kernel σ (arcsec); used only when `method: gaussian`. Larger = smoother cube. |
| `rlim_arcsec` | float | `1.6` | Radius (arcsec) beyond which a fiber contributes nothing to a spaxel. Roughly 2–3× the kernel σ; smaller for less smoothing. |
| `use_broadcasting` | bool | `false` | Kept for compatibility — both settings now take the same memory-bounded reconstruction, which streams wavelength chunks (peak memory ≈ the output cube + the per-fiber weight map + ~256 MB working planes, shown by *Estimate cube time…*). The old vectorised path could demand hundreds of GB and is gone. |
| `dar_correct` | bool | `false` | *(Tier 3)* Register wavelength planes for differential atmospheric refraction. Uses `AIRMASS` from the header unless overridden in code. |
| `parallactic_angle` | float | `0.0` | DAR direction (deg E of N). Set to the exposure's parallactic angle. |
| `ref_wave` | float | `0.0` | DAR reference wavelength (Å); `0` = median of the axis. |
| `covariance` | bool | `false` | *(Tier 3)* Compute the per-channel covariance factor (median → `COVARMED` header; full array on `cube.covar_g`). Use `cube.aperture_variance(...)` for exact binned-aperture errors. |
| `celestial_wcs` | bool | `false` | *(Tier 3)* Write an RA/Dec(TAN)+wavelength 3-D WCS. Needs `RA`/`DEC` in the header (deg). |
| `position_angle` | float | `0.0` | Field position angle (deg) for the celestial WCS CD matrix. |
| `pixel_shape` | `rectangle` \| `hexagon` | `rectangle` | Output **spaxel lattice**. `rectangle`: square spaxels of `out_arcsec_per_pixel` (the usual grid). `hexagon`: spaxel centres on a hexagonal lattice — odd rows staggered by half a pixel, rows √3/2 × the pitch apart — so each spaxel is a regular hexagon with flat-to-flat = `out_arcsec_per_pixel`. Needs `method: gaussian` (drizzle integrates over square cells). The header records the shape (`PIXSHAPE`, `HEXROWP`) and notes that the odd-row stagger is not expressible in a linear FITS WCS (the WCS gives even-row centres). |
| `objects_only` | bool | `true` | Grid **object fibers only**: sky-flagged fibers sit far outside the science bundle (e.g. SMI's bundles at ±98″) and would only stretch the grid with empty spaxels — with them the SMI grid is 395×39, objects-only it is ~46×39. Set `false` to include everything. |
| `x_min` / `x_max` | float | `0.0` | Cube **x limits** in arcsec (fiber-map frame). Leave `x_min == x_max` for automatic extent from the fiber positions; when set, the grid spans exactly these limits and fibers outside are dropped (`CUBEXLIM` records them in the header). |
| `y_min` / `y_max` | float | `0.0` | Same for y (`y_min == y_max` → automatic). |

Combined products (from `combine`) always cube with their EMBEDDED
super-sampled fiber map — it is the concatenation of every exposure's fibers
with the measured offsets applied, which no per-exposure CSV can describe.
The log notes this calmly; a loud fiber-map warning now only appears for a
genuine mismatch on a single-exposure product.

Cube extensions. `SCI` and `IVAR` are always written; `cube.write_variance`
(on by default) adds an explicit `VAR` = 1/IVAR and `cube.write_error` adds
`ERR` = sqrt(VAR), because most downstream tools look for a variance or error
cube BY NAME and do not recognise inverse variance. An `ARC` extension is written when the cube carries an arc cube (see below).

**The ARC extension.** Three equivalent routes:

*GUI* — Parameters tab -> Cube page -> **Add ARC extension from arcs…**. The
dialog pre-fills `arc_rss_wcal.fits` and `combined_rss_cube.fits` from the
product folder, asks how many exposures to mirror (match your science combine),
and runs it on a worker thread with the usual task gating. Clear the attach
path to write only the standalone arc cube.

*CLI* — `fibra arccube <config> out/arc_rss_wcal.fits -n 3 --attach-to out/combined_rss_cube.fits`

*Python* (`pipeline.arc_cube_from_arcs`):

```python
from fibra.config import ReductionConfig
from fibra import pipeline as pl
cfg = ReductionConfig.load("smi300.yaml")
pl.arc_cube_from_arcs(cfg, ["out/arc_rss_wcal.fits"] * 3,   # N = your science N
                      out="out/arc_cube.fits",
                      attach_to="out/combined_rss_cube.fits")
```

The arc RSS files are combined and cubed through exactly the same path as the
science, so the arc cube shares the science cube's grid and `WAVE` axis by
construction. The standalone product carries the arc cube twice -- as the
primary HDU and as its own 3-D `ARC` extension -- so it has the same layout as
a science cube that has been given one. `attach_to` adds the result to an
existing cube as an `ARC` extension (replacing any existing one, never
duplicating).

The science cube is usually NOT on the arc's native grid -- combine harmonises
wavelengths across exposures and later stages trim channels -- so `match_grid`
(default on, and only active with `attach_to`) forces the arc onto the science
cube's EXACT grid: the arc is resampled onto the science `WAVE` axis and
gridded to the science cube's exact spatial size. The size is pinned from the
target's NAXIS whatever its WCS type -- a cube written with `celestial_wcs`
has `CTYPE1='RA---TAN'` and carries no linear limits to copy, which is the
common case once RA/DEC are in the headers.

Registration matters as much as size: the arc must be placed with the SAME
dither offsets as the science, or its spaxels line up in shape but not on the
sky. `combine` now stamps `XOFFnn`/`YOFFnn`/`SCALnn` on the combined product,
and the arc build reads them back from the cube you attach to. Cubes combined
before this version have no such cards -- the arc is then built with zero
offsets and a loud WARNING says so; pass `offsets=` explicitly or re-run
combine to stamp them. Pass `match_grid=False` to build the arc on its own grid instead; a
resulting mismatch is then refused with a message naming which axis differs
(wavelength channels, spatial spaxels, or both). The extension holds the arc SPECTRUM of every
spaxel -- raw counts on the science grid, not a derived quantity -- so you can
fit line widths, check the wavelength solution spaxel by spaxel, or derive a
resolution yourself with whatever convention you prefer. `NARC` records how
many arc exposures went in; repeat the same file N times to mirror an
N-exposure science combine.

### `combine` — register and stack dithered exposures

**How the exposures are combined (`combine.mode`, 0.2.5).** `append` (the
default) concatenates every fiber of every exposure, for dithers; the rest of
this section describes it. Every other mode is a plain combination of the
spectra **row by row**: row *i* of the result combines row *i* of every
exposure with the chosen method. No fiber map, offsets, flux scales,
astrometry or registration are needed or used (`combine.method`,
`offsets_file` and `astrometry_file` are ignored); the exposures only need
the same number of rows, and their wavelength ranges are matched as for
`append`. The result keeps the first exposure's header and embedded fiber
map.

| `combine.mode` | result | parameters |
|---|---|---|
| `mean` | mean of each pixel | — |
| `wmean` | inverse-variance weighted mean | — |
| `median` | median (variance × π/2) | — |
| `sum` | sum, × N/n_used where values were rejected | `sum_rescale` |
| `sigma_clip` | reject about `clip_center` in units of `clip_scale`, then combine the kept values | `sigma_low`, `sigma_high`, `maxiters`, `clip_center`, `clip_scale`, `clip_combine`, `min_keep` |
| `minmax` | drop the `nlow` lowest and `nhigh` highest values, then combine | `nlow`, `nhigh`, `clip_combine`, `min_keep` |
| `std` | standard deviation across exposures (a scatter map) | `ddof` |
| `mad` | 1.4826 × median absolute deviation (a robust scatter map) | — |

Spectra after `fluxcal` are per second, so a `sum` of N exposures is N times
the flux: use `mean`, `wmean`, `median` or a clipped mean. For a few
exposures, clip with `clip_scale: noise` (each value's own variance): with N
values a single outlier sits at most (N−1)/√N standard deviations from the
mean, so `std` cannot clip it below about 10 exposures at 3σ, and `mad` is
unstable below about 5 (with 3 exposures of MaNGA 11982-12704 it rejected
10.8 % of the values; `noise` at 4σ rejected 0.015 %). A rejected value is
never put back; a round that would leave fewer than `min_keep` values keeps the
`min_keep` values closest to the centre. The header records `COMBMODE`, the
parameters used, `CMBREJ`/`CMBREJF` (values rejected) and `CMBNMIN` (fewest
exposures in a pixel).

**Output name.** `combine.output` names the combined RSS: blank writes
`combined_rss.fits` in `paths.output_dir`, a bare name (`ngc1234_mean.fits`)
goes in that folder, and a path with a folder is used as given. The dialog's
*Output file* field sets it and asks before overwriting; its cube is
`<name>_cube.fits`.

**Which image of each file.** fibra products hold the spectra in the primary
HDU. For other files, `combine.ext` names the HDU (index, or EXTNAME such as
`SCI`); blank uses the primary HDU when it holds a 2-D image, else the single
image extension. A file with several image extensions is refused with their
list, and the Frame Combination dialog asks which to use. A 3-D image (several
frames stacked in a single HDU) gives a frame per plane: `combine.planes`
picks them (`0,2`, `1-3`; blank or `all` = every plane), and the dialog asks
when it is blank. IVAR, VAR, MASK and WAVE extensions of the same shape are
used with the frames. `append` takes a single frame per file.

The Frame Combination dialog has a *Combination* menu
that shows the parameters of the chosen method (registration and offsets are
greyed out for every mode but `append`), and the arc cube is combined
with the science product's `COMBMODE` (the mean for `std`/`mad`).


Every exposure's fiber map must have exactly one row per extracted spectrum.
Combine stacks the fiber coordinates while renumbering trace ids to the data
rows, so a longer map (a configured CSV listing all fibers, attached to a
product whose extraction found fewer traces) produces columns of different
lengths and fails. This is now caught up front with the counts and the frame
name, and the two directions are diagnosed differently: a map LONGER than the
data means undetected traces (fix `extract`), while a map SHORTER than the data
means the WRONG map -- typically another instrument's (a 244-fiber SMI-300 map
against 327-fiber SMI-200 data), so point `paths.fibermap` at this
instrument's map or clear it to use each frame's embedded one. The arc build resolves the map per
exposure: an embedded map that matches the row count wins; if it is missing or
inconsistent (a stale product carrying another setup's map), `paths.fibermap`
is used instead when THAT one matches, with a note naming both; if neither
matches, it refuses and reports the row count and both map sizes. the underlying problem is undetected traces, so fix it at `extract`
(set `extract.n_fiber` or lower the detection threshold until every fiber is
found) rather than by trimming the map -- nothing records WHICH fibers are
missing, so a trimmed map would silently misassign sky positions. `extract`
also warns as soon as it attaches a map that does not match its row count.
`combine.astrometry_file` accepts a FITS bintable, a plain `x y` / `trace x y` text file, **or a fiber-map CSV** (named `sky_x`/`sky_y` and optionally `trace` columns; non-numeric columns such as `Type` are skipped) — so `paths.fibermap` itself can be pointed at directly. Leave it blank to use the fiber map already attached to each frame. If the configured file is missing, combine now warns and falls back to the attached fiber maps instead of failing.

Registers and stacks 2+ reduced exposures of the same field into **one
combined RSS file — and nothing else**: every exposure's fibers, shifted by
its offset and flux-scaled, are concatenated into `combined_rss.fits` (traces
renumbered, sky flags carried, `NCOMBINE` in the header). Cubes are then built
separately — the Cube page's picker lists `combined_rss.fits` right alongside
the individual frames, so the same combined frame can be re-cubed with
different parameters without re-registering. If the exposures' **wavelength
coverage doesn't match, the overlapping range is selected automatically**
(each exposure is trimmed to the common λ range; only when the samplings
differ inside the overlap is anything resampled — linearly onto the first
exposure's grid, with a note that interpolated variances are approximate;
`WAVETRIM` in the header records it). Ranges that don't overlap at all are
refused with a clear message. **How to run it:** the *Combine frames* button
opens a dialog that **detects the reduced frames in the product folder** — the
most-reduced product per frame, telluric-corrected (`*_tell.fits`) first, then
fluxcal/sky-subtracted/… — in a multi-select list (pick as many as you like;
*Add files…* brings in anything not detected). Next to it, a
per-selected-frame table takes the `x/y` offset and flux scale: it is
**prefilled from an offsets file found in the folder** (the configured
`combine.offsets_file`, else the newest `*offset*` text file), and whatever
you enter is written back to `combine_offsets.txt` there, so the run is
reproducible. Also runs automatically at the end of a full `fibra run` when
`combine` is in `stages` (skipped by `--only`/`--from`), or from a script via
`ProjectSession.combine_frames([...])`.

**Offsets from the exposures' cubes.** Two buttons above the offsets table fill
it: **Load offsets file…** picks any offsets file from the directory tree, and
**Measure from cubes…** measures the offsets on the cubes of the individual
exposures (`<frame>_cube.fits`, prefilled for the selected frames in their
order; build them with *Build cube(s) from RSS…* on rectangular spaxels):

* **Map** — *white light* (the mean over all wavelengths, or over the bands you
  give, `6250:6480,6560:6700`) or an *emission line* (the line window, e.g.
  `6729.4:6735.4` for redshifted Hα, minus the continuum beside it).
* **Method** — *cross-correlate*: each map is matched to the template by least
  squares, `M_k(x) = a·T(x + d) + b`, after a coarse search within the search
  range; the map and the template are each divided by their robust amplitude
  for the fit, so maps in physical flux units and a reference in other units
  work alike; suited to galaxies and other extended light. *centroid*: the
  light-weighted centroid within the radius of the brightest peak; suited to
  stars and other compact sources.
* **Reference map** (optional) — an image of the known object in the same light
  (white light, or the same emission line: e.g. a MaNGA Hα map or a narrow-band
  image), or a fibra cube. Its pixel scale comes from the header (CUBESCAL,
  CD/CDELT, PIXSCALE) unless given; the pixel at x = y = 0 is the image centre
  unless given; *mirror* and *rotation* bring its axes onto the fiber map's
  `sky_x`, `sky_y`; *blur* brings a sharp image to the cubes' resolution. With a
  reference every exposure is placed on the reference's frame; without one the
  first exposure is the template and its offset is 0.
* **Output** — an offsets file (default `combine_offsets_measured.txt`, any
  path), each row commented with its exposure, the uncertainty and the match
  quality; the table in the Frame Combination window is filled with the values.
  `flux_scale` is `a_0/a_k`, the factor that brings exposure k to the first.

The same from the command line:

```
fibra offsets drpop/mbxgpP202605080091_cube.fits drpop/mbxgpP202605080092_cube.fits \
      drpop/mbxgpP202605080093_cube.fits --map line --line 6729.4:6735.4 \
      --out drpop/combine_offsets_measured.txt [--ref ha_map.fits --ref-fwhm 1.5]
```

Fiber-fixed structure follows the fibers, not the sky, and pulls the measured
shift toward zero: measure on flat-fielded, sky-subtracted cubes, and prefer an
emission line or a compact source when the white light still carries
throughput residuals.

| Parameter | Type / values | Default | Description & how to change |
|---|---|---|---|
| `method` | `manual` \| `auto` | `manual` | `manual`: apply the rows in `offsets_file`; with no file, stack as-is with zero offsets (the GUI button instead insists you set a file or switch to `auto`). `auto`: register on background-subtracted white-light centroids and scale every exposure to the first. |
| `astrometry_file` | str/null | `null` | Per-fiber positions that **override** the fiber map's `sky_x`/`sky_y` for combination. Text/CSV: `x y` or `trace x y` rows (arcsec) — one shared table applied to every exposure (you still register with `offsets_file` or `auto`). FITS: one bintable HDU (shared) **or exactly one HDU per exposure** — per-exposure tables are absolute, already-registered positions, so `manual` mode then needs no `offsets_file` (zero offsets are used). Columns matched case-insensitively: `x`/`x_arcsec`/`sky_x`, same for y, optional `trace`/`fiber` to match by fiber id (otherwise row count must equal the fiber count). |
| `offsets_file` | str/null | `null` | Text file, one `X_offset Y_offset [flux_scale]` row per exposure (arcsec; the offset is what is *added* to that exposure's fiber positions to align it with the first, or with the reference map when measured against one; `fibra offsets` / *Measure from cubes…* writes it). Commas/semicolons and `#` comments are tolerated; row count must match the exposure count, same order. |
| `aperture_radius_pixels` | float | `5.0` | Photometry aperture radius for `auto` centroid registration. |

---

## 7. Turning instrument-specific features on/off

**Non-telecentric sky variation** is an instrument property, not a fixed
assumption. For an instrument with **no** field-dependent sky, leave
`skysub.zoning: auto` — it automatically builds a single global sky. To force
that regardless of instrument, set `zoning: none` (or `num_zones: 1`). For a
**different known** non-telecentricity law, subclass `Spectrograph`, set
`has_nontelecentricity = True` with your own `nt_scale` (or override
`sky_zone_coordinate`), and register it — no change to `skysub`.

Under the `radial` law the zone coordinate is non-telecentricity ∝ focal-plane
radius **from the object-array centre**, scaled by `nt_scale` (arcsec per arcsec
of radius; override with `skysub.nt_per_arcsec` in the **Parameters** tab). The
value is **signed**, and the sign comes from `sky_x`: fibers left of the array
centre get a negative NT, fibers to the right a positive one, so the two sides of
the field — whose non-telecentricity tilts in opposite directions — are
distinguishable in the Step-1 histogram. Object fibers use `sign · radius · scale`
directly. Sky fibers are first grouped into clusters (the same grouping the Step-1
windows use — friends-of-friends when `n_sky_groups: 0`, or exactly `n_sky_groups`
groups when you set a positive value); because a sky bundle sits far out in the
field and spans only a narrow radial range, each bundle's fibers are ordered by
radius and **mapped onto the object |NT| distribution** (closest-to-centre fiber →
smallest object |NT|, farthest → largest), keeping the bundle's side sign. That
spreads every bundle evenly across the whole NT range so each bundle contributes
sky fibers to *all* zones, instead of piling up at one large radius. (This replaces
the old single fixed `nt_sky_offset`.)

Zones are **object-driven** and **radial**: the effective count is
`min(num_zones, n_sky // min_sky_per_zone)`, and the edges are *object-fiber*
percentiles of **|NT|** (the sign is only for the side/display), so each zone holds
a similar number of object fibers — concentric non-telecentricity rings of roughly
equal population — rather than being balanced on the sky fibers. Because each
bundle is spread over the object |NT| distribution, every zone typically gets a
similar number of sky fibers from every bundle; any zone that still ends up with
fewer than `min_sky_per_zone` sky fibers builds its master sky continuum from the
full sky pool, so a sky-poor zone still gets a well-determined sky — see the
`num_zones`/`min_sky_per_zone`/`nt_per_arcsec`/`n_sky_groups` rows in §6.

The skysub **Step 1** window drives these interactively: a **sky fibers? (Yes/No)**
radio (`use_sky_fibers` — *No* collapses to one global sky), a **zoning** radio, a
**num zones** slider, a **min sky/zone** slider, and a **# sky groups (0=auto)**
slider (`n_sky_groups`), then **Re-zone** to preview and **Accept Spatial Zones**
to persist. The scatter shows one **object-fibers** panel (object fibers only) plus
one panel per **sky group** (that group's sky fibers only), each coloured by zone —
so `# sky groups = k` gives `1 + k` panels and you can see how each bundle's sky
fibers spread across the zones without objects and sky overlapping in the same
panel. NT-per-arcsec is not a Step-1 slider — set it once in the Parameters tab and
Step-1 reads it.

Per-fiber custom zoning needs no code at all: add a `zone_coord` column to the
fiber map and set `zoning: database`. If the fiber map has **no sky fibers** at
all, `auto` is unavailable (it needs them) — use `none` for one global sky, or
`fibermap` to zone explicitly; the skysub tuner enforces this by hiding `auto`
in that case.

**Detector orientation** is an instrument property, not a fixed assumption. The
pipeline's canonical layout is dispersion along columns (x) and fibers stacked
along rows (y); tracing and extraction assume it. If your detector reads out
transposed or flipped, set `detproc.orient` (`transpose`, `flipx`, `flipy`,
`rot90/180/270`, or a `+`-joined combination) to bring frames into that layout —
no code change, and it applies to science, standard, arc and flat alike. It runs
after overscan/trim/bias/dark, so those regions stay in native detector
coordinates.

**Atmospheric-refraction (DAR) conditions** are site properties: set
`cube.dar_temperature`, `cube.dar_pressure`, and `cube.dar_water_vapour` to your
observatory (the defaults suit a mid-altitude site). They only matter when
`cube.dar_correct` is on.

**Illumination correction** is switched with `illum.source`: `fibermap` (a CSV
column, name set by `csv_column`), `flat` (derived from `flat_path`, works for
any instrument), or `none` (off). You can also drop `illum` from `stages`.

---

## 8. Common scenarios

- **Skip a stage:** remove it from `stages`, or for `illum` set `source: none`.
- **Run only some stages:** `fibra run cfg.yaml --stage cosrem,extract,cube`.
- **No arc / no standard yet:** run without `--arc`/`--std`; wavecal/fluxcal are
  skipped with a message and the rest completes.
- **Tune once, batch many:** `tune` each interactive stage on a representative
  frame, then `run` over the whole night — `run` replays the saved parameters.
- **Different telescope:** set `fluxcal.telescope_diameter_m` and (if relevant)
  `cube.core_diameter_arcsec`, `cube.out_arcsec_per_pixel`.

---

## 9. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `[wavecal] need RSS + --arc + wavecal.linelist; skipping` | Pass `--arc` and set `wavecal.linelist`. |
| `[fluxcal] need --std + fluxcal.catalog; skipping` | Run `stdcor` first to make the 1-D standard, then pass `--std` and set `fluxcal.catalog`. |
| `[cube] need RSS + fiber map; skipping` | Set `paths.fibermap` (or the instrument `default_fibermap`). |
| `illum source='fibermap' but no '<col>' column` | Set `illum.csv_column` to an existing column, switch `source` to `flat`/`none`, or drop `illum`. |
| `zoning='instrument' but <NAME> defines no sky_zone_coordinate` | The instrument is telecentric; use `zoning: none` or `fibermap`. |
| autoidentify fails | Check `cdelt` is roughly right, widen `cdsearch`, set `wmin`/`wmax` to your range, or lower `min_snr`. |
| GUI won't open | Install the `[gui]` extra (`pip install -e ".[gui]"`). |

---

## 10. Using another instrument (frame typing & instrument files)

The pipeline is instrument-agnostic: an instrument is a **YAML file**, not code.

### 10.1 Extra commands

```bash
fibra instruments                          # list available instruments
fibra setup <raw_dir> [config.yaml] --instrument NAME [--manifest frames.yaml]
```

`setup` reads every frame's FITS header, classifies it
(bias/dark/flat/arc/standard/science) using the instrument's keyword map, writes
a `frames.yaml` manifest, and (if a config path is given) writes a config seeded
with that instrument's default parameters, fiber map, and the manifest path.
`run` then reads the manifest to select the science frames and to default the
arc and standard, so you don't have to pass `--arc`/`--std` by hand. The
manifest's arc is a **raw** detector frame, so `run` routes it to
`wavecal.arc_raw` and boxcar-extracts it with the **science/flat trace** at the
wavecal step — you do *not* need to pre-extract an arc RSS for this path (only
`--arc`/`paths.arc` expect an already-extracted RSS):

```bash
fibra setup ./raw smi.yaml --instrument SMI
fibra run  smi.yaml
```

### 10.2 Where instruments live and how they're resolved

`--instrument NAME` (and `instrument:` in the config) resolves in this order:

1. a YAML **path** if `NAME` ends in `.yaml`/`.yml`;
2. a bundled `fibra/instruments/<name>.yaml` — **the definitions are the source of truth**;
3. a registered Python class (`GENERIC`, `SMI`) as a fallback;
4. otherwise a `GENERIC` telecentric default.

Two instruments ship: `SMI` (reference, non-telecentric) and `DEMOIFU` (a
different, telecentric instrument), the latter present to demonstrate that a new
instrument needs no code.

### 10.3 Instrument-YAML schema

```yaml
name: MYIFU
gain: 1.2                 # e-/ADU
read_noise: 3.8           # e-
plate_scale: 0.2          # arcsec / pixel
default_fibermap: ./myifu_fibermap.csv

# Field-dependent sky (non-telecentricity)
has_nontelecentricity: false   # true if sky varies across the field
nt_law: none                   # none | radial  (radial uses the values below)
nt_scale: 76.0                 # focal-plane radius -> arcsec (override via skysub.nt_per_arcsec)
nt_fof_factor: 5.0             # sky-cluster linking length = this x median sky spacing
nt_sky_offset: 70.0            # legacy fixed sky offset; superseded by per-cluster offsets (see §7)

sky_fibers: []            # 1-based trace ids viewing sky (omit if fiber map has is_sky)

# Frame typing: how to read the frame class from headers (substring, case-insensitive)
header_keys:
  type_keyword: IMAGETYP       # the header card giving the frame class
  exptime_keyword: EXPTIME
  bias:     [BIAS, ZERO]
  dark:     [DARK]
  flat:     [FLAT, DOMEFLAT]
  arc:      [ARC, COMP]
  standard: [STD, STANDARD]
  science:  [OBJECT, SCIENCE]

# Default stage parameters merged into a fresh config at init/setup
defaults:
  extract: {lower: -4.0, upper: 4.0}
  wavecal: {cdelt: 1.0}
  skysub:  {zoning: none}      # telecentric -> single global sky
  cube:    {out_arcsec_per_pixel: 0.6}
```

### 10.4 Adding your instrument

1. Copy `fibra/instruments/demoifu.yaml` to `fibra/instruments/<name>.yaml` (or
   keep it anywhere and pass the path), and edit the values above.
2. `fibra instruments` should now list it.
3. `fibra setup ./raw cfg.yaml --instrument <name>` types your frames and writes
   a config seeded with your defaults.
4. `fibra run cfg.yaml` reduces it — no Python changes.

If your sky varies with field position by something other than a radial law, set
`nt_law: none` and instead add a `zone_coord` column to your fiber map with
`skysub.zoning: database` (see §7), or register a `Spectrograph` subclass that
overrides `sky_zone_coordinate` for a fully custom law.

---

## 11. Resume, QA, and the GUI (Tier 4)

The per-stage execution is one shared engine; the CLI and the GUI both drive it,
so anything you do in the GUI is reproducible from the config on the command line.

### 11.1 Resumable runs (start in the middle)

Every product is written with a **cumulative provenance key** — a hash of the
frame plus the ordered stage+parameter chain that produced it — stamped into the
FITS header (`FIBRKEY`/`FIBRSTG`) and indexed in `paths.output_dir/_store.json`.
Because the key is cumulative, changing any upstream parameter marks that stage
**and everything downstream** stale automatically.

```bash
fibra run cfg.yaml --reuse                 # reuse every product whose key still matches;
                                           #   recompute only what changed
fibra run cfg.yaml --from skysub --reuse   # load cached products up to skysub, run from there
fibra run cfg.yaml --only wavecal          # re-run one stage on its cached input, then stop
fibra run cfg.yaml --sample 3              # process only the first 3 frames (quick preview)
```

If a stage you ask to start from has a **stale or missing** upstream product, the
run refuses that frame with a message rather than silently using bad data; pass
`--force` to override (e.g. you know the inputs are fine). Without `--reuse`, a
`run` recomputes everything as before — the resume machinery is opt-in.

### 11.2 QA

Each stage emits a small metrics dict (median, median SNR, masked/fill fraction,
plus stage-specific cards like the flexure shift and the cube covariance factor).
A run writes `paths.output_dir/qa_report.json` and flags per-stage **outlier
frames** with a robust (median/MAD) z-score. Inspect it any time:

```bash
fibra qa cfg.yaml      # prints a per-frame/stage table and the outlier flags
```

Use `--sample N` first, read the QA, then commit to the full directory — rather
than tuning on one frame and trusting all.

### 11.3 The GUI

```bash
fibra gui cfg.yaml      # or `fibra gui` and pick the config in the dialog
```

The GUI is a full front-end to the same engine the CLI uses: every choice you
make is written to the config, so anything done here is reproducible from the
command line. It needs a desktop display (it will not run over a bare SSH
session without X forwarding). The main window is titled **FIBRA — FIber Bundle
Reduction of Astronomical spectra** and has eight tabs plus a shared **Log**
panel at the bottom that streams progress during a run. Stages are shown by
their proper names everywhere — *Cosmic Ray Removal*, *Spectral Extraction*,
*Wavelength Calibration*, *Sky Subtraction*, and so on — and every interactive
preview window carries the same name in its title bar (with a sub-name when a
stage opens more than one window, e.g. *Sky Subtraction — Step 1: Spatial
Zoning* or *Wavelength Calibration — Identify (reference aperture)*). Every tab
opens with a short usage note — at what point to use it, what it needs, what
comes out, and the usual gotcha — and each Parameters sub-tab opens with a
WHEN / NEEDS / OUTPUT / ISSUES / TIPS block for its stage. The last tab,
**Help**, is the complete built-in rundown (see Tab 7 below).

#### Tab 1 — Project

Set up *where* the data is. From top to bottom:

* **Config** — the open config file. **Open…** loads an existing one; **New…**
  asks for an instrument name and a path, seeds a config with that instrument's
  defaults, and loads it.
* **Input directory** — the folder of science frames (browse and **Set**).
* **Output directory** — where all products, `_store.json`, and
  `qa_report.json` are written.
* **Fiber map CSV** — the fiber map (leave blank to use the instrument default).
* **Frame types** — **Detect frame types** scans the input directory and
  classifies each frame (bias/dark/flat/arc/standard/science) from its header,
  trying the instrument's keyword first, then common alternatives (OBSTYPE,
  IMAGETYPE, …), then a **filename** guess. The result fills an **editable
  table**: every frame has a type drop-down you can correct by hand (use **List
  frames** to load them all as `unknown` and type them yourself). **Save
  manifest** writes your choices — so even if detection returns all *unknown*,
  you can simply assign the types and proceed. The pipeline then runs on the
  frames marked *science* and can auto-find the arc/standard.

Each row's **Set** button (and Browse) writes that path straight into the config.

#### Tab 2 — Stages & Files  *(the file-selection workflow)*

This is where you choose **which stages to run** and **select every file those
stages need**.

* **Left — Stages to run.** A checkbox per stage. Tick **one** stage, **several**,
  or use **All** / **None**. Your selection drives both the file panel on the
  right and the *Run selected* button on the Run tab.
* **Right — Files needed by the selected stage(s).** This panel rebuilds itself
  from your stage selection and shows **exactly the files those stages consume**,
  deduplicated, each with a **Browse… / Set** row. The tag in brackets after
  each label shows which selected stage(s) need that file. Setting a file writes
  it to the config immediately.

Which files appear for which stage:

| Stage(s) you tick | Files offered |
|---|---|
| `detproc` | bias frame, dark frame, bad-pixel mask |
| `extract`, `skysub`, `stdcor`, `cube` | fiber map CSV (shown once, shared) |
| `wavecal` | arc frame (extracted RSS) + arc line list |
| `illum` | fiber-flat RSS (only used when `illum.source = flat`) |
| `fluxcal` | standard-star spectrum (1-D) + reference catalog spectrum |
| `telluric` | standard-star spectrum (1-D) + telluric transmission file |
| `cosrem`, `flexure`, `flatnorm` | (none — they need no extra files) |

So to prepare, say, a wavelength + sky-subtraction pass: tick `wavecal` and
`skysub`, then the right panel asks for exactly the arc, the line list, and the
fiber map — nothing else. With no stage ticked, the panel shows the union of
files for the whole chain, so you can fill everything in once up front.

#### Tab 3 — Parameters

The full options editor: **every parameter of every stage**, grouped by stage in
pipeline order (then `paths`), each populated from the config. This is where you
interactively dial in the reduction and **save your choices to the YAML**, so the
same settings drive a full run and can be reused on any data from a similar
instrument/configuration. Two pages carry action buttons instead of a live
preview: **Cube Construction** has *Estimate cube time…* (ETA + peak memory)
and *Build cube(s) from RSS…* (a picker of the detected reduced frames,
combined first — one cube per selected frame, no full chain needed), and
**Frame Combination** has *Combine dithered frames…*, whose dialog detects the
reduced frames, takes per-frame offsets, and writes `combined_rss.fits` (see
the `combine` and `cube` sections in §6).

* Each parameter shows its current value, an editable widget, and its one-line
  description (the same text written as an inline comment in the YAML).
* Widget by type: a **checkbox** for on/off flags, a **drop-down** for options
  with a fixed set of choices (e.g. `extract.method` → boxcar / optimal / joint,
  `skysub.zoning` → auto / none / instrument / fibermap, `illum.source`,
  `telluric.source`) — the drop-downs are editable, so you can still type a value
  — and a **text box** otherwise. Path-valued fields (e.g. `extract.trace_flat`,
  `detproc.bias_path`, `wavecal.arc_raw`, `paths.input_dir`) get a **Browse (…)**
  button right beside them, so when you set `extract.trace_source = flat` you can
  pick the trace flat in the same place. List-valued fields (e.g. an overscan
  region) accept comma- or space-separated numbers, or JSON like `[0, 4200, 0, 50]`.
* **Save all to YAML** coerces every field back to its correct type and writes
  the config; **Reload from YAML** discards edits and re-reads the file. You no
  longer have to remember to save before running — **a run automatically commits
  whatever is currently in the Parameters fields first**, so what you see is what
  runs. (Saving explicitly is still useful to persist between sessions.)
* **Preview *stage* (live)…** — stages with an interactive tuner (`cosrem`,
  `extract`, `wavecal`, `flatnorm`, `skysub`) show a Preview button at the top of
  their block. It opens the matplotlib live-preview window (the same one as
  `fibra tune`) in a separate process, seeded with your current parameters and a
  sensible input frame, so you can *see* how a parameter change affects the
  result; **Accept & Save** in that window writes the values back, and closing it
  reloads the config in the GUI. The **extract** preview includes **reference-
  column (x)** and **y-shift** sliders so you can move where fibers are detected
  and nudge the aperture centres. The **wavecal** preview needs an *extracted* arc
  RSS; if you only set `wavecal.arc_raw` (a raw 2-D arc), the GUI boxcar-extracts
  it for you first. (The preview needs matplotlib and a display; if it can't open,
  the reason is printed to the Log, and if no suitable input file is found you'll
  be asked to pick one.)

Because saving changes a stage's parameters, the **Status** tab immediately marks
that stage — and everything downstream — *stale*, and the next run recomputes
exactly those. The loop is: edit a stage here → **Save** → on the **Run** tab set
**sample N** and **Run selected** (or **Run all**) → check **QA** → adjust →
repeat. When you're happy, run the full set; on data from the same instrument,
just reuse the saved config (`fibra run cfg.yaml`).

#### Tab 4 — Run

**One task at a time.** The GUI gate-keeps every launcher: while anything is
running — a batch run, a live Preview window, Frame Combination, cube builds
from the picker, even the cube time estimate — every other task button
(including *Save all to YAML*, *Detect frame types* and *Open…/New…*) is
disabled and greyed out, and clicking a still-reachable action just prints
`! busy: a task is already running …` in the Log. Everything unlocks the
moment the task finishes (buttons return to exactly their previous state, so
a Preview that was disabled for an unticked stage stays disabled).

* **reuse cached (resume)** — reuse any product whose provenance key still
  matches; recompute only what changed. On by default.
* **force** — proceed even if a required upstream product is stale or missing
  (otherwise such a frame is refused with a message in the Log).
* **sample N** — process only the first *N* frames, for a quick preview.
* **Run selected stage(s)** — runs the stages you ticked on Tab 2:
  * one stage ticked → runs just that stage on its cached input;
  * several ticked → runs the contiguous range from the first to the last,
    seeding the earlier stages from cache (selection order doesn't matter — it
    always uses the pipeline order);
  * none ticked → runs the full chain.
* **Run all stages** — always the complete chain.

Runs execute on a worker thread, so the window stays responsive and the Log
updates live (`✓` computed, `(reused)`, `skipped`, `! …` for a refused frame).
A run can't be interrupted mid-stage; use **sample N** to test quickly first.

#### Tab 5 — Status

A grid, reconstructed **from disk**, of every science frame and the state of
each stage: **done** (cached, key matches the current config), **stale** (the
config changed since that product was made — it will be recomputed), or
**missing** (never run). Editing a parameter or a file on the other tabs flips
the affected stage and everything downstream to *stale* here. **Refresh**
re-reads the store; closing and reopening the GUI restores this view.

#### Tab 6 — QA

After a run, a per-frame/stage table of the QA metrics (median, SNR, …) with an
**OUTLIER** marker on any frame the robust z-score flagged. **Refresh** reloads
`qa_report.json`.

#### Tab 7 — Display

Quick-look inspection of **any FITS file** — usable any time, even while a run
works (viewing is read-only, so it is deliberately outside the one-task gate).
The *product* drop-down lists your output folder's FITS files (newest first);
*Open file…* browses anywhere else. What you get depends on the file:

* **2-D image / RSS** — shown immediately with a colorbar; axis labels come
  from the file (an RSS shows *Wavelength* vs *Fiber (row)* when its `WAVE`
  extension matches). A **row/column radio** chooses what a **mouse click on
  the image** plots: the row or column under the click (RSS rows plot against
  wavelength), marked with a crosshair.
* **3-D cube** — opens on its **white-light** view; a *frame* selector offers
  *White light / Brightest channel / Channel*, with a **wavelength slider**
  (the λ readout uses the cube's WCS) and **playback buttons** — ◀ / ▶ step a
  single channel (clamped at the ends), ◀◀ / ▶▶ play continuously backward or
  forward (wrapping), ■ stops; stepping, loading a file, or changing the frame
  mode also stops playback. **Clicking a spaxel plots its
  spectrum.**
* **1-D spectrum** — plotted directly.

Plot options: **log/linear** for the image stretch and for each 1-D axis
(impossible log requests fall back with a Log message), a **colormap** choice
(viridis / gray / magma / cividis), **gridlines**, and the matplotlib toolbar
for **zoom / pan / home / save**. **Fit line (pick 2 points)** does an
splot-style Gaussian fit between two clicked points on the 1-D plot — linear
continuum from the window edges. Each picked point is marked with a dotted
line and the panel guides you (image clicks are ignored while picking; press
the button again to cancel); the model is overplotted and it reports
**centre, FWHM, peak, flux and equivalent width** (EW negative for emission)
in the panel and the Log.

#### Tab 8 — Help

The complete built-in rundown (read-only, scrollable): what FIBRA can and
can't do; the process flow with every stage's product suffix; the order of
work across the tabs and exactly what to select in each; **when parameters are
saved** (Save all to YAML, the automatic commit before Run/Preview, and the
Accept/close behaviour of the preview windows); the live-preview list with the
multi-window sequences spelled out; a per-stage guide repeating each
Parameters page's WHEN / NEEDS / OUTPUT / ISSUES / TIPS block; the common
problems (stale embedded fiber maps, read-only parameter pages, display-less
sessions, silent flexure/telluric skips, cube runtimes) with their fixes; and
the matching CLI commands. It ends by pointing at this file for the full
parameter reference.

#### A typical session

1. **Project**: New… (or Open…) a config; set input/output dirs; **Detect frame
   types**.
2. **Stages & Files**: tick **All**; fill in the fiber map, arc + line list, and
   standard + catalog in the right-hand panel.
3. **Parameters**: tune any stage's options (extraction method, sky zoning, DAR,
   …) and **Save all to YAML**.
4. **Run**: set **sample 2**, **Run all**, and check the **Log** + **QA** tabs.
5. Iterate on Parameters until the QA looks right, then clear the sample box and
   **Run all** on the full set; re-runs with **reuse** on only recompute the
   stages you changed. Reuse the saved config for future data from the same
   instrument.

#### Reopening the GUI and continuing where you left off

State lives on disk (the config + the `_store.json` product index in the output
directory), not in the window. To resume after closing, just reopen the **same
config**:

```bash
fibra gui my_config.yaml
```

The **Status** tab reconstructs each frame's per-stage state (done / stale /
missing) from the store, so you carry on exactly where you stopped — recompute
only what changed with **reuse** on, or **Run from** a stage.

Do **not** point the input directory at the output directory to "feed products
back in" — the pipeline starts from *raw* frames and finds the cached
intermediate products through the store, not by re-reading `_rss`/`_cube` files
as if they were raw exposures. (As a safeguard, the GUI now ignores files with
fibra product suffixes when listing input frames, so an overlapping input/output
folder no longer mis-lists products as raw frames — but keeping them separate is
still cleanest.) To start mid-chain from existing products, use **Run from
\<stage\>** / `--reuse`; the products are located via the store automatically.

#### Scripting the controller

The GUI's logic is the headless `ProjectSession`, which you can drive from a
script or notebook (no display required):

```python
from fibra.gui.app import ProjectSession
s = ProjectSession("cfg.yaml")
s.status()                                   # {frame: {stage: done|stale|missing}}
s.required_files(["wavecal", "fluxcal"])     # what those stages need + current values
s.set_file("paths", "arc", "product/arc_rss.fits")   # writes the config
s.params("extract")                          # every extract option: value, type, choices, help
s.apply_params("extract", {"method": "optimal", "fwhm": "4.2"})  # coerced + saved to YAML
s.run_selection(["skysub", "fluxcal"])       # run just those stages (seeded from cache)
s.run_all(sample=2)                          # preview the whole chain on 2 frames
s.qa_summary()                               # outlier flags from the last run
```

`ProjectSession`, the engine, the resume policy, the file-requirement logic, and
QA are all unit-tested headlessly; the tkinter view needs a display and is
validated by constructing every tab/widget under a stub toolkit.

---

## 12. Cosmic-ray modes and arc extraction

### 12.1 Cosmic-ray rejection: `lacosmic` vs `temporal`

`cosrem.method` selects how cosmic rays are found:

* **`lacosmic`** (default) — single-frame Laplacian edge detection. Works on one
  exposure; no extra inputs.
* **`temporal`** — median + MAD rejection **across a stack of repeat exposures of
  the same field** (needs ≥ 3, aligned to the same pixel grid). This catches CRs
  as per-pixel outliers between exposures and is cleaner than `lacosmic` when you
  have repeats.

Temporal mode needs to know **which frames form the object stack**. Set them
explicitly:

```yaml
cosrem:
  method: temporal
  object_frames: [obj_01.fits, obj_02.fits, obj_03.fits]   # >=3, same field
  sigma_high: 3.5      # upper clip used only by temporal
```

If `object_frames` is left empty, all science frames are used. In the **GUI**,
the *Stages & Files* tab shows an **Object frames for temporal CR** multi-select
(populated from your science frames) whenever `cosrem` is among the selected
stages — pick the exposures and **Set object frames**; the list is saved to the
config. The engine builds the cleaned stack once at the start of a run (applying
the same detproc first), so every frame's `cosrem` step uses it. With fewer than
3 frames it warns and falls back to `lacosmic`. Changing `object_frames` marks
`cosrem` and everything downstream stale, as with any parameter.

### 12.2 Arc extraction (for `wavecal`)

An arc lamp frame has **no continuum**, so it cannot be traced from itself, and
its emission lines must be **summed (boxcar)**, never profile-weighted — optimal
or joint extraction would distort line flux and centroids. fibra therefore
extracts the arc with the **science/flat trace** and a **boxcar**. Two ways to
provide the arc:

1. **Raw 2-D arc (recommended)** — give the raw arc frame and let the pipeline
   extract it correctly:
   ```yaml
   wavecal:
     arc_raw: raw/arc_CuArNe.fits     # boxcar-extracted with the current trace
     linelist: linelists/CuArNe.dat
   ```
   The arc is extracted with the same trace used for the science frame.

2. **Pre-extracted arc RSS** — if you already have an extracted arc, point
   `paths.arc` (or `--arc`) at it; `arc_raw` takes precedence when both are set.

For fiber data it is usually best to trace from a **flat** and reuse that trace
for both the science frames and the arc:

```yaml
extract:
  trace_source: flat
  trace_flat: cals/fiberflat.fits     # continuum source for the trace
```

With `trace_source: flat`, the arc in (1) is boxcar-extracted using the flat's
trace — the correct recipe for arc wavelength calibration. In the **GUI**, the
*Stages & Files* tab now offers pickers for the **trace flat** (under `extract`)
and the **raw arc frame** (under `wavecal`), and `extract.trace_source` is a
drop-down on the **Parameters** tab.

---

## 13. Pitfalls & architectural constraints

These are things the architecture **deliberately does not let you do** (or that
fail quietly if you try). Most are consequences of the core design: stages are
pure *container → container* functions chained in a fixed dependency order, the
config is the single typed source of truth, and variance is originated once and
then propagated.

### Stage ordering & dependencies
- **`extract` must run before anything downstream.** Every stage after it
  consumes an RSS (row-stacked spectra). `wavecal`, `skysub`, `fluxcal`, `cube`,
  `combine` will return nothing (stage skipped) if no RSS exists yet. "Run
  wavecal alone" means run the short prefix that builds its input in the same
  call: `--stage cosrem,extract,wavecal`.
- **`wavecal` must precede `flexure`, `skysub` (sky-line work), `telluric`, and
  any wavelength-aware step.** `flexure` needs a wavelength axis; with none it is
  skipped (a caught `ValueError`), not errored.
- **`fluxcal` needs the 1-D standard from `stdcor`.** Run `stdcor` on the
  *standard-star* exposure first to make `*_std1d.fits`, then pass it with
  `--std` on the science run. You cannot produce a sensitivity function inside a
  single science run that never saw the standard.
- **`cube`/`combine` still need `extract` in the chain** even if that's all you
  want — they consume the RSS, not the raw frame. Single-stage starts
  (`--only`/`--from`) seed from the **nearest** upstream product when the
  immediate one is absent (conditional stages like `stdcor`/`fluxcal`/`telluric`
  often have none), logging what was skipped; only a frame with no valid
  upstream product at all is refused.
- **Reordering is not free.** `stages` is executed in list order; the runner does
  not topologically re-sort. Removing a stage is fine (it's skipped); moving one
  ahead of its inputs breaks it.

### Wavecal-specific
- **`output_sampling: native` is a terminal/inspection product.** It keeps the
  pixel grid and attaches a 2-D wavelength map instead of rectifying. Stages that
  assume a *common linear grid* — `skysub` (cross-fiber sky model), `cube`,
  `combine` — expect a resampled RSS and will misbehave on a native product. Use
  `native` only as the last step when you specifically want the unresampled data.
- **A blank `wavecal.linelist` silently skips the stage.** It is treated as "no
  calibration requested", not an error. If wavecal "did nothing", check the line
  list path first.
- **`cdelt` is a seed and the matcher is sensitive to it.** A `cdelt` that is a
  few percent off the true dispersion can make the RANSAC identify fail even with
  a correct arc and line list (e.g. 0.482 vs a true 0.49 Å/px). This is expected
  behaviour, not a bug — set `cdelt` near the real grating dispersion, and widen
  `cdsearch` only if you're unsure.
- **The arc must share the science fiber layout / trace.** Calibrate the arc with
  the *same* trace used for the science (`extract.trace_source: flat` is the safe
  recipe). A quick preview arc that has **not** been cosmic-ray cleaned can carry
  spurious peaks that destabilise the line identification.
- **`interp` and `nsinc` only matter when `flux_conserve: false`.** With
  flux-conserving rebin on (the default), the interpolation kernel is unused;
  changing it has no effect. Likewise `nsinc` applies only to `interp: sinc`.

### Variance & provenance
- **Variance is originated once** (in `detproc`, or in `cosrem` if `detproc`
  didn't) and then propagated. Don't expect a stage to "create" errors out of
  order; a stage that runs before variance exists has nothing to propagate.
- **`flexure` does not resample.** It removes a wavelength *zero-point* shift by
  relabelling the wavelength axis, so the variance array is intentionally
  unchanged. If you were expecting flexure to alter the errors, it won't.
- **`wavecal` rebins variance with the flux** (when resampling); the other
  multiplicative stages scale it (fiber flat-field `var /= flat²`, `fluxcal`
  `var ×= factor²`; legacy `flatnorm.target: science` does `var /= fit²`).
  Inserting a custom step that edits flux without the matching variance update
  breaks error propagation.
- **Fiber flat-fielding (`flatfield`) must run before `wavecal`.** It builds a
  master flat in detector-pixel space and divides the science by it, so it has to
  come before `wavecal` rectifies the science onto a wavelength grid. The canonical
  `stages` order already does this; if you move `flatfield` after `wavecal` the flat
  and science no longer share an x-axis and the stage refuses to run (shape
  mismatch) rather than corrupt the data. Set `flatnorm.target: science` only if you
  actually want the legacy self-normalisation instead of a real flat-field.
- **`flatfield` makes ONE object product (`*_ff.fits`).** The master flat is a
  shared calibration intermediate written once as `master_flat.fits`, not per
  object. (Older builds split this into `flatnorm`+`illum` stages and emitted a
  redundant `*_fnorm.fits` per object; that's gone.)

### Fiber map & sky
- **Zoned sky subtraction needs sky fibers.** Provide `is_sky` in the fiber-map
  CSV or an instrument `sky_fibers` list; without them the sky model can't be
  built. `flexure use_sky_only: true` likewise needs an `is_sky` flag.
- **The fiber map must align with RSS rows by `trace` id.** A misaligned map does
  not error — it silently mislabels which fibers are sky / which zone they're in.
- **`skysub.zoning: instrument` requires a non-telecentric instrument** (one that
  defines `sky_zone_coordinate`). On a telecentric instrument use `zoning: none`
  or `fibermap`.

### Config & editing
- **The YAML is safe-loaded and typed.** No arbitrary Python; a value that can't
  coerce to the field type is rejected. Lists accept JSON or comma/space-separated
  values; blanks become "unset" for optional numbers.
- **Don't hand-edit the YAML while the GUI or a tuner is open.** The tool writes
  back on Save/Close and can overwrite your edit. Use one editor at a time.
- **On the Parameters tab, only *selected* stages are editable.** To change
  `wavecal.cdelt` you must tick `wavecal` on the Stages tab first; unselected
  stages' fields are read-only on purpose so you don't change a stage you're not
  running.

### Resume & products
- **Resume reads products from disk; it does not recompute skipped stages.**
  `--start-at` / resuming picks up the last saved product, so the stage that
  produces your starting input must have been run and saved earlier. You can't
  resume at `cube` if no `*_rss.fits` (or the expected upstream product) exists.
- **Stages don't reach backwards.** A stage only sees the container handed to it;
  it can't modify an earlier on-disk product. Fix an upstream parameter and
  re-run the prefix, rather than expecting a later stage to repair earlier data.

**"fibra can't find my extracted files"** -- reuse is driven by the product
INDEX (`<output_dir>/_store.json`), not by file names. A product is reused only
when this run recorded it, so files made in a different output folder, under a
different target (each target has its own `paths.output_dir`), or before the
index existed are invisible even though they sit right there. The error now
names which of the three cases applies -- no index entry, the indexed file has
moved, or the parameters have changed since it was written -- lists the FITS
files actually in the folder, and points out when the frame name being run is
not among those present.

To use products that are already there, register them — in the GUI, the
**Status** tab's **Adopt existing products...** button (it lists exactly what
would be adopted and waits for confirmation before changing anything), or from
the command line:

```
fibra adopt <config> --dry-run          # list what would be adopted
fibra adopt <config>                    # register them
fibra adopt <config> --frame X --stage extract   # or just some
```

Adoption records each product under the CURRENT parameter key. Nothing in a
file says which settings produced it, so this declares "these were made with my
current config" -- adopt only products you know match, and re-run instead when
unsure, or later stages will silently mix settings.

**Editing the YAML by hand.** A config stores every parameter twice: at the top
level, and again in the active target's snapshot (`targets.<name>`). The top
level is authoritative -- it is what you edit and what the command line runs --
so opening the file, and the Parameters tab's **Reload from YAML**, refresh the
active snapshot from it (the log lists any values adopted). Re-selecting the
target that is already active changes nothing, and switching to another target
first snapshots the one you are leaving, so its live edits come back when you
return. Snapshot values are type-converted like top-level ones, so
`catalog_scale: 1e-17` written without a decimal point is a number, not text.

**Trace spacing check.** `extract` now reports the spacing of the fibers it
detects at the reference column. A gap well below the median pitch means one
fiber was detected twice or noise was accepted; a gap well above it means a
fiber was missed. Pinning the count with `n_fibers_target` hides both -- one
missed fiber plus one spurious peak still totals the right number while every
fiber between them carries the wrong identity -- so read this line before
trusting a pinned count. Fix detection first: `peak_distance` about 0.7x the
pitch, and `peak_prominence` scaled to the `nsum`-summed profile.

**How many sensitivity points you get.** By default (`fluxcal.sample_step: 0`)
the standard is sampled only at the wavelengths tabulated in the catalog file,
so the catalog alone sets the count; `band_width` is the window averaged
around each point and cannot add any. A table tabulated every 100 A gives ~30
points over 3000 A whatever `band_width` is. Set `sample_step` (A) to sample on
a regular grid instead: the catalog is interpolated in log F_nu between its
points, which is valid only where the star's spectrum is smooth, so list the
star's absorption lines (and telluric bands) in `sample_exclude` as
`lo:hi,lo:hi`. Keep `band_width <= sample_step`, or neighbouring points share
pixels and the fit treats correlated points as independent.

**Catalog units.** `fluxcal.catalog_units: flux` reads column 2 as F_lambda in
units of `catalog_scale` (ESO `f*.dat`, CALSPEC-style tables). IRAF `onedstds`
tables and ESO `m*.dat` files hold AB MAGNITUDES -- set `catalog_units: abmag`.
Reading magnitudes as flux bends the sensitivity SHAPE rather than just its
scale; fibra warns when column 2 looks like magnitudes.

**Sampling in the sensfunc window.** The interactive sensitivity window has a
`catalog` radio (flux | abmag) and `Band A`, `Step A` and `Exclude A` boxes.
These decide which points exist, so pressing Enter in any of them (or clicking
the radio) RESAMPLES the standard and redraws; hand-removed points are cleared
because they belonged to the old point set. Accept writes all of them to the
config. The same options are on the Parameters tab's fluxcal page.

**Cube coordinates: degrees and arcsec.** With `cube.celestial_wcs: true` the
primary WCS gives RA/Dec in DEGREES -- the FITS standard requires it for
`RA---TAN`/`DEC--TAN`, and every WCS reader assumes it. The cube also carries
an alternate WCS 'A' (`WCSNAMEA = OFFSET`) giving the spatial axes as offsets
in ARCSEC from the IFU centre, in the fiber map's own frame (a position angle
rotates the sky WCS, not the offsets). Select it in DS9 with WCS -> wcsa, or
in Python with `astropy.wcs.WCS(header, key='A')`.

The reference pixel is the pixel of the fiber-frame ORIGIN, the point RA/DEC
refer to. Earlier versions put it at the grid centre, which is right only when
the grid is centred on the origin: with automatic limits the RA/Dec of every
cube was shifted by about 1.5 px (0.75" at 0.5"/spaxel), and by more with
asymmetric limits. Rebuild existing cubes to correct their WCS -- the data are
unaffected. Stale linear keywords inherited from the RSS header (CDELT1/2,
PCi_j) are now removed so they cannot be misread next to the CD matrix.

**Cube display.** The Display tab shows a cube's spatial axes as offsets in
arcsec from the IFU centre, with square spaxels, rather than as pixel indices.
It takes the offsets from the cube's OFFSET WCS, a LINEAR arcsec WCS, or a
celestial CD matrix around CRPIX, so cubes from other tools display correctly
too. Clicking a point selects the spaxel nearest that offset. Earlier versions
drew pixel indices under the celestial axis label, so a 50-spaxel cube read as
"50 x 50 degrees".

**Cubes from uncalibrated RSS.** An RSS that has been extracted but not
wavelength-calibrated keeps its detector keywords (`CTYPE1 = pixel`,
`CRVAL1 = 1`, `CDELT1 = 1`). These are not a wavelength solution, so fibra now
reports no wavelength for it, and a cube built from it gets `CTYPE3 = PIXEL`
with no WAVE extension. Earlier versions turned those keywords into a
wavelength axis labelled Angstrom, so such a cube claimed to span 2-6342 A.

**Running several stages in one go (fixed).** Each stage hands its product to
the next through the run's context. Computed products were written to disk but
not handed on when the stage returned a new object instead of updating the
context -- flatfield does -- so in a single run chaining flatfield -> wavecal,
wavecal and everything after it worked on the UN-flat-fielded RSS, while the
`_ff` file on disk looked correct. Running the stages separately was unaffected,
because the second run reads the `_ff` product back from disk. The runner now
hands every computed product on exactly as it does a reused one.

Products made that way were recorded with unchanged parameter keys and would
have been reused. A per-stage code revision (`provenance.STAGE_REVISION`) now
re-keys wavecal and every stage after it, so they are recomputed on the next
run; extract and flatfield products keep their keys and are still reused. Do not
`fibra adopt` old wavecal-or-later products, since adoption would record them
under the new key.

**Scrolling through cube channels.** Dragging the channel slider fires one event
per channel. Each used to trigger a full redraw (axes cleared, image and
colorbar rebuilt), so a fast drag across a few-thousand-channel cube queued tens
of seconds of drawing and the window froze. Slider events are now coalesced --
only the latest requested channel is drawn, at most every ~30 ms -- and a
channel change updates the existing image and colorbar in place. The white-light
image and brightest channel are computed once per cube instead of on every
redraw.

**Arc reidentification across the slit.** Each fiber's arc is matched to its
already-solved neighbour. Four weaknesses are fixed:
- a cosmic ray in the arc (arcs are not cosmic-ray cleaned, by design) could
  dominate the neighbour cross-correlation and give a shift of several pixels;
  outliers are now capped before correlating, and a shift that departs from the
  smooth fiber-to-fiber progression is re-searched close to the expected value;
- a fiber that failed seeded the next one, so its lost lines were lost for every
  fiber beyond it; seeding now always comes from the last fiber that solved
  cleanly;
- the walk carried forward only the lines each fiber found, so a weak line
  missed once was gone for the rest of the slit; every fiber is now seeded with
  the FULL reference line list, placed through the last good solution;
- a line was accepted whenever its fitted amplitude was positive, which noise
  always satisfies; it must now exceed `wavecal.min_snr` times the fiber's own
  noise, so a dead fiber is flagged rather than fitted to noise.
The per-fiber result is no longer discarded: wavecal prints which fibers failed
and which solved with under 60% of the lines, and stamps WCNFLAG, WCNFEW and
WCFLAGD (failed rows, 0-based) in the header.
