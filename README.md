# fibra — Tier-4 (resumable, QA'd, interactive fiber-IFU pipeline)

An instrument-agnostic, Python-only reduction package for **fiber-fed IFUs**, refactored
from the original loose scripts. **Tier 1** split every stage into a pure *core* and a thin
*GUI* shell and threaded a **variance + mask** model end to end; **Tier 2** made instruments
pure data (YAML) with header-based frame typing; **Tier 3** added the science-grade upgrades
(detector pre-processing, optimal & cross-talk-deconvolving extraction, sky-line flexure,
telluric, cube DAR/covariance/WCS); **Tier 4** adds a **resumable, provenance-tracked engine**
with per-frame **QA**, plus an interactive **GUI** that drives the very same engine — so the
CLI and the GUI are equal clients of one config + product store.

## Stages (full chain)

`detproc → cosrem → traceflex → extract → flatfield (flatnorm, illum) → wavecal → flexure → skysub → stdcor → fluxcal → telluric → cube → combine`

| Stage | Core (`fibra/core/`) | GUI (`fibra/gui/`) | Ported from / added |
|---|---|---|---|
| detproc  | `detproc.py`  | (CLI-only)        | Tier 3 (new) |
| cosrem   | `cosrem.py`   | `cosrem_gui.py`   | `cosrem.py` |
| traceflex | `tracereg.py` | (CLI-only)       | new in 0.2.8: trace flexure from the sky lines |
| extract  | `extract.py`  | `extract_gui.py`  | `apextract.py`, `apextract_gui.py` (+optimal/joint) |
| wavecal  | `wavecal.py`  | `wavecal_gui.py`  | `wavecal.py` |
| flexure  | `flexure.py`  | (CLI-only)        | Tier 3 (new): wavelength flexure |
| flatnorm | `flatnorm.py` | `flatnorm_gui.py` | `flatnorm_alltrace.py` |
| illum    | `illum.py`    | (CLI-only)        | `illumcorr.py` / `illumcorr_def.py` |
| skysub   | `skysub.py`   | `skysub_gui.py`   | `sky_sub.py` |
| stdcor   | `stdcor.py`   | (non-interactive) | `std_corr_moffat.py` |
| fluxcal  | `fluxcal.py`  | `fluxcal_gui.py`  | `flux_calib.py` |
| telluric | `telluric.py` | (CLI-only)        | Tier 3 (new) |
| cube     | `cube.py`     | (non-interactive) | `cube_ifu.py` (+DAR/covariance/WCS) |
| combine  | `combine.py`  | (non-interactive) | `auto_run_v3_2.py` |

## What changed vs. the original scripts

| Original | Now |
|---|---|
| Numerics + Tk/matplotlib GUI fused per file | Pure core in `core/*`, thin GUI shell in `gui/*` calling the same core |
| Bare FITS arrays + accreting CSV | Typed containers (`Image2D`, `RSS`, `Cube`, `Spectrum`, `FiberMap`) with flux **+ variance + mask** + WCS + provenance |
| No propagated error array | Variance originated at `cosrem` and propagated through every stage into the cube |
| `parameter.txt` parsed with `eval` | `configs/*.yaml` via `yaml.safe_load`; one block per stage |
| Hard-coded SMI constants / sky-fiber lists / absolute paths | `Spectrograph` abstraction (gain, read noise, plate scale, sky fibers, NT scaling) |
| Tune in one GUI, batch in another, no shared params | Single config: `tune` writes it, `run` replays it headlessly |

## Install

FIBRA needs Python 3.10 or newer. The GUI and the interactive tuners also need a
Python built with Tk (`python -c "import tkinter"` must succeed). The python.org
installers and conda include Tk; with Homebrew, install `python-tk` as well.

From the release files, in a fresh environment:

```bash
python -m venv fibra-env
source fibra-env/bin/activate          # Windows: fibra-env\Scripts\activate
pip install "fibra-ifu[gui]"        # from PyPI; the package imports as fibra
fibra --help
fibra gui my.yaml                       # the workflow GUI
```

Optional extras: `[auto]` adds photutils for automatic dither registration, and
`[all]` installs every optional dependency. From a source checkout:

```bash
cd fibra
pip install -e ".[gui]"     # editable install, numpy, scipy, astropy, pyyaml, matplotlib
```

On macOS, FIBRA switches matplotlib from its native Cocoa backend to TkAgg,
because the tuner windows are Tk windows. A backend set through `MPLBACKEND`
is left unchanged.

## Manuals

| Manual | For | Files |
|---|---|---|
| Beginner's Guide | first-time users: the GUI step by step, with real window captures, recipes and scenarios | [PDF](https://github.com/sabyachat/fibra/blob/main/docs/manuals/FIBRA_Beginners_Guide.pdf) |
| User Manual | what every stage computes: equations, defaults, decision rules and the measured effect of each parameter | [PDF](https://github.com/sabyachat/fibra/blob/main/docs/manuals/fibra_user_manual.pdf) |
| Practice Manual | a course on a real SMI-300 data set, stage by stage, with reference answers | [PDF](https://github.com/sabyachat/fibra/blob/main/docs/manuals/fibra_practice_manual.pdf), [interactive HTML](https://github.com/sabyachat/fibra/blob/main/docs/manuals/fibra_practice_manual.html) |
| Reduction Studio | interactive: a guided reduction of the practice set in the browser, with a coach for every parameter | [HTML](https://github.com/sabyachat/fibra/blob/main/docs/manuals/fibra_reduction_studio.html) |

[`HOW_TO_RUN.md`](https://github.com/sabyachat/fibra/blob/main/HOW_TO_RUN.md) is the
parameter reference of the current version; [`docs/README.md`](https://github.com/sabyachat/fibra/blob/main/docs/README.md) lists
the version each manual describes and how to rebuild them. Download an HTML
manual and open it in a browser (GitHub shows HTML files as source).

## Use

See **HOW_TO_RUN.md** for the full run guide and a parameter-by-parameter
reference. Every generated config is **self-documenting**: `fibra init` (and
each `tune` save) writes an inline comment on every parameter, and
`configs/smi.yaml` is a ready-to-edit annotated template.

```bash
fibra init my.yaml --instrument SMI

# tune interactively (each writes its block back into my.yaml)
fibra tune my.yaml --stage cosrem   --flat master_flat.fits
fibra tune my.yaml --stage extract  --flat master_flat.fits
fibra tune my.yaml --stage wavecal  --arc  arc_rss.fits        # needs wavecal.linelist
fibra tune my.yaml --stage flatnorm --rss  some_rss.fits
fibra tune my.yaml --stage skysub   --rss  some_rss.fits

# contamination map from the trace flat; --auto --apply sets per-section apertures
fibra contam my.yaml --contamination 5 --apply

# bulk-process a directory headlessly with those parameters
fibra run my.yaml --arc arc_rss.fits --std std_rss.fits
# or a subset / custom order:
fibra run my.yaml --stage cosrem,extract,wavecal,cube
```

`run` writes multi-extension FITS at each stage (`FLUX` primary, `IVAR`, `MASK`, `WAVE`,
`FIBERMAP`) and skips any stage whose extra input is missing (arc for wavecal, catalog/std
for fluxcal, fiber map for cube/skysub) with a clear message, so a partial run still
completes.

## The interactive ↔ bulk contract

Every stage is two layers:

1. **pure core** — `core/<stage>.py`: `container (+params) -> container`, no GUI, no global
   state. This is what `run` and unit tests call.
2. **optional GUI** — `gui/<stage>.py`: subclasses `gui.base.InteractiveStage`, previews via
   the core, and on **Accept & Save** writes the tuned parameters into the `ReductionConfig`
   and saves the YAML. `run` then re-reads that config.

## Algorithm fidelity (what each core reproduces)

- **detproc** *(Tier 3)* — overscan (row/column level), bias, exptime-scaled dark, gain
  (ADU→e⁻), bad-pixel mask; **originates `var`** = Poisson(signal) + read-noise².
- **cosrem** — IFU Laplacian proxy (van Dokkum 2001 / Husemann 2012): fiber-aware
  asymmetric background, Poisson+read-noise map, 3×3 Laplacian, fine-structure contrast,
  dilation; plus temporal MAD clipping. Originates `var`/`mask` if `detproc` didn't.
- **extract** — peak trace + outward tracking + polynomial fit; methods: sub-pixel boxcar
  (`var = Σ w² var_pix`), *Horne optimal* (profile-weighted, `var = 1/Σ P²/V`), and *joint*
  *(Tier 3)* per-column banded LSQ that deconvolves adjacent-fiber cross-talk.
  **Per-fiber apertures** (`core/aperture.py`): asymmetric bounds and a centre offset per
  fiber, constant or interpolated between up to 50 wavelength knots, edited by click-and-drag
  or as a table in the extract tuner, stored in `extract.aperture_file`; neighbour clipping is
  evaluated per column. **Aperture-loss correction** (`core/aploss.py`): the fraction of each
  fiber's light inside its aperture, from the pinhole cross-dispersion profile of its slit zone
  (normalised; the central `aploss_ee` = 98 % defines the total), per wavelength when the
  aperture varies with wavelength; applied at extraction to science, standard, flat and arc.
- **wavecal** — `DispSolution` (poly families / spline3, iterative clip); spacing-vote
  `autoidentify`; neighbour-seeded `reidentify` (xcorr); `dispcor` (flux-conserving rebin
  or kernel resample). Variance rebinned with the same operator.
- **flexure** *(Tier 3)* — centroids known night-sky lines, removes the median
  wavelength zero-point offset; no resample, so `var` is unchanged.
- **flatnorm** — per-fiber iterative-clip continuum fit (poly/cheby/legendre/cubicspline,
  100-px edge guard) + max-of-means throughput; `var /= fit²`.
- **illum** — per-fiber throughput division; `var /= factor²`.
- **skysub** — radial non-telecentricity zoning (≥N sky/zone) → per-fiber continuum →
  per-column Chebyshev spatial sky-line model → iterative-sigma-clipped master sky.
- **stdcor** — 2D Moffat (q=2) per wavelength bin, spline ADR/seeing tracks, analytic
  integration `πAα²/fiber_area` → 1-D `Spectrum`.
- **fluxcal** — counts→F_ν, extinction, catalog comparison, log-F_ν sensfunc fit
  (legendre/cheby/spline3, iterative reject), apply, →F_λ; `var ×= factor²`.
- **telluric** *(Tier 3)* — transmission from the standard (band-free Chebyshev continuum)
  or a file; science `/= T`, `var /= T²`.
- **cube** — inverse-drizzle + Gaussian/Shepard (MaNGA Law 2016), inverse-variance cube;
  *(Tier 3)* DAR plane-recentring (Filippenko 1982), per-channel covariance factor +
  exact `aperture_variance`, and an RA/Dec(TAN)+wavelength 3-D WCS.
- **combine** — manual/auto dither registration, flux scaling, single combined cube.

## Instrument-specific features: switching them on/off

Two stages encode effects that some instruments have and others don't. Neither is
hard-wired — the physics lives on the `Spectrograph`, and each stage has an explicit switch.

**Non-telecentric sky variation (`skysub.zoning`).** Whether sky lines vary with field
position is an instrument property: `Spectrograph.has_nontelecentricity` plus a
`sky_zone_coordinate(fibermap, is_sky)` method returning the per-fiber scalar to bin on
(SMI returns its radial NT in arcmin; the base class is telecentric and returns `None`).
The stage consumes whatever the instrument provides:

- `zoning: auto` (default) — use the instrument's coordinate if it has one, else a single
  global sky model. A telecentric instrument needs no special casing.
- `zoning: none` — force a single global sky regardless of instrument.
- `zoning: instrument` — require the instrument coordinate (errors if telecentric).
- `zoning: fibermap` — bin on a `zone_coord` column you put in the fiber map.

*Known but different NT law?* Subclass `Spectrograph`, set `has_nontelecentricity = True`,
set your own `nt_scale`/`nt_sky_offset` (or override `sky_zone_coordinate` for a non-radial
law), and register it — no change to `skysub`.

**Illumination / throughput (`illum.source`).** The per-fiber factor can come from:

- `source: fibermap` (default) — a named column (`illum.csv_column`) of precomputed factors.
- `source: flat` — derived on the fly from a flat (`illum.flat_path`) as the normalised
  per-fiber mean; works for any instrument with no external table.
- `source: none` — no-op; the correction is off while the stage stays in the pipeline (or
  just drop `illum` from `stages`).

*Known but different values?* Point `csv_column` at a different column or supply a different
flat; programmatically, `apply_illumination(rss, source="external", factors=...)` takes an
explicit array.

## Tier 2: instrument-agnosticism

Instruments are **data, not code**. Each is a YAML file (shipped in `fibra/instruments/`,
or supplied by path) holding the detector constants (gain, read noise, plate scale), the
sky-fiber list, the field-dependent-sky law, a header-keyword map for frame typing, and a
block of default stage parameters. `get_spectrograph(name)` resolves a name to a YAML
definition (or a registered Python class as fallback). Two instruments ship: `SMI` (the
reference, non-telecentric radial sky law) and `DEMOIFU` (a deliberately different,
telecentric instrument with a different detector and header convention) — present to prove
the package reduces a second instrument through configuration alone.

```bash
fibra instruments                 # list available instruments
fibra setup ./raw smi.yaml --instrument SMI    # type frames -> manifest + seeded config
fibra run smi.yaml                # run auto-finds arc/standard from the manifest
```

`fibra setup` reads each frame's header and classifies it (bias/dark/flat/arc/standard/
science) using the instrument's keyword map, writes a `frames.yaml` manifest, and seeds a
config with that instrument's default parameters and fiber map. `run` then uses the manifest
to pick the science frames and default the arc/standard. The non-telecentricity that used to
be hard-coded for SMI is now a declared law (`nt_law: radial` + `nt_scale`/`nt_sky_offset`)
that the base `Spectrograph` implements, so any YAML instrument can switch field-dependent
sky on or off. See HOW_TO_RUN.md §10 for the instrument-YAML schema and how to add your own.

## Tier 3: scientific upgrades

Implemented as pure cores (variance threaded throughout), opt-in via config:

- **3.1 Detector pre-processing** (`detproc`, new front stage) — overscan, bias, dark, gain
  (ADU→e⁻), bad-pixel mask; **originates the variance map at the pixel level** (Poisson +
  read noise), one stage ahead of `cosrem`.
- **3.2 Extraction methods** (`extract.method`) — `boxcar` (default), `optimal` (Horne
  profile-weighted), and `joint` (all traces of a group fitted together per column with
  the **Gaussian core + Lorentzian wing** profiles of SMI Paper II, cores and wings calibrated
  on the flat with a whole-slit model, which **deconvolves adjacent-fiber cross-talk**;
  `fibra glprofile` builds and plots the profile model).
- **3.3 Flexure & telluric** — `flexure` measures the sky-line wavelength zero-point shift
  and removes it (no resample, variance untouched); `telluric` derives a transmission from
  the standard star (or a file) and divides it out (`var /= T²`).
- **3.4 Cube DAR & covariance** — per-channel differential-refraction recentring (Filippenko
  1982, or a measured ADR track) and a per-channel **covariance factor** that quantifies how
  much the naive ivar cube underestimates binned-aperture errors (`cube.aperture_variance`
  gives the exact covariance-aware value).
- **3.5 Full celestial WCS** — `cube` writes an RA/Dec(TAN) + wavelength 3-D WCS with a
  rotated CD matrix, not just an arcsec grid.

All are off or set to the conservative default unless enabled, so existing configs behave as
before. See HOW_TO_RUN.md §6 for every new parameter.

### Remaining (beyond Tier 3)
Full spectro-perfectionism (global 2-D PSF deconvolution) rather than banded per-column
joint extraction; a full spaxel-covariance *matrix* cube rather than the per-channel factor;
and a measured-PSF profile for optimal extraction (currently a Gaussian of configurable
FWHM). These are diminishing-return refinements on top of the Tier-3 treatments.

## Tier 4: resumable workflow, QA, and GUI

The per-stage execution is now one **shared engine** (`fibra/pipeline.py`) that both the CLI
and the GUI call — there is no second code path. Three capabilities sit on top of it:

**Resume / start-in-the-middle.** Every product is written with a **cumulative provenance
key** (a hash of the frame plus the ordered stage+parameter chain that made it) stamped into
the FITS header and a small `_store.json` index. Because the key is cumulative, changing any
upstream parameter automatically marks that stage *and everything downstream* stale. The
runner uses this to reuse what is still valid and refuse to start on a stale/missing upstream:

```bash
fibra run cfg.yaml --reuse                 # recompute only what changed
fibra run cfg.yaml --from skysub --reuse   # resume mid-chain from cached products
fibra run cfg.yaml --only skysub           # re-run one stage on its cached input
fibra run cfg.yaml --sample 3              # preview on the first 3 frames first
#   (a stale/missing upstream is refused unless you pass --force)
```

**QA.** Each stage emits cheap metrics (median, SNR, masked/fill fraction, flexure shift,
covariance factor…); a run writes `qa_report.json` and flags per-stage **outlier frames**
with a robust z-score. `fibra qa cfg.yaml` prints the table and flags.

**GUI.** `fibra gui cfg.yaml` opens a six-tab front-end (`fibra/gui/app.py`): **Project**
(directories, instrument, frame-typing), **Stages & Files** — tick one, several, or all
stages and the panel offers *exactly the files those stages need* (arc + line list for
wavecal, standard + catalog for fluxcal, bias/dark/BPM for detproc, fiber map for the rest),
each written straight to the config — **Parameters**, a full editor of *every option of every
stage* (checkboxes for flags, drop-downs for fixed choices auto-derived from the config's own
descriptions, type-checked text/list fields) that saves back to the YAML, then **Run**
(reuse/force/sample; *Run selected* or *Run all*), **Status** (per-frame done/stale/missing,
reconstructed from disk), and **QA** (metrics table with outlier flags). Editing a parameter
marks that stage and everything downstream stale, so the loop is *tune → save → sample-run →
check QA → repeat*, then reuse the saved config for the full run (or any similar instrument).
Every action delegates to the same engine on a worker thread, so the window never blocks. The
headless `ProjectSession` controller holds the logic (stage→file requirements,
parameter introspection/coercion, selection→engine-args, disk-reconstructed status) and is
unit-tested; the tkinter view is a wrapper, so nothing is GUI-only.

The resume policy, provenance, QA aggregation, and disk-reconstructed status are all tested
headlessly. (The tkinter view itself needs a display and is validated by import/compile, not
run.) Next is **Tier 5 — polish**: full test suite, example dataset, CI, docs site, release.
