"""
fibra.gui.app
-------------
Interactive workflow GUI (Tier 4, step 4.3).

Two layers, deliberately separated so the policy is testable without a display:

* :class:`ProjectSession` -- a **headless controller**.  It owns the config and
  the product store, reconstructs per-(frame, stage) status *from disk*
  (done / stale / missing), knows which **files each stage needs**, maps a stage
  *selection* to engine arguments, and drives the *same*
  :func:`fibra.pipeline.run_pipeline` engine the CLI uses.  No tkinter import;
  unit-testable (gates G1/G2/G4).
* :func:`launch_app` -- a tabbed tkinter *view* (Project / Stages & Files / Run /
  Status / QA) that wires the controller to widgets and runs jobs on a worker
  thread.  tkinter is imported lazily, so importing this module never needs a
  display.

Every file a stage consumes is a **config field**, so picking a file in the GUI
writes the config (the single source of truth) and the choice is reproducible
from the command line.
"""

from __future__ import annotations

import contextlib
import dataclasses
import glob
import io
import os
import re
import subprocess
import sys
import threading
from typing import Dict, List, Optional

from ..config import ReductionConfig
from ..provenance import ProductStore, cumulative_keys
from ..pipeline import STAGE_META, reconcile_store_from_disk
from .base import stage_title, ellipsize, stage_doc_text, STAGE_TITLES, STAGE_DOCS

# Main-window title: the acronym plus its full form.
APP_TITLE = "FIBRA \u2014 FIber Bundle Reduction of Astronomical spectra"

# Stages that have a live matplotlib preview (launched via `fibra tune`), and the
# CLI flag each needs for its input file.
INTERACTIVE_TUNERS = {"cosrem": "--flat", "extract": "--flat", "wavecal": "--arc",
                      "flatnorm": "--rss", "skysub": "--rss", "stdcor": "--rss",
                      "fluxcal": "--std"}

# Config sections whose owning chain stage has a different name, so the Parameters
# tab can gate their editability on the correct Stages-tab checkbox. The flat-field
# is one stage ('flatfield') driven by two sections ('flatnorm' + 'illum').
SECTION_OWNER_STAGE = {"flatnorm": "flatfield", "illum": "flatfield"}


# Which config file(s) each stage consumes, beyond the science frame.
# Each entry: (section, key, label, kind) where kind is "file" or "dir".
STAGE_FILE_REQS: Dict[str, List[tuple]] = {
    "detproc":  [("detproc", "bias_path", "Bias frame", "file"),
                 ("detproc", "dark_path", "Dark frame", "file"),
                 ("detproc", "bpm_path", "Bad-pixel mask", "file")],
    "cosrem":   [],
    "traceflex": [("extract", "trace_flat", "Trace flat (its profile model is the reference)", "file")],
    "extract":  [("paths", "fibermap", "Fiber map CSV", "file"),
                 ("extract", "trace_flat", "Trace flat (if trace_source=flat)", "file"),
                 ("crosstalk", "pinhole", "Pinhole frame for wing cross-talk (optional)", "file"),
                 ("extract", "aperture_file", "Per-fiber aperture table (CSV, optional)", "file"),
                 ("extract", "aploss_profile", "Pinhole profile for the aperture-loss correction (FITS or .npz, optional)", "file")],
    "wavecal":  [("paths", "arc", "Arc frame (extracted RSS)", "file"),
                 ("wavecal", "arc_raw", "Raw arc frame (boxcar-extracted w/ trace)", "file"),
                 ("wavecal", "linelist", "Arc line list", "file")],
    "flexure":  [],
    "flatnorm": [],
    "illum":    [("illum", "flat_path", "Fiber flat RSS (if source=flat/flat_sky)", "file"),
                 ("illum", "sky_path", "Sky-emission RSS (if source=flat_sky)", "file")],
    "skysub":   [("paths", "fibermap", "Fiber map CSV", "file")],
    "stdcor":   [("stdcor", "standard_rss", "Sky-subtracted standard RSS (blank = auto-detect *_ss.fits)", "file"),
                 ("paths", "fibermap", "Fiber map CSV", "file")],
    "fluxcal":  [("fluxcal", "standard", "Standard-star 1-D spectrum (the stdcor _std1d output)", "file"),
                 ("fluxcal", "catalog", "Std reference spectrum (catalog)", "file"),
                 ("fluxcal", "extinction", "Atmospheric extinction table", "file")],
    "telluric": [("fluxcal", "standard", "Standard-star 1-D spectrum (the stdcor _std1d output)", "file"),
                 ("telluric", "transmission_path", "Telluric transmission (if source=file)", "file")],
    "cube":     [("paths", "fibermap", "Fiber map CSV", "file")],
}


# Chain order used by the Help tab's per-stage guide.
_HELP_CHAIN = ("detproc", "cosrem", "traceflex", "extract", "flatfield", "wavecal",
               "flexure", "skysub", "stdcor", "fluxcal", "telluric", "cube")


def gui_help_text() -> str:
    """The complete Help-tab rundown: what FIBRA can and can't do, the process
    flow, the tab-by-tab workflow (which tab first, what to select where), when
    parameters are saved, the live previews, a per-stage guide (when / needs /
    output / issues / parameter tips), and the common problems. Module-level so
    it can be generated and checked without a display."""
    suffix = {k: v[1] for k, v in STAGE_META.items()}
    flow = "  " + " -> ".join(STAGE_TITLES[k] for k in
                              ("detproc", "cosrem", "traceflex", "extract", "flatfield", "wavecal"))
    flow += "\n     -> " + " -> ".join(STAGE_TITLES[k] for k in
                                       ("flexure", "skysub", "fluxcal", "telluric", "cube"))
    stage_lines = "\n".join(
        f"  {STAGE_TITLES[k]:<26} {k:<10} writes *{suffix.get(k, '')}.fits"
        for k in _HELP_CHAIN)
    tuner_lines = "\n".join(
        f"  {stage_title(k):<26} input flag {flag}" for k, flag in INTERACTIVE_TUNERS.items())
    guide = ""
    for k in _HELP_CHAIN:
        d = STAGE_DOCS.get(k)
        if not d:
            continue
        guide += (f"\n{STAGE_TITLES[k]}  ({k})\n"
                  f"  when   : {d['when']}\n"
                  f"  needs  : {d['needs']}\n"
                  f"  output : {d['output']}\n"
                  f"  issues : {d['issues']}\n"
                  f"  tips   : {d['tips']}\n")
    return (
        f"{APP_TITLE}\n"
        "Instrument-agnostic reduction for fiber-fed integral-field spectrographs.\n"
        "\n"
        "NEW HERE? THE SHORT VERSION\n"
        "  (The illustrated Beginner's Guide, docs/manuals/ in the repository, walks all\n"
        "  of this with pictures; every topic on the left documents one tab,\n"
        "  window or stage down to each button and parameter.)\n"
        "  FIBRA turns raw telescope files from a fiber-fed IFU into a 3-D data\n"
        "  cube (x, y, wavelength). You work left to right through the tabs:\n"
        "    1. Project        point FIBRA at your raw folder, an output folder\n"
        "                      and the fiber map (the CSV of fiber positions),\n"
        "                      then click 'Detect frame types'.\n"
        "    2. Stages & Files tick the steps to run (All for everything) and\n"
        "                      fill in the extra files the right panel asks for.\n"
        "    3. Parameters     defaults are fine for a first try; tune later\n"
        "                      with the Preview buttons.\n"
        "    4. Run            press Run and watch the Log. Results land in the\n"
        "                      output folder; each step writes its own file.\n"
        "  Tip: run with 'sample 1' first to test on a single file. Everything\n"
        "  below is the longer reference for when you want the details.\n"
        "\n"
        "WHAT IT CAN AND CAN'T DO\n"
        "  Can:   reduce raw fiber-IFU FITS frames end-to-end (detector processing,\n"
        "         cosmic-ray removal, extraction to fiber spectra, flat fielding,\n"
        "         wavelength calibration, flexure touch-up, sky subtraction,\n"
        "         standard-star handling, flux + telluric calibration, cube\n"
        "         building); build master bias/dark/flat/arc; run headless from\n"
        "         the CLI with the exact same config this GUI edits; adapt to a\n"
        "         new instrument via a YAML instrument description.\n"
        "  Can't: run without a fiber-map CSV (extraction needs it); show these\n"
        "         windows over a display-less SSH session; interrupt a run\n"
        "         mid-stage; identify frame types the header/typing manifest\n"
        "         doesn't reveal; substitute for looking at your data — the\n"
        "         previews exist so you check each step before committing.\n"
        "\n"
        "PROCESS FLOW  (each stage reads the previous stage's product)\n"
        f"{flow}\n"
        "  Standard-star frames run the same chain but stop after Standard-Star\n"
        "  Correction; science frames skip it. Flat Fielding is configured on the\n"
        "  Flat-Field Normalization + Illumination Correction parameter pages.\n"
        "\n"
        "STAGES AND PRODUCTS  (window titles match these names)\n"
        f"{stage_lines}\n"
        "\n"
        "ORDER OF WORK - WHICH TAB, AND WHAT TO SELECT THERE\n"
        "  1. Project        FIRST. Open... an existing config or New... to create\n"
        "                    one from an instrument's defaults. Set the input and\n"
        "                    output folders and paths.fibermap, then press Detect\n"
        "                    frame types so bias/dark/flat/arc are typed and the\n"
        "                    flat/arc get bound into the config. Pick the\n"
        "                    Reduction target (science vs standard) here too.\n"
        "  2. Stages & Files tick the stages for this run (All for a full\n"
        "                    reduction); the right panel lists each file those\n"
        "                    stages still need - fill every empty box (arc + line\n"
        "                    list for Wavelength Calibration, standard + catalog\n"
        "                    for Flux Calibration, fiber map for extraction/sky/\n"
        "                    cube).\n"
        "  3. Parameters     one sub-tab per stage, in run order; each page opens\n"
        "                    with WHEN/NEEDS/OUTPUT/ISSUES/TIPS for that stage and\n"
        "                    inline help on every field. Use the Preview buttons\n"
        "                    to tune interactively (see LIVE PREVIEWS below).\n"
        "                    Frame Combination's button merges dithered frames\n"
        "                    into combined_rss.fits; Cube Construction's picker\n"
        "                    builds one cube per selected RSS (the combined one\n"
        "                    is listed first).\n"
        "  4. Run            choose reuse cached (resume) to keep valid products,\n"
        "  +  Display        inspect any FITS at any time (even mid-run): 2-D\n"
        "                    images with row/column click-plots, cubes with a\n"
        "                    wavelength slider + spaxel spectra, log/linear,\n"
        "                    colormaps, zoom, and a Gaussian line fit.\n"
        "                    ONE TASK AT A TIME: while anything runs (a run, a\n"
        "                    preview, combine, cube builds, the ETA), every other\n"
        "                    launch button is locked and greyed out; the Log says\n"
        "                    'busy' if you try. Buttons unlock when it finishes.\n"
        "                    or force to rebuild despite stale upstream; then Run\n"
        "                    selected stage(s) and watch the Log.\n"
        "  5. Status         per-frame x per-stage progress; Refresh re-scans the\n"
        "                    output folder (CLI-made products appear too).\n"
        "  6. QA             per-frame medians and S/N with OUTLIER flags - a\n"
        "                    flagged frame is the one to re-tune and re-run.\n"
        "\n"
        "WHEN ARE PARAMETERS SAVED?\n"
        "  - Parameters-tab edits live in the form until committed: 'Save all to\n"
        "    YAML' writes them immediately, and starting a Run or opening a\n"
        "    Preview commits any edited fields first (the log says so).\n"
        "  - Inside a preview window, Accept writes that step's values to the\n"
        "    YAML; closing the window (or its X) also commits the current values,\n"
        "    so cancel-without-saving does not exist - re-tune if needed.\n"
        "  - Project-tab Set/Save buttons and Detect frame types save right away.\n"
        "  Good practice: tune a stage's preview until happy, Accept, then move to\n"
        "  the next stage; press 'Save all to YAML' after hand-editing fields.\n"
        "\n"
        "LIVE PREVIEWS  (interactive matplotlib windows; also `fibra tune`)\n"
        f"{tuner_lines}\n"
        "  Sky Subtraction opens four windows in sequence (Step 1 Spatial Zoning,\n"
        "  Step 2 Continuum, Step 3 Sky Lines, Step 4 Master Background);\n"
        "  Wavelength Calibration opens three (Identify -> Reidentify -> Dispcor).\n"
        "  Each window's Accept moves to the next step and saves; Close commits\n"
        "  and stops the sequence.\n"
        "\n"
        "PER-STAGE GUIDE  (also shown at the top of each Parameters sub-tab)\n"
        f"{guide}"
        "\n"
        "COMMON PROBLEMS\n"
        "  - Old fiber map keeps appearing: RSS products embed the map they were\n"
        "    extracted with. Point paths.fibermap at the new CSV and re-run\n"
        "    Spectral Extraction; the configured CSV then wins (a count mismatch\n"
        "    falls back to the embedded map and says so in the log).\n"
        "  - GUI or previews won't open: install the [gui] extra and run on a\n"
        "    machine with a display (X forwarding over SSH works).\n"
        "  - A stage's parameter page is read-only: tick that stage on the\n"
        "    Stages & Files tab.\n"
        "  - Nothing happens for flexure/telluric: no configured line/band falls\n"
        "    inside the wavelength range - that skip is intentional.\n"
        "  - Cube takes forever: press 'Estimate cube time...' on the Cube page\n"
        "    before running; enlarge spaxels for a quick look.\n"
        "\n"
        "CONVENTIONS AND CLI\n"
        "  0 or -1 on a numeric option usually means auto / off (the field's\n"
        "  inline help says which). The same YAML drives the CLI:\n"
        "    fibra run <config.yaml>\n"
        "    fibra tune <config.yaml> <stage> --rss <file>   (previews)\n"
        "    fibra masters <config.yaml> --type bias|dark|flat|arc\n"
        "    fibra cube <config.yaml> <reduced_rss.fits>   (grid one RSS)\n"
        "\n"
        "The full parameter reference is HOW_TO_RUN.md in the package folder.\n"
    )


_COMBINE_SUFFIX_ORDER = ("_tell.fits", "_fluxcal.fits", "_ss.fits", "_flex.fits",
                         "_wcal.fits", "_ff.fits", "_rss.fits")


def _looks_like_rss(path):
    """Cheap header sniff: a fibra RSS regardless of its filename — 2-D primary
    plus at least one of our extensions (IVAR/MASK/WAVE/FIBERMAP)."""
    try:
        from ..containers import fits
        with fits.open(path, memmap=True) as hd:
            if hd[0].header.get("NAXIS", 0) != 2:
                return False
            names = {(h.name or "").upper() for h in hd[1:]}
        return bool(names & {"IVAR", "MASK", "WAVE", "FIBERMAP"})
    except Exception:
        return False


def detect_combine_frames(out_dir):
    """Detect combinable reduced frames in the product folder: for each science
    frame, its most-reduced product, **telluric-corrected first** (then fluxcal,
    sky-subtracted, ... down to plain RSS). Calibration products (arc_/flat_/
    master_), standards (_std1d), cubes and previous combines are skipped.
    Returns a list of paths, best-reduced group first."""
    if not out_dir or not os.path.isdir(out_dir):
        return []
    best = {}
    for rank, suf in enumerate(_COMBINE_SUFFIX_ORDER):
        for p in sorted(glob.glob(os.path.join(out_dir, "*" + suf))):
            b = os.path.basename(p)
            if (b.startswith(("arc_", "flat_", "master_", "combined_"))
                    or "_std1d" in b or "_cube" in b):
                continue
            stem = b[:-len(suf)]
            if stem not in best or rank < best[stem][0]:
                best[stem] = (rank, p)
    items = sorted(best.values(), key=lambda t: (t[0], os.path.basename(t[1])))
    found = [p for _, p in items]
    # FALLBACK: reduced RSS that do not follow the canonical suffixes (renamed
    # products, frames from another run) — sniff every remaining *.fits for the
    # RSS signature instead of trusting the filename.
    seen = set(found)
    extra = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.fits"))):
        b = os.path.basename(p)
        if p in seen or b.startswith(("arc_", "flat_", "master_", "combined_")) \
                or "_std1d" in b or "_cube" in b:
            continue
        # an intermediate product of a frame already listed (its _proc/_cr images,
        # _ff/_wcal/_flex steps, a tuner's _c_ss output) is not another exposure:
        # listing it offered 2-D detector images as cube/combine inputs
        if any(b.startswith(stem + "_") for stem in best):
            continue
        if _looks_like_rss(p):
            extra.append(p)
    return found + extra


def find_offsets_file(out_dir, configured=None):
    """The offsets file to prefill the combine dialog from: the configured
    ``combine.offsets_file`` when it exists, else the newest ``*offset*``
    text file found in the product folder (so a dropped-in offsets.txt is
    picked up automatically)."""
    if configured and os.path.exists(str(configured)):
        return str(configured)
    cands = []
    if out_dir and os.path.isdir(out_dir):
        for pat in ("*offset*.txt", "*offset*.dat", "*offset*.csv", "*offsets*"):
            cands += glob.glob(os.path.join(out_dir, pat))
    cands = [c for c in set(cands) if os.path.isfile(c)]
    return max(cands, key=os.path.getmtime) if cands else None


def gate_register(state, widget):
    """Track a task-launching widget so :func:`gate_set_busy` can lock it while
    a task runs. Widgets from rebuilt pages are pruned lazily."""
    state.setdefault("gate_widgets", []).append(widget)
    return widget


def gate_set_busy(state, on):
    """The stage gatekeeper: while a task runs, every registered launch widget
    is disabled; on release each is restored to the exact state it had before
    (a Preview button that was already disabled for an unticked stage stays
    disabled). Also flips ``state['running']``. Call only from the Tk main
    thread (workers schedule it with ``root.after``)."""
    ws, alive = state.setdefault("gate_widgets", []), []
    if on:
        saved = state["gate_saved"] = {}
        for w in ws:
            try:
                if not int(w.winfo_exists()):
                    continue
            except Exception:
                continue
            alive.append(w)
            try:
                saved[id(w)] = str(w.cget("state"))
                w.configure(state="disabled")
            except Exception:
                pass
    else:
        saved = state.pop("gate_saved", {})
        for w in ws:
            try:
                if not int(w.winfo_exists()):
                    continue
            except Exception:
                continue
            alive.append(w)
            try:
                w.configure(state=saved.get(id(w), "normal"))
            except Exception:
                pass
    state["gate_widgets"] = alive
    state["running"] = bool(on)


def gate_blocked(state, logln, action):
    """True — with a visible message — when a task is already running, so no
    second task can start and the user learns why the click did nothing."""
    if state.get("running"):
        logln(f"! busy: a task is already running — {action} is locked until "
              f"it finishes (watch the Log)")
        return True
    return False


def detect_cube_inputs(out_dir, combined=None):
    """RSS frames the cube picker offers: the combined RSS first (``combined``,
    the configured ``combine.output``, and ``combined_rss.fits``, when they
    exist), then each science frame's most-reduced product (telluric-corrected
    first) — the same detection Frame Combination uses."""
    head = []
    for comb in (combined, os.path.join(out_dir or ".", "combined_rss.fits")):
        if comb and os.path.isfile(comb) and os.path.abspath(comb) not in map(os.path.abspath, head):
            head.append(comb)
    rest = [p for p in detect_combine_frames(out_dir)
            if os.path.abspath(p) not in map(os.path.abspath, head)]
    return head + rest


def _frame_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def selection_to_run_args(selected: List[str], canonical: List[str]) -> dict:
    """Map a set of selected stages to engine arguments (pure, testable).

    * nothing selected   -> run the whole chain
    * exactly one stage  -> ``only`` that stage (loads its cached input)
    * several stages     -> run **exactly** those stages, in canonical order,
      skipping any unselected stage in between. The first selected stage is seeded
      from its canonical predecessor's cached product (so a mid-chain start still
      gets its input), but unselected intermediate stages are NOT run.

    The previous behaviour expanded a multi-select into the contiguous range
    first..last, which silently ran unselected stages that happened to sit between
    two selected ones (e.g. selecting extract+flexure would also run wavecal).
    """
    sel = [s for s in canonical if s in set(selected)]
    if not sel:
        return {"stages": list(canonical), "from_stage": None, "only": None}
    if len(sel) == 1:
        return {"stages": list(canonical), "from_stage": None, "only": sel[0]}
    first_idx = canonical.index(sel[0])
    pred = [canonical[first_idx - 1]] if first_idx > 0 else []   # cached seed only
    return {"stages": pred + sel, "from_stage": sel[0], "only": None}


def _type_tag(value, annotation) -> str:
    """Classify a field as bool/int/float/list/str from its value (then annotation)."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, (list, tuple)):
        return "list"
    if isinstance(value, str):
        return "str"
    ann = str(annotation)                       # value is None -> fall back to annotation
    if "bool" in ann:
        return "bool"
    if "int" in ann:
        return "int"
    if "float" in ann:
        return "float"
    if "list" in ann or "tuple" in ann or "Sequence" in ann:
        return "list"
    return "str"


def _choices_from_desc(desc: Optional[str]) -> Optional[List[str]]:
    """Derive enum choices from a self-documenting description like
    ``"auto = ... | none = ... | instrument = ..."`` -> ['auto','none','instrument'].
    Returns None unless every '|'-segment starts with a clean identifier token."""
    if not desc or "|" not in desc:
        return None
    toks = []
    for part in desc.split("|"):
        part = part.strip()
        head = part.split("=", 1)[0].strip() if "=" in part else (part.split() or [""])[0]
        if head and re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]*", head):
            toks.append(head)
        else:
            return None
    return toks if len(toks) >= 2 else None


def coerce_param(tag: str, raw, *, optional: bool = True, current=None):
    """Convert a raw widget value (string, or bool from a checkbox) to the field type.

    Blank numeric/list -> None when the field is optional (else keep ``current``);
    blank string -> ``""``. Lists accept JSON or comma/space-separated values.
    Pure and FITS-free -> unit-testable.
    """
    if tag == "bool":
        return raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
    s = raw.strip() if isinstance(raw, str) else raw
    if tag == "str":
        return s if isinstance(s, str) else ("" if s is None else str(s))
    if s == "" or s is None:
        return None if (optional or current is None) else current
    if tag == "int":
        return int(float(s))
    if tag == "float":
        return float(s)
    if tag == "list":
        import json
        try:
            v = json.loads(s)
            if isinstance(v, list):
                return v
        except Exception:
            pass
        out = []
        for p in re.split(r"[,\s]+", s):
            if p == "":
                continue
            try:
                out.append(int(p))
            except ValueError:
                try:
                    out.append(float(p))
                except ValueError:
                    out.append(p)
        return out
    return s


def display_param(value) -> str:
    """Render a field value for an entry box (lists as comma-separated, None as blank)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(x) for x in value)
    return str(value)


def param_file_kind(section: str, key: str) -> Optional[str]:
    """Classify a parameter as a 'dir' or 'file' path (for a Browse button), or None."""
    if section == "paths" and key in ("input_dir", "output_dir"):
        return "dir"
    if (key.endswith(("_path", "_flat", "_raw"))
            or key in ("linelist", "catalog", "fibermap", "arc", "standard",
                       "extinction", "transmission_path", "manifest")):
        return "file"
    return None


class ProjectSession:
    """Headless controller: config + product store + engine, reconstructable from disk."""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.cfg = ReductionConfig.load(config_path)
        self._persist_if_migrated()
        self.last_sync = []
        self._sync_active_snapshot()      # a hand-edited file opens as written
        self._spec = None
        self._store = None          # built lazily; rebinds whenever output_dir changes
        self._store_out = None
        # An already-saved manifest should also leave the project "ready": bind its
        # flat/arc into the config now (idempotent -- only fills fields still unset).
        mp = self.cfg.paths.manifest
        if mp and os.path.exists(mp):
            try:
                from .. import setup as fsetup
                self._bind_manifest_calibrations(fsetup.load_manifest(mp))
            except Exception:
                pass

    # out + store always reflect the *current* config, so editing the output dir
    # (target switch, manual edit, or reload) takes effect immediately -- no need
    # to reopen the session for the flow to pick up the new directory.
    @property
    def out(self) -> str:
        return self.cfg.paths.output_dir

    @property
    def store(self) -> ProductStore:
        out = self.cfg.paths.output_dir
        if self._store is None or self._store_out != out:
            self._store = ProductStore(out)
            self._store_out = out
        return self._store

    @store.setter
    def store(self, value) -> None:
        self._store = value
        self._store_out = self.cfg.paths.output_dir

    def _persist_if_migrated(self):
        """If load() reordered a legacy stage list (flat-field moved before
        wavecal), write it back so the YAML and the GUI tabs agree."""
        if getattr(self.cfg, "_stages_migrated", False):
            try:
                self.cfg.save(self.config_path)
            except Exception:
                pass

    # -- lazy spectrograph (defers astropy-touching import until a real run) --
    @property
    def spec(self):
        if self._spec is None:
            from ..instrument import get_spectrograph
            self._spec = get_spectrograph(self.cfg.instrument)
        return self._spec

    # -- discovery ------------------------------------------------------------
    def run_stages(self) -> List[str]:
        """The ordered run list for the active target kind (includes 'combine').
        'science' drops the standard-star Moffat extraction (stdcor); 'standard'
        reduces only as far as the 1-D standard spectrum (through stdcor). With no
        target selected, the full configured chain runs."""
        return self.cfg.run_stages()

    def stages(self) -> List[str]:
        """Per-frame stages to show as checkboxes (run_stages projected onto the
        stages that actually produce a product)."""
        return [s for s in self.run_stages() if s in STAGE_META]

    def frames(self) -> List[str]:
        """The exposures this target reduces. With a manifest, the frames typed
        for the active target ('standard' frames when the standard target is
        selected, else 'science'). Without one, raw *.fits in input_dir minus any
        fibra product AND minus the configured calibration files (flat, arc, bias,
        dark, bad-pixel mask, trace flat, 1-D standard) -- so a run never pushes
        the flat/arc sitting alongside the target through the science chain."""
        want_type = "standard" if self.cfg.active_target == "standard" else "science"
        man = self.cfg.paths.manifest
        if man and os.path.exists(man):
            from .. import setup as fsetup
            by_type = fsetup.load_manifest(man).get("by_type", {}) or {}
            picked = by_type.get(want_type, [])
            if picked:
                return sorted(picked)
            # manifest has no frames of this type -> fall through to the glob
        prod_suffixes = tuple(s[1] for s in STAGE_META.values()) + ("_arc_preview",)
        cal = (self.cfg.flatnorm.flat_path, self.cfg.wavecal.arc_raw, self.cfg.paths.arc,
               self.cfg.fluxcal.standard, self.cfg.extract.trace_flat,
               self.cfg.detproc.bias_path, self.cfg.detproc.dark_path, self.cfg.detproc.bpm_path)
        cal_abs = {os.path.abspath(c) for c in cal if c}
        cal_base = {os.path.basename(c) for c in cal if c}
        out = []
        for f in sorted(glob.glob(os.path.join(self.cfg.paths.input_dir, "*.fits"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            if stem == "combined_cube" or any(stem.endswith(sx) for sx in prod_suffixes):
                continue
            if os.path.abspath(f) in cal_abs or os.path.basename(f) in cal_base:
                continue
            out.append(f)
        return out

    # -- per-stage file requirements (the "select files for stage(s)" feature)-
    def required_files(self, stages: List[str]) -> List[dict]:
        """Deduplicated list of files needed by the given stage selection."""
        seen, out = set(), []
        for s in stages:
            for section, key, label, kind in STAGE_FILE_REQS.get(s, []):
                fid = f"{section}.{key}"
                if fid in seen:
                    continue
                seen.add(fid)
                out.append({"section": section, "key": key, "label": label,
                            "kind": kind, "value": self.file_value(section, key),
                            "stages": [s2 for s2 in stages
                                       if any(section == a and key == b
                                              for a, b, _, _ in STAGE_FILE_REQS.get(s2, []))]})
        return out

    def file_value(self, section: str, key: str) -> str:
        return getattr(getattr(self.cfg, section), key, "") or ""

    def set_file(self, section: str, key: str, value: str) -> None:
        self.set_param(section, key, value)

    def set_object_frames(self, paths: List[str]) -> None:
        """Persist the temporal-mode object stack to cosrem.object_frames."""
        self.set_param("cosrem", "object_frames", list(paths))

    # -- editing (writes config -> single source of truth, G1) ---------------
    def set_param(self, section: str, key: str, value) -> None:
        self.cfg.set(section, key, value)
        self.cfg.save(self.config_path)

    # -- full parameter introspection (every stage's options) ----------------
    def param_sections(self) -> List[str]:
        """Editable config blocks in run order, then paths. When a target kind is
        active, only the sections its scripts actually use are shown (so e.g. the
        science target hides stdcor, and the standard target hides
        fluxcal/telluric/cube/combine), matching the filtered stage list."""
        secs = self.cfg._SECTIONS
        order = []
        for s in self.cfg.stages:
            if s == "flatfield":                 # the flatfield stage reads two sections
                order += [x for x in ("flatnorm", "illum") if x in secs]
            elif s in secs:
                order.append(s)
        order += [s for s in secs if s not in order and s != "paths"]
        order.append("paths")
        if self.cfg.active_target in ("science", "standard"):
            run = set(self.run_stages())
            order = [s for s in order
                     if s == "paths" or SECTION_OWNER_STAGE.get(s, s) in run]
        return order

    def section_doc(self, section: str) -> str:
        return self.cfg._SECTION_DOC.get(section, "")

    def params(self, section: str) -> List[dict]:
        """List every field of a section with value, type tag, choices, and help.

        Per-zone override fields (name ends in ``_by_zone``) ARE shown -- their help
        is augmented with the effective per-zone orders so the skysub zones and their
        parameters are visible in the Parameters tab (and reflect the skysub tuner)."""
        block = getattr(self.cfg, section)
        out = []
        for f in dataclasses.fields(block):
            val = getattr(block, f.name)
            desc = self.cfg._DESC.get(f"{section}.{f.name}", "")
            choices = _choices_from_desc(desc)
            if f.name.endswith("_by_zone"):
                desc = self._zone_param_desc(section, f.name, val, desc)
            out.append({"key": f.name, "value": val,
                        "tag": _type_tag(val, f.type),
                        "choices": choices,
                        "optional": ("Optional" in str(f.type)) or (val is None),
                        "desc": desc})
        return out

    def _zone_param_desc(self, section, name, val, desc):
        """Augment a per-zone override field's help with the EFFECTIVE value of
        every zone, so the zones are visible even when no override is set (blank
        list = the scalar for every zone). Works for every per-zone list: orders
        (numbers), sky/all fibers (true/false) and the word choices (sky_combine,
        master_source, skyline_model). Never raises: a malformed entry is shown
        as written rather than taking the whole Parameters page down."""
        if section != "skysub":
            return desc
        sk = self.cfg.skysub
        scalar_name = name[:-len("_by_zone")]
        if not hasattr(sk, scalar_name):
            return desc
        scalar = getattr(sk, scalar_name)
        try:
            nz = max(1, int(sk.num_zones))
        except (TypeError, ValueError):
            nz = 1
        vals = list(val) if isinstance(val, (list, tuple)) else []
        eff = []
        for z in range(nz):
            v = vals[z] if z < len(vals) else None
            eff.append(scalar if v in (None, "") else v)
        kinds = {"continuum_order": "continuum order",
                 "skyline_order": "spatial sky-line order",
                 "skyline_use_all": "sky lines on all fibers (true) or sky fibers only (false)",
                 "sky_combine": "sky averaging method",
                 "master_source": "fibers averaged into the master sky",
                 "skyline_model": "sky-line model"}
        kind = kinds.get(scalar_name, scalar_name)
        shown = "[" + ", ".join(str(v).lower() if isinstance(v, bool) else str(v)
                                for v in eff) + "]"
        return (f"{desc} -- per-zone {kind}, index = zone. Effective now: {shown} "
                f"across {nz} zone(s) (num_zones; the tuner may find fewer). Blank "
                f"list = {scalar_name} ({scalar}) for every zone. The skysub tuner "
                f"writes this on Accept.")

    def ensure_arc_for_preview(self) -> str:
        """Return a path to an *extracted* arc RSS for the wavecal tuner.

        Precedence mirrors the run: use ``paths.arc`` if set; else, if the extract
        step has already produced ``<out>/arc_rss.fits`` (a real run or part run),
        reuse that extracted arc automatically; else boxcar-extract the raw arc
        (``wavecal.arc_raw`` or the manifest's raw arc) once to a temp RSS. The
        wavecal tuner cannot open a raw arc directly, which is why this is needed.
        """
        if self.cfg.paths.arc and os.path.exists(self.cfg.paths.arc):
            return self.cfg.paths.arc
        extracted = os.path.join(self.out, "arc_rss.fits")   # the extract step's product
        if os.path.exists(extracted):
            return extracted
        raw = self.cfg.wavecal.arc_raw
        if not (raw and os.path.exists(raw)):
            from .. import setup as fsetup            # else the manifest's raw arc
            man = self.cfg.paths.manifest
            if man and os.path.exists(man):
                raw = fsetup.first_of(fsetup.load_manifest(man), "arc") or ""
        if not (raw and os.path.exists(raw)):
            return ""
        from ..containers import Image2D
        from ..core import extract as cext
        p = self.cfg.extract
        if p.trace_source == "flat" and p.trace_flat and os.path.exists(p.trace_flat):
            tsrc = Image2D.read(p.trace_flat)
        else:
            fr = self.frames()
            if not fr:
                return ""
            tsrc = Image2D.read(fr[0])
        coeffs = cext.trace_fibres(tsrc, **cext.trace_params(p))
        from ..core.aperture import ApertureSet
        apset = ApertureSet.from_config(p, len(coeffs),
                                        base_dir=os.path.dirname(getattr(self.cfg, "_path", "") or ""))
        arc_rss = cext.extract_arc(Image2D.read(raw), coeffs, lower=p.lower,
                                   upper=p.upper, fibermap=self._fibermap(), apertures=apset)
        os.makedirs(self.out, exist_ok=True)
        out = os.path.join(self.out, "_arc_preview_rss.fits")
        arc_rss.write(out)
        return out

    def _target_product(self, *suffixes):
        """Output product for one of the ACTIVE TARGET's own frames -- science
        frames when the science target is active, standard frames when the standard
        target is active -- trying each suffix in order. This is target-aware AND
        never returns a calibration product (arc_rss/flat_rss/master_flat), because
        those are not among the target's frame names. Falls back to the newest
        non-calibration product with that suffix if no target-frame product exists.
        """
        names = [os.path.splitext(os.path.basename(f))[0] for f in self.frames()]
        for suf in suffixes:
            for nm in names:
                p = os.path.join(self.out, f"{nm}{suf}.fits")
                if os.path.exists(p):
                    return p
        calib = {"arc_rss", "flat_rss", "master_flat", "_arc_preview_rss"}
        for suf in suffixes:
            cand = [p for p in sorted(glob.glob(os.path.join(self.out, f"*{suf}.fits")))
                    if os.path.splitext(os.path.basename(p))[0] not in calib]
            if cand:
                return cand[-1]
        return ""

    def default_tune_input(self, stage: str) -> str:
        """Best-guess input file for a stage's live preview."""
        if stage == "cosrem":
            fr = self.frames()
            return fr[0] if fr else ""
        if stage == "extract":
            from .. import setup as fsetup
            man = self.cfg.paths.manifest
            man_flat = ""
            if man and os.path.exists(man):
                man_flat = fsetup.first_of(fsetup.load_manifest(man), "flat") or ""
            return (self.cfg.extract.trace_flat or self.cfg.flatnorm.flat_path or man_flat
                    or (self.frames()[0] if self.frames() else ""))
        if stage == "wavecal":
            return self.ensure_arc_for_preview()     # extracts a raw arc if needed
        if stage in ("flatnorm", "skysub"):
            return self._target_product("_wcal", "_rss")
        if stage == "stdcor":
            # the sky-subtracted standard RSS: an explicit guide path if set, else
            # the active (standard) target's own *_ss.fits (then _wcal/_rss). Picking
            # the target's frame keeps it from grabbing a calibration product such as
            # the extracted arc, and opens without asking for a file.
            ov = self.cfg.stdcor.standard_rss
            if ov and os.path.exists(ov):
                return ov
            return self._target_product("_ss", "_wcal", "_rss")
        if stage == "fluxcal":
            if self.cfg.fluxcal.standard:
                return self.cfg.fluxcal.standard
            cand = sorted(glob.glob(os.path.join(self.out, "*_std1d.fits")))
            return cand[0] if cand else ""
        return ""

    def tune_command(self, stage: str, input_path: Optional[str] = None):
        """Build the argv to launch a stage's live preview, or signal missing input.

        Returns an argv list, ``None`` if the stage has no tuner, or
        ``{"need_input": flag, "stage": stage}`` if no input file could be resolved.
        """
        flag = INTERACTIVE_TUNERS.get(stage)
        if flag is None:
            return None
        inp = input_path or self.default_tune_input(stage)
        if not inp:
            return {"need_input": flag, "stage": stage}
        return [sys.executable, "-m", "fibra.cli", "tune", self.config_path,
                "--stage", stage, flag, inp]

    def apply_params(self, section: str, edits: Dict[str, object]) -> None:
        """Coerce raw widget values to field types, set them, and save the config."""
        block = getattr(self.cfg, section)
        by_name = {f.name: f for f in dataclasses.fields(block)}
        for key, raw in edits.items():
            f = by_name.get(key)
            if f is None:
                continue
            cur = getattr(block, key)
            tag = _type_tag(cur, f.type)
            optional = ("Optional" in str(f.type)) or (cur is None)
            self.cfg.set(section, key, coerce_param(tag, raw, optional=optional, current=cur))
        self.cfg.save(self.config_path)

    def combine_frames(self, rss_paths, out: Optional[str] = None) -> str:
        """Run the **Frame Combination** task: register 2+ reduced, dithered RSS
        exposures (``combine.method`` = ``manual`` -> per-exposure rows from
        ``combine.offsets_file``; ``auto`` -> white-light centroid registration)
        and concatenate all their fibers into **combined_rss.fits** — the
        combined RSS only; build cubes from it (or any frame) with the Cube
        page's picker / `fibra cube`. Non-matching wavelength coverage is
        harmonized by selecting the overlapping range (resampling onto the
        first exposure's grid only when the samplings differ, with a note).
        Returns the written RSS path; raises with an actionable message on any
        problem (this backs the 'Combine frames' button)."""
        from ..containers import RSS
        from ..core import combine as ccomb
        from ..instrument import get_spectrograph
        paths = [str(p) for p in rss_paths]
        c = self.cfg.combine
        st = ccomb.stack_settings(c)
        # the frames: the image HDU given by combine.ext (automatic when blank)
        # and, for a 3-D image, every plane in combine.planes
        frames, labels = ccomb.read_exposures(paths, getattr(c, "ext", ""), getattr(c, "planes", ""))
        if len(frames) < 2:
            raise ValueError(f"only {len(frames)} frame found ({', '.join(labels)}); pick at least "
                             f"two exposures, or a file holding several frames")
        if st["mode"] != "append":
            # a plain combination of the spectra (sum, mean, median, ...): no
            # fiber map, offsets or registration are needed or used
            crss, _cfm = ccomb.combine_to_rss(frames, **st)
            crss.header["COMMENT"] = "combine frames: " + "; ".join(labels)
            odir = self.cfg.paths.output_dir or "."
            os.makedirs(odir, exist_ok=True)
            rss_path = out or ccomb.output_path(getattr(c, "output", ""), odir)
            os.makedirs(os.path.dirname(os.path.abspath(rss_path)), exist_ok=True)
            crss.write(rss_path)
            print(f"[combine] {len(frames)} frames (row by row, {st['mode']}): "
                  + ", ".join(labels) + f" -> {rss_path} ({crss.flux.shape[0]} rows)")
            return rss_path
        if len(frames) != len(paths):
            raise ValueError("combine.mode 'append' takes a single frame per file (it needs each "
                             "exposure's offsets); the files hold " + ", ".join(labels) +
                             ". Choose one plane with combine.planes, or a row-by-row mode.")
        rss_list, fms = [], []
        for p, r in zip(paths, frames):
            if r.fibermap is None:
                raise ValueError(f"{os.path.basename(p)} carries no fiber map; "
                                 f"combine needs the positions embedded at extraction")
            rss_list.append(r); fms.append(r.fibermap)
        fms, astro_per, astro_note = ccomb.apply_astrometry_safe(
            fms, c.astrometry_file or "")
        # per-exposure astrometry is already registered, so zero offsets are then
        # legitimate; otherwise the button insists on an explicit choice.
        offs, src = ccomb.resolve_offsets(
            rss_list, fms, method=c.method, offsets_file=c.offsets_file,
            aperture_radius_pixels=c.aperture_radius_pixels,
            strict_manual=not astro_per)
        if astro_note:
            src = f"{src}; {astro_note}"
        # combine produces the combined RSS ONLY; cubes are built separately
        # (the Cube page's picker lists combined_rss.fits alongside the
        # individual frames), so the same combined frame can be re-cubed with
        # different parameters without re-registering.
        crss, _cfm = ccomb.combine_to_rss(rss_list, fms, offs, **st)
        odir = self.cfg.paths.output_dir or "."
        os.makedirs(odir, exist_ok=True)
        rss_path = out or ccomb.output_path(getattr(c, "output", ""), odir)
        os.makedirs(os.path.dirname(os.path.abspath(rss_path)), exist_ok=True)
        crss.write(rss_path)
        print(f"[combine] {len(rss_list)} exposures ({src}) -> {rss_path} "
              f"({crss.flux.shape[0]} fibers)")
        return rss_path

    def build_cube(self, rss_path: str, out: Optional[str] = None) -> str:
        """Grid ONE reduced RSS into a cube with the current cube parameters
        (see pipeline.cube_from_rss). Backs the Cube page's
        'Build cube from RSS…' button."""
        from ..pipeline import cube_from_rss
        return cube_from_rss(self.cfg, rss_path, out)

    def build_arc_cube(self, arc_paths, out=None, attach_to=None):
        """Combine the wavelength-calibrated arc RSS file(s), cube them on the
        science grid, and write the arc cube (attaching it as the ARC extension
        of a science cube when asked). Backs the Cube page's
        'Add ARC extension from arcs…' button."""
        from ..pipeline import arc_cube_from_arcs
        return arc_cube_from_arcs(self.cfg, list(arc_paths), out=out,
                                  attach_to=attach_to)

    def detect_frame_types(self, manifest_path: Optional[str] = None) -> dict:
        """Scan input_dir, write a frame-typing manifest, and adopt it -- and
        immediately bind the flat/arc it found into the config so the run and the
        tuners use them without re-selection."""
        from .. import setup as fsetup
        man = fsetup.scan_directory(self.cfg.paths.input_dir, self.spec)
        path = manifest_path or os.path.join(self.cfg.paths.output_dir, "manifest.json")
        os.makedirs(self.cfg.paths.output_dir, exist_ok=True)
        fsetup.write_manifest(path, man)
        self.set_param("paths", "manifest", path)
        self._bind_manifest_calibrations(man)
        return man

    def set_manifest(self, frame_types: Dict[str, str],
                     manifest_path: Optional[str] = None) -> dict:
        """Write a manifest from explicit ``{frame_path: type}`` assignments and adopt it.

        This is the manual override for when header-based detection can't classify
        frames; the user's choices become the source of truth.
        """
        from .. import setup as fsetup
        by_type = {t: [] for t in fsetup.FRAME_TYPES}
        by_type["unknown"] = []
        frames = []
        for p, t in frame_types.items():
            by_type.setdefault(t, []).append(p)
            frames.append({"path": p, "type": t})
        man = {"instrument": self.cfg.instrument, "by_type": by_type, "frames": frames}
        path = manifest_path or os.path.join(self.cfg.paths.output_dir, "manifest.json")
        os.makedirs(self.cfg.paths.output_dir, exist_ok=True)
        fsetup.write_manifest(path, man)
        self.set_param("paths", "manifest", path)
        self._bind_manifest_calibrations(man)
        return man

    def _bind_manifest_calibrations(self, manifest) -> list:
        """Bind the flat/arc typed in a just-saved manifest into the config (and the
        active target snapshot, via save) so the run and tuners know them without
        re-selection. Returns the [(field, path)] it set."""
        from .. import setup as fsetup
        applied = fsetup.apply_manifest_calibrations(self.cfg, manifest)
        if applied:
            self.cfg.save(self.config_path)
            for field, p in applied:
                print(f"[manifest] {field} <- {os.path.basename(p)}")
        return applied

    # -- status reconstructed from disk (G4) ---------------------------------
    def status(self) -> Dict[str, Dict[str, str]]:
        """{frame: {stage: 'done'|'stale'|'missing'}} from the store + keys.

        Freshness keys are computed over the CANONICAL chain (``cfg.stages``),
        exactly as ``run_pipeline`` writes them -- not over the target's filtered
        stage list. A stage's cumulative key depends on every earlier stage, so
        hashing over the filtered list made the key depend on the active target:
        the science target (which drops ``stdcor`` mid-chain) then computed a
        different key for ``fluxcal``/``telluric``/``cube`` than was stored, and
        the panel showed those as 'stale' though their products were valid. Only
        the target's relevant stages are displayed.
        """
        canon = [s for s in self.cfg.stages if s in STAGE_META]
        shown = self.stages()
        rows: Dict[str, Dict[str, str]] = {}
        for path in self.frames():
            name = _frame_name(path)
            keys = cumulative_keys(name, canon, self.cfg)
            # Adopt products already on disk (output dir) whose stamped key matches,
            # so the panel agrees with what a run would actually find/reuse.
            try:
                reconcile_store_from_disk(self.store, self.out, name, canon, keys)
            except Exception:
                pass
            st = {}
            for s in shown:
                e = self.store.get(name, s)
                if not e or not os.path.exists(e.get("path", "")):
                    st[s] = "missing"
                else:
                    st[s] = "done" if e.get("key") == keys.get(s) else "stale"
            rows[name] = st
        return rows

    # -- execution (delegates to the shared engine) --------------------------
    def reload(self) -> None:
        self.cfg = ReductionConfig.load(self.config_path)
        self._persist_if_migrated()
        self._store = None      # rebind the store to the (possibly new) output_dir
        self._sync_active_snapshot()

    def _sync_active_snapshot(self) -> list:
        """Make the active target's snapshot match the file's top level.

        A config holds every parameter twice: at the top level, and again in
        ``targets.<active>``. Editing the YAML by hand changes only the top
        level, so the snapshot goes stale -- and the next time the target is
        applied (the Project-tab dropdown does this) the stale copy overwrote
        the edit and was then saved back to disk, destroying it. Whether an
        edit survived depended on whether the dropdown was touched, which is
        why reloading looked unreliable. The top level is what you edit and
        what the command line runs, so it is authoritative: the snapshot is
        refreshed from it here, in memory. Returns the keys that changed.
        """
        act = self.cfg.active_target
        self.last_sync = []
        if not act or act not in self.cfg.targets:
            return []
        before = dict(self.cfg.targets[act])
        self.cfg.save_target(act)
        after = self.cfg.targets[act]
        self.last_sync = sorted(k for k in after if before.get(k) != after.get(k))
        return self.last_sync

    # -- input bundles (targets): one parameter set, many input/output sets ---
    def targets(self) -> List[str]:
        return list(self.cfg.targets.keys())

    def active_target(self) -> str:
        return self.cfg.active_target

    def set_active_target(self, name: str) -> None:
        """Select an input bundle: rewrite the input/output fields, persist, and
        rebind the product store to that bundle's output_dir -- so switching
        between e.g. 'science' and 'standard' never recomputes or forgets the
        other bundle's products (each output_dir is its own store)."""
        cur = self.cfg.active_target
        if name == cur:
            # re-selecting the target that is already live must not restore its
            # (possibly older) snapshot over the live values
            self._store = None
            return
        if cur:
            # keep the outgoing target's live edits rather than discarding them:
            # switching away and back then returns exactly what you left
            self.cfg.save_target(cur)
        self.cfg.apply_target(name)
        self.cfg.save(self.config_path)
        self._store = None      # next access rebinds the store to this target's output_dir

    def save_target(self, name: str) -> None:
        """Snapshot the full current state (directories, calibrations AND every
        reduction parameter) as a named target."""
        self.cfg.save_target(name)
        self.cfg.save(self.config_path)

    def run(self, *, stages=None, from_stage=None, only=None, reuse=True,
            force=False, sample=None, arc=None, std=None, on_event=None):
        from .. import pipeline as pl
        arc = arc or (self.cfg.paths.arc or None)
        std = std or (self.cfg.fluxcal.standard or None)
        res = pl.run_pipeline(self.cfg, self.spec, self._fibermap(),
                              self.frames(), stages or self.run_stages(), self.out,
                              arc=arc, std=std, from_stage=from_stage, only=only,
                              reuse=reuse, force=force, sample=sample, on_event=on_event)
        self.store = res["store"]
        return res

    def run_selection(self, selected: List[str], **kw):
        """Run exactly the stage(s) the user selected (one, several, or all)."""
        args = selection_to_run_args(selected, self.stages())
        return self.run(**args, **kw)

    def run_all(self, **kw):
        return self.run(reuse=True, **kw)

    def run_from(self, stage: str, **kw):
        return self.run(from_stage=stage, reuse=True, **kw)

    def step(self, stage: str, **kw):
        return self.run(only=stage, reuse=True, **kw)

    def qa_records(self) -> list:
        import json
        path = os.path.join(self.out, "qa_report.json")
        if not os.path.exists(path):
            return []
        with open(path) as fh:
            return json.load(fh).get("records", [])

    def qa_summary(self) -> dict:
        import json
        path = os.path.join(self.out, "qa_report.json")
        if not os.path.exists(path):
            return {}
        with open(path) as fh:
            return json.load(fh).get("summary", {})

    def _fibermap(self):
        from ..cli import _load_fibermap
        return _load_fibermap(self.cfg, self.spec)


def _cube_eta_estimate(session):
    """Estimate cube-build time for the session's current cube parameters.

    Times a couple of wavelength-slices of a real science RSS in the output dir
    (the product the cube would consume), or a synthetic RSS at the expected size
    if none exists yet, on this machine. Returns ``(seconds, basis, info)`` or
    ``(None, reason, {})`` when it cannot run."""
    import numpy as np
    from ..core import cube as ccube
    from ..containers import RSS
    cfg, spec, out = session.cfg, session.spec, session.out
    try:
        fm = session._fibermap()
    except Exception as exc:                       # pragma: no cover - defensive
        return None, f"could not load the fiber map ({exc})", {}
    if fm is None:
        return None, "no fiber map configured (set paths.fibermap)", {}
    ps = float(getattr(spec, "plate_scale", 0.2) or 0.2)
    from ..pipeline import cube_kwargs
    params = cube_kwargs(cfg)
    rss = None
    basis = ""
    if out and os.path.isdir(out):                 # prefer a real science RSS product
        cands = []
        for sx in ("_ss.fits", "_ff.fits", "_fluxcal.fits", "_rss.fits"):
            cands += sorted(glob.glob(os.path.join(out, "*" + sx)))
        cands = [p for p in cands
                 if not os.path.basename(p).startswith(("arc_", "flat_", "master_"))]
        for path in cands:
            try:
                rss = RSS.read(path)
                basis = (f"measured on {os.path.basename(path)} "
                         f"({rss.n_fiber} fibers x {rss.n_wave} channels)")
                break
            except Exception:
                rss = None
    if rss is None:                                # synthesise one at the expected size
        try:
            nfib = int(len(np.atleast_1d(fm.trace)))
        except Exception:
            nfib = 500
        nwave = int(cfg.wavecal.output_nw) or 2048
        rng = np.random.default_rng(0)
        flux = rng.normal(100.0, 10.0, (nfib, nwave))
        wave = np.linspace(cfg.wavecal.wmin or 4000.0, cfg.wavecal.wmax or 7000.0, nwave)
        rss = RSS(flux=flux, var=np.full_like(flux, 100.0), wavelength=wave, fibermap=fm)
        basis = (f"estimated for a synthetic {nfib} x {nwave} RSS "
                 f"(no science product in the output dir yet)")
    try:
        secs, info = ccube.estimate_cube_seconds(rss, fm, plate_scale=ps, params=params)
    except Exception as exc:
        return None, f"timing run failed ({exc})", {}
    try:                                           # peak-memory estimate for the message
        mem, parts = ccube.estimate_cube_memory(rss, fm, params=params)
        info["peak_bytes"] = int(mem)
        info["grid"] = parts.get("grid")
    except Exception:
        pass
    return secs, basis, info


# ===========================================================================
# Tabbed tkinter view (imported lazily; needs a display)
# ===========================================================================
def launch_app(config_path: Optional[str] = None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import tkinter.simpledialog  # used by New… config dialog

    state = {"session": None, "stage_vars": {}, "file_rows": {}, "running": False}

    root = tk.Tk()
    root.title(APP_TITLE)
    root.geometry("1100x720")

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    proj = ttk.Frame(nb, padding=10); nb.add(proj, text="Project")
    sftab = ttk.Frame(nb, padding=10); nb.add(sftab, text="Stages & Files")
    paramtab = ttk.Frame(nb, padding=10); nb.add(paramtab, text="Parameters")
    runtab = ttk.Frame(nb, padding=10); nb.add(runtab, text="Run")
    stattab = ttk.Frame(nb, padding=10); nb.add(stattab, text="Status")
    qatab = ttk.Frame(nb, padding=10); nb.add(qatab, text="QA")
    disptab = ttk.Frame(nb, padding=10); nb.add(disptab, text="Display")
    helptab = ttk.Frame(nb, padding=10); nb.add(helptab, text="Help")

    def _intro(parent, text):
        """Usage note pinned to the top of a tab: when to use it, what it needs,
        what comes out, and the usual gotcha."""
        ttk.Label(parent, text=text, wraplength=1050, justify="left",
                  foreground="gray25").pack(anchor="w", pady=(0, 8))

    _intro(proj,
        "STEP 1 of 4 — tell FIBRA where your data lives. Open an existing "
        "config file or make a New one, then set three folders/files: the "
        "folder with your raw telescope files (input), an empty folder for "
        "results (output), and the fiber map — the CSV that says where each "
        "fiber sits on the sky. Finish by clicking 'Detect frame types' so "
        "FIBRA sorts your files into bias / flat / arc / science by itself. "
        "Nothing is processed yet; you are only filling in addresses. Then go "
        "to Stages & Files.")
    _intro(sftab,
        "STEP 2 of 4 — choose what to do and hand over the extra files. Tick "
        "the processing steps you want (tick All for a full reduction). The "
        "right panel then shows every extra file those steps need — for "
        "example the arc lamp exposure and its line list, or a standard star. "
        "Fill any empty box (Browse buttons help). Leaving a step unticked "
        "simply skips it — its settings page just becomes read-only. Then go "
        "to Parameters.")
    _intro(paramtab,
        "STEP 3 of 4 — the settings, one page per step, in the order they "
        "run. You can leave everything at its defaults for a first try. Each "
        "page starts with a plain WHEN / NEEDS / OUTPUT / ISSUES / TIPS note, "
        "and every setting has a one-line explanation next to it (0 or -1 "
        "usually means 'automatic'). Steps with a Preview button let you try "
        "settings on real data in a live window — Accept there saves them. "
        "'Save all to YAML' saves everything; starting a Run saves your edits "
        "automatically too. Then go to Run.")
    _intro(runtab,
        "STEP 4 of 4 — press the button and watch the Log at the bottom. "
        "FIBRA processes every science file through the ticked steps and "
        "writes the results into your output folder (each step adds its own "
        "file, ending in the 3-D cube). 'reuse cached' continues from work "
        "already done; 'force' redoes everything. A run cannot be stopped "
        "mid-step, so try 'sample 1' first to test on a single file. While "
        "anything runs, every other task button is locked (greyed) until it "
        "finishes — one task at a time.")
    _intro(stattab,
        "Check progress here, during or after a run: one row per file per "
        "step, showing what is done. Refresh re-scans the output folder, so "
        "work done outside this window shows up too.")
    _intro(qatab,
        "Quality check, after a run: simple statistics (median level, "
        "signal-to-noise) for every file and step. Anything marked OUTLIER "
        "looks unusual compared to its siblings — that is the file to look at "
        "and re-tune. Refresh reloads the numbers.")
    _intro(disptab,
        "Look at any FITS file — use it any time, even mid-run. Pick a "
        "product from the drop-down (your output folder) or Open a file from "
        "anywhere. A 2-D image shows immediately; a 3-D cube opens on its "
        "white-light view with a wavelength slider and playback buttons "
        "(◀◀ ◀ ■ ▶ ▶▶: step a channel, play either way, stop). Click on a "
        "2-D image to "
        "plot the row or column under the mouse (radio button chooses which); "
        "click on a cube image to plot that spaxel's spectrum. The toolbar "
        "zooms and pans; options give log/linear axes, colormaps, a colorbar "
        "and gridlines; 'Fit line' fits a Gaussian between two clicked points "
        "and reports centre / FWHM / flux / EW.")

    # shared log: taller, with a scrollbar, and it grows with the window
    ttk.Label(root, text="Log").pack(anchor="w", padx=10)
    _logfrm = ttk.Frame(root)
    _logfrm.pack(fill="both", expand=True, padx=10, pady=(0, 8))
    log = tk.Text(_logfrm, height=14)
    _logsb = ttk.Scrollbar(_logfrm, orient="vertical", command=log.yview)
    log.configure(yscrollcommand=_logsb.set)
    _logsb.pack(side="right", fill="y")
    log.pack(side="left", fill="both", expand=True)

    def logln(s):
        log.insert("end", str(s) + "\n"); log.see("end")

    def session():
        return state["session"]

    # ---------- Display tab (read-only viewer; intentionally not gated) ----
    from .display import DisplayPane
    DisplayPane(disptab, logln=logln,
                get_default_dir=lambda: (session().cfg.paths.output_dir
                                         if session() else None))

    def need_session():
        if session() is None:
            messagebox.showwarning("FIBRA", "Open or create a config first (Project tab).")
            return False
        return True

    # ---------- Project tab ----------
    cfg_var = tk.StringVar(value=config_path or "")
    instr_var = tk.StringVar(value="")
    path_vars = {k: tk.StringVar() for k in ("input_dir", "output_dir", "fibermap", "manifest")}

    def load_session(path):
        try:
            state["session"] = ProjectSession(path)
        except Exception as e:
            messagebox.showerror("FIBRA", f"Could not load config:\n{e}"); return
        s = state["session"]
        cfg_var.set(path)
        instr_var.set(s.cfg.instrument)
        for k, v in path_vars.items():
            v.set(getattr(s.cfg.paths, k, "") or "")
        build_stage_checks()
        refresh_files()
        build_params()
        refresh_status()
        refresh_targets()
        logln(f"Loaded {path}  (instrument {s.cfg.instrument}, "
              f"{len(s.frames())} science frame(s))")

    def open_cfg():
        if gate_blocked(state, logln, "opening a config"):
            return
        p = filedialog.askopenfilename(title="Open config", filetypes=[("YAML", "*.yaml"), ("All", "*")])
        if p:
            load_session(p)

    def new_cfg():
        if gate_blocked(state, logln, "creating a config"):
            return
        instrument = tk.simpledialog.askstring("New config", "Instrument name:", initialvalue="SMI")
        if not instrument:
            return
        p = filedialog.asksaveasfilename(title="Save new config", defaultextension=".yaml",
                                         filetypes=[("YAML", "*.yaml")])
        if not p:
            return
        try:
            from ..instrument import get_spectrograph
            cfg = ReductionConfig(instrument=instrument)
            try:
                cfg.apply_instrument_defaults(get_spectrograph(instrument))
            except Exception:
                pass
            cfg.save(p)
        except Exception as e:
            messagebox.showerror("FIBRA", f"Could not create config:\n{e}"); return
        load_session(p)

    row = ttk.Frame(proj); row.pack(fill="x")
    ttk.Label(row, text="Config:").pack(side="left")
    ttk.Entry(row, textvariable=cfg_var, width=64).pack(side="left", padx=4)
    gate_register(state, ttk.Button(row, text="Open…", command=open_cfg)).pack(side="left")
    gate_register(state, ttk.Button(row, text="New…", command=new_cfg)).pack(side="left", padx=4)
    ttk.Label(proj, textvariable=instr_var).pack(anchor="w", pady=(2, 8))

    def _save_path(field):
        if not need_session():
            return
        session().set_param("paths", field, path_vars[field].get())
        logln(f"paths.{field} = {path_vars[field].get()!r}")
        if field == "manifest":
            mp = path_vars[field].get()
            if mp and os.path.exists(mp):
                from .. import setup as fsetup
                applied = session()._bind_manifest_calibrations(fsetup.load_manifest(mp))
                for fld, p in applied:
                    logln(f"  bound {fld} <- {os.path.basename(p)}")
                if applied:
                    build_params()
        if field in ("input_dir", "manifest", "output_dir"):
            refresh_status()

    def _browse_dir(field):
        d = filedialog.askdirectory(title=f"Select {field}")
        if d:
            path_vars[field].set(d); _save_path(field)

    def _browse_file(field):
        f = filedialog.askopenfilename(title=f"Select {field}")
        if f:
            path_vars[field].set(f); _save_path(field)

    for field, label, kind in (("input_dir", "Input directory (science frames)", "dir"),
                               ("output_dir", "Output directory (products)", "dir"),
                               ("fibermap", "Fiber map CSV", "file"),
                               ("manifest", "Frame-typing manifest", "file")):
        r = ttk.Frame(proj); r.pack(fill="x", pady=2)
        ttk.Label(r, text=label, width=30).pack(side="left")
        ttk.Entry(r, textvariable=path_vars[field], width=52).pack(side="left", padx=4)
        cmd = (lambda f=field: _browse_dir(f)) if kind == "dir" else (lambda f=field: _browse_file(f))
        ttk.Button(r, text="Browse…", command=cmd).pack(side="left")
        # Browse commits immediately; a hand-typed path commits on <Return>
        # (the separate 'Set' button did nothing after Browse and is gone)
        _entry = r.winfo_children()[1]
        _entry.bind("<Return>", lambda _e, f=field: _save_path(f))

    # reduction target: exactly two kinds, each its own input/output bundle.
    # Selecting one applies its bundle, filters the stage list to the relevant
    # scripts (science drops stdcor; standard stops at stdcor), and rebinds the
    # product store to its output dir -- all without reopening the session.
    target_var = tk.StringVar()
    _TARGET_KINDS = ("science", "standard")

    def refresh_targets():
        s = state.get("session")
        target_combo["values"] = _TARGET_KINDS
        cur = s.active_target() if s else ""
        target_var.set(cur if cur in _TARGET_KINDS else "")

    def switch_target(_evt=None):
        if not need_session():
            return
        name = target_var.get()
        if name not in _TARGET_KINDS:
            return
        try:
            session().set_active_target(name)     # applies bundle (if saved) + rebinds store
        except Exception as e:
            logln(f"! target switch failed: {e}"); return
        for k in path_vars:                        # reflect the bundle's input/output fields
            path_vars[k].set(getattr(session().cfg.paths, k, "") or "")
        build_stage_checks()                       # show only this kind's relevant scripts
        refresh_files(); build_params(); refresh_status()
        saved = "" if name in session().cfg.targets else "  (no inputs saved yet — set them, then Save)"
        logln(f"target -> {name}: stages = "
              f"{', '.join(stage_title(x) for x in session().stages())}{saved}")

    def save_target():
        if not need_session():
            return
        name = target_var.get()
        if name not in _TARGET_KINDS:
            logln("pick 'science' or 'standard' first, then save its input/output fields")
            return
        # commit pending Parameters-tab edits FIRST: the snapshot is taken from
        # the config object, so a path typed or browsed but not yet committed
        # (no focus change, no other action) would be silently saved as its old
        # value -- the target would look saved while keeping the previous map.
        _flush_params()
        session().save_target(name)
        fmp = session().cfg.paths.fibermap or "(none)"
        logln(f"saved the {name!r} target: current directories, calibrations and "
              f"all reduction parameters (reselecting {name!r} restores them); "
              f"fiber map = {os.path.basename(str(fmp))}")

    tr = ttk.LabelFrame(proj, text="Reduction target  (science vs standard — identical "
                                   "parameters, each its own inputs, outputs and scripts)",
                        padding=6)
    tr.pack(fill="x", pady=(8, 2))
    ttk.Label(tr, text="Target", width=30).pack(side="left")
    target_combo = ttk.Combobox(tr, textvariable=target_var, width=14, state="readonly",
                                values=_TARGET_KINDS)
    target_combo.pack(side="left", padx=4)
    target_combo.bind("<<ComboboxSelected>>", switch_target)
    ttk.Button(tr, text="Save current inputs as this target",
               command=save_target).pack(side="left", padx=4)

    # frame-type table (Detect prefills it; every frame is overridable by hand)
    ft_box = ttk.LabelFrame(proj, text="Frame types  (Detect, then correct any row; "
                                       "Save writes the manifest)", padding=6)
    ft_box.pack(fill="both", expand=True, pady=8)
    ft_btns = ttk.Frame(ft_box); ft_btns.pack(fill="x")

    def detect_types():
        if not need_session() or gate_blocked(state, logln, "Detect frame types"):
            return
        try:
            man = session().detect_frame_types()
        except Exception as e:
            logln(f"! frame typing failed: {e}"); return
        types = {fr["path"]: fr["type"] for fr in man.get("frames", [])}
        counts = {t: len(v) for t, v in (man.get("by_type", {}) or {}).items() if v}
        logln(f"Detected: {counts}")
        build_ft_table(types)
        path_vars["manifest"].set(session().cfg.paths.manifest)
        build_params()      # show the flat/arc just bound from the manifest

    def load_ft_frames():
        """Populate the table from the input directory without auto-typing."""
        if not need_session():
            return
        import glob as _g
        files = sorted(_g.glob(os.path.join(session().cfg.paths.input_dir, "*.fits")))
        build_ft_table({f: "unknown" for f in files})

    def save_manifest():
        if not need_session() or not state.get("ft_vars"):
            return
        mapping = {p: v.get() for p, v in state["ft_vars"].items()}
        session().set_manifest(mapping)
        path_vars["manifest"].set(session().cfg.paths.manifest)
        counts = {}
        for t in mapping.values():
            counts[t] = counts.get(t, 0) + 1
        logln(f"Saved manifest: {counts}")
        build_params()      # show the flat/arc just bound from the manifest
        refresh_status()

    gate_register(state, ttk.Button(ft_btns, text="Detect frame types", command=detect_types)).pack(side="left")
    ttk.Button(ft_btns, text="List frames", command=load_ft_frames).pack(side="left", padx=4)
    ttk.Button(ft_btns, text="Save manifest", command=save_manifest).pack(side="left")

    ft_body = ttk.Frame(ft_box); ft_body.pack(fill="both", expand=True)

    def build_ft_table(types: dict):
        for w in ft_body.winfo_children():
            w.destroy()
        state["ft_vars"] = {}
        if not types:
            ttk.Label(ft_body, text="(no .fits frames found in the input directory)").pack(anchor="w")
            return
        canvas = tk.Canvas(ft_body, highlightthickness=0, height=180)
        sb = ttk.Scrollbar(ft_body, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        choices = list(fsetup_frame_types())
        for path, ftype in types.items():
            row = ttk.Frame(inner); row.pack(fill="x", pady=1)
            ttk.Label(row, text=os.path.basename(path), width=40).pack(side="left")
            var = tk.StringVar(value=ftype if ftype in choices else "unknown")
            ttk.Combobox(row, textvariable=var, values=choices, width=12,
                         state="readonly").pack(side="left")
            state["ft_vars"][path] = var

    def fsetup_frame_types():
        from .. import setup as fsetup
        return list(fsetup.FRAME_TYPES) + ["unknown"]

    # ---------- Stages & Files tab ----------
    left = ttk.LabelFrame(sftab, text="Stages to run (check one, several, or all)", padding=8)
    left.pack(side="left", fill="y")
    right = ttk.LabelFrame(sftab, text="Files needed by the selected stage(s)", padding=8)
    right.pack(side="right", fill="both", expand=True)

    def build_stage_checks():
        for w in left.winfo_children():
            w.destroy()
        state["stage_vars"] = {}
        if session() is None:
            return
        for s in session().stages():
            var = tk.BooleanVar(value=False)
            state["stage_vars"][s] = var
            ttk.Checkbutton(left, text=stage_title(s), variable=var,
                            command=lambda: (_flush_params(), refresh_files(),
                                             build_params())).pack(anchor="w")
        br = ttk.Frame(left); br.pack(anchor="w", pady=6)
        ttk.Button(br, text="All", command=lambda: _set_all(True)).pack(side="left")
        ttk.Button(br, text="None", command=lambda: _set_all(False)).pack(side="left", padx=4)

    def _set_all(val):
        _flush_params()
        for v in state["stage_vars"].values():
            v.set(val)
        refresh_files(); build_params()

    def selected_stages():
        return [s for s, v in state["stage_vars"].items() if v.get()]

    def refresh_files():
        for w in right.winfo_children():
            w.destroy()
        if session() is None:
            return
        sel = selected_stages() or session().stages()   # show all if none picked
        reqs = session().required_files(sel)
        if not reqs:
            ttk.Label(right, text="(selected stages need no extra files)").pack(anchor="w")
        for req in reqs:
            r = ttk.Frame(right); r.pack(fill="x", pady=3)
            tag = " + ".join(stage_title(x) for x in req["stages"])
            ttk.Label(r, text=ellipsize(f"{req['label']}  [{tag}]", 46),
                      width=46).pack(side="left")
            var = tk.StringVar(value=req["value"])
            ttk.Entry(r, textvariable=var, width=44).pack(side="left", padx=4)

            def _browse(section=req["section"], key=req["key"], var=var):
                f = filedialog.askopenfilename(title="Select file")
                if f:
                    var.set(f); _set(section, key, var)

            def _set(section=req["section"], key=req["key"], var=var):
                _flush_params()
                session().set_file(section, key, var.get())
                logln(f"{section}.{key} = {var.get()!r}")
                v = (var.get() or "").strip()
                if v and not os.path.exists(v):
                    logln(f"  ! warning: {v!r} does not exist on disk right now")
                build_params(); refresh_status()

            ttk.Button(r, text="Browse…", command=_browse).pack(side="left")
            # Browse commits immediately; typing + <Return> commits too
            r.winfo_children()[1].bind("<Return>", lambda _e, f=_set: f())

        # temporal cosmic-ray rejection: choose which frames are the object stack
        if "cosrem" in sel:
            grp = ttk.LabelFrame(right, text="Object frames for temporal CR "
                                            "(cosrem.method = temporal; >=3, same field)",
                                 padding=6)
            grp.pack(fill="both", expand=True, pady=(8, 0))
            ttk.Label(grp, text="Select the object/science frames to median-stack "
                                "(none selected = use all science frames):",
                      wraplength=420, foreground="#555").pack(anchor="w")
            lb = tk.Listbox(grp, selectmode="multiple", height=8, exportselection=False)
            frames = session().frames()
            chosen = set(session().cfg.cosrem.object_frames or [])
            for i, fpath in enumerate(frames):
                lb.insert("end", os.path.basename(fpath))
                if fpath in chosen:
                    lb.selection_set(i)
            lb.pack(fill="both", expand=True, pady=4)

            def _set_objframes():
                _flush_params()
                idx = lb.curselection()
                picked = [frames[i] for i in idx]
                session().set_object_frames(picked)
                logln(f"cosrem.object_frames = {len(picked)} frame(s)")
                build_params(); refresh_status()

            ttk.Button(grp, text="Set object frames", command=_set_objframes).pack(anchor="w")

    # ---------- Parameters tab (every stage's options -> YAML) ----------
    def _param_row(parent, section, p, editable=True):
        row = ttk.Frame(parent); row.pack(fill="x", pady=1)
        ttk.Label(row, text=p["key"], width=20).pack(side="left")
        st = "normal" if editable else "disabled"
        if p["tag"] == "bool":
            var = tk.BooleanVar(value=bool(p["value"]))
            ttk.Checkbutton(row, variable=var, state=st).pack(side="left")
            is_bool = True
        elif p["choices"]:
            var = tk.StringVar(value=display_param(p["value"]))
            ttk.Combobox(row, textvariable=var, values=p["choices"], width=22,
                         state=("readonly" if editable else "disabled")).pack(side="left")
            is_bool = False
        else:
            var = tk.StringVar(value=display_param(p["value"]))
            ttk.Entry(row, textvariable=var, width=24, state=st).pack(side="left")
            is_bool = False
            fkind = param_file_kind(section, p["key"])
            if fkind:
                def _pick(var=var, fkind=fkind):
                    val = (filedialog.askdirectory(title="Select folder") if fkind == "dir"
                           else filedialog.askopenfilename(title="Select file"))
                    if val:
                        var.set(val)
                ttk.Button(row, text="…", width=3, command=_pick,
                           state=st).pack(side="left", padx=2)
        if p["desc"]:
            ttk.Label(row, text=p["desc"], foreground="#666",
                      wraplength=360).pack(side="left", padx=6)
        if editable:
            state["param_editors"].append({"section": section, "key": p["key"],
                                           "var": var, "is_bool": is_bool, "initial": var.get()})

    def build_params():
        for w in paramtab.winfo_children():
            w.destroy()
        state["param_editors"] = []
        if session() is None:
            return
        bar = ttk.Frame(paramtab); bar.pack(fill="x")
        gate_register(state, ttk.Button(bar, text="Save all to YAML", command=save_params)).pack(side="left")
        ttk.Button(bar, text="Reload from YAML",
                   command=lambda: _reload_from_yaml()
                   ).pack(side="left", padx=4)
        ttk.Label(bar, text="One page per stage (pick it in the Stage list). Edits commit on Save and automatically "
                            "before a run (only fields you changed).",
                  foreground="#555").pack(side="left", padx=8)

        # one page per stage so each list is short enough to reach the sliders.
        # The stages are picked from a list down the left side, not from notebook
        # tabs: a tab strip does not wrap or scroll, so on a narrow window (macOS
        # draws wide tabs) every tab past the window edge -- e.g. Standard-Star
        # Correction -- simply disappeared. The list shows every section always.
        sel = set(selected_stages())
        stage_set = set(session().stages())
        body_pw = ttk.Frame(paramtab); body_pw.pack(fill="both", expand=True, pady=4)
        side = ttk.Frame(body_pw); side.pack(side="left", fill="y", padx=(0, 6))
        ttk.Label(side, text="Stage", foreground="#555").pack(anchor="w")
        sections = list(session().param_sections())
        lb = tk.Listbox(side, exportselection=False, activestyle="none",
                        width=max(12, max((len(stage_title(x)) for x in sections), default=12) + 2),
                        height=max(1, len(sections)))
        lb.pack(side="left", fill="y")
        for section in sections:
            lb.insert("end", stage_title(section))
        _sty = ttk.Style()
        try:                                       # a notebook without its tab strip
            _sty.layout("Pages.TNotebook.Tab", [])
        except tk.TclError:
            pass
        subnb = ttk.Notebook(body_pw, style="Pages.TNotebook")
        subnb.pack(side="left", fill="both", expand=True)

        def _show_page(_evt=None):
            cur = lb.curselection()
            if cur:
                subnb.select(int(cur[0]))
                state["param_page"] = sections[int(cur[0])]
        lb.bind("<<ListboxSelect>>", _show_page)
        for section in sections:
            page = ttk.Frame(subnb, padding=4); subnb.add(page, text=stage_title(section))
            _doc = stage_doc_text(section)
            if _doc:                    # when to use / needs / output / issues / tips
                ttk.Label(page, text=_doc, wraplength=820, justify="left",
                          foreground="gray25").pack(anchor="w", pady=(0, 6))
            # a stage's parameters are editable only when that stage is ticked on
            # the Stages tab; non-stage sections (e.g. paths) are always editable,
            # and if nothing is selected everything stays editable. flatnorm/illum
            # map to the single 'flatfield' stage via SECTION_OWNER_STAGE.
            owner = SECTION_OWNER_STAGE.get(section, section)
            editable = (owner not in stage_set) or (not sel) or (owner in sel)
            if section in INTERACTIVE_TUNERS:
                pv = gate_register(state, ttk.Button(
                    page, text=f"Preview {stage_title(section)} (live)…",
                    command=lambda s=section: launch_tuner(s)))
                pv.pack(anchor="w", pady=(0, 4))
                if not editable:
                    pv.configure(state="disabled")
            elif section == "cube":
                # cube has no live tuner; its parameter page gets an ETA button
                # (estimated build time for these parameters + the science frame size)
                # in place of the live-preview button the other stage tabs carry.
                ev = gate_register(state, ttk.Button(
                    page, text="Estimate cube time…",
                    command=lambda: estimate_cube_time()))
                ev.pack(anchor="w", pady=(0, 4))
                bv = gate_register(state, ttk.Button(
                    page, text="Build cube(s) from RSS…",
                    command=lambda: run_cube_from_rss()))
                bv.pack(anchor="w", pady=(0, 4))
                av = gate_register(state, ttk.Button(
                    page, text="Add ARC extension from arcs…",
                    command=lambda: run_arc_extension()))
                av.pack(anchor="w", pady=(0, 4))
                if not editable:
                    ev.configure(state="disabled")
            elif section == "combine":
                # frame combination is a side task rather than a chain stage, so
                # its parameter page carries the button that actually runs it.
                cbv = gate_register(state, ttk.Button(
                    page, text="Combine dithered frames…",
                    command=lambda: run_frame_combine()))
                cbv.pack(anchor="w", pady=(0, 4))
            if not editable:
                ttk.Label(page, text="(stage not selected on the 'Stages & Files' tab — "
                                     "tick it there to edit these parameters)",
                          foreground="#a00", wraplength=620).pack(anchor="w")
            doc = session().section_doc(section)
            if doc:
                ttk.Label(page, text=doc, foreground="#555", wraplength=620).pack(anchor="w")
            body = ttk.Frame(page); body.pack(fill="both", expand=True)
            canvas = tk.Canvas(body, highlightthickness=0)
            sb = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
            inner = ttk.Frame(canvas)
            inner.bind("<Configure>", lambda e, c=canvas: c.configure(scrollregion=c.bbox("all")))
            canvas.create_window((0, 0), window=inner, anchor="nw")
            canvas.configure(yscrollcommand=sb.set)
            canvas.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            try:
                for p in session().params(section):
                    _param_row(inner, section, p, editable=editable)
            except Exception as exc:
                # a single bad value must not take the remaining pages with it
                ttk.Label(inner, text=f"could not show the {section} parameters: {exc!r}",
                          foreground="#a00", wraplength=620).pack(anchor="w")
                logln(f"! Parameters: {section} page failed: {exc!r}")
        # reopen on the page that was showing (rebuilds happen on every tick,
        # target switch and reload), else the first
        keep = state.get("param_page")
        idx = sections.index(keep) if keep in sections else 0
        if sections:
            lb.selection_set(idx); lb.see(idx); subnb.select(idx)

    def _reload_from_yaml():
        s = session()
        s.reload()
        build_params(); refresh_status()
        for k in path_vars:                    # the Project tab's path fields too
            path_vars[k].set(getattr(s.cfg.paths, k, "") or "")
        if s.last_sync:
            shown = ", ".join(s.last_sync[:8]) + (" ..." if len(s.last_sync) > 8 else "")
            logln(f"reloaded {os.path.basename(s.config_path)}; adopted "
                  f"{len(s.last_sync)} edited value(s) into the "
                  f"'{s.cfg.active_target}' target: {shown}")
        else:
            logln(f"reloaded {os.path.basename(s.config_path)} (no hand edits to adopt)")

    def _flush_params():
        """Commit only the Parameters-tab fields the user actually edited.

        Committing the whole form would overwrite values set on other tabs (file
        pickers, object frames, frame types) with stale form contents, so we apply
        a field only when its current value differs from what was last loaded.
        """
        if session() is None or not state.get("param_editors"):
            return
        edits: dict = {}
        changed = []
        for e in state["param_editors"]:
            cur = e["var"].get()
            if cur != e["initial"]:
                edits.setdefault(e["section"], {})[e["key"]] = cur
                changed.append(e)
        for section, d in edits.items():
            session().apply_params(section, d)
        for e in changed:                       # remember new baseline
            e["initial"] = e["var"].get()
        return bool(changed)

    def save_params():
        if gate_blocked(state, logln, "'Save all to YAML'"):
            return
        if not need_session():
            return
        try:
            _flush_params()
            logln(f"Saved all parameters to {session().config_path}")
        except Exception as ex:
            logln(f"! save failed: {ex}")
        refresh_status()

    # ---------- Run tab ----------
    reuse_var = tk.BooleanVar(value=True)
    force_var = tk.BooleanVar(value=False)
    sample_var = tk.StringVar(value="")
    opts = ttk.Frame(runtab); opts.pack(fill="x")
    ttk.Checkbutton(opts, text="reuse cached (resume)", variable=reuse_var).pack(side="left")
    ttk.Checkbutton(opts, text="force (ignore stale upstream)", variable=force_var).pack(side="left", padx=8)
    ttk.Label(opts, text="sample N:").pack(side="left")
    ttk.Entry(opts, textvariable=sample_var, width=6).pack(side="left")

    def _emit(ev, **k):
        msg = {"frame_start": lambda: f"[{k.get('frame')}]",
               "stage_done": lambda: f"   {k.get('stage')} \u2713",
               "stage_reuse": lambda: f"   {k.get('stage')} (reused)",
               "stage_recovered": lambda: f"   {k.get('stage')} (recovered from output dir)",
               "stage_skip": lambda: (f"   {k.get('stage')} skipped"
                                      + (f" ({k.get('reason')})" if k.get("reason") else ""))
                                     + (f": {k['reason']}" if k.get("reason") else ""),
               "frame_error": lambda: f"   ! {k.get('error')}",
               "warn": lambda: f"   ! {k.get('msg')}",
               "temporal": lambda: f"temporal cosrem: cleaned {k.get('n')} object frames",
               "combined": lambda: f"combined -> {k.get('path')}",
               "done": lambda: "done."}.get(ev)
        if msg:
            root.after(0, logln, msg())

    def _sample():
        try:
            return int(sample_var.get()) if sample_var.get().strip() else None
        except ValueError:
            return None

    def task_end():
        """Release the gate (main thread): re-enable every launch widget."""
        gate_set_busy(state, False)

    def _run(fn):
        if not need_session() or gate_blocked(state, logln, "starting a run"):
            return
        _flush_params()                 # commit any pending Parameters-tab edits first
        gate_set_busy(state, True)      # gatekeeper: lock every launch button
        logln("--- run started (parameters committed; other tasks locked) ---")

        def worker():
            try:
                fn()
            except Exception as e:
                root.after(0, logln, f"! {e}")
            finally:
                root.after(0, task_end)
                root.after(0, refresh_status)
                root.after(0, refresh_qa)
        threading.Thread(target=worker, daemon=True).start()

    def launch_tuner(stage):
        """Open a stage's live preview window (separate process) to see parameter effects.
        Previews count as a running task: they write the config on Accept, so
        the gate locks runs (and vice versa) until the window is closed."""
        if not need_session() or gate_blocked(
                state, logln, f"the {stage_title(stage)} preview"):
            return
        _flush_params()                 # preview reflects current on-screen parameters
        cmd = session().tune_command(stage)
        if cmd is None:
            logln(f"no interactive preview for {stage_title(stage)}")
            return
        if isinstance(cmd, dict):       # need an input file -> ask
            f = filedialog.askopenfilename(
                title=f"Select input for the {stage_title(stage)} preview ({cmd['need_input']})")
            if not f:
                return
            cmd = session().tune_command(stage, input_path=f)
        gate_set_busy(state, True)      # a preview holds the gate until closed
        logln(f"opening the {stage_title(stage)} preview on {os.path.basename(cmd[-1])} "
              f"in a separate window — adjust, Accept & Save, then close it to return "
              f"(other tasks are locked meanwhile)…")

        def worker():
            try:
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    tail = (r.stderr or r.stdout or "").strip().splitlines()
                    why = tail[-1] if tail else f"exit code {r.returncode}"
                    root.after(0, logln, f"! {stage_title(stage)} preview did not open: {why}")
            except Exception as e:
                root.after(0, logln, f"! preview failed to launch: {e}")
            root.after(0, task_end)
            root.after(0, lambda: (session().reload(), build_params(), refresh_status(),
                                   logln(f"{stage_title(stage)} preview closed; reloaded config")))
        threading.Thread(target=worker, daemon=True).start()

    def run_frame_combine():
        """Frame-Combination dialog: the detected reduced frames (telluric-
        corrected first) in a multi-select list, an Add-files… escape hatch for
        anything else, and a per-selected-frame offsets table prefilled from an
        offsets file found in the product folder. Combine writes
        combined_rss.fits (only; build its cube from the Cube page's picker)."""
        if not need_session() or gate_blocked(state, logln, "Frame Combination"):
            return
        _flush_params()                 # combine reflects on-screen params
        s = session()
        odir = s.cfg.paths.output_dir or "."
        from ..core.combine import read_offsets_rows, write_offsets_file
        from ..core.combine import output_path as _op
        _prev = os.path.abspath(_op(getattr(s.cfg.combine, "output", ""), odir))
        paths = [p for p in detect_combine_frames(odir) if os.path.abspath(p) != _prev]
        pre = find_offsets_file(odir, s.cfg.combine.offsets_file)
        pre_rows = []
        if pre:
            try:
                pre_rows = [(o.x_offset, o.y_offset, o.flux_scale)
                            for o in read_offsets_rows(pre)]
            except Exception:
                pre_rows = []

        dlg = tk.Toplevel(root); dlg.title("Frame Combination — exposures & offsets")
        dlg.transient(root); dlg.grab_set()
        left = ttk.Frame(dlg, padding=8); left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="Detected reduced frames (telluric-corrected first). "
                             "Select any number:").pack(anchor="w")
        lb = tk.Listbox(left, selectmode="extended", width=46, height=16,
                        exportselection=False)
        lb.pack(fill="both", expand=True, pady=(2, 4))
        for p in paths:
            lb.insert("end", os.path.basename(p))
        lbrow = ttk.Frame(left); lbrow.pack(anchor="w")

        def add_files():
            more = filedialog.askopenfilenames(
                parent=dlg, title="Add reduced RSS files",
                initialdir=odir,
                filetypes=[("FITS", "*.fits *.fit *.fits.gz"), ("All files", "*.*")])
            for m in more:
                if m not in paths:
                    paths.append(m); lb.insert("end", os.path.basename(m))
                    lb.selection_set("end")
            rebuild_rows()

        ttk.Button(lbrow, text="Add files…", command=add_files).pack(side="left")
        ttk.Button(lbrow, text="Select all",
                   command=lambda: (lb.selection_set(0, "end"), rebuild_rows())
                   ).pack(side="left", padx=6)

        right = ttk.Frame(dlg, padding=8); right.pack(side="left", fill="both")
        mode = tk.StringVar(value=str(s.cfg.combine.method or "manual"))
        mrow = ttk.Frame(right); mrow.pack(anchor="w")
        ttk.Label(mrow, text="Registration:").pack(side="left")
        reg_btns = []
        for m in ("manual", "auto"):
            rb = ttk.Radiobutton(mrow, text=m, value=m, variable=mode,
                                 command=lambda: rebuild_rows())
            rb.pack(side="left", padx=4)
            reg_btns.append(rb)
        # how the exposures are combined (combine.mode and its parameters)
        from ..core.combine import COMBINE_MODES
        cmb = s.cfg.combine
        cmode = tk.StringVar(value=str(getattr(cmb, "mode", "append") or "append"))
        crow = ttk.Frame(right); crow.pack(anchor="w", pady=(4, 0))
        ttk.Label(crow, text="Combination:").pack(side="left")
        ttk.Combobox(crow, textvariable=cmode, width=12, state="readonly",
                     values=list(COMBINE_MODES)).pack(side="left", padx=4)
        chint = ttk.Label(right, foreground="gray25", wraplength=440, justify="left")
        chint.pack(anchor="w")
        pfrm = ttk.Frame(right); pfrm.pack(anchor="w")
        C_HINT = {
            "append": "every fiber of every exposure becomes a row (dithers); the offsets below place them",
            "mean": "mean of the spectra, row by row (no registration or offsets used)",
            "wmean": "inverse-variance weighted mean of the spectra, row by row",
            "median": "median of the spectra, row by row",
            "sum": "sum of each fiber (inputs in counts only; after fluxcal use a mean)",
            "sigma_clip": "reject outliers about the centre, then combine the kept values",
            "minmax": "drop the nlow lowest and nhigh highest values per pixel, then combine",
            "std": "standard deviation across the exposures: a scatter map, not a flux",
            "mad": "1.4826 x median absolute deviation across the exposures: a scatter map",
        }
        C_USES = {"sigma_clip": ("sigma_low", "sigma_high", "maxiters", "clip_center",
                                 "clip_scale", "clip_combine", "min_keep"),
                  "minmax": ("nlow", "nhigh", "clip_combine", "min_keep"),
                  "sum": ("sum_rescale",), "std": ("ddof",)}
        C_CHOICES = {"clip_center": ("median", "mean"), "clip_scale": ("noise", "mad", "std"),
                     "clip_combine": ("mean", "wmean", "median", "sum"),
                     "sum_rescale": ("true", "false")}
        cvars = {k: tk.StringVar(value=str(getattr(cmb, k)).lower()
                                 if isinstance(getattr(cmb, k), bool) else str(getattr(cmb, k)))
                 for ks in C_USES.values() for k in ks}

        def show_cparams(*_a):
            for w in pfrm.winfo_children():
                w.destroy()
            m = cmode.get()
            chint.configure(text=C_HINT.get(m, ""))
            # registration and offsets only matter when the fibers are appended
            for rb in reg_btns:
                rb.configure(state=("normal" if m == "append" else "disabled"))
            try:
                rebuild_rows()
            except NameError:            # first call, before the offsets table exists
                pass
            for k in C_USES.get(m, ()):
                r = ttk.Frame(pfrm); r.pack(anchor="w")
                ttk.Label(r, text=k, width=14).pack(side="left")
                if k in C_CHOICES:
                    ttk.Combobox(r, textvariable=cvars[k], width=10, state="readonly",
                                 values=list(C_CHOICES[k])).pack(side="left")
                else:
                    ttk.Entry(r, textvariable=cvars[k], width=10).pack(side="left")
        cmode.trace_add("write", show_cparams)
        show_cparams()
        # which image (and which planes of a 3-D image) of each file to read
        xrow = ttk.Frame(right); xrow.pack(anchor="w", pady=(6, 0))
        ttk.Label(xrow, text="FITS extension:").pack(side="left")
        ext_var = tk.StringVar(value=str(getattr(cmb, "ext", "") or ""))
        ttk.Entry(xrow, textvariable=ext_var, width=8).pack(side="left", padx=4)
        ttk.Label(xrow, text="planes:").pack(side="left")
        planes_var = tk.StringVar(value=str(getattr(cmb, "planes", "") or ""))
        ttk.Entry(xrow, textvariable=planes_var, width=8).pack(side="left", padx=4)
        ttk.Label(right, foreground="gray25", wraplength=440, justify="left",
                  text="extension: HDU index or name (blank = automatic); planes: frames of a "
                       "3-D image, e.g. 0,2 or 1-3 (blank = ask). fibra asks when a file holds "
                       "several images or frames.").pack(anchor="w")
        # where the combined RSS goes (combine.output)
        orow = ttk.Frame(right); orow.pack(anchor="w", pady=(6, 0))
        ttk.Label(orow, text="Output file:").pack(side="left")
        out_var = tk.StringVar(value=str(getattr(cmb, "output", "") or ""))
        ttk.Entry(orow, textvariable=out_var, width=30).pack(side="left", padx=4)

        def browse_out():
            from ..core.combine import output_path as _op
            cur = _op(out_var.get(), odir)
            f = filedialog.asksaveasfilename(
                title="combined RSS file", initialdir=os.path.dirname(os.path.abspath(cur)),
                initialfile=os.path.basename(cur), defaultextension=".fits",
                filetypes=[("FITS", "*.fits *.fit"), ("All files", "*.*")], parent=dlg)
            if f:
                # inside the product folder keep just the name, so the config stays portable
                same = os.path.abspath(os.path.dirname(f)) == os.path.abspath(odir)
                out_var.set(os.path.basename(f) if same else f)
        ttk.Button(orow, text="Browse…", command=browse_out).pack(side="left")
        ttk.Label(right, foreground="gray25", wraplength=440, justify="left",
                  text="blank = combined_rss.fits; a bare name is written in the product "
                       "folder").pack(anchor="w")

        def choose_frames(path, cands, planes_only=False):
            """Ask which image extension (and which planes) of ``path`` to use."""
            w = tk.Toplevel(dlg); w.title("Which frames?")
            w.transient(dlg); w.grab_set()
            base = os.path.basename(str(path))
            if planes_only:
                c0 = cands[0]
                msg = (f"{base}: the image in HDU {c0['index']} ({c0['name'] or 'no name'}) is "
                       f"{' x '.join(map(str, c0['shape']))}, i.e. {c0['nframes']} frames. "
                       f"Which planes should be combined? (0 to {c0['nframes'] - 1}; all = every plane)")
            else:
                msg = (f"{base} has {len(cands)} images and no spectra in its primary HDU. "
                       f"Which extension holds the spectra? The choice is used for every "
                       f"selected file.")
            ttk.Label(w, text=msg, wraplength=440, justify="left").pack(anchor="w", padx=10, pady=(10, 6))
            labels = [f"{c['index']}  {c['name'] or '-'}  {' x '.join(map(str, c['shape']))}"
                      + (f"  ({c['nframes']} frames)" if c["nframes"] > 1 else "") for c in cands]
            sel_v = tk.StringVar(value=labels[0])
            cb = ttk.Combobox(w, textvariable=sel_v, values=labels, state="readonly", width=44)
            cb.pack(anchor="w", padx=10)
            if planes_only:
                cb.configure(state="disabled")
            prow = ttk.Frame(w); prow.pack(anchor="w", padx=10, pady=6)
            ttk.Label(prow, text="planes (3-D images):").pack(side="left")
            pv = tk.StringVar(value=planes_var.get().strip() or "all")
            ttk.Entry(prow, textvariable=pv, width=10).pack(side="left", padx=4)
            brow = ttk.Frame(w); brow.pack(anchor="e", padx=10, pady=(0, 10))

            def ok():
                c = cands[labels.index(sel_v.get())]
                if not planes_only:
                    ext_var.set(str(c["index"]))
                planes_var.set(pv.get().strip() or "all")
                w.destroy()
                go()
            ttk.Button(brow, text="Use these", command=ok).pack(side="left", padx=4)
            ttk.Button(brow, text="Cancel", command=w.destroy).pack(side="left")
        src_lbl = ttk.Label(right, foreground="gray25",
                            text=(f"offsets prefilled from {os.path.basename(pre)}"
                                  if pre_rows else
                                  "no offsets file found in the product folder — "
                                  "enter values below (arcsec)"))
        src_lbl.pack(anchor="w", pady=(4, 2))
        offrow = ttk.Frame(right); offrow.pack(anchor="w", pady=(0, 2))

        def _fill_offsets(rows, label):
            pre_rows[:] = [tuple(map(float, r)) for r in rows]
            if cmode.get() == "append" and mode.get() != "manual":
                mode.set("manual")
            src_lbl.configure(text=label)
            rebuild_rows()

        def load_offsets():
            """Pick an offsets file anywhere (directory tree) and fill the table."""
            fp = filedialog.askopenfilename(
                parent=dlg, title="Offsets file (x_offset y_offset [flux_scale] per exposure)",
                initialdir=os.path.dirname(pre) if pre else odir,
                filetypes=[("offsets", "*.txt *.dat *.csv"), ("All files", "*.*")])
            if not fp:
                return
            try:
                rows = [(o.x_offset, o.y_offset, o.flux_scale) for o in read_offsets_rows(fp)]
            except Exception as e:
                status.configure(text=f"cannot read {os.path.basename(fp)}: {e}"); return
            n = len(lb.curselection())
            note = ("" if len(rows) == n else
                    f" — {len(rows)} rows for {n} selected frames: rows are matched in order")
            _fill_offsets(rows, f"offsets from {fp}{note}")

        ttk.Button(offrow, text="Load offsets file…", command=load_offsets).pack(side="left")
        ttk.Button(offrow, text="Measure from cubes…",
                   command=lambda: measure_offsets_dialog()).pack(side="left", padx=6)

        def measure_offsets_dialog():
            """Measure the dither offsets on the exposures' cubes (white light or
            an emission map; cross-correlation or centroid; optionally against a
            reference map of the known object) and write an offsets file."""
            from ..core import register as reg
            sel_frames = [paths[i] for i in lb.curselection()]

            def cube_for(frame):
                fid = os.path.basename(frame).split("_")[0]
                folder = os.path.dirname(os.path.abspath(frame)) or odir
                for d_ in (folder, odir):
                    exact = os.path.join(d_, f"{fid}_cube.fits")
                    if os.path.exists(exact):
                        return exact
                for d_ in (folder, odir):
                    c_ = sorted(glob.glob(os.path.join(d_, f"{fid}*_cube.fits")),
                                key=os.path.getmtime)
                    if c_:
                        return c_[-1]
                return None
            cubes = [c_ for c_ in (cube_for(f) for f in sel_frames) if c_]

            w = tk.Toplevel(dlg); w.title("Measure dither offsets from cubes")
            w.transient(dlg); w.grab_set()
            frm = ttk.Frame(w, padding=8); frm.pack(fill="both", expand=True)
            ttk.Label(frm, wraplength=900, justify="left", foreground="gray25",
                      text="Cubes of the individual exposures, in the order the exposures "
                           "are combined (the order of the selected frames). Without a "
                           "reference map the first cube is the template and its offset is "
                           "0; with a reference map every exposure is placed on the "
                           "reference's frame.").pack(anchor="w")
            clb = tk.Listbox(frm, width=100, height=5, exportselection=False)
            clb.pack(fill="x", pady=(2, 2))
            for c_ in cubes:
                clb.insert("end", c_)
            cb = ttk.Frame(frm); cb.pack(anchor="w")

            def c_add():
                for m_ in filedialog.askopenfilenames(
                        parent=w, title="Exposure cubes", initialdir=odir,
                        filetypes=[("cubes", "*_cube.fits *.fits"), ("All files", "*.*")]):
                    clb.insert("end", m_)

            def c_move(dk):
                cur = clb.curselection()
                if not cur:
                    return
                i_ = cur[0]; j_ = i_ + dk
                if 0 <= j_ < clb.size():
                    v_ = clb.get(i_); clb.delete(i_); clb.insert(j_, v_); clb.selection_set(j_)

            def c_del():
                for i_ in reversed(clb.curselection()):
                    clb.delete(i_)
            for t_, f_ in (("Add cubes…", c_add), ("Up", lambda: c_move(-1)),
                           ("Down", lambda: c_move(1)), ("Remove", c_del)):
                ttk.Button(cb, text=t_, command=f_).pack(side="left", padx=(0, 4))
            if len(cubes) < len(sel_frames):
                ttk.Label(frm, foreground="darkred",
                          text=f"{len(sel_frames) - len(cubes)} selected frame(s) have no "
                               f"<frame>_cube.fits; build them with 'Build cube(s) from RSS…' "
                               f"(rectangular spaxels) or add them here").pack(anchor="w")

            def row(parent, label, value="", width=14):
                r_ = ttk.Frame(parent); r_.pack(anchor="w", pady=1)
                ttk.Label(r_, text=label, width=24).pack(side="left")
                v_ = tk.StringVar(value=value)
                e_ = ttk.Entry(r_, textvariable=v_, width=width); e_.pack(side="left")
                return v_, r_

            cols = ttk.Frame(frm); cols.pack(fill="x")
            colL = ttk.Frame(cols); colL.pack(side="left", fill="both", expand=True, padx=(0, 6))
            colR = ttk.Frame(cols); colR.pack(side="left", fill="both", expand=True)
            mp = ttk.LabelFrame(colL, text="Map", padding=6); mp.pack(fill="x", pady=4)
            kind = tk.StringVar(value="white")
            kr = ttk.Frame(mp); kr.pack(anchor="w")
            for t_, v_ in (("white light", "white"), ("emission line", "line")):
                ttk.Radiobutton(kr, text=t_, value=v_, variable=kind).pack(side="left", padx=4)
            band, _ = row(mp, "white light bands (A)", "", 24)
            line, _ = row(mp, "line window lo:hi (A)", "", 24)
            cont, _ = row(mp, "continuum windows (A)", "", 24)
            ttk.Label(mp, foreground="gray25", wraplength=420, justify="left",
                      text="bands blank = all wavelengths; continuum blank = windows as wide "
                           "as the line window on either side of it").pack(anchor="w")

            me = ttk.LabelFrame(colL, text="Method", padding=6); me.pack(fill="x", pady=4)
            meth = tk.StringVar(value="xcorr")
            mr = ttk.Frame(me); mr.pack(anchor="w")
            for t_, v_ in (("cross-correlate (extended objects)", "xcorr"),
                           ("centroid (compact objects)", "centroid")):
                ttk.Radiobutton(mr, text=t_, value=v_, variable=meth).pack(side="left", padx=4)
            radius, _ = row(me, "centroid radius (arcsec)", "2.0", 8)
            maxsh, _ = row(me, "search range (arcsec)", "3.0", 8)
            do_scale = tk.BooleanVar(value=True)
            ttk.Checkbutton(me, text="also measure flux_scale (relative to the first exposure)",
                            variable=do_scale).pack(anchor="w")

            rf = ttk.LabelFrame(colR, text="Reference map of the known object (optional)",
                                padding=6)
            rf.pack(fill="x", pady=4)
            rpath, rrow = row(rf, "FITS image or fibra cube", "", 30)

            def r_browse():
                fp = filedialog.askopenfilename(parent=w, title="Reference map",
                                                initialdir=odir,
                                                filetypes=[("FITS", "*.fits *.fit *.fits.gz"),
                                                           ("All files", "*.*")])
                if fp:
                    rpath.set(fp)
            ttk.Button(rrow, text="Browse…", command=r_browse).pack(side="left", padx=4)
            rext, _ = row(rf, "HDU (blank = first image)", "", 10)
            rplane, _ = row(rf, "plane of a map stack", "", 10)
            rscale, _ = row(rf, "arcsec/pixel (blank = header)", "", 10)
            rorig, _ = row(rf, "pixel i,j at x = y = 0", "", 10)
            rrot, _ = row(rf, "rotation (deg, ccw)", "0", 10)
            rfwhm, _ = row(rf, "blur to FWHM (arcsec)", "0", 10)
            rflip = tk.BooleanVar(value=False)
            ttk.Checkbutton(rf, text="mirror left-right first", variable=rflip).pack(anchor="w")
            ttk.Label(rf, foreground="gray25", wraplength=420, justify="left",
                      text="The map must show the same light as the chosen map (white light, "
                           "or the same emission line). Give rotation/mirror so its x, y axes "
                           "match the fiber map's sky_x, sky_y; blur a sharp image to about "
                           "the seeing combined with the fiber size.").pack(anchor="w")

            of = ttk.Frame(colR); of.pack(fill="x", pady=4)
            ttk.Label(of, text="offsets file to write", width=24).pack(side="left")
            outv = tk.StringVar(value=os.path.join(odir, "combine_offsets_measured.txt"))
            ttk.Entry(of, textvariable=outv, width=30).pack(side="left")

            def o_browse():
                fp = filedialog.asksaveasfilename(
                    parent=w, title="Write offsets file", initialdir=os.path.dirname(outv.get()) or odir,
                    initialfile=os.path.basename(outv.get()), defaultextension=".txt",
                    filetypes=[("offsets", "*.txt"), ("All files", "*.*")])
                if fp:
                    outv.set(fp)
            ttk.Button(of, text="Browse…", command=o_browse).pack(side="left", padx=4)
            mstat = ttk.Label(frm, foreground="darkred", wraplength=900, justify="left", text="")
            mstat.pack(anchor="w")
            res_box = tk.Text(frm, width=100, height=5, font=("TkFixedFont", 9))
            res_box.pack(fill="x")

            def _close_measure():
                try:
                    w.grab_release()
                finally:
                    w.destroy()
                    try:
                        dlg.grab_set()
                    except Exception:
                        pass
            w.protocol("WM_DELETE_WINDOW", _close_measure)

            def run_measure():
                cl = list(clb.get(0, "end"))
                if not cl:
                    mstat.configure(text="add the exposures' cubes first"); return
                try:
                    rad = float(radius.get()); ms = float(maxsh.get())
                    rot = float(rrot.get() or 0); fw = float(rfwhm.get() or 0)
                    sc = float(rscale.get()) if rscale.get().strip() else None
                except ValueError:
                    mstat.configure(text="radius, range, rotation, FWHM and scale must be numbers")
                    return
                if kind.get() == "line" and not line.get().strip():
                    mstat.configure(text="give the line window lo:hi for an emission map"); return
                outp = outv.get().strip()
                if not outp:
                    mstat.configure(text="give the offsets file to write"); return
                mstat.configure(text="measuring … (collapsing the cubes)", foreground="gray25")
                go_btn.configure(state="disabled")
                args = dict(kind=kind.get(), band=band.get().strip(), line=line.get().strip(),
                            cont=cont.get().strip())

                def work():
                    try:
                        ref = None
                        if rpath.get().strip():
                            ref = reg.read_reference(rpath.get().strip(),
                                                     ext=rext.get().strip() or None,
                                                     plane=rplane.get().strip() or None,
                                                     scale=sc, origin=rorig.get().strip() or None,
                                                     rotation=rot, flip_x=rflip.get(),
                                                     smooth_fwhm=fw, **args)
                        res = reg.measure_offsets(
                            cl, method=meth.get(), reference=ref, radius=rad, max_shift=ms,
                            flux_scale=do_scale.get(),
                            on_progress=lambda m_: root.after(0, mstat.configure,
                                                              {"text": f"measuring … {m_}"}),
                            **args)
                        what = args["kind"] + (f" {args['line']}" if args["kind"] == "line"
                                               else (f" {args['band']}" if args["band"] else ""))
                        reg.write_offsets(outp, res, header_lines=[
                            f"measured in the Frame Combination window: method {meth.get()}, "
                            f"map {what}",
                            ("template: " + os.path.basename(rpath.get().strip()))
                            if ref is not None else
                            "template: the first exposure (offsets relative to it)"])
                        root.after(0, _done, res, None)
                    except Exception as e:
                        root.after(0, _done, None, e)

                def _done(res, err):
                    go_btn.configure(state="normal")
                    if err is not None:
                        mstat.configure(text=f"{type(err).__name__}: {err}", foreground="darkred")
                        return
                    res_box.delete("1.0", "end")
                    for r_ in res:
                        e_ = (f" +-({r_.err_x:.3f},{r_.err_y:.3f})" if r_.err_x == r_.err_x else "")
                        q_ = (f" q {r_.quality:.3f}" if r_.quality == r_.quality else "")
                        res_box.insert("end", f"{reg.frame_of_cube(r_.path):34s} "
                                              f"{r_.x_offset:+8.3f} {r_.y_offset:+8.3f} "
                                              f"{r_.flux_scale:7.3f}{e_}{q_}\n")
                    n_sel = len(lb.curselection())
                    note = ("" if len(res) == n_sel else
                            f" — {len(res)} cubes for {n_sel} selected frames; check the order")
                    _fill_offsets([(r_.x_offset, r_.y_offset, r_.flux_scale) for r_ in res],
                                  f"offsets measured -> {outp}{note}")
                    s.cfg.combine.offsets_file = outp
                    mstat.configure(text=f"written {outp}; the table in the Frame Combination "
                                         f"window is filled with these values", foreground="darkgreen")
                    logln(f"offsets measured from {len(res)} cubes -> {outp}")
                threading.Thread(target=work, daemon=True).start()

            br = ttk.Frame(frm); br.pack(anchor="e", pady=6)
            go_btn = ttk.Button(br, text="Measure", command=run_measure)
            go_btn.pack(side="left")
            ttk.Button(br, text="Close", command=_close_measure).pack(side="left", padx=6)

        hdr = ttk.Frame(right); hdr.pack(anchor="w")
        for txt, w in (("frame", 26), ("x_off", 9), ("y_off", 9), ("scale", 8)):
            ttk.Label(hdr, text=txt, width=w).pack(side="left")
        canvas = tk.Canvas(right, width=440, height=300, highlightthickness=0)
        vsb = ttk.Scrollbar(right, orient="vertical", command=canvas.yview)
        rows_frame = ttk.Frame(canvas)
        rows_frame.bind("<Configure>",
                        lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")
        entries = []                     # [(path, ex, ey, es)]

        def rebuild_rows(_evt=None):
            for w in rows_frame.winfo_children():
                w.destroy()
            entries.clear()
            manual = mode.get() == "manual" and cmode.get() == "append"
            for k, i in enumerate(lb.curselection()):
                p = paths[i]
                r = ttk.Frame(rows_frame); r.pack(anchor="w")
                ttk.Label(r, text=ellipsize(os.path.basename(p), 25),
                          width=26).pack(side="left")
                vals = pre_rows[k] if k < len(pre_rows) else (0.0, 0.0, 1.0)
                es = []
                for v, w_ in zip(vals, (9, 9, 8)):
                    e = ttk.Entry(r, width=w_)
                    e.insert(0, f"{float(v):g}")
                    if not manual:
                        e.configure(state="disabled")
                    e.pack(side="left")
                    es.append(e)
                entries.append((p, *es))

        lb.bind("<<ListboxSelect>>", rebuild_rows)
        lb.selection_set(0, "end"); rebuild_rows()
        status = ttk.Label(right, foreground="darkred", text="")
        status.pack(anchor="w", pady=(4, 2))

        def go():
            sel = [(p, ex, ey, es) for (p, ex, ey, es) in entries]
            if not sel:
                status.configure(text="select the frames to combine"); return
            files = [p for p, *_ in sel]
            # check what each file holds before anything runs: ask when a file
            # has several image extensions, or a 3-D image (several frames)
            from ..core.combine import inspect_frames, FrameChoiceNeeded
            try:
                info = inspect_frames(files, ext_var.get().strip(), planes_var.get().strip())
            except FrameChoiceNeeded as e:
                choose_frames(e.path, e.candidates); return
            except Exception as e:
                status.configure(text=f"{type(e).__name__}: {e}"); return
            multi = [(p_, k_, nm_, shp_) for p_, k_, nm_, shp_, _i in info if len(shp_) == 3]
            if multi and not planes_var.get().strip():
                p_, k_, nm_, shp_ = multi[0]
                choose_frames(p_, [{"index": k_, "name": nm_, "shape": shp_, "nframes": shp_[0]}],
                              planes_only=True); return
            nfr = sum(len(_i) for *_x, _i in info)
            if nfr < 2:
                status.configure(text=f"only {nfr} frame selected; combine needs at least two"); return
            from ..core.combine import output_path as _op
            outp = _op(out_var.get(), odir)
            if os.path.abspath(outp) in map(os.path.abspath, files):
                status.configure(text="the output file is one of the frames to combine; "
                                      "choose another name"); return
            if os.path.exists(outp) and not messagebox.askyesno(
                    "Frame Combination", f"{outp} exists. Overwrite it?", parent=dlg):
                return
            s.cfg.combine.output = out_var.get().strip()
            s.cfg.combine.ext = ext_var.get().strip()
            s.cfg.combine.planes = planes_var.get().strip()
            s.cfg.combine.mode = cmode.get()
            if cmode.get() == "append":
                s.cfg.combine.method = mode.get()
            types = {"sigma_low": float, "sigma_high": float, "maxiters": int, "nlow": int,
                     "nhigh": int, "min_keep": int, "ddof": int}
            try:
                for k in C_USES.get(cmode.get(), ()):
                    v = cvars[k].get().strip()
                    if k == "sum_rescale":
                        v = v == "true"
                    elif k in types:
                        v = types[k](float(v)) if types[k] is int else types[k](v)
                    setattr(s.cfg.combine, k, v)
            except ValueError:
                status.configure(text="combination parameters must be numbers"); return
            if mode.get() == "manual" and cmode.get() == "append":
                try:
                    rows = [(float(ex.get()), float(ey.get()), float(es.get() or 1))
                            for _, ex, ey, es in sel]
                except ValueError:
                    status.configure(text="offsets must be numbers"); return
                opath = os.path.join(odir, "combine_offsets.txt")
                write_offsets_file(opath, rows, frames=files)
                s.cfg.combine.offsets_file = opath
            s.cfg.save(s.config_path)
            dlg.destroy()
            gate_set_busy(state, True)
            logln(f"--- Frame Combination: {len(files)} exposures "
                  f"(registration={mode.get()}, combination={cmode.get()}; "
                  f"other tasks locked) ---")

            def worker():
                try:
                    rss_path = s.combine_frames(files)
                    root.after(0, logln, f"combined RSS -> {rss_path}")
                    root.after(0, logln,
                               f"{os.path.basename(rss_path)} is now detected by Cube "
                               f"Construction: open 'Build cube(s) from RSS…' "
                               f"there — it is listed first and preselected")
                except Exception as e:
                    root.after(0, logln,
                               f"! Frame Combination failed: {type(e).__name__}: {e}")
                finally:
                    root.after(0, task_end)
                    root.after(0, refresh_status)
            threading.Thread(target=worker, daemon=True).start()

        brow = ttk.Frame(right); brow.pack(anchor="e", pady=6)
        ttk.Button(brow, text="Combine frames", command=go).pack(side="left")
        ttk.Button(brow, text="Cancel", command=dlg.destroy).pack(side="left", padx=6)

    def run_arc_extension():
        """Build the ARC extension: pick the wavelength-calibrated arc RSS
        (arc_rss_wcal.fits), say how many exposures to mirror, and optionally
        attach the result to an existing science cube as its ARC extension."""
        if not need_session() or gate_blocked(state, logln, "ARC extension"):
            return
        _flush_params()
        s = session()
        odir = s.cfg.paths.output_dir or "."

        dlg = tk.Toplevel(root); dlg.title("ARC extension — build the arc cube")
        dlg.transient(root); dlg.grab_set()
        frm = ttk.Frame(dlg, padding=8); frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Wavelength-calibrated arc RSS (written by wavecal "
                            "as arc_rss_wcal.fits):").pack(anchor="w")
        arc_var = tk.StringVar(value="")
        cand = os.path.join(odir, "arc_rss_wcal.fits")
        if os.path.exists(cand):
            arc_var.set(cand)
        r1 = ttk.Frame(frm); r1.pack(fill="x", pady=(2, 6))
        ttk.Entry(r1, textvariable=arc_var, width=46).pack(side="left")
        ttk.Button(r1, text="Browse…",
                   command=lambda: arc_var.set(
                       filedialog.askopenfilename(
                           title="wavelength-calibrated arc RSS",
                           initialdir=odir,
                           filetypes=[("FITS", "*.fits"), ("All", "*")])
                       or arc_var.get())).pack(side="left", padx=4)

        ttk.Label(frm, text="Number of exposures to mirror (use the same count "
                            "as the science combine):").pack(anchor="w")
        n_var = tk.IntVar(value=3)
        ttk.Spinbox(frm, from_=1, to=20, textvariable=n_var,
                    width=6).pack(anchor="w", pady=(2, 6))

        ttk.Label(frm, text="Attach as the ARC extension of this cube "
                            "(optional — leave blank to only write the arc "
                            "cube):").pack(anchor="w")
        att_var = tk.StringVar(value="")
        from ..core.combine import output_path as _comb_out
        _cp = _comb_out(getattr(session().cfg.combine, "output", ""), odir)
        cand2 = os.path.splitext(_cp)[0] + "_cube.fits"
        if os.path.exists(cand2):
            att_var.set(cand2)
        r2 = ttk.Frame(frm); r2.pack(fill="x", pady=(2, 6))
        ttk.Entry(r2, textvariable=att_var, width=46).pack(side="left")
        ttk.Button(r2, text="Browse…",
                   command=lambda: att_var.set(
                       filedialog.askopenfilename(
                           title="science cube to attach the ARC extension to",
                           initialdir=odir,
                           filetypes=[("FITS", "*.fits"), ("All", "*")])
                       or att_var.get())).pack(side="left", padx=4)
        ttk.Button(r2, text="Clear attach path",
                   command=lambda: att_var.set("")).pack(side="left")

        status = ttk.Label(frm, text="", foreground="gray25", wraplength=420)
        status.pack(anchor="w", pady=(2, 0))

        def go():
            arc = arc_var.get().strip()
            if not arc or not os.path.exists(arc):
                status.configure(text="pick an existing arc RSS file"); return
            n = max(1, int(n_var.get()))
            att = att_var.get().strip() or None
            dlg.destroy()
            gate_set_busy(state, True)
            logln(f"--- ARC extension: {n} arc exposure(s); other tasks locked ---")

            def worker():
                try:
                    outp = s.build_arc_cube([arc] * n, attach_to=att)
                    root.after(0, logln, f"arc cube -> {outp}")
                    if att:
                        root.after(0, logln,
                                   f"ARC extension attached to "
                                   f"{os.path.basename(att)}")
                except Exception as e:
                    root.after(0, logln,
                               f"! ARC extension failed: {type(e).__name__}: {e}")
                root.after(0, task_end)
                root.after(0, refresh_status)
            threading.Thread(target=worker, daemon=True).start()

        brow = ttk.Frame(frm); brow.pack(anchor="e", pady=6)
        ttk.Button(brow, text="Build ARC extension", command=go).pack(side="left")
        ttk.Button(brow, text="Cancel", command=dlg.destroy).pack(side="left", padx=6)

    def run_cube_from_rss():
        """Cube picker: detect the reduced RSS frames in the product folder
        (combined_rss.fits first, then per-frame products, telluric-corrected
        first), let the user select ANY number — e.g. one individual frame and
        the combined frame — and build one cube per selection."""
        if not need_session() or gate_blocked(state, logln, "Cube Construction"):
            return
        _flush_params()                 # cubes reflect on-screen parameters
        s = session()
        odir = s.cfg.paths.output_dir or "."
        paths = []                      # filled by refresh()
        manual = []                     # files brought in via Add files…

        dlg = tk.Toplevel(root); dlg.title("Cube Construction — pick RSS frames")
        dlg.transient(root); dlg.grab_set()
        frm = ttk.Frame(dlg, padding=8); frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Detected reduced RSS frames (combined first). One "
                            "cube is built per selected frame:").pack(anchor="w")
        lb = tk.Listbox(frm, selectmode="extended", width=48, height=14,
                        exportselection=False)
        lb.pack(fill="both", expand=True, pady=(2, 4))
        det_var = tk.StringVar(value="")
        det_lbl = ttk.Label(frm, textvariable=det_var, foreground="gray25",
                            wraplength=380)
        det_lbl.pack(anchor="w", pady=(0, 3))
        row = ttk.Frame(frm); row.pack(anchor="w")

        def refresh():
            """Re-detect the product folder (so a combine that just finished
            shows up) and preselect combined_rss.fits when present."""
            keep = {paths[i] for i in lb.curselection()}
            from ..core.combine import output_path as _comb_out
            comb_path = _comb_out(getattr(session().cfg.combine, "output", ""), odir)
            paths[:] = list(detect_cube_inputs(odir, comb_path))
            # .extend, NOT `paths += ...`: augmented assignment on the bare
            # name makes `paths` local to this closure and the line above
            # dies with UnboundLocalError before anything is listed
            paths.extend(m for m in manual if m not in paths)
            lb.delete(0, "end")
            for p in paths:
                lb.insert("end", os.path.basename(p))
            for i, p in enumerate(paths):
                if p in keep or (not keep and os.path.abspath(p) == os.path.abspath(comb_path)):
                    lb.selection_set(i)
            n = len(paths)
            det_var.set(f"{n} frame(s) detected in {odir}" if n else
                        f"no reduced RSS detected in {odir} — check the output "
                        f"directory / active target, or use Add files…")
            det_lbl.configure(foreground=("gray25" if n else "darkred"))

        def add_files():
            more = filedialog.askopenfilenames(
                parent=dlg, title="Add RSS files", initialdir=odir,
                filetypes=[("FITS", "*.fits *.fit *.fits.gz"), ("All files", "*.*")])
            for m in more:
                if m not in manual and m not in paths:
                    manual.append(m)
            refresh()
            for i, p in enumerate(paths):
                if p in more:
                    lb.selection_set(i)

        ttk.Button(row, text="Add files…", command=add_files).pack(side="left")
        ttk.Button(row, text="Select all",
                   command=lambda: lb.selection_set(0, "end")).pack(side="left", padx=6)
        ttk.Button(row, text="Refresh", command=refresh).pack(side="left", padx=6)
        refresh()
        status = ttk.Label(frm, foreground="darkred", text="")
        status.pack(anchor="w", pady=(4, 2))

        def go():
            sel = [paths[i] for i in lb.curselection()]
            if not sel:
                status.configure(text="select at least one frame"); return
            dlg.destroy()
            gate_set_busy(state, True)
            logln(f"--- Cube Construction: {len(sel)} frame(s); other tasks locked ---")

            def worker():
                for p in sel:            # one cube per selected frame
                    try:
                        outp = s.build_cube(p)
                        root.after(0, logln, f"cube <- {os.path.basename(p)} -> {outp}")
                    except Exception as e:
                        root.after(0, logln,
                                   f"! cube failed for {os.path.basename(p)}: "
                                   f"{type(e).__name__}: {e}")
                root.after(0, task_end)
                root.after(0, refresh_status)
            threading.Thread(target=worker, daemon=True).start()

        brow = ttk.Frame(frm); brow.pack(anchor="e", pady=6)
        ttk.Button(brow, text="Build cube(s)", command=go).pack(side="left")
        ttk.Button(brow, text="Cancel", command=dlg.destroy).pack(side="left", padx=6)

    def estimate_cube_time():
        """Cube tab's analogue of the live-preview button: estimate build time for
        the current cube parameters + science frame size, on this machine."""
        s = session()
        if s is None or gate_blocked(state, logln, "the cube time estimate"):
            return
        _flush_params()                     # estimate reflects on-screen cube parameters
        gate_set_busy(state, True)
        logln("estimating cube-build time (timing a few wavelength channels)…")

        def worker():
            try:
                secs, basis, info = _cube_eta_estimate(s)
            finally:
                root.after(0, task_end)
            def show():
                if secs is None:
                    logln(f"! cube time estimate unavailable: {basis}")
                    messagebox.showinfo("Cube time estimate",
                                        f"Could not estimate cube time:\n\n{basis}")
                    return
                from ..core.cube import format_eta
                per = info.get("per_channel") or 0.0
                detail = (f"{info.get('nchan', '?')} wavelength channels"
                          + (f", ~{per * 1000:.1f} ms/channel" if per else "") + ".")
                mem_line = ""
                mem = info.get("peak_bytes")
                if mem:
                    g = info.get("grid")
                    mem_line = (f"Peak memory \u2248 {mem / 2**30:.1f} GiB"
                                + (f" (grid {g[0]}\u00d7{g[1]}; reconstruction "
                                   f"streams wavelength chunks)" if g else ""))
                    logln(f"cube ETA ~ {format_eta(secs)}; {mem_line}  ({basis}; {detail})")
                else:
                    logln(f"cube ETA ~ {format_eta(secs)}  ({basis}; {detail})")
                messagebox.showinfo(
                    "Cube time estimate",
                    f"Estimated cube-build time:\n\n    \u2248 {format_eta(secs)}\n\n"
                    f"{basis}.\n{detail}"
                    + (f"\n\n{mem_line}." if mem_line else ""))
            root.after(0, show)
        threading.Thread(target=worker, daemon=True).start()

    gate_register(state, ttk.Button(runtab, text="Run selected stage(s)",
               command=lambda: _run(lambda: session().run_selection(
                   selected_stages(), reuse=reuse_var.get(), force=force_var.get(),
                   sample=_sample(), on_event=_emit)))).pack(fill="x", pady=3)
    gate_register(state, ttk.Button(runtab, text="Run all stages (full chain)",
               command=lambda: _run(lambda: session().run_all(
                   force=force_var.get(), sample=_sample(), on_event=_emit)))).pack(fill="x", pady=3)
    ttk.Label(runtab, text="Tip: pick stages on the 'Stages & Files' tab, set their files, "
                           "then Run selected. A run cannot be interrupted mid-stage; while "
                           "it runs, every other task button is locked (one task at a time).",
              wraplength=600, foreground="#555").pack(anchor="w", pady=6)

    # ---------- Status tab ----------
    status_tree = ttk.Treeview(stattab, columns=("stage", "state"), show="headings", height=20)
    status_tree.heading("stage", text="stage"); status_tree.heading("state", text="state")
    status_tree.column("stage", width=160); status_tree.column("state", width=100)
    status_tree.pack(side="left", fill="both", expand=True)
    _sbtn = ttk.Frame(stattab); _sbtn.pack(side="right", anchor="n")
    ttk.Button(_sbtn, text="Refresh",
               command=lambda: refresh_status()).pack(anchor="e")
    ttk.Button(_sbtn, text="Adopt existing products…",
               command=lambda: adopt_existing()).pack(anchor="e", pady=(6, 0))

    def adopt_existing():
        """Register products already in the output folder with the index.

        Reuse is driven by the index, not by file names, so products made in a
        different output folder, under a different target, or before the index
        existed are invisible even when the files are right there. This lists
        what WOULD be adopted first, because adoption assumes the products match
        the current parameters and nothing in a file can confirm that.
        """
        from .. import pipeline as pl
        if not need_session():
            return
        _flush_params()
        s = session()
        out = s.cfg.paths.output_dir or "."
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                found = pl.adopt_products(s.cfg, dry_run=True)
        except Exception as e:
            logln(f"! adopt failed: {type(e).__name__}: {e}")
            return
        if not found:
            logln(f"nothing to adopt in {out!r} — no files matching "
                  f"<frame><stage suffix>.fits that are not already indexed. "
                  f"If your products live elsewhere, point paths.output_dir at "
                  f"that folder (each target keeps its own).")
            return
        lines = "\n".join(f"   {os.path.basename(p)}  ->  {fr}::{st}  ({state})"
                           for fr, st, p, state in found[:25])
        more = f"\n   … and {len(found) - 25} more" if len(found) > 25 else ""
        if not messagebox.askyesno(
                "Adopt existing products",
                f"Register {len(found)} product(s) from\n{out}\n\n{lines}{more}"
                f"\n\nThey will be recorded under the CURRENT parameter key. "
                f"Nothing in a file says which settings produced it, so this "
                f"declares that these were made with your current config. If "
                f"they were not, later stages will silently mix settings.\n\n"
                f"Proceed?"):
            logln("adopt cancelled — nothing changed")
            return
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            done = pl.adopt_products(s.cfg)
        for line in buf.getvalue().splitlines():
            logln(line)
        logln(f"adopted {len(done)} product(s); they will now be reused")
        refresh_status()

    def refresh_status():
        status_tree.delete(*status_tree.get_children())
        if session() is None:
            return
        try:
            st = session().status()
        except Exception as e:
            logln(f"! status: {e}"); return
        for frame, stages in st.items():
            parent = status_tree.insert("", "end", values=(f"\u25be {frame}", ""))
            for stage, stt in stages.items():
                status_tree.insert(parent, "end", values=(stage_title(stage), stt))
            status_tree.item(parent, open=True)

    # ---------- QA tab ----------
    qa_tree = ttk.Treeview(qatab, columns=("frame", "stage", "median", "snr", "flag"),
                           show="headings", height=20)
    for c, w in (("frame", 140), ("stage", 110), ("median", 100), ("snr", 100), ("flag", 80)):
        qa_tree.heading(c, text=c); qa_tree.column(c, width=w)
    qa_tree.pack(side="left", fill="both", expand=True)
    ttk.Button(qatab, text="Refresh", command=lambda: refresh_qa()).pack(side="right", anchor="n")

    def refresh_qa():
        qa_tree.delete(*qa_tree.get_children())
        if session() is None:
            return
        recs = session().qa_records()
        flags = {(f["frame"], f["stage"]) for f in session().qa_summary().get("flags", [])}
        for r in recs:
            m = r.get("metrics", {})
            med = m.get("median"); snr = m.get("median_snr")
            qa_tree.insert("", "end", values=(
                r["frame"], r["stage"],
                f"{med:.4g}" if isinstance(med, (int, float)) else "-",
                f"{snr:.3g}" if isinstance(snr, (int, float)) else "-",
                "OUTLIER" if (r["frame"], r["stage"]) in flags else ""))

    # ---------- Help tab ----------
    help_text = gui_help_text()
    # Help tab: IRAF-style topic browser — pick a topic (tab, window, dialog,
    # stage, cli, files) on the left; the page (every control and parameter
    # documented, completeness machine-checked in helpsys) renders on the right.
    from .. import helpsys
    _ht_frame = ttk.Frame(helptab)
    _ht_frame.pack(fill="both", expand=True)
    _topics = helpsys.topics()
    _tlist = tk.Listbox(_ht_frame, width=34, exportselection=False)
    for _k, _title in _topics:
        _tlist.insert("end", _title)
    _tlist.pack(side="left", fill="y")
    _ht_scroll = ttk.Scrollbar(_ht_frame)
    _ht_scroll.pack(side="right", fill="y")
    help_widget = tk.Text(_ht_frame, wrap="word", font=("TkFixedFont", 10),
                          yscrollcommand=_ht_scroll.set, borderwidth=0,
                          padx=8, pady=8)
    help_widget.pack(side="left", fill="both", expand=True)
    _ht_scroll.configure(command=help_widget.yview)

    def _show_topic(_evt=None):
        sel = _tlist.curselection()
        key = _topics[sel[0]][0] if sel else "overview"
        try:
            page = helpsys.render_page(key)
        except Exception as e:                     # pragma: no cover - defensive
            page = f"(help page {key!r} failed to render: {e})"
        help_widget.configure(state="normal")
        help_widget.delete("1.0", "end")
        help_widget.insert("1.0", page)
        help_widget.configure(state="disabled")

    _tlist.bind("<<ListboxSelect>>", _show_topic)
    _tlist.selection_set(0)
    _show_topic()

    # boot
    if config_path:
        load_session(config_path)

    root.mainloop()
