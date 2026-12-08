"""Build FIBRA_Beginners_Guide.pdf — the illustrated, novice-level manual
(expanded edition: ~3x the text, 38 figures, every interactive window shown
as a REAL capture). Appendices are generated from fibra.helpsys so they
cannot drift from the code.

    python docs/make_figures.py   # once, to (re)build the figures
    python docs/build_guide.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fpdf import FPDF

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "manuals", "FIBRA_Beginners_Guide.pdf")
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FM = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


class Doc(FPDF):
    def __init__(self, toc=None):
        super().__init__(format="A4")
        self.toc_in = toc or []          # [(level, title, page)] from pass 1
        self.toc_out = []                # recorded during this pass
        self.set_auto_page_break(True, margin=16)
        self.add_font("dv", "", F); self.add_font("dv", "B", FB)
        self.add_font("mono", "", FM if os.path.exists(FM) else F)
        self.set_margins(16, 14, 16)

    def multi_cell(self, w, h=None, text="", *a, **kw):
        kw.setdefault("new_x", "LMARGIN"); kw.setdefault("new_y", "NEXT")
        return super().multi_cell(w, h, text, *a, **kw)

    def header(self):
        if self.page_no() > 1:
            self.set_font("dv", "", 7); self.set_text_color(120)
            self.cell(0, 5, "FIBRA — Beginner's Guide · companion to the fibra Practice Manual", align="R",
                      new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0)

    def footer(self):
        self.set_y(-12); self.set_font("dv", "", 7); self.set_text_color(120)
        self.cell(0, 6, f"{self.page_no()}", align="C"); self.set_text_color(0)

    def h1(self, t):
        self.add_page(); self.toc_out.append((1, t, self.page_no()))
        self.set_font("dv", "B", 16); self.set_text_color(30, 60, 110)
        self.multi_cell(0, 8, t); self.set_text_color(0); self.ln(2)

    def h2(self, t):
        if self.get_y() > 255:
            self.add_page()
        self.toc_out.append((2, t, self.page_no()))
        self.ln(2); self.set_font("dv", "B", 12)
        self.set_text_color(30, 60, 110)
        self.multi_cell(0, 6, t); self.set_text_color(0); self.ln(1)

    def h3(self, t):
        self.ln(1); self.set_font("dv", "B", 10)
        self.multi_cell(0, 5.4, t); self.ln(0.5)

    def p(self, t):
        self.set_font("dv", "", 9.3); self.multi_cell(0, 4.9, t); self.ln(1.2)

    def b(self, t):
        self.set_font("dv", "", 9.3); self.cell(4, 4.9, "•")
        self.multi_cell(0, 4.9, t); self.ln(0.4)

    def kv(self, k, v):
        self.set_font("dv", "B", 9); self.multi_cell(0, 4.8, k)
        self.set_font("dv", "", 9); self.set_x(self.l_margin + 6)
        self.multi_cell(0, 4.7, v); self.ln(0.6)

    def code(self, t):
        self.set_font("mono", "", 8.2); self.set_fill_color(244, 244, 244)
        self.multi_cell(0, 4.3, t, fill=True)
        self.set_font("dv", "", 9.3); self.ln(1.2)

    def img(self, name, w=170, caption=None):
        p = os.path.join(FIG, name)
        if not os.path.exists(p):
            self.p(f"[figure {name} missing]"); return
        if self.get_y() > 200:
            self.add_page()
        self.image(p, x=(210 - w) / 2, w=w)
        if caption:
            self.set_font("dv", "", 8); self.set_text_color(90)
            self.multi_cell(0, 4.2, caption, align="C"); self.set_text_color(0)
        self.ln(2)

    def scenario(self, title, body):
        if self.get_y() > 225:
            self.add_page()
        self.set_fill_color(235, 242, 250); self.set_font("dv", "B", 9.3)
        self.multi_cell(0, 5.2, "Scenario — " + title, fill=True)
        self.set_font("dv", "", 9); self.set_fill_color(245, 248, 252)
        self.multi_cell(0, 4.7, body, fill=True); self.ln(2)

    def good_bad(self, good, bad):
        self.set_fill_color(232, 245, 232); self.set_font("dv", "B", 9)
        self.multi_cell(0, 5.0, "What GOOD looks like", fill=True)
        self.set_font("dv", "", 9); self.set_fill_color(242, 250, 242)
        self.multi_cell(0, 4.6, good, fill=True)
        self.set_fill_color(250, 234, 234); self.set_font("dv", "B", 9)
        self.multi_cell(0, 5.0, "What BAD looks like (and the first knob)", fill=True)
        self.set_font("dv", "", 9); self.set_fill_color(252, 242, 242)
        self.multi_cell(0, 4.6, bad, fill=True); self.ln(2)

    def knob(self, rows):
        for name, typical, when in rows:
            self.set_font("dv", "B", 9)
            self.multi_cell(0, 4.8, f"{name}   (typical: {typical})")
            self.set_font("dv", "", 9); self.set_x(self.l_margin + 6)
            self.multi_cell(0, 4.6, when); self.ln(0.6)

    def cheat(self, t):
        self.set_fill_color(255, 249, 224); self.set_font("dv", "B", 8.8)
        self.multi_cell(0, 4.8, "Cheat line:  " + t, fill=True); self.ln(2)

    def toc_page(self):
        self.add_page()
        self.set_font("dv", "B", 15); self.set_text_color(30, 60, 110)
        self.multi_cell(0, 8, "Contents"); self.set_text_color(0); self.ln(2)
        for lvl, title, page in self.toc_in:
            self.set_font("dv", "B" if lvl == 1 else "", 9.5 if lvl == 1 else 8.8)
            indent = 0 if lvl == 1 else 6
            self.set_x(self.l_margin + indent)
            avail = self.w - self.r_margin - self.x - 12
            self.cell(avail, 4.9 if lvl == 1 else 4.5, title[:86])
            self.cell(12, 4.9 if lvl == 1 else 4.5, str(page), align="R",
                      new_x="LMARGIN", new_y="NEXT")
            if lvl == 1:
                self.ln(0.6)


# ============================ CONTENT ======================================
def build(toc=None):
    d = Doc(toc)
    # ------------------------------------------------------------- cover
    d.add_page(); d.ln(36)
    d.set_font("dv", "B", 26); d.set_text_color(30, 60, 110)
    d.multi_cell(0, 12, "FIBRA", align="C")
    d.set_font("dv", "B", 15)
    d.multi_cell(0, 8, "FIber Bundle Reduction of Astronomical spectra", align="C")
    d.ln(6); d.set_font("dv", "", 12); d.set_text_color(0)
    d.multi_cell(0, 7, "The Beginner's Guide — companion to the fibra Practice Manual\n\n"
                       "from raw telescope files to a science-ready data cube,\nfor "
                       "readers with no prior spectroscopy experience", align="C")
    d.ln(10); d.set_font("dv", "", 9); d.set_text_color(110)
    d.multi_cell(0, 5, "Every interactive window in this guide is a REAL "
                       "capture of the running code,\nnot an artist's "
                       "impression. Schematics are labelled as such.\n\n"
                       "Read it alongside the fibra Practice Manual (PDF and interactive "
                       "HTML),\nwhich reduces the public practice set "
                       "fibra_practice_12510-9102 stage by stage.\n"
                       "Section 0.0 maps each Practice Manual chapter to the "
                       "pages here.\n\nOther companions: the fibra User Manual (every algorithm, "
                       "equation and parameter, measured on the practice set),\nthe in-app Help tab "
                       "(every button & parameter, topic by topic)\nand "
                       "HOW_TO_RUN.md (the full reference).", align="C")
    d.set_text_color(0)
    if toc:
        d.toc_page()

    # ------------------------------------------------------------ Part 0
    d.h1("Part 0 — Orientation: the words, the files, the units")
    d.h2("0.0  Using this guide with the fibra Practice Manual")
    d.p("The fibra Practice Manual (a PDF and an interactive HTML page) is "
        "a course built on one public data set: the right CCD of an SMI-300 "
        "observation of the galaxy MaNGA 12510-9102 with SALT RSS on "
        "2026-04-25 (PG0900 grating, about 6580–7510 Å, 244 fibers). Each of "
        "its chapters lets you change one stage's parameters on the real "
        "frames, either in the browser explorers or by re-running fibra, "
        "and compare your numbers with the reference answers. This guide "
        "is the companion: it explains the words, the windows and the "
        "reasoning behind each stage in more depth, and covers parts of "
        "fibra that the practice set does not exercise (masters, combining "
        "dithers, other instruments). The fibra User Manual is the reference "
        "for what each stage computes: its equations, every parameter with "
        "its typical values, and the effect of each one measured on the "
        "practice set.")
    d.p("A suggested way to work: read Parts 0 and I here, install the "
        "practice set (it unpacks to a folder with raw/, the support files "
        "and practice.yaml), then follow the Practice Manual chapter by "
        "chapter. When a chapter mentions a window or a parameter you want "
        "to understand better, look it up in the section listed below.")
    d.h3("Practice Manual chapter → where to read more in this guide")
    for k, v in [
        ("00  Before you start",
         "0.4 The files; Part II Tabs 1–4 (Project, Stages & Files, "
         "Parameters, Run); IV.6 The same night, command line only."),
        ("01  Raw frames (detproc)",
         "1.3 The calibration frames; 1.5 What raw data looks like; "
         "Tab 7 Display."),
        ("02  Cosmic rays (cosrem)", "III.5 Cosmic Ray Removal."),
        ("03  Finding the fiber traces (extract)",
         "III.1 Spectral Extraction (the trace part)."),
        ("04  Trace flexure (traceflex)",
         "III.1 Spectral Extraction (traces offset on the science); Part V traceflex."),
        ("05  The profile of a trace (extract, joint)",
         "III.1 Spectral Extraction (extraction methods); the in-app Help for extract."),
        ("06  Apertures and contamination (extract)",
         "III.1 Spectral Extraction (apertures, contamination); "
         "the in-app Help for the contamination window."),
        ("07  Flat field (flatnorm)", "III.4 Flat-Field Normalization."),
        ("08  Wavelength calibration (wavecal)",
         "III.2 Wavelength Calibration (Identify → Reidentify → Dispcor)."),
        ("09  Wavelength flexure (flexure)",
         "III.2 (the paragraph on shifts between exposures); 1.3."),
        ("10  Sky subtraction (skysub)", "III.3 Sky Subtraction (Steps 1–4)."),
        ("11  Standard star and flux calibration (fluxcal)",
         "III.6 Standard-Star Correction & Flux Calibration."),
        ("12  Telluric correction (telluric)",
         "III.6 (telluric bands in the sensitivity fit); glossary 0.6."),
        ("13  The data cube (cube)",
         "III.7 Cube Construction; V.18 The cube's memory design and its WCS."),
        ("Parameter reference",
         "Appendix A — Every parameter (both are generated from fibra's code)."),
    ]:
        d.kv(k, v)
    d.p("Two practical notes for the practice set. First, practice.yaml "
        "stores every parameter twice: at the top level, and in the "
        "targets: block, one snapshot per target. Its active target is "
        "science, so the top-level values are the ones a science run uses: "
        "when an exercise asks you to change a parameter for the science "
        "frame, edit it at the top of the file (the run log lists any "
        "snapshot value it replaced). The standard run uses its own values "
        "under targets: standard:. Second, the practice frames are stored with "
        "lossy RICE compression (quantisation noise about 2% of the photon "
        "noise), so your numbers can differ slightly from a reduction of "
        "the original frames; the Practice Manual's reference answers were "
        "computed from the compressed practice frames themselves.")
    d.h2("0.1  What you need to already know: nothing")
    d.p("This guide assumes you can use a computer and have a folder of FITS "
        "files from a fiber-fed spectrograph. Everything else — what a "
        "spectrum is, why calibrations exist, what every button does, which "
        "number to change and by how much — is in here. Read Parts 0–II "
        "before your first run; keep Parts III and VI open while you tune; "
        "Part V is for the day you want to know what the code really does.")
    d.h2("0.2  Reading a spectrum")
    d.img("spectrum_anatomy.png", 172)
    d.p("A spectrum is brightness versus wavelength. The smooth base is the "
        "CONTINUUM (starlight, galaxy light). Narrow peaks are EMISSION "
        "LINES — atoms in hot gas emitting at fixed wavelengths (Hα at "
        "6563 Å is the classic). Narrow dips are ABSORPTION LINES — cooler "
        "atoms in front removing those same colours. The night sky adds its "
        "own bright emission lines to every fiber; removing them without "
        "harming your object is what half of this pipeline is about.")
    d.h2("0.3  Units you will meet")
    d.kv("Ångström (Å)", "the wavelength unit: 1 Å = 0.1 nm. Optical light "
         "spans roughly 3500–9000 Å. FIBRA writes wavelengths in Å "
         "everywhere (WCS unit 'Angstrom').")
    d.kv("counts → electrons → flux",
         "the detector reports COUNTS (ADU); detproc multiplies by the gain "
         "into ELECTRONS (so Poisson statistics work); fluxcal finally "
         "converts to physical FLUX (erg s⁻¹ cm⁻² Å⁻¹) using the standard "
         "star. Before fluxcal, all y-axes are instrumental.")
    d.kv("arcsecond (″)", "the sky-angle unit: 1″ = 1/3600 degree. Fiber "
         "positions, dither offsets and cube spaxel sizes are all in "
         "arcsec. Typical seeing blurs a point source to 0.7–1.5″.")
    d.kv("S/N (signal-to-noise)",
         "how many times brighter your signal is than its uncertainty. "
         "S/N≈3 is a hint, ≈10 is a measurement, ≈50 is a luxury. The QA "
         "tab reports a median S/N per product.")
    d.h2("0.4  The files, literally")
    d.img("fits_structure.png", 176)
    d.p("Open any product in the Display tab or ds9 and this is what you "
        "are looking at. Two structures matter: the RSS (row-stacked "
        "spectra: a 2-D image whose ROWS are fibers, plus extensions "
        "carrying the variance, mask, wavelength axis and the fiber table) "
        "and the CUBE (wavelength × y × x, with a full WCS so ds9's slider "
        "reads in Å). Every product also carries a provenance stamp "
        "(FIBRKEY) recording the exact parameters that made it — that is "
        "how 'reuse cached' knows a product is still valid.")
    d.h2("0.5  FITS header keys FIBRA writes (so nothing looks mysterious)")
    for k, v in [
        ("FIBRKEY / FIBRSTG", "the provenance fingerprint + the stage that "
         "wrote this product; 'reuse cached' trusts a product only when "
         "FIBRKEY still matches today's parameters."),
        ("CTYPE3=AWAV, CRVAL3/CDELT3/CRPIX3", "the cube's wavelength axis "
         "in air-wavelength Å — this is what makes ds9's slider read λ."),
        ("CUBESCAL / CUBEXORG / CUBEYORG / CUBEXLIM / CUBEYLIM",
         "spaxel pitch, grid origin (arcsec), and any explicit limits you "
         "set — enough to reconstruct exactly where every spaxel points."),
        ("CUBEOBJO", "True when sky fibers were excluded from the grid "
         "(the default)."),
        ("PIXSHAPE / HEXROWP", "the spaxel lattice, and for hexagons the "
         "row pitch (√3/2 × pixel) plus a comment about the odd-row "
         "stagger."),
        ("NCOMBINE / WAVETRIM", "how many exposures a combined RSS holds, "
         "and whether their wavelength coverage had to be harmonised "
         "first (the COMMENT says exactly what was done)."),
        ("BUNIT", "the flux unit — instrumental until fluxcal, physical "
         "after."),
    ]:
        d.kv(k, v)
    d.h2("0.6  Glossary (the 20 words that cover everything)")
    for k, v in [
        ("frame", "one telescope exposure file."),
        ("bias / dark / flat / arc", "the four calibration exposure types — "
         "§I.3 explains each."),
        ("master", "many calibration frames combined into one (median-"
         "stacked bias, etc.); built by 'fibra masters'."),
        ("trace", "the path a fiber's spectrum draws across the detector; "
         "also the fiber's ID number in the fiber map."),
        ("aperture", "the strip of pixels around a trace that extraction "
         "sums."),
        ("RSS", "row-stacked spectra: fibers × wavelength, the working "
         "format."),
        ("dispersion", "the wavelength direction on the detector; cdelt is "
         "Å per pixel along it."),
        ("identify / reidentify / dispcor", "the three wavelength-"
         "calibration acts: solve one fiber, propagate to all, resample "
         "onto a clean grid."),
        ("sky fiber", "a fiber pointed at blank sky, flagged in the fiber "
         "map; the sky model is built from these."),
        ("non-telecentricity (NT)", "a field-dependent instrument effect "
         "that makes sky brightness vary across the bundle; FIBRA bins "
         "fibers into NT ZONES to model it."),
        ("standard star", "a star with published fluxes; comparing it to "
         "your counts yields the SENSITIVITY FUNCTION."),
        ("telluric", "absorption from Earth's atmosphere (O₂, H₂O bands); "
         "divided out separately."),
        ("dither", "small deliberate pointing shifts between exposures so "
         "fiber gaps get filled; combine undoes the shifts."),
        ("spaxel", "one spatial pixel of the cube."),
        ("DAR", "differential atmospheric refraction: the atmosphere "
         "shifts blue light relative to red; the cube stage can undo it "
         "per wavelength."),
        ("white light", "the cube summed over wavelength — a plain image."),
        ("provenance / FIBRKEY", "the parameter fingerprint stamped into "
         "every product."),
        ("seeding", "when you run only a late stage, FIBRA starts each "
         "frame from its NEAREST existing product."),
        ("QA / outlier", "automatic per-product statistics; a robust "
         "z-score flags frames that differ from their siblings."),
        ("one-task gate", "while anything runs, every other launch button "
         "is locked — by design."),
    ]:
        d.kv(k, v)

    # ------------------------------------------------------------ Part I
    d.h1("Part I — What you are doing, in plain words")
    d.h2("1.1  Fiber (integral-field) spectroscopy in one page")
    d.p("An ordinary camera records how bright each point of the sky is. A "
        "spectrograph records how bright ONE point is at every wavelength. "
        "An integral-field unit does both at once: a bundle of optical "
        "fibers sits in the telescope's focal plane, each fiber catching "
        "one small patch of your target; the spectrograph disperses every "
        "fiber's light, and the detector records hundreds of spectra "
        "stacked in rows on a single image.")
    d.img("concept.png", 172)
    d.p("The whole reduction exists to undo that packing: find each "
        "fiber's strip on the detector, calibrate it in wavelength and "
        "flux, remove the sky, and finally place every fiber back at its "
        "true sky position — the DATA CUBE.")
    d.h2("1.2  The pipeline at a glance")
    d.img("flow.png", 178)
    d.p("In reading order, each stage consumes the previous product and "
        "writes its own, suffixed file. Nothing is overwritten; you can "
        "open any intermediate in the Display tab, and a re-run with "
        "'reuse cached' continues from whatever already exists. Two side "
        "tasks sit off the chain: 'fibra masters' (builds the combined "
        "calibrations) and Frame Combination (merges dithers into "
        "combined_rss.fits).")
    d.h2("1.3  The calibration frames, and what happens if you skip one")
    d.kv("BIAS (zero-second exposures)",
         "the electronic zero level plus its fixed pattern. Skip it and "
         "every count in the night is offset by ~hundreds of ADU with a "
         "spatial pattern printed through everything.")
    d.kv("DARK (long closed-shutter exposures)",
         "thermal electrons per second. Modern cooled CCDs often need "
         "none — check one: if a 20-minute dark is indistinguishable from "
         "bias, skip darks.")
    d.kv("FLAT (a lamp through every fiber)",
         "three jobs at once: it is where TRACES are found (bright, "
         "featureless fibers), where the fiber-to-fiber THROUGHPUT is "
         "measured, and where pixel-to-pixel response is normalised (the "
         "science's traces can sit slightly off the flat's; the traceflex "
         "stage measures that on the sky lines). A "
         "saturated flat poisons all three — keep peak counts at ~half "
         "of full well.")
    d.kv("ARC (an emission-line lamp)",
         "the wavelength ruler: lines at exactly known Å land at "
         "measurable pixels. Take arcs close in time to science — "
         "flexure moves the ruler.")
    d.kv("STANDARD STAR",
         "optional but transformative: it turns instrumental counts into "
         "physical flux and calibrates the telluric bands.")
    d.h2("1.4  Why masters: statistics you can feel")
    d.img("master_bias.png", 176)
    d.p("Combining N frames beats random noise down by √N while the fixed "
        "pattern stays — so subtracting the MASTER removes the pattern "
        "and adds almost no noise. Nine biases → noise ÷3. The same logic "
        "builds master darks, flats and arcs; 'fibra masters' does it with "
        "median (cosmic-ray-proof) or mean stacking and optional sigma "
        "rejection, and can write each master's path straight into the "
        "config (--update-config).")
    d.h2("1.5  What raw data looks like")
    d.img("raw_flat.png", 162)
    d.img("raw_arc.png", 162)
    d.img("raw_science.png", 162,
          "Synthetic but faithful. Horizontal stripes are fibers; on the "
          "arc, bright verticals are lamp lines; on the science frame, "
          "note the sky lines crossing ALL fibers and the single-pixel "
          "cosmic hits.")

    # ------------------------------------------------------------ Part II
    d.h1("Part II — Your first reduction, click by click")
    d.p("Start the application:")
    d.code("fibra gui")
    d.p("You work LEFT to RIGHT through the tabs. This part narrates one "
        "full first night, including what FIBRA writes behind each click "
        "and the errors beginners actually hit.")
    d.h2("Tab 1 — Project")
    d.img("tab_project.png", 168)
    d.b("New… writes a fresh YAML config — the one file that remembers "
        "every choice. Keep it beside the night's data; version it if you "
        "like, it is plain text.")
    d.b("Set input (raw files), output (an EMPTY folder), and the fiber "
        "map CSV from your instrument team.")
    d.b("Detect frame types reads headers and pixel statistics and sorts "
        "every FITS into bias/dark/flat/arc/science/standard; it writes "
        "the typing manifest and binds the flat and arc it found. CHECK "
        "the table — a mis-typed frame here derails everything later — "
        "fix rows, then Save manifest.")
    d.p("Behind the scenes: paths.* keys are written; the manifest file "
        "appears in the output folder; nothing is processed yet.")
    d.kv("First-run error #1", "'no frames found' — the input path points "
         "one folder too high or the files are .fit not .fits; both are "
         "fine, just point at the right folder.")
    d.kv("First-run error #2", "the arc was typed as science (some lamps "
         "have long exposures) — fix the row, Save manifest.")
    d.h2("Tab 2 — Stages & Files")
    d.img("tab_stages.png", 168)
    d.b("Tick All for a full reduction; every unticked stage is simply "
        "skipped and its Parameters page goes read-only.")
    d.b("The right panel lists each extra file the ticked stages need. "
        "Red = missing. Typically: the arc exposure, its LINE LIST (a "
        "text file of lamp wavelengths — ask the observatory or use the "
        "shipped ones), and the standard star + its catalogue if you "
        "observed one.")
    d.kv("First-run error #3", "line list in nm not Å (values ~350–900 "
         "instead of 3500–9000). Multiply by 10 or fetch the Å version; "
         "Auto-ID cannot bridge a ×10 unit error.")
    d.h2("Tab 3 — Parameters")
    d.img("tab_parameters.png", 168)
    d.b("For the first pass set exactly ONE thing: wavecal.cdelt = "
        "(wavelength span) ÷ (detector columns). Everything else can stay "
        "default.")
    d.b("Each stage page opens with WHEN / NEEDS / OUTPUT / ISSUES / TIPS; "
        "every field has a one-line explanation; 0 or −1 means "
        "'automatic'.")
    d.b("The Preview buttons open the real interactive windows of "
        "Part III; Accept there writes tuned values back into the config.")
    d.h2("Tab 4 — Run (and how to read the Log)")
    d.img("tab_run.png", 168)
    d.b("Set sample N = 1, press Run selected stage(s). One frame goes "
        "through the whole chain in a minute or two.")
    d.p("A healthy sample-1 Log looks like this (annotated):")
    d.code("--- run started (parameters committed; other tasks locked) ---\n"
           " n0042  detproc   -> n0042_proc.fits      # e-, variance born here\n"
           " n0042  cosrem    -> n0042_cr.fits  (241 px replaced)\n"
           " n0042  extract   -> n0042_rss.fits (303 fibers)\n"
           " n0042  wavecal   identify RMS 0.041 A (28 lines)   # << 0.1*cdelt: good\n"
           "        reidentify 303/303 apertures, max shift 0.6 px\n"
           " n0042  skysub    zones auto->4, 24 sky fibers\n"
           " n0042  cube      -> n0042_ss_cube.fits  wcs(linear/awav)\n"
           "--- run finished ---")
    d.b("If a stage fails, the Log names it and why; open that stage's "
        "page (its ISSUES paragraph usually names the same cause), fix, "
        "and Run again with 'reuse cached' ticked — finished stages are "
        "skipped instantly.")
    d.b("ONE TASK AT A TIME: while anything runs, every other launch "
        "button is greyed out; a stray click answers '! busy …' in the "
        "Log. This includes Previews (they hold the gate until closed) "
        "and even the cube ETA button.")
    d.b("Happy with the test frame? Clear sample, Run again: the whole "
        "night processes, one '<frame>_cube.fits' per exposure.")
    d.h2("Tabs 5–6 — Status and QA")
    d.img("qa_outlier.png", 150)
    d.b("Status: one row per frame per stage; Refresh re-scans the folder "
        "so CLI-made products appear too.")
    d.b("QA: per-product medians and S/N with OUTLIER flags from a robust "
        "z-score across sibling frames. An outlier is not necessarily "
        "wrong — clouds happen — but it is always worth opening in "
        "Display before you trust it.")
    d.h2("Tab 7 — Display (your microscope)")
    d.img("display_rss.png", 166,
          "REAL capture: a 2-D RSS. The image is fibers × wavelength; the "
          "click plotted fiber row 30 against the WAVE extension.")
    d.b("Works on ANY FITS, any time, even mid-run (it is read-only and "
        "outside the one-task gate). Product drop-down = your output "
        "folder, newest first; Open file… goes anywhere.")
    d.b("2-D files show instantly; the row/column radio decides what a "
        "click plots. 3-D cubes open on white light with a wavelength "
        "slider; a click plots the spaxel's spectrum. Part IV.5 is the "
        "full tour including the line-fit tool.")

    d.h2("Tab walk-through, complete: one annotated first night")
    d.p("A fictitious but exactly-shaped night: 9 biases, 7 flats, 3 arcs, "
        "one standard (BD+33), six 20-min science exposures of NGC 1234 in "
        "a 3-point dither done twice. Every command and Log block below is "
        "what you would actually see; the comments are the guide talking.")
    d.h3("Step 1 - masters (terminal, 2 minutes)")
    d.code("$ fibra masters n1234.yaml --type bias --update-config\n"
           "[masters] 9 bias frames -> median -> master_bias.fits\n"
           "[masters] config updated: detproc.bias_path\n"
           "$ fibra masters n1234.yaml --type flat --scale mean --update-config\n"
           "[masters] 7 flats -> scale(mean) -> mean+sigclip -> master_flat.fits\n"
           "$ fibra masters n1234.yaml --type arc --update-config\n"
           "[masters] 3 arc frames -> median -> master_arc.fits")
    d.p("Checkpoint: open master_flat.fits in Display - 303 clean stripes, "
        "peak about 28 000 e- (half of full well: perfect).")
    d.h3("Step 2 - the standard star (GUI, 10 minutes)")
    d.code("Project > Target: standard > input = the BD+33 frame > Save "
           "current inputs as this target" + chr(10) +
           "Stages: detproc ... skysub  |  Run, sample 1" + chr(10) +
           "--- run started (parameters committed; other tasks locked) ---" + chr(10) +
           " bd33  detproc  -> bd33_proc.fits" + chr(10) +
           " bd33  extract  -> bd33_rss.fits (303 fibers)" + chr(10) +
           " bd33  wavecal  identify RMS 0.052 A (31 lines)   # < 0.1*cdelt" + chr(10) +
           " bd33  skysub   zones auto->4, 24 sky fibers" + chr(10) +
           "--- run finished ---")
    d.p("Now Parameters > Standard-Star Correction > Preview: the growth "
        "curve flattens by r = 2.6 alpha, so radius x alpha = 3 stands. "
        "Accept. Flux Calibration > Preview: order 5 spline3 fits "
        "smoothly; the 6870 A telluric points are rejected on iteration "
        "2. Accept.")
    d.h3("Step 3 - the science night (GUI, one click + coffee)")
    d.code("Target: science > All stages > sample 1 > Run ... inspect ... ok" + chr(10) +
           "sample cleared > Run selected stage(s)" + chr(10) +
           " n0042 ... n0047: 6 frames x 10 stages (Log scrolls; Status fills)" + chr(10) +
           " n0044  skysub  zones auto->4     # every frame, same story" + chr(10) +
           " n0047  cube -> n0047_ss_cube.fits  wcs(linear/awav)" + chr(10) +
           "--- run finished ---   6 cubes in the output folder")
    d.p("QA flags n0045 OUTLIER (median 62 percent of siblings) - Display "
        "shows the same field, just fainter: a cloud crossed. Keep it; "
        "combine will compensate via its flux scale.")
    d.h3("Step 4 - combine the dithers (GUI, 2 minutes)")
    d.code("Parameters > Frame Combination > Combine dithered frames..." + chr(10) +
           "detected: n0042_tell ... n0047_tell (telluric-corrected)" + chr(10) +
           "offsets prefilled from combine_offsets.txt:" + chr(10) +
           "   n0042   0.0   0.0   1.00" + chr(10) +
           "   n0043  -0.6   0.0   1.00   # was pointed +0.6 arcsec in x" + chr(10) +
           "   n0044   0.0  -0.6   1.00" + chr(10) +
           "   n0045   0.0   0.0   1.61   # the cloudy one, scaled up" + chr(10) +
           "[combine] wavelengths: trimmed to the overlapping range "
           "[4712.0, 7488.0] A (3792 channels)" + chr(10) +
           "[combine] 6 exposures (offsets from combine_offsets.txt) -> "
           "combined_rss.fits (1818 fibers)")
    d.h3("Step 5 - cubes and a first measurement (2 minutes)")
    d.code("Cube Construction > Build cube(s) from RSS..." + chr(10) +
           "detected (combined first): combined_rss.fits, n0042_tell, ..." + chr(10) +
           "[select combined_rss.fits + n0042_tell] > Build cube(s)" + chr(10) +
           "cube <- combined_rss.fits -> combined_rss_cube.fits" + chr(10) +
           "cube <- n0042_tell.fits   -> n0042_tell_cube.fits")
    d.p("Display > combined_rss_cube.fits > Brightest channel lands on "
        "H-alpha > click the nucleus > Fit line: centre 6592.1 A, so "
        "v = c x (6592.1 - 6562.8)/6562.8 = 1340 km/s. Night reduced, "
        "science started.")
    # ----------------------------------------------------------- Part III
    d.h1("Part III — The interactive windows: which knob, by how much")
    d.p("Each section: what the window is for, a REAL capture, what good "
        "and bad results look like, every knob with a typical value and "
        "the size of a sensible change, then scenarios from real nights. "
        "The in-app Help tab documents every single control; this part "
        "teaches judgement.")

    # ---- extract
    d.h2("III.1  Spectral Extraction")
    d.p("Purpose: find where every fiber's spectrum runs across the "
        "detector (TRACING, done on the flat) and sum each strip into one "
        "spectrum per fiber (the RSS). Everything downstream lives or "
        "dies by this window.")
    d.img("win_extract.png", 176,
          "REAL capture: the detector with traced apertures overlaid, and "
          "the cross-section inspector.")
    d.img("extract_profile.png", 160)
    d.h3("Wing cross-talk correction (pinhole data)")
    d.p("Aperture extraction credits each fiber with everything inside its "
        "window — including the PSF wings of its neighbours. If you have a "
        "pinhole-mask exposure, set 'crosstalk.pinhole' to it and extraction "
        "is followed by an automatic wing cross-talk correction: each of the "
        "7 isolated pinhole traces is traced and its cross-dispersion profile "
        "recorded (per dispersion bin), defining one slit ZONE — assignment "
        "is nearest-pinhole in y, symmetric about every trace. Fiber "
        "locations come from the same trace the extraction used; integrating "
        "a source fiber's zone profile over its neighbours' apertures gives "
        "the contamination fraction as a function of separation, which "
        "scales linearly with the source's measured flux. Per column the "
        "banded system (I+C) F_true = F_meas is solved, removing what each "
        "fiber's wings deposited in its neighbours. The reach is "
        "'crosstalk.max_dist' px (0 = automatic: where the strongest wing "
        "falls below 'wing_floor' of its peak); choose 'halfwidth' to cover "
        "the reach you want. In the synthetic test below a faint fiber next "
        "to a 30x brighter one recovers from a 7.2% flux error to 0.4%.")
    d.img("crosstalk.png", 150,
          "Measured per-zone wings; the contamination fraction c vs "
          "separation; a faint fiber beside a bright one, before/after.")
    d.good_bad(
        "Every aperture (pair of red lines) hugs a bright stripe on BOTH "
        "the 'flat' and the 'science' views; the cross-section shows each "
        "fiber's peak centred between its aperture edges; Extract RSS "
        "reports the full fiber count.",
        "Apertures drift off stripes toward one edge → the trace "
        "polynomial is too stiff: halve 'trace step' (40 → 20) and/or "
        "raise 'trace order' 3 → 4, press Update (re-trace). Apertures "
        "fine on the flat but uniformly offset on the science → trace flexure: "
        "the traceflex stage measures that offset on the sky lines and "
        "corrects it (traceflex.apply: ask / auto); 'y shift' remains for "
        "frames without sky lines. Fewer "
        "fibers found than the map says → raise 'sum cols' 10 → 30.")
    d.knob([
        ("trace step (px)", "20–40",
         "Distance between trace measurements. Halve when traces curve "
         "strongly; double for speed on straight traces."),
        ("sum cols (nsum)", "10–20",
         "Columns summed per measurement. Raise to 30 for faint flats "
         "(scattered trace points tighten immediately)."),
        ("trace order", "3",
         "Polynomial order along dispersion. +1 only for visible residual "
         "curvature; >5 fits noise."),
        ("y shift (px)", "0",
         "Rigid shift of ALL apertures. The traceflex stage measures and "
         "applies the flat-to-science offset itself; use this only for "
         "frames without sky lines, set to the offset you can see."),
        ("lower / upper (px)", "2.5–3.5",
         "Aperture half-widths. Widen +1 px if flux keeps rising when you "
         "widen (wings clipped); narrow if the cross-section shows the "
         "neighbour inside your edges (cross-talk)."),
        ("inspect col / y", "mid-detector",
         "Where the cross-section looks. Check BOTH ends of the detector "
         "before accepting — curvature hides at the edges."),
    ])
    d.scenario("a handful of fibers are missing from the RSS",
        "Faint edge fibers fell under the flat's detection threshold. "
        "'sum cols' 10 → 30 first; if still short, lower the threshold "
        "one notch on the Parameters page (5σ → 3σ), Update (re-trace), "
        "and confirm on the 'science' view that each new aperture sits on "
        "real signal, not on scattered light.")
    d.scenario("counts look fine but the extracted spectra are noisy",
        "Apertures are probably too narrow (clipping wings throws away "
        "photons) or too wide (adding read-noise pixels). Widen/narrow by "
        "0.5 px steps while watching one bright fiber's extracted "
        "spectrum: S/N peaks at roughly ±1.5× the profile sigma.")
    d.cheat("step 40→20 for curves · nsum 10→30 for faint flats · "
            "y-shift = the offset you SEE · width ±0.5 px steps")

    # ---- wavecal
    d.h2("III.2  Wavelength Calibration (Identify → Reidentify → Dispcor)")
    d.p("Purpose: turn 'pixel 1834' into '6562.8 Å'. Three acts: solve one "
        "reference fiber against the lamp atlas (Identify), carry that "
        "solution to every fiber (Reidentify), and resample all spectra "
        "onto one clean grid (Dispcor).")
    d.img("win_wavecal.png", 176,
          "REAL capture after a successful Auto-ID: matched lines flagged "
          "on the arc, per-line residuals below, status line reporting "
          "lines used / RMS.")
    d.p("First, the one number you must supply — the dispersion guess:")
    d.code("cdelt  =  wavelength span / detector columns\n"
           "example: grating covers 4500-7500 A on 4096 px\n"
           "         cdelt = 3000 / 4096 = 0.73 A/px")
    d.p("Auto-ID is deliberately stubborn: it tries your matcher, then "
        "the other, then widens its cdelt search ×3 and ×10 in BOTH "
        "dispersion directions, and refuses to 'lock' unless the fit RMS "
        "passes a quality gate; a merely-best poor solution is shown but "
        "flagged '⚠ low confidence'. Every attempt is reported in the "
        "status line, so you always know what it did.")
    d.img("wavecal_residuals.png", 176)
    d.good_bad(
        "20–40 matched lines spread over the full range; residuals a "
        "random cloud; RMS well under 0.1 × cdelt (e.g. < 0.07 Å at "
        "cdelt 0.73). Reidentify then shows per-fiber RMS flat and small "
        "shifts.",
        "Residuals curve smoothly → order +1. One point far off → a "
        "mis-identified line: Delete it, Fit again. RMS fine but few "
        "lines → your list is sparse: switch matcher to 'spacing'. "
        "'low confidence' → see the scenario below; never Accept it.")
    d.knob([
        ("cdelt (Å/px)", "computed above",
         "Auto-ID survives a factor ~2 error by widening its own search — "
         "but a ×10 unit error (nm list!) is unbridgeable."),
        ("cdsearch", "0.1",
         "± range scanned around cdelt. If the status line says the "
         "widened search was needed, fix cdelt itself instead of raising "
         "this permanently."),
        ("order", "3–4",
         "Dispersion polynomial. Judge from the residual PATTERN, never "
         "raise blindly."),
        ("identify method", "either (Auto-ID tries both)",
         "Pin 'spacing' for sparse lists (<15 lines), 'RANSAC' for rich "
         "ones."),
        ("reidentify mode", "refit",
         "'shift' (rigid) is faster and fine on very stable benches; it "
         "cannot follow per-fiber dispersion changes."),
        ("window / max_shift", "5 / 60 px",
         "How far reidentify hunts per fiber. Raise max_shift only for "
         "strongly curved pseudo-slits."),
        ("dispcor sampling", "linear",
         "linear for most work; 'log' if you plan velocity work "
         "(constant km/s per pixel)."),
    ])
    d.h3("Identify by hand, start to finish (when you ever need to)")
    d.b("1. Load arc; you see the reference fiber's lamp spectrum.")
    d.b("2. Pick 4 unmistakable lines spread across the range. Click near "
        "one, press Add, type its wavelength from the printed atlas "
        "(e.g. 4471.5); repeat for the other three.")
    d.b("3. Fit. Four points define the low orders; residuals of the four "
        "should be ~0.")
    d.b("4. Find rest from marks: with your anchors, every remaining atlas "
        "line is matched automatically. Fit again.")
    d.b("5. Read the status line: 30+ lines, RMS < 0.1×cdelt → Accept & "
        "Next. That is the whole art; Auto-ID just does steps 2–4 for "
        "you.")
    d.scenario("Auto-ID reports '⚠ low confidence'",
        "Nothing passed the RMS gate. In order: (1) recompute cdelt from "
        "the grating maths above — the status line's tried-range tells "
        "you how far it looked; (2) open the line-list file and confirm "
        "units (Å!) and the right LAMP (HeAr ≠ ThAr); (3) mark 3–4 strong "
        "lines by hand (Add, type λ), Fit, then 'Find rest from marks' — "
        "with anchors the matcher is essentially unbreakable. Accept only "
        "when the RMS line goes green.")
    d.scenario("reidentify loses fibers near one detector edge",
        "The plot's per-fiber RMS spikes at the top rows. Those fibers' "
        "arcs are faint or shifted: raise 'window' 5 → 9 and 'max_shift' "
        "60 → 100 for one pass; if the same fibers also misbehaved in "
        "extraction, the real fix is upstream (aperture placement).")
    d.scenario("dispcor output looks fine but sky lines land 1 px apart "
               "between exposures",
        "That is flexure BETWEEN exposures, not a wavecal error — enable "
        "the flexure stage (it cross-correlates sky lines and nudges each "
        "solution) rather than re-running identify per frame.")
    d.cheat("cdelt = span/Npix · RMS < 0.1×cdelt or don't Accept · "
            "curvature→order+1, one outlier→Delete · anchors beat any "
            "matcher")

    # ---- skysub
    d.h2("III.3  Sky Subtraction (Steps 1–4)")
    d.p("Purpose: the night sky shines in every fiber — continuum plus "
        "bright emission lines — and often varies ACROSS the field "
        "(non-telecentricity). FIBRA models it from the sky fibers in "
        "four accepted steps: zoning, continuum, sky lines, master "
        "background.")
    d.img("win_skysub.png", 172,
          "REAL capture, Step 1 on the SMI fiber map: the object hexagon "
          "and both sky bundles, coloured by NT zone.")
    d.img("win_skysub2.png", 172,
          "REAL capture, Step 2: one zone's sky continuum and its "
          "sigma-clipped fit.")
    d.p("Masking: the step-2 window carries Mask range / Clear masks buttons and a "
        "mask A box (type lo:hi in Angstrom, comma-separate several). Masked ranges "
        "draw grey on steps 2-4 and are excluded from the continuum and sky-line "
        "fits; data there passes through unaltered. The set is stored in skysub.mask "
        "so batch runs apply the same exclusions.")
    d.img("win_skysub3.png", 172,
          "REAL capture, Step 3: a sky line's strength across fibers with "
          "the spatial polynomial.")
    d.good_bad(
        "Step 1: every sky bundle shows ALL zone colours (each zone owns "
        "sky). Step 2: the fit rides the sky continuum between lines. "
        "Step 3: dots (line strengths) scatter around the curve. Final "
        "check in Display: an object-free fiber of the _ss product is "
        "flat noise around zero.",
        "A zone with no sky fibers (it pools all sky — fine, but check "
        "it). Step-2 fit dips into object features → sigma too loose. "
        "Stripes at sky-line cores in the _ss image → spatial order too "
        "low (figure below). A smooth bowl left across the field → too "
        "few zones.")
    d.img("skyline_spatial_bad.png", 158)
    d.img("skyline_spatial.png", 158,
          "The Step-3 knob in pictures: order 1 leaves a systematic "
          "residual → stripes; order 2 follows the field.")
    d.knob([
        ("num zones", "0 (auto)",
         "0 lets the instrument model bin by signed NT radius. Force 1 "
         "for instruments with genuinely uniform sky; 2–6 manually only "
         "when you can SEE a gradient the auto zoning missed."),
        ("split +/- NT", "off",
         "Treat the two DIRECTIONS of non-telecentricity as separate "
         "zones: the count is divided between the negative and positive "
         "side (4 => 2 + 2) with a hard boundary at NT = 0, so no zone "
         "mixes both signs. Turn on when the sky residuals differ "
         "between the two sides of the slit."),
        ("min sky/zone", "3",
         "Zones owning fewer sky fibers pool ALL sky for their continuum. "
         "Raise to 5 if a sparse zone's model looks noisy."),
        ("# sky groups", "0 (auto)",
         "Spatial sky bundles found by friends-of-friends; set manually "
         "only if your map's bundles are unusually close together."),
        ("Polynomial Order (continuum)", "3",
         "Raise 3 → 5 only for smooth waves left BETWEEN sky lines; every "
         "extra order risks eating real object continuum."),
        ("Sigma Clip / Iterations", "3 / 2",
         "Loosen to 4/1 if faint real features vanish from the sky "
         "model; tighten to 2.5/3 if cosmic leftovers pollute it."),
        ("Spatial Polynomial Order", "2",
         "The stripes knob: raise to 3 when sky-line residuals vary "
         "smoothly across fibers (see the figure)."),
    ])
    d.h3("How many zones? The decision tree")
    d.b("Does the instrument model declare non-telecentricity? NO → num "
        "zones 1 and you are done.")
    d.b("YES → leave 0 (auto). The zoning is OBJECT-DRIVEN: the object "
        "fibers' signed NT radii are split into equal-population bands, "
        "and each sky fiber joins the band its own radius falls in — so "
        "zones always mean something for the fibers you care about.")
    d.b("After Re-zone, look at the sky bundles: every bundle should show "
        "every zone colour. A colour missing from ALL bundles → that "
        "zone owns no sky and will pool (fine, but know it).")
    d.b("Manual override (2–6) is for the day you can SEE a gradient the "
        "model does not predict — set it, Re-zone, watch the histogram "
        "panel equalise.")
    d.img("skysub_1d.png", 164, "The payoff, one object fiber.")
    d.scenario("sky-line cores leave ± stripes in the _ss image",
        "Spatial order 2 → 3, Execute Line Subtraction again. If ONE "
        "fiber still misbehaves everywhere, it is almost certainly "
        "mis-flagged in the fiber map's sky column — fix the CSV, "
        "re-extract (the map rides with the RSS from extraction).")
    d.scenario("object flux visibly dimmed after skysub",
        "Your object fills the bundle and leaked into 'sky' fibers, or "
        "the continuum order chased object features. Check the sky "
        "bundles really are on blank sky; if not, reduce with sky "
        "fibers = No and subtract a scaled offset-sky exposure instead.")
    d.scenario("a smooth brightness bowl survives across the field",
        "Classic NT with too few zones: set num zones 0 (auto), confirm "
        "each bundle spans all zone colours, redo steps 2–4. One global "
        "sky can never remove a field-dependent background.")
    d.cheat("zones auto · continuum order 3 (waves→5) · stripes→spatial "
            "2→3 · one bad fiber→check the CSV's sky flag")

    # ---- flatnorm
    d.h2("III.4  Flat-Field Normalization")
    d.img("win_flatnorm.png", 172,
          "REAL capture: one fiber's flat spectrum with its smooth model.")
    d.img("flatnorm_ripple.png", 176)
    d.p("Purpose: divide each fiber's flat by a smooth model of ITSELF so "
        "only pixel/fiber response remains. The single knob is model "
        "stiffness, and the figure above is the whole story: the model "
        "must follow the LAMP COLOUR but must NOT follow the fringes — "
        "the fringes are exactly what you want the flat to keep, so they "
        "divide out of the science.")
    d.h3("Edge fibers and the smooth illumination model")
    d.p("A strong centre-to-edge throughput gradient makes the classic "
        "correction noisy exactly where the signal is weakest: dividing by "
        "a per-fiber, per-pixel measurement adds the correction's own "
        "noise (sigma_t/t) on top of the science's photon noise, and it is "
        "the edge fibers that pay. Set 'illum.model: smooth' (with "
        "'illum.flat_path') and the correction becomes a fitted, factorised "
        "surface t = a_f * g(lambda) * V(slit, lambda): a per-fiber gray "
        "factor, a shared spectral shape, and a low-order Chebyshev "
        "vignetting surface. Every component averages thousands of pixels, "
        "so the correction's measurement noise collapses while the true "
        "gradient is preserved — and the residual scatter is propagated "
        "into the variance, so downstream inverse-variance weighting "
        "de-weights edge fibers honestly. 'illum.min_throughput' FLAGS "
        "hopeless fibers instead of boosting them; 'illum.shrinkage' "
        "switches to the Wiener form t/(t^2+sigma_t^2) (bounded variance, "
        "small book-kept bias); 'illum.gray_from_sky' refines the per-fiber "
        "gray factors from the brightest sky lines of each science frame, "
        "with no extra calibration exposure.")
    d.knob([
        ("Model Order / Knots", "3–5",
         "If the science-divided-by-flat view shows the broad lamp shape "
         "→ raise by 1–2. If it shows periodic ripples appearing → you "
         "went too far, lower it. Check 2–3 fibers across the detector, "
         "then Apply to All."),
    ])
    d.cheat("model = colour, not fringes · judge on science/flat, not on "
            "the flat itself")

    # ---- cosrem
    d.h2("III.5  Cosmic Ray Removal")
    d.img("cosmic_real.png", 178,
          "REAL run of clean_lacosmic on the synthetic science frame: "
          "hits gone, fibers untouched, the mask counting replacements.")
    d.knob([
        ("Option 1 detection sigma", "4.5",
         "Raise to 6 if bright emission-line CORES appear in the mask "
         "(being eaten); lower to 4 if obvious hits survive. Judge on "
         "the mask panel, not the cleaned image."),
        ("Option 1 iterations", "2–4",
         "More passes catch halo pixels around big hits."),
        ("Option 2 (temporal) threshold", "5σ vs the median",
         "Needs ≥3 exposures of the SAME pointing. Prefer it whenever "
         "you have them — it cannot mistake a narrow line for a hit."),
    ])
    d.scenario("the mask lights up along every bright fiber",
        "Gain/read-noise are wrong so the noise model is too optimistic: "
        "set detproc's real gain (e-/ADU) and read noise first — cosrem "
        "inherits its statistics from there.")
    d.cheat("judge the MASK · sigma 4.5, up for eaten lines, down for "
            "survivors · 3+ repeats → temporal")

    # ---- stdcor + fluxcal
    d.h2("III.6  Standard-Star Correction & Flux Calibration")
    d.img("win_stdcor.png", 170,
          "REAL capture: the standard's light across fibers and the "
          "profile-based re-extraction.")
    d.p("stdcor first: a star's light lands on MANY fibers; the window "
        "fits its radial profile per wavelength bin and re-extracts one "
        "clean 1-D spectrum within radius × alpha. Watch the growth "
        "curve: it must flatten before the radius edge.")
    d.knob([
        ("radius × alpha", "3",
         "Growth curve still rising at the edge → 4 (flux was missing). "
         "Neighbouring object contaminating → 2.5."),
        ("n_bins", "20",
         "More bins follow a wavelength-dependent PSF; fewer are steadier "
         "for faint standards."),
    ])
    d.img("win_fluxcal.png", 172,
          "REAL capture of the sensitivity-function tuner.")
    d.img("win_fluxcal_cat.png", 172,
          "Its companion Catalog & Observation window — Tier-0's panels: "
          "observed F_nu (raw + extinction-corrected), catalog F_lambda, and "
          "catalog F_nu (log), sampled band points in red.")
    d.img("sensfunc.png", 164)
    d.p("fluxcal compares the standard's counts, integrated in catalogue "
        "bandpasses, with its published magnitudes; the ratio versus "
        "wavelength is the SENSITIVITY FUNCTION. It must be SMOOTH — "
        "atmospheric telluric bands will try to drag it down and must be "
        "rejected, not fitted.")
    d.knob([
        ("order / func", "4–6, spline3",
         "Raise order only if the smooth residual trend demands it; "
         "wiggles synchronised with telluric bands mean rejection, not "
         "order, is the fix."),
        ("loRej / hiRej / nIter", "2 / 3 / 3",
         "Asymmetric ON PURPOSE: absorption pulls points DOWN, so clip "
         "harder below. More iterations = more decisive rejection."),
        ("Band Å", "50",
         "Wider bands average over noise but blur sharp sensitivity "
         "features; 30–80 is the sane range."),
        ("Tel m", "your aperture",
         "Only scales the absolute flux level; get it right once."),
    ])
    d.scenario("sensitivity shows a step at ~6300 or ~7600 Å",
        "The fit followed a telluric band. Raise nIter 3 → 5 so "
        "rejection wins, or widen Band Å past the feature; the shaded "
        "points must sit OUTSIDE the final fit.")
    d.cheat("growth curve must flatten · sensfunc smooth or nothing · "
            "clip low harder than high")

    # ---- cube page knobs
    d.h2("III.7  Cube Construction (the Parameters-page knobs)")
    d.img("kernel.png", 128)
    d.knob([
        ("out_arcsec_per_pixel", "≈ seeing / 2",
         "Spaxel size. 0.7″ seeing → 0.3–0.4″ spaxels. Halving it "
         "quadruples spaxel count (and cube size) for little gain below "
         "the seeing."),
        ("gaussian_sigma_arcsec", "≈ 0.5–0.7 × fiber core radius",
         "Kernel width: smaller = sharper but gappier between fibers; "
         "larger = smoother but blurrier. Change in 0.1″ steps."),
        ("rlim_arcsec", "≈ 2–3 × sigma",
         "Truncation radius. Too small leaves faint grid-shaped holes; "
         "beyond 3σ only costs time."),
        ("method", "gaussian",
         "'drizzle' gives exact area weights for photometry on square "
         "pixels; gaussian is the default and required for hexagons."),
        ("pixel_shape", "rectangle",
         "'hexagon' places spaxels on a true hex lattice (flat-to-flat = "
         "the pixel size, rows √3/2 closer, odd rows staggered). Real "
         "comparison below."),
        ("objects_only / x_min…y_max", "true / auto",
         "Sky fibers are excluded by default; explicit limits pin the "
         "extent exactly (fibers outside are dropped, with a note)."),
        ("DAR correction", "on above airmass ~1.3",
         "Shifts each wavelength plane to undo atmospheric refraction; "
         "harmless when off at low airmass, essential for blue work high "
         "in airmass."),
    ])
    d.img("hex_vs_rect.png", 168,
          "The SAME synthetic source really cubed onto both lattices.")
    d.img("cube_channels.png", 176,
          "What the Display slider walks through: continuum — Hα core — "
          "continuum.")
    d.img("memory.png", 132)
    d.p("Memory is a solved problem: footprints are precomputed and the "
        "accumulation streams over wavelength chunks, so the peak stays "
        "near the size of the output cube itself (measured above). The "
        "'Estimate cube time…' button reports BOTH the ETA and that peak "
        "before you commit; if the peak alarms you, objects_only plus "
        "explicit x/y limits shrink the grid dramatically.")
    d.h3("Worked example: what the ETA button computes")
    d.code("field 22 x 22 arcsec, spaxel 0.35 arcsec -> grid 63 x 63 = 3969 spaxels" + chr(10) +
           "4096 channels, float32:" + chr(10) +
           "  output cube     3969 x 4096 x 4 B x 3 planes (flux/ivar/weight)" + chr(10) +
           "                  = 0.20 GiB" + chr(10) +
           "  footprints      327 fibers x (2*rlim/spaxel)^2 px  = a few MB" + chr(10) +
           "  chunk buffers   capped near 256 MB by design" + chr(10) +
           "  reported peak   about 0.5 GiB    # what the button prints" + chr(10) +
           "halve the spaxel (0.35 -> 0.175): spaxels x4, peak x4 -> think first")
    d.p("So when the button reports gigabytes you did not expect, the "
        "lever order is: objects_only (default on), explicit x/y limits "
        "around the target, then spaxel size. Each is a header-recorded, "
        "reproducible choice - not a quality compromise hidden in code.")
    d.cheat("spaxel ≈ seeing/2 · σ ≈ 0.6×core radius · rlim ≈ 2.5σ · "
            "hexagon needs gaussian · ETA button before big builds")

    # ------------------------------------------------------------ Part IV
    d.h1("Part IV — The four flows, end to end")
    d.h2("IV.1  Standard flow: calibrations, once per night")
    d.code("fibra masters night.yaml --type bias --update-config\n"
           "fibra masters night.yaml --type dark --update-config   # if needed\n"
           "fibra masters night.yaml --type flat --scale mean --update-config\n"
           "fibra masters night.yaml --type arc  --update-config")
    d.b("median stacking is cosmic-ray-proof; --scale mean equalises flat "
        "levels before combining; --reject sigclip trims fliers on mean "
        "stacks; --update-config writes each master's path into the right "
        "field so the GUI simply finds them.")
    d.b("Checkpoint: open master_flat.fits in Display — every fiber "
        "bright, none saturated, no cosmic residue.")
    d.b("Then the STANDARD STAR: on the Project tab create a 'standard' "
        "Target (same calibrations, the star as input), run the chain "
        "through skysub, tune stdcor + fluxcal in their windows, Accept. "
        "The sensitivity function now serves every science frame.")
    d.h2("IV.2  Science flow: every object frame")
    d.b("Targets back to 'science'; All stages; sample 1; Run; inspect "
        "_ss and the cube in Display (checkpoint: sky lines gone, Hα "
        "where you expect it); clear sample; Run the night.")
    d.b("Each exposure gets its OWN cube — combining is a choice, below, "
        "never forced.")
    d.h2("IV.3  Combine flow: dithered exposures into one deep frame")
    d.img("dither.png", 148)
    d.img("offsets_sign.png", 150)
    d.b("Parameters ▸ Frame Combination ▸ Combine dithered frames…: the "
        "dialog DETECTS the reduced frames (most-reduced product per "
        "frame, telluric first). Select any number; Add files… fetches "
        "strays.")
    d.b("Offsets table: one x / y / scale row per frame, prefilled from "
        "any '*offset*' file found in the folder; whatever you type is "
        "written back to combine_offsets.txt for reproducibility. The "
        "sign rule is the figure above: the offset is what is ADDED to "
        "that frame's fiber positions to align it with the first.")
    d.b("Registration 'auto' instead: background-subtracted white-light "
        "centroids give offsets and relative flux scales — good when the "
        "target is compact and bright; distrust it for diffuse fields.")
    d.b("Mismatched wavelength coverage is harmonised automatically: "
        "every frame is trimmed to the common λ range; only when the "
        "SAMPLINGS differ inside the overlap is anything resampled (onto "
        "the first frame's grid, with a note that interpolated variances "
        "are approximate). WAVETRIM in the header records it; fully "
        "disjoint ranges are refused with the two ranges printed.")
    d.b("Output: combined_rss.fits ONLY (NCOMBINE in the header). Then "
        "Cube Construction ▸ Build cube(s) from RSS… lists it FIRST — "
        "select it (plus any individual frames) and one cube is built "
        "per selection. Re-cube the same combined frame with different "
        "spaxels any time without re-registering.")
    d.h2("IV.4  Masters flow details (the fibra masters options)")
    d.kv("--method median|mean|sum", "median for bias/dark/arc (CR-proof); "
         "mean+rejection for flats when you have many.")
    d.kv("--reject sigclip", "per-pixel sigma clipping before the mean.")
    d.kv("--scale mean|median|exposure", "equalise frame levels first — "
         "'exposure' for darks of mixed lengths.")
    d.kv("--detproc", "run overscan/bias/trim on each frame BEFORE "
         "combining (use when combining raw frames).")
    d.h2("IV.5  Display flow: measuring things by hand")
    d.img("display_cube.png", 166,
          "REAL capture: cube white-light, a clicked spaxel's spectrum, "
          "and a Gaussian fitted between two clicked points.")
    d.b("Open the cube → white light. Slider to scrub channels (λ "
        "readout from the WCS); 'Brightest channel' jumps to the line.")
    d.b("Click your object's peak spaxel → its spectrum appears below.")
    d.b("Zoom into the line with the toolbar, press Fit line, click just "
        "left and just right of it: dotted markers show your picks, the "
        "dashed model overlays, and centre / FWHM / peak / flux / EW "
        "print in the panel and the Log (EW negative = emission).")
    d.b("Practice exercise: fit Hα in your cube; FWHM should be ≈ the "
        "instrument resolution for unresolved gas (a few Å) — much "
        "wider means blending or kinematics; note the centre and compute "
        "the velocity: v ≈ c × (λ − 6562.8)/6562.8.")
    d.h2("IV.6  The same night, command line only")
    d.p("Every GUI action has a terminal twin and both read the SAME "
        "YAML, so you can mix freely: set up on a laptop GUI, run the "
        "batch over ssh, inspect back in the GUI (Status > Refresh sees "
        "CLI-made products). The whole annotated night again, as a "
        "terminal session:")
    d.h3("Setup and masters")
    d.code("$ fibra init n1234.yaml --instrument SMI" + chr(10) +
           "$ nano n1234.yaml          # paths: input / output / fibermap" + chr(10) +
           "$ fibra setup n1234.yaml   # = Detect frame types (writes manifest)" + chr(10) +
           "$ fibra masters n1234.yaml --type bias --update-config" + chr(10) +
           "$ fibra masters n1234.yaml --type flat --scale mean --update-config" + chr(10) +
           "$ fibra masters n1234.yaml --type arc  --update-config")
    d.h3("Standard star and the two tuners")
    d.code("$ fibra run  n1234.yaml --sample 1     # one frame through the chain" + chr(10) +
           "$ fibra tune stdcor  n1234.yaml        # the exact window Preview opens" + chr(10) +
           "$ fibra tune fluxcal n1234.yaml        # Accept writes back to the YAML")
    d.h3("The science batch, and the three run modes")
    d.code("$ fibra run n1234.yaml                 # full chain, every frame" + chr(10) +
           "$ fibra run n1234.yaml --reuse         # resume: finished stages skip" + chr(10) +
           "$ fibra run n1234.yaml --only skysub --force   # redo ONE stage" + chr(10) +
           "$ fibra run n1234.yaml --from skysub   # redo from skysub onward")
    d.b("--only / --from seed each frame from its NEAREST valid product "
        "and the log names every stage that was skipped over; asking for "
        "a late stage in an empty folder is refused with the same "
        "message.")
    d.b("--stage a,b,c runs an explicit comma-separated subset, in "
        "pipeline order, exactly like ticking those boxes in the GUI.")
    d.h3("Cubes (and where combine lives)")
    d.code("$ fibra cube n1234.yaml out/combined_rss.fits out/n0042_tell.fits" + chr(10) +
           "cube <- combined_rss.fits -> combined_rss_cube.fits" + chr(10) +
           "cube <- n0042_tell.fits   -> n0042_tell_cube.fits")
    d.b("Any number of RSS paths in one call: one cube per input, all "
        "with the current cube parameters — combined_rss.fits is just a "
        "normal input here.")
    d.b("Frame COMBINATION itself is dialog-driven by design (the "
        "offsets table wants eyes on it); the dialog writes "
        "combine_offsets.txt, so the choice is fully reproducible and "
        "re-runnable from the file.")

    # ------------------------------------------------------------ Part V
    d.h1("Part V — How each script actually works")
    d.p("One honest passage per stage — inputs, algorithm, outputs, and "
        "its characteristic failure modes — enough to reason about any "
        "log line. The same algorithm texts live in the Help tab beside "
        "every parameter.")
    from fibra import helpsys
    extras = {
        "detproc": ("raw frame + masters", "_proc.fits (e-, VAR born, canonical layout)",
                    ["wrong gain/read-noise poisons every later sigma",
                     "overscan region misconfigured → level offsets"]),
        "cosrem": ("_proc (or repeats)", "_cr.fits + mask",
                   ["sigma too low eats emission-line cores",
                    "temporal mode with moving target flags the object"]),
        "extract": ("_cr + flat", "_rss.fits (fibers × λpix)",
                    ["lost fibers = threshold/nsum", "traces offset on the science = traceflex",
                     "cross-talk = apertures too wide"]),
        "traceflex": ("_cr + flat + profile model", "_tflex.fits (decision in header) + _tracereg.csv",
                      ["no sky lines (short exposure) → offset not measured",
                       "widths flagged = defocus; exclude the fiber or shrink its aperture"]),
        "wavecal": ("arc RSS + line list", "solution + _wcal.fits",
                    ["low confidence = cdelt/list mismatch",
                     "edge fibers lost in reidentify = window/max_shift"]),
        "flatnorm": ("flat RSS", "normalised flat (+ applied → _ff.fits)",
                     ["ripples in science/flat = model followed fringes"]),
        "flexure": ("_ff + sky lines", "_flex.fits (updated λ)",
                    ["no strong sky lines in range → stage reports and skips"]),
        "skysub": ("_flex + fiber map", "_ss.fits",
                   ["stripes = spatial order", "bowl = zoning",
                    "dimmed object = sky fibers see the object"]),
        "stdcor": ("standard's _ss", "std 1-D spectrum",
                   ["growth curve not flat = radius too small"]),
        "fluxcal": ("std 1-D + catalogue", "sensfunc (+ _fluxcal.fits)",
                    ["steps at telluric bands = rejection lost"]),
        "telluric": ("_fluxcal + template", "_tell.fits",
                     ["over-correction outside the bands = template scaled "
                      "against the wrong airmass"]),
        "cube": ("any reduced RSS", "<rss>_cube.fits + WCS",
                 ["holes = rlim too small", "blur = sigma too large",
                  "huge memory estimate = use limits/objects_only"]),
        "combine": ("2+ reduced RSS + offsets", "combined_rss.fits",
                    ["disjoint λ ranges are refused",
                     "auto registration on diffuse fields drifts"]),
        "illum": ("twilight/sky RSS", "illumination correction",
                  ["applying a stale illum after refibering the bench"]),
        "qa": ("every product", "qa_report.json",
               ["an outlier is a flag to LOOK, not proof of failure"]),
    }
    order = ["detproc", "cosrem", "traceflex", "extract", "wavecal", "flatnorm", "flexure",
             "skysub", "stdcor", "fluxcal", "telluric", "cube", "combine",
             "illum", "qa"]
    for k in order:
        if k not in helpsys.ALGO:
            continue
        d.h3(k)
        if k in extras:
            i, o, fails = extras[k]
            d.set_font("dv", "", 8.6)
            d.multi_cell(0, 4.4, f"input: {i}    →    output: {o}")
            d.ln(0.5)
        d.p(helpsys.ALGO[k])
        for f in extras.get(k, (None, None, []))[2]:
            d.b("failure mode: " + f)
    d.h2("V.15  The variance ledger (how errors travel)")
    d.p("Every product carries IVAR (inverse variance) beside FLUX, and "
        "it is treated as seriously as the flux itself. The ledger "
        "opens in detproc: var = read_noise squared + counts in "
        "electrons (Poisson) — which is exactly why the gain must be "
        "right there and only there. From then on every stage "
        "transforms flux and variance TOGETHER:")
    d.kv("extract", "aperture sums add variances (optimal extraction "
         "adds weight-squared times variance); a masked pixel "
         "contributes nothing rather than a guess.")
    d.kv("flatnorm", "dividing by the normalised flat scales variance "
         "by 1/flat squared; the master flat itself adds negligible "
         "noise if built from several frames (Part I.4).")
    d.kv("wavecal / dispcor (and combine resampling)",
         "flux-conserving rebinning mixes neighbouring pixels, so "
         "rebinned variances are approximate and slightly optimistic, "
         "and adjacent pixels become correlated. FIBRA says so in the "
         "log whenever it resamples (and stamps WAVETRIM when combine "
         "harmonises grids).")
    d.kv("skysub", "subtracting the sky model adds the model's own "
         "(small, pooled-fiber) variance to every object fiber.")
    d.kv("fluxcal / telluric", "multiplying by a calibration curve "
         "scales variance by the curve squared — S/N is untouched, "
         "units change.")
    d.kv("cube", "spaxels are inverse-variance weighted sums over "
         "overlapping fibers; the cube's IVAR plane is the honest "
         "per-spaxel answer, already accounting for how many fibers "
         "landed there.")
    d.p("Practical reading: S/N = FLUX times the square root of IVAR — "
        "that is precisely the number the QA tab medians. And when the "
        "log warns that interpolated variances are approximate, trust "
        "absolute error bars but be gentle with chi-squared fits across "
        "resampled pixels: their errors are mildly correlated.")
    d.h2("V.16  One pipeline, any instrument (the canonical layout)")
    d.p("The whole chain relies on exactly ONE geometric promise, made "
        "by detproc: after it, dispersion runs along x and fibers stack "
        "along y, whatever the raw frame looked like. Everything the "
        "pipeline must know about a specific instrument lives in two "
        "data files, not in code:")
    d.kv("instruments/<name>.yaml", "raw orientation (how to rotate/"
         "flip into the canonical layout), overscan geometry, default "
         "gain and read noise, the plate scale, and the "
         "non-telecentricity model skysub's auto-zoning uses.")
    d.kv("the fiber map CSV", "one row per fiber: trace number, x and y "
         "on the sky in arcsec, the sky flag, and the core diameter "
         "the cube kernel needs.")
    d.p("Adding an instrument therefore means writing those two files "
        "and nothing else — every stage, window and this guide apply "
        "unchanged. It is also why a WRONG fiber map fails so loudly: "
        "the geometry is data, and the data disagreed (see the "
        "scenario in Part VI).")
    d.h2("V.17  Provenance, caching and seeding")
    d.p("Every product is stamped with FIBRKEY — a fingerprint of the "
        "parameters that made it. 'reuse cached' compares fingerprints, "
        "so changing one skysub knob invalidates _ss and later, not the "
        "extraction. Running '--only cube' (or ticking only late stages) "
        "SEEDS each frame from its nearest existing product and the log "
        "says exactly which stages were skipped over; asking for a late "
        "stage in an empty folder is refused with that same message.")
    d.h2("V.18  The cube's memory design and its WCS")
    d.p("Older gridders materialised fibers × channels × spaxels at once. "
        "FIBRA computes each fiber's small kernel footprint ONCE, then "
        "streams flux/weight/ivar accumulation over wavelength chunks "
        "sized to ~256 MB — the measured difference on a full night is "
        "the bar chart in III.7. Every cube gets a full 3-axis WCS "
        "(CTYPE3=AWAV, CRVAL3/CDELT3/CRPIX3) so ds9's slider reads Å; "
        "hexagonal cubes additionally record PIXSHAPE and HEXROWP, and a "
        "header comment states the one honest WCS limitation: the "
        "odd-row half-pixel stagger cannot be expressed in a linear WCS, "
        "so celestial coordinates refer to even-row centres.")

    # ------------------------------------------------------------ Part VI
    d.h1("Part VI — Real-world scenarios, end to end")
    for t, b_ in [
        ("first night ever, unknown instrument",
         "Project: New config, three paths, Detect frame types (fix rows, "
         "Save manifest). Stages: All. Parameters: set ONLY wavecal.cdelt "
         "= span/columns. Run sample 1; fix what the Log names (usually "
         "the line-list path or units); clear sample; run; open a cube in "
         "Display. Under an hour, believably."),
        ("Auto-ID low confidence at 2 a.m.",
         "Do not accept. cdelt from the grating maths; line-list units "
         "and lamp species; then 3 hand anchors + 'Find rest from marks'. "
         "The status line's tried-range tells you how far off you were."),
        ("sky residual stripes at line cores",
         "Step 3 spatial order 2 → 3, Execute again. Persisting on ONE "
         "fiber → the map's sky flag is wrong for it; fix CSV, "
         "re-extract."),
        ("smooth bowl across the field after skysub",
         "num zones 0 (auto); every bundle must span all zone colours; "
         "redo steps 2–4. One global sky cannot remove NT."),
        ("standard's sensitivity has a step at 6300 Å",
         "Telluric band got fitted: nIter 3 → 5 (or widen Band Å past "
         "it); shaded points must end OUTSIDE the fit."),
        ("cube channel slider shows numbers, not Å, in ds9",
         "Old or foreign cube. Rebuild in seconds: Build cube(s) from "
         "RSS… → pick the _ss/_tell product. Check ds9's coordinate menu "
         "is on WCS."),
        ("combined frame missing from the cube picker",
         "The picker lists the folder when it OPENS. Combine first, wait "
         "for 'combined RSS -> …' in the Log, reopen the picker — it is "
         "first. Still absent → combine and cube point at different "
         "output folders."),
        ("combine refuses: wavelength ranges do not overlap",
         "The message prints both ranges — usually one frame was reduced "
         "with a different dispcor window. Re-dispcor that frame onto "
         "the night's grid, or drop it."),
        ("'hexagonal output pixels need method: gaussian'",
         "Exactly what it says: drizzle integrates over square cells. "
         "Either pixel_shape rectangle + drizzle, or hexagon + gaussian."),
        ("cube ETA reports a scary peak memory",
         "objects_only true (default) plus explicit x/y limits around "
         "your target shrink the grid; spaxel 0.5″ → 1.0″ for a "
         "quick-look divides everything by 4. Re-press Estimate."),
        ("run refuses: cannot start at cube (no earlier product)",
         "--only cube in an empty folder. Run the chain (or through "
         "skysub) once; then '--only cube' rebuilds cubes alone in "
         "seconds, seeded from _ss."),
        ("QA flags one frame OUTLIER",
         "Open its _ss in Display next to a sibling. Half the median → "
         "clouds (keep or drop, your call); sky lines doubled → flexure "
         "drifted, enable the flexure stage; looks identical → the "
         "z-score caught a boring statistical straggler; move on."),
        ("Preview button does nothing",
         "Look at the Log: '! busy: a task is already running — the "
         "Extraction preview is locked …'. Something (a run, another "
         "preview, an ETA) holds the one-task gate; wait or close it."),
        ("everything ran but Hα is 40 km/s off",
         "Fit the line in Display, compute v = c·Δλ/λ. A constant "
         "offset for all fibers → arc taken far from the science: "
         "enable flexure. Fiber-dependent → reidentify with mode "
         "'refit' (not 'shift') and check its per-fiber RMS plot."),
        ("moonlight puts a smooth gradient across the field",
         "Bright-time sky is not flat: scattered moonlight adds a tilt "
         "that radial NT zones only partly describe. Raise num zones "
         "(auto -> 4-6) so the binning follows radius finely, and in "
         "Step 2 keep the continuum order LOW (2-3) so the zones, not "
         "the polynomial, carry the shape. Verify on an object-free "
         "fiber of _ss; a residual tilt of a few counts is normal near "
         "full Moon — schedule faint targets darker."),
        ("the standard star saturated",
         "Tells: a flat-topped core in the stdcor window, a growth "
         "curve that never flattens, MASK set through the star's "
         "centre. Do not calibrate from clipped pixels — the "
         "sensitivity would bias low. Use the short standard exposure "
         "if one exists; otherwise treat tonight's absolute flux scale "
         "as suspect and fix it at the telescope next time (expose "
         "standards to about half full well)."),
        ("wrong fiber map for tonight's plate",
         "Everything runs, yet the cube is scrambled — the object "
         "split into islands, skysub zones nonsensical. The early tell "
         "is in the extract log: fiber count found vs map rows "
         "disagree. Point paths.fibermap at the map matching THIS "
         "bundle, then 'fibra run --from extract --force': the map "
         "rides with the RSS, so everything downstream heals."),
        ("arc and science taken with different detector binning",
         "The frames are different SIZES (see the manifest or any "
         "header), so traces and wavelength solutions cannot be "
         "shared: cdelt differs by the bin factor and apertures land "
         "between rows. Do not paper over it — reduce the two "
         "binnings as separate Targets with their own arcs, and take "
         "arcs in the science binning next run."),
    ]:
        d.scenario(t, b_)

    # ----------------------------------------------------------- Part VII
    d.h1("Part VII — Quick reference")
    d.h2("VII.1  Symptom → first knob")
    for s_, k_ in [
        ("fibers missing from RSS", "extract: nsum 10→30, then threshold 5σ→3σ"),
        ("apertures off the stripes", "extract: step 40→20 / order +1"),
        ("apertures offset on science only", "extract: y shift = the visible px"),
        ("wavecal low confidence", "cdelt = span/Npix; list units; 3 anchors"),
        ("residuals curved", "wavecal: order +1"),
        ("one residual point far off", "wavecal: Delete that line, Fit"),
        ("sky-line stripes", "skysub: spatial order 2→3"),
        ("sky bowl across field", "skysub: num zones 0 (auto)"),
        ("ripples after flat division", "flatnorm: LOWER the model order"),
        ("line cores eaten by cosrem", "sigma 4.5→6 (judge the mask)"),
        ("sensfunc step at telluric", "fluxcal: nIter 3→5 / widen Band Å"),
        ("cube has faint grid holes", "rlim 2σ→3σ"),
        ("cube too blurry", "gaussian sigma −0.1″"),
        ("cube memory too big", "objects_only + x/y limits + bigger spaxel"),
        ("button does nothing", "read the Log: the one-task gate is held"),
    ]:
        d.kv(s_, k_)
    d.h2("VII.2  FAQ")
    for q, a in [
        ("Do I have to use the GUI?", "No — every action has a CLI twin "
         "(Appendix C); the config is shared, so you can mix freely."),
        ("Can I edit the YAML by hand?", "Yes, it is the intended power-"
         "user path; 'Reload from YAML' picks up your edits."),
        ("Are my raw files ever modified?", "Never. Everything is written "
         "as new products in the output folder."),
        ("Can I re-run just one stage?", "Tick only it (or --only stage); "
         "the frame is seeded from the nearest existing product and the "
         "log names what was skipped."),
        ("Why is the combined product an RSS and not a cube?",
         "So you can re-cube it with different spaxels/limits/lattices "
         "instantly, without re-registering; the picker lists it first."),
        ("rectangle or hexagon spaxels?", "Rectangle for compatibility "
         "with most analysis tools; hexagon when you want the lattice to "
         "match the fiber packing (gaussian kernel only; the WCS caveat "
         "in V.18 applies)."),
        ("Does viewing block a run?", "No — Display is read-only and "
         "deliberately outside the one-task gate."),
        ("Where do the numbers in this guide come from?",
         "The typical values are the shipped defaults; the deltas are "
         "the sizes at which each effect becomes visible in the windows "
         "shown; the memory chart is a measurement, labelled as such."),
    ]:
        d.kv("Q: " + q, "A: " + a)
    d.h2("VII.3  The whole pipeline on one page")
    d.code("masters:  fibra masters cfg --type bias/flat/arc --update-config\n"
           "standard: Target 'standard' -> chain to skysub -> stdcor+fluxcal windows\n"
           "science:  All stages -> sample 1 -> inspect _ss -> full run\n"
           "          each frame -> <frame>_cube.fits (AWAV WCS)\n"
           "dithers:  Combine frames (offsets: ADD to align; auto = centroids)\n"
           "          -> combined_rss.fits (WAVETRIM if harmonised)\n"
           "cubes:    Build cube(s) from RSS… (combined first; one per pick)\n"
           "look:     Display -> white light -> slider -> click spaxel -> Fit line\n"
           "rules:    RMS < 0.1*cdelt | spaxel ~ seeing/2 | sigma ~ 0.6*core\n"
           "          judge cosrem on the MASK | sensfunc smooth or nothing\n"
           "          one task at a time; the Log always says why")
    d.h2("VII.4  The numbers card (print me)")
    d.code("wavecal   cdelt = span/Npix      accept only if RMS < 0.1 x cdelt" + chr(10) +
           "          order 3-4 (pattern-driven)   cdsearch 0.1" + chr(10) +
           "extract   step 20-40   nsum 10-30   trace order 3" + chr(10) +
           "          aperture 2.5-3.5 px, tune in 0.5 px steps" + chr(10) +
           "skysub    zones 0=auto   min sky/zone 3   continuum order 3" + chr(10) +
           "          sigma 3 / iters 2      sky-line spatial order 2 -> 3" + chr(10) +
           "flatnorm  model order 3-5: follow lamp COLOUR, never fringes" + chr(10) +
           "cosrem    sigma 4.5 (judge the MASK)   temporal needs >= 3 frames" + chr(10) +
           "stdcor    radius x alpha = 3      n_bins = 20" + chr(10) +
           "fluxcal   order 4-6 spline3   loRej 2 / hiRej 3 / nIter 3   Band 50 A" + chr(10) +
           "cube      spaxel ~ seeing/2   sigma ~ 0.6 x core radius" + chr(10) +
           "          rlim ~ 2.5 x sigma   hexagon -> gaussian only" + chr(10) +
           "combine   offset = what is ADDED to align onto frame 1" + chr(10) +
           "run       sample 1 first | --reuse to resume | --only + seeding" + chr(10) +
           "always    one task at a time | Display never blocks | read the Log")

    # ---------------------------------------------------------- appendices
    d.h1("Appendix A — Every parameter (generated from the code)")
    d.p("Identical to the Help tab's 'stage:' pages; regenerated with the "
        "guide so it cannot go stale.")
    for sec, rows in helpsys.collect_config_parameters().items():
        d.h3(f"section: {sec}")
        for n, t, default, desc in rows:
            d.set_font("dv", "B", 8.6)
            d.multi_cell(0, 4.4, f"{n}  ({t}, default {default})")
            d.set_font("dv", "", 8.6)
            d.set_x(d.l_margin + 5)
            d.multi_cell(0, 4.2, desc)
            d.ln(0.5)

    d.h1("Appendix B — Every button and control (generated from the code)")
    d.p("Harvested from the GUI sources and machine-checked for "
        "completeness; the same text the Help tab shows per topic.")
    pages = helpsys._page_labels()
    titles = dict(helpsys.topics())
    for pg, labels in pages.items():
        if pg == "?" or not labels:
            continue
        d.h3(titles.get(pg, helpsys.WINDOW_TITLES.get(pg, pg)))
        docs = helpsys.CONTROL_DOCS.get(pg, {})
        for lab in labels:
            d.set_font("dv", "B", 8.6)
            d.multi_cell(0, 4.4, lab)
            d.set_font("dv", "", 8.6)
            d.set_x(d.l_margin + 5)
            d.multi_cell(0, 4.2, docs.get(lab, ""))
            d.ln(0.4)

    d.h1("Appendix C — Products and the command line")
    d.code(helpsys.render_page("files"))
    d.code(helpsys.render_page("cli"))

    return d


if __name__ == "__main__":
    # three passes so the Contents page's own length is accounted for:
    # pass 1 records headings without a TOC; pass 2 inserts the TOC (shifting
    # everything by however many pages it takes) and records the TRUE numbers;
    # pass 3 prints those. Stability is asserted, so a TOC that ever grows
    # onto a second page still converges.
    p1 = build()
    p2 = build(toc=p1.toc_out)
    p3 = build(toc=p2.toc_out)
    assert [e[2] for e in p3.toc_out] == [e[2] for e in p2.toc_out],         "TOC page numbers did not converge"
    p3.output(OUT)
    print("wrote", OUT, f"({len(p3.toc_out)} TOC entries)")
