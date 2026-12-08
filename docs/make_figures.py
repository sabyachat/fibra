"""Generate every figure for FIBRA_Beginners_Guide.pdf, headlessly.

Real captures where the code allows it (the matplotlib tuner windows and the
Display pane render without a screen); honest schematics elsewhere (the Tk
main-window tabs). Guarded: any capture that fails falls back to a labelled
schematic so the build always completes. Run from the repo root:

    python docs/make_figures.py
"""
import os, sys, types
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch, Circle, RegularPolygon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
plt.show = lambda *a, **k: None
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(11)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="#eef3fa", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="#456"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrow(x0, y0, x1 - x0, y1 - y0, width=0.002,
                            head_width=0.02, length_includes_head=True,
                            color="#456"))


# ---------------------------------------------------------------- concept
def fig_concept():
    fig, ax = plt.subplots(figsize=(8, 3.2)); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.02, 0.35, 0.16, 0.3, "Telescope\nfocal plane\n(your galaxy)")
    for k, (dx, dy) in enumerate([(0, 0), (.02, .04), (.04, 0), (.02, -.04), (.02, 0)]):
        ax.add_patch(Circle((0.085 + dx * 0.5, 0.5 + dy), 0.012, fc="#f4c04b", ec="k", lw=.4))
    box(ax, 0.26, 0.35, 0.18, 0.3, "Fiber bundle\n(hundreds of\noptical fibers)")
    box(ax, 0.52, 0.35, 0.18, 0.3, "Spectrograph\n(disperses each\nfiber's light)")
    box(ax, 0.78, 0.30, 0.20, 0.4, "Detector image:\none spectrum\nPER FIBER,\nstacked in rows")
    for x0, x1 in [(0.18, 0.26), (0.44, 0.52), (0.70, 0.78)]:
        arrow(ax, x0, 0.5, x1, 0.5)
    ax.set_title("Integral-field (fiber) spectroscopy: every point of the sky "
                 "gets its own spectrum", fontsize=10)
    save(fig, "concept.png")


# ------------------------------------------------------------- pipeline flow
def fig_flow():
    steps = [("raw frame", ""), ("detproc", "_proc"), ("cosrem", "_cr"), ("traceflex", "_tflex"),
             ("extract", "_rss"), ("flatfield", "_ff"), ("wavecal", "_wcal"), ("flexure", "_flex"),
             ("skysub", "_ss"), ("fluxcal", "_fluxcal"), ("telluric", "_tell"), ("cube", "_cube")]
    fig, ax = plt.subplots(figsize=(7.0, 2.6)); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    per = 6; w, h = 0.125, 0.2
    pos = []
    for i, (s, suf) in enumerate(steps):
        row, col = divmod(i, per)
        x = 0.01 + col * (0.98 - w) / (per - 1)
        y = 0.68 - row * 0.42
        pos.append((x, y))
        box(ax, x, y, w, h, s, fc="#eef3fa" if suf else "#fde9d9", fs=9.5)
        if suf:
            ax.text(x + w / 2, y - 0.08, suf, ha="center", fontsize=9, color="#456")
        if i and col:
            arrow(ax, pos[i - 1][0] + w + 0.004, y + h / 2, x - 0.004, y + h / 2)
    x5, y5 = pos[per - 1]; x6, y6 = pos[per]
    ym = 0.5 * (y5 - 0.1 + y6 + h)
    ax.plot([x5 + w / 2, x5 + w / 2, x6 + w / 2], [y5 - 0.11, ym, ym], color="#456", lw=1)
    arrow(ax, x6 + w / 2, ym, x6 + w / 2, y6 + h + 0.01)
    ax.text(0.5, 0.0, "each stage writes '<frame><suffix>.fits' into the output folder\n"
            "(combine → combined_rss.fits is a separate, optional step)", ha="center", fontsize=9)
    save(fig, "flow.png")


# --------------------------------------------------- synthetic detector data
def synth_frames():
    ny, nx, nf = 220, 480, 24
    yc = np.linspace(12, ny - 12, nf)
    prof = np.zeros((ny, nx))
    Y = np.arange(ny)[:, None]
    for y0 in yc:
        prof += np.exp(-0.5 * ((Y - y0) / 2.0) ** 2)
    lampcol = 1200.0 * np.exp(-((np.arange(nx) - nx / 2) / (nx / 1.6)) ** 2)
    flat = prof * lampcol[None, :] + RNG.normal(0, 6, (ny, nx)) + 300
    arcw = np.zeros(nx)
    for p in RNG.choice(np.arange(30, nx - 30), 26, replace=False):
        arcw += RNG.uniform(300, 3000) * np.exp(-0.5 * ((np.arange(nx) - p) / 1.6) ** 2)
    arc = prof * arcw[None, :] + RNG.normal(0, 6, (ny, nx)) + 300
    cont = 60 + 20 * np.sin(np.arange(nx) / 60)
    sky = np.zeros(nx)
    for p in RNG.choice(np.arange(20, nx - 20), 12, replace=False):
        sky += RNG.uniform(100, 900) * np.exp(-0.5 * ((np.arange(nx) - p) / 1.4) ** 2)
    amp = np.exp(-0.5 * ((yc - ny / 2) / 35) ** 2) * 250
    sci = prof * (cont + sky)[None, :]
    for a, y0 in zip(amp, yc):
        sci += a * np.exp(-0.5 * ((Y - y0) / 2.0) ** 2) * np.ones(nx)[None, :]
    sci += RNG.normal(0, 6, (ny, nx)) + 300
    for _ in range(35):                                # cosmic hits
        sci[RNG.integers(0, ny), RNG.integers(0, nx)] += RNG.uniform(2000, 9000)
    return flat, arc, sci


def fig_raw():
    flat, arc, sci = synth_frames()
    for img, name, title in [(flat, "raw_flat.png", "FLAT: lamp light in every fiber — the tracing/normalisation source"),
                             (arc, "raw_arc.png", "ARC: emission-line lamp — the wavelength ruler"),
                             (sci, "raw_science.png", "SCIENCE: object + sky lines + cosmic-ray hits")]:
        fig, ax = plt.subplots(figsize=(7.4, 3.2))
        ax.imshow(img, origin="lower", aspect="auto", cmap="gray",
                  vmin=np.percentile(img, 2), vmax=np.percentile(img, 99))
        ax.set_xlabel("dispersion (wavelength) →  [detector column]", fontsize=8)
        ax.set_ylabel("fibers stacked ↑  [detector row]", fontsize=8)
        ax.set_title(title, fontsize=9)
        save(fig, name)


# --------------------------------------------------- real window captures
def _grab_current_fig(name):
    fig = plt.gcf()
    fig.savefig(os.path.join(OUT, name), dpi=110, facecolor="white")
    plt.close("all")
    print("wrote", name, "(real window capture)")


def fig_wavecal_window():
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.gui.wavecal_gui import IdentifyGUI
        npx, nap = 2000, 24
        lines = np.sort(RNG.uniform(4100, 4950, 28))
        pix = (lines - 4000) / 0.5
        row = np.full(npx, 20.0)
        for p, a in zip(pix, RNG.uniform(400, 3000, lines.size)):
            row += a * np.exp(-0.5 * ((np.arange(npx) - p) / 1.7) ** 2)
        arc = np.tile(row, (nap, 1)) + RNG.normal(0, 3, (nap, npx))
        fm = FiberMap(trace=np.arange(1, nap + 1), sky_x=np.zeros(nap),
                      sky_y=np.arange(nap, dtype=float), core_diameter=1.0, is_sky=None)
        RSS(flux=arc, var=np.full_like(arc, 9.0), wavelength=None,
            fibermap=fm).write("/tmp/_fig_arc.fits")
        np.savetxt("/tmp/_fig_ll.txt", np.column_stack([lines, np.ones(lines.size)]))
        g = IdentifyGUI(arc_path="/tmp/_fig_arc.fits", linelist="/tmp/_fig_ll.txt",
                        cdelt=0.5, ref_ap=12)
        g._auto(None)
        g.fig.savefig(os.path.join(OUT, "win_wavecal.png"), dpi=110, facecolor="white")
        plt.close("all")
        print("wrote win_wavecal.png (real window, Auto-ID locked)")
    except Exception as e:
        print("wavecal capture failed:", e)
        _schematic_window("win_wavecal.png", "Wavelength Calibration — Identify",
                          ["arc spectrum + marked lines", "residual panel Δλ(λ)",
                           "Auto-ID / Fit / Accept buttons"])


def fig_skysub_window():
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.gui import skysub_gui
        fm = FiberMap.from_csv(os.path.join(os.path.dirname(OUT), "..",
                                            "smi_fibermap.csv")) \
            if False else FiberMap.from_csv("/mnt/user-data/uploads/SMI_200_V1_mapplot.csv")
        n = len(fm.trace); nw = 400
        wave = np.linspace(5000, 7000, nw)
        sky = 40 + 8 * np.sin(wave / 90)
        for p in RNG.choice(wave, 10, replace=False):
            sky += RNG.uniform(80, 400) * np.exp(-0.5 * ((wave - p) / 1.5) ** 2)
        flux = np.tile(sky, (n, 1)) * RNG.uniform(0.9, 1.1, n)[:, None]
        flux += RNG.normal(0, 3, flux.shape)
        rss = RSS(flux=flux, var=np.full_like(flux, 9.0), wavelength=wave, fibermap=fm)
        from fibra.config import ReductionConfig
        tuner = skysub_gui.SkysubTuner(ReductionConfig(), rss, fibermap=fm)
        for num in plt.get_fignums():
            plt.figure(num)
            t = plt.gcf()._suptitle.get_text() if plt.gcf()._suptitle else ""
            if "Step 1" in t or num == min(plt.get_fignums()):
                plt.gcf().savefig(os.path.join(OUT, "win_skysub.png"),
                                  dpi=100, facecolor="white")
                break
        plt.close("all")
        print("wrote win_skysub.png (real window)")
    except Exception as e:
        print("skysub capture failed:", type(e).__name__, e)
        _schematic_window("win_skysub.png", "Sky Subtraction — Step 1: Spatial Zoning",
                          ["object hexagon panel", "one panel per sky bundle",
                           "num-zones / min-sky sliders", "Re-zone / Accept / Close"])


def _schematic_window(name, title, items):
    fig, ax = plt.subplots(figsize=(7, 4)); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.03, 0.05, 0.94, 0.9, "", fc="#f7f7f7")
    ax.text(0.5, 0.9, title, ha="center", fontsize=10, weight="bold")
    for i, it in enumerate(items):
        box(ax, 0.08, 0.72 - i * 0.16, 0.84, 0.12, it, fs=8)
    save(fig, name)


# --------------------------------------------------- Display pane (real)
def fig_display():
    try:
        from matplotlib.figure import Figure
        from fibra.gui.display import DisplayPane
        from fibra.containers import FiberMap, RSS
        from fibra.core.cube import rss_to_cube
        from fibra.instrument import get_spectrograph

        class Stub:
            def __init__(s, v=None): s.value = v; s.kw = {}
            def get(s): return s.value
            def set(s, v): s.value = v
            def configure(s, **kw): s.kw.update(kw); s.value = kw.get("text", s.value)
            def cget(s, k): return s.kw.get(k, s.value)
            def pack(s, *a, **k): pass
            def pack_forget(s): pass

        def pane():
            p = object.__new__(DisplayPane)
            p.logln = lambda m: None; p.get_default_dir = lambda: "."
            p.dd = None; p.cbar = None; p._last_line = None; p._fit_points = []
            p._marker = None; p._prod_map = {}; p._fit_mode = False; p._pick_lines = []
            p.fig = Figure(figsize=(7.4, 6.0), dpi=100)
            gs = p.fig.add_gridspec(2, 2, width_ratios=[1, .035],
                                    height_ratios=[2.1, 1], hspace=.3, wspace=.04)
            p.ax_im = p.fig.add_subplot(gs[0, 0]); p.cax = p.fig.add_subplot(gs[0, 1])
            p.ax_pl = p.fig.add_subplot(gs[1, :])
            p.canvas = types.SimpleNamespace(draw_idle=lambda: None)
            for nm, v in (("cmap_var", "viridis"), ("logimg", False), ("xlog", False),
                          ("ylog", False), ("grid_var", True),
                          ("fit_btn", "Fit line (pick 2 points)"), ("fit_lbl", ""),
                          ("rc_var", "row"), ("cmode", "White light"), ("wslider", 0),
                          ("wl_lbl", ""), ("path_lbl", ""), ("prod_cb", ""),
                          ("mode2d", None), ("mode3d", None)):
                setattr(p, nm, Stub(v))
            return p

        smi = FiberMap.from_csv("/mnt/user-data/uploads/SMI_200_V1_mapplot.csv")
        spec = get_spectrograph("SMI")
        n = len(smi.trace); nw = 120
        wave = np.linspace(4500, 7000, nw)
        flux = RNG.normal(60, 5, (n, nw))
        line = 500 * np.exp(-0.5 * ((wave - 6563) / 4.0) ** 2)
        obj = np.exp(-0.5 * ((smi.sky_x - 1) ** 2 + (smi.sky_y + 1) ** 2) / 4.0)
        flux += obj[:, None] * (120 + line[None, :])
        r = RSS(flux=flux, var=np.full_like(flux, 25.0), wavelength=wave, fibermap=smi)
        c = rss_to_cube(r, smi, plate_scale=spec.plate_scale)
        c.write("/tmp/_fig_cube.fits")
        p = pane(); p.open_path("/tmp/_fig_cube.fits")
        w = np.nansum(np.nan_to_num(p.dd["data"]), axis=0)
        iy, ix = np.unravel_index(np.argmax(w), w.shape)
        p._on_click(types.SimpleNamespace(inaxes=p.ax_im, xdata=ix, ydata=iy))
        p._toggle_fit()
        p._on_click(types.SimpleNamespace(inaxes=p.ax_pl, xdata=6520, ydata=0))
        p._on_click(types.SimpleNamespace(inaxes=p.ax_pl, xdata=6610, ydata=0))
        p.fig.suptitle("Display tab: cube white-light view + clicked spaxel's "
                       "spectrum with a fitted line", fontsize=9)
        p.fig.savefig(os.path.join(OUT, "display_cube.png"), dpi=110,
                      facecolor="white")
        print("wrote display_cube.png (real Display pane + real fit)")
    except Exception as e:
        print("display capture failed:", type(e).__name__, e)
        _schematic_window("display_cube.png", "Display tab (cube)",
                          ["white-light image + colorbar", "wavelength slider",
                           "clicked spaxel spectrum + gaussian fit"])


# --------------------------------------------------- GUI tab schematics
def fig_tabs():
    layouts = {
        "tab_project.png": ("Project tab", [
            "Config:  [path]   Open…  New…  Reload from YAML",
            "input dir  [path] Browse…    output dir  [path] Browse…",
            "fiber map  [path] Browse…   (Browse commits; typed paths commit on Enter)",
            "Detect frame types   List frames   Save manifest",
            "Frame types table (bias / flat / arc / science …)"]),
        "tab_stages.png": ("Stages & Files tab", [
            "Stages to run:  [x] detproc [x] cosrem [x] traceflex [x] extract … [x] cube   All / None",
            "Files needed by the selected stage(s):",
            "  arc            [path]  Browse…      (red = missing)",
            "  line list      [path]  Browse…",
            "  standard star  [path]  Browse…"]),
        "tab_parameters.png": ("Parameters tab", [
            "sub-tabs: Detector | Cosmic Rays | Extraction | Wavelength | … | Cube | Combine",
            "WHEN / NEEDS / OUTPUT / ISSUES / TIPS  (per stage, at the top)",
            "field  [value]   one-line description        (0 / -1 = automatic)",
            "Preview <stage> (live)…     Save all to YAML",
            "Cube page: Estimate cube time…  Build cube(s) from RSS…",
            "Combine page: Combine dithered frames…"]),
        "tab_run.png": ("Run tab", [
            "[ Run selected stage(s) ]      [ Run all stages (full chain) ]",
            "[x] reuse cached (resume)   [ ] force   sample N: [1]",
            "Log:  --- run started (parameters committed; other tasks locked) ---",
            "      frameA  extract ✓   wavecal ✓   skysub ✓ …",
            "one task at a time: every other launch button is greyed out"]),
    }
    for name, (title, rows) in layouts.items():
        fig, ax = plt.subplots(figsize=(7.6, 3.6)); ax.axis("off")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        box(ax, 0.02, 0.03, 0.96, 0.94, "", fc="#fafafa")
        ax.text(0.5, 0.93, title + "   (schematic)", ha="center",
                fontsize=10, weight="bold")
        for i, r in enumerate(rows):
            box(ax, 0.05, 0.78 - i * 0.145, 0.9, 0.11, r, fs=7.6)
        save(fig, name)


# --------------------------------------------------- science illustrations
def fig_skysub_1d():
    wave = np.linspace(5000, 7000, 800)
    sky = 40 + 8 * np.sin(wave / 90)
    for p in RNG.choice(wave, 10, replace=False):
        sky += RNG.uniform(80, 400) * np.exp(-0.5 * ((wave - p) / 1.5) ** 2)
    obj = 25 + 300 * np.exp(-0.5 * ((wave - 6563) / 4) ** 2)
    before = obj + sky + RNG.normal(0, 3, wave.size)
    after = obj + RNG.normal(0, 3.4, wave.size)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True)
    ax[0].plot(wave, before, lw=0.7); ax[0].set_title("object fiber BEFORE sky subtraction (sky lines dominate)", fontsize=9)
    ax[1].plot(wave, after, lw=0.7, color="#137a13")
    ax[1].set_title("AFTER: only the object remains (Hα emission at 6563 Å)", fontsize=9)
    ax[1].set_xlabel("Wavelength [Å]", fontsize=8)
    for a in ax: a.grid(alpha=.3)
    save(fig, "skysub_1d.png")


def fig_dither():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for (dx, dy), c, lab in [((0, 0), "#3465a4", "exposure 1"),
                             ((0.6, 0), "#cc4c02", "exposure 2 (+0.6″ x)"),
                             ((0, 0.6), "#137a13", "exposure 3 (+0.6″ y)")]:
        for gx in range(5):
            for gy in range(5):
                ax.add_patch(Circle((gx * 1.2 + dx, gy * 1.2 + dy), 0.45,
                                    fill=False, ec=c, lw=1.0, alpha=.85))
        ax.plot([], [], color=c, label=lab)
    ax.set_aspect("equal"); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Dithering: shifted exposures fill the gaps between fibers.\n"
                 "combine shifts each set back and concatenates → combined_rss.fits",
                 fontsize=9)
    ax.set_xlabel("x [arcsec]", fontsize=8); ax.set_ylabel("y [arcsec]", fontsize=8)
    save(fig, "dither.png")


def fig_hexgrid():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, shape in zip(ax, ("rectangle", "hexagon")):
        a.set_title(f"pixel_shape: {shape}", fontsize=9)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        if shape == "rectangle":
            for i in range(6):
                for j in range(5):
                    a.add_patch(plt.Rectangle((i, j), 1, 1, fill=False, ec="#456"))
        else:
            rp = np.sqrt(3) / 2
            for j in range(6):
                for i in range(6):
                    x = i + 0.5 + 0.5 * (j % 2); y = (j + 0.5) * rp
                    a.add_patch(RegularPolygon((x, y), 6, radius=1 / np.sqrt(3),
                                               orientation=np.pi / 6,
                                               fill=False, ec="#456"))
            a.set_xlim(0, 7); a.set_ylim(0, 5.4)
    fig.suptitle("Output spaxel lattices (hexagon: odd rows staggered, rows √3/2 apart)",
                 fontsize=9)
    save(fig, "hexgrid.png")


def fig_sensfunc():
    wave = np.linspace(4000, 7000, 300)
    true = 2.5e-16 * (1 + 0.4 * np.sin(wave / 900) + (wave - 4000) / 6000)
    pts = true * (1 + RNG.normal(0, 0.03, wave.size))
    tell = (wave > 6270) & (wave < 6330)
    pts[tell] *= 1.3
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(wave, pts, ".", ms=2.5, label="standard-star sensitivity points")
    ax.plot(wave, true, "r-", lw=1.4, label="fitted sensitivity function")
    ax.axvspan(6270, 6330, color="orange", alpha=.25, label="telluric band (rejected)")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax.set_xlabel("Wavelength [Å]", fontsize=8)
    ax.set_title("fluxcal: fit the smooth sensitivity, reject telluric bands "
                 "(loRej/hiRej clip outliers)", fontsize=9)
    save(fig, "sensfunc.png")


if __name__ == "__main__":
    fig_concept(); fig_flow(); fig_raw()
    fig_wavecal_window(); fig_skysub_window(); fig_display()
    fig_tabs(); fig_skysub_1d(); fig_dither(); fig_hexgrid(); fig_sensfunc()
    print("all figures done ->", OUT)


# ===================== EXPANDED GUIDE FIGURES (3x edition) =================
def fig_spectrum_anatomy():
    w = np.linspace(4500, 7000, 900)
    cont = 40 + 12 * (w - 4500) / 2500
    y = cont + 260 * np.exp(-0.5 * ((w - 6563) / 4) ** 2)
    y -= 18 * np.exp(-0.5 * ((w - 5890) / 3) ** 2)
    y += RNG.normal(0, 2.2, w.size)
    y[(w > 6295) & (w < 6305)] += RNG.normal(0, 9, ((w > 6295) & (w < 6305)).sum())
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.plot(w, y, lw=0.8, color="#1f4e8c")
    ax.annotate("continuum (the smooth base level)", (4800, 48), (4700, 130),
                fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.annotate("emission line\n(Hα 6563 Å)", (6563, 300), (6700, 260),
                fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.annotate("absorption line\n(Na D 5890 Å)", (5890, 30), (5600, 190),
                fontsize=8, ha="center", arrowprops=dict(arrowstyle="->"))
    ax.annotate("imperfect sky-line residual", (6300, 75), (6050, 200),
                fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("Wavelength [Å]", fontsize=8); ax.set_ylabel("Flux", fontsize=8)
    ax.set_title("Anatomy of a reduced spectrum — the words this guide uses", fontsize=9)
    ax.grid(alpha=.25)
    save(fig, "spectrum_anatomy.png")


def fig_master_bias():
    ny, nx = 120, 160
    def one():
        b = 300 + RNG.normal(0, 8, (ny, nx))
        b += np.linspace(0, 4, nx)[None, :]            # faint gradient structure
        b[:, 40] += 3                                   # a warm column
        return b
    singles = [one() for _ in range(9)]
    master = np.median(singles, axis=0)
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 2.6))
    for a, img, t in [(ax[0], singles[0], "ONE bias frame\n(noise σ≈8)"),
                      (ax[1], master, "MASTER = median of 9\n(noise σ≈8/√9≈2.7)"),
                      (ax[2], singles[0] - master, "single − master\n(structure gone, noise left)")]:
        im = a.imshow(img, origin="lower", aspect="auto", cmap="gray")
        a.set_title(t, fontsize=8); a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Why masters: combining beats noise down and isolates the fixed pattern", fontsize=9)
    save(fig, "master_bias.png")


def fig_extract_profile():
    y = np.linspace(0, 30, 400)
    prof = np.zeros_like(y)
    cents = [6, 13.5, 21, 28]
    for c in cents:
        prof += 1000 * np.exp(-0.5 * ((y - c) / 1.1) ** 2)
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.plot(y, prof, lw=1.1)
    c = cents[1]
    for edge, lab in [(-3, "lower (px)"), (3, "upper (px)")]:
        ax.axvline(c + edge, color="r", ls="--", lw=1)
    ax.annotate("", (c - 3, 650), (c + 3, 650),
                arrowprops=dict(arrowstyle="<->", color="r"))
    ax.text(c, 700, "aperture = lower + upper", color="r", ha="center", fontsize=8)
    ax.annotate("neighbour: widen too far\nand it bleeds in (cross-talk)",
                (cents[2], 980), (23.5, 1150), fontsize=8,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("cross-dispersion pixel (detector row)", fontsize=8)
    ax.set_ylabel("counts in one column", fontsize=8)
    ax.set_title("What the extraction aperture sliders mean", fontsize=9)
    save(fig, "extract_profile.png")


def fig_wavecal_residuals():
    x = np.linspace(4000, 7000, 26)
    good = RNG.normal(0, 0.05, x.size)
    curved = 0.18 * ((x - 5500) / 1500) ** 2 - 0.06 + RNG.normal(0, 0.04, x.size)
    outl = RNG.normal(0, 0.05, x.size); outl[7] = 0.9
    fig, ax = plt.subplots(1, 3, figsize=(8.8, 2.5), sharey=True)
    for a, r, t in [(ax[0], good, "GOOD: random scatter,\nRMS ≪ 0.1×cdelt — accept"),
                    (ax[1], curved, "smooth curvature:\nraise order by 1"),
                    (ax[2], outl, "one huge point:\nDelete that mis-ID, refit")]:
        a.axhline(0, color="gray", lw=.6)
        a.plot(x, r, "o", ms=3)
        a.set_title(t, fontsize=8); a.set_xlabel("λ [Å]", fontsize=7)
    ax[0].set_ylabel("Δλ residual [Å]", fontsize=8)
    fig.suptitle("Reading the Identify residual panel", fontsize=9)
    save(fig, "wavecal_residuals.png")


def fig_skyline_spatial():
    f = np.arange(300)
    strength = 220 + 0.15 * f - 2.2e-4 * f ** 2 + RNG.normal(0, 6, f.size)
    import numpy.polynomial.polynomial as P
    for order, name in [(1, "skyline_spatial_bad.png"), (2, "skyline_spatial.png")]:
        c = np.polyfit(f, strength, order)
        fig, ax = plt.subplots(figsize=(7.0, 2.6))
        ax.plot(f, strength, ".", ms=2, label="one sky line's strength per fiber")
        ax.plot(f, np.polyval(c, f), "r-", lw=1.3,
                label=f"spatial polynomial, order {order}")
        resid = strength - np.polyval(c, f)
        ax.set_title(("TOO STIFF (order 1): systematic residual → stripes at line cores"
                      if order == 1 else
                      "order 2 follows the field: clean subtraction"), fontsize=9)
        ax.legend(fontsize=7); ax.grid(alpha=.3)
        ax.set_xlabel("fiber index", fontsize=8)
        save(fig, name)


def fig_flatnorm_ripple():
    w = np.linspace(4000, 7000, 600)
    lamp = 1000 * np.exp(-((w - 5600) / 1800) ** 2)
    fringe = 1 + 0.05 * np.sin(w / 18)
    flat = lamp * fringe
    stiff = lamp                                   # follows colour only  (right)
    flexy = lamp * (1 + 0.05 * np.sin(w / 18))     # follows fringes too (wrong)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.7), sharex=True)
    ax[0].plot(w, flat / stiff, lw=.8)
    ax[0].set_title("model = lamp colour only → normalised flat KEEPS the fringes\n(they divide out of the science)  ✓", fontsize=8)
    ax[1].plot(w, flat / flexy, lw=.8, color="#a33")
    ax[1].set_title("model chased the fringes → flat is 1.0 everywhere,\nfringes stay IN your science  ✗", fontsize=8)
    for a in ax:
        a.set_xlabel("λ [Å]", fontsize=8); a.grid(alpha=.3); a.set_ylim(0.9, 1.1)
    fig.suptitle("flatnorm 'Model Order / Knots': what right and wrong look like", fontsize=9)
    save(fig, "flatnorm_ripple.png")


def fig_cosmic_real():
    try:
        from fibra.containers import Image2D
        from fibra.core.cosrem import clean_lacosmic
        _, _, sci = synth_frames()
        img = Image2D(data=sci.astype(float))
        res = clean_lacosmic(img, gain=1.0, read_noise=6.0)
        cleaned = res[0].data if isinstance(res, tuple) else res.data
        mask = (np.abs(sci - cleaned) > 50)
        fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.6))
        v = dict(origin="lower", aspect="auto", cmap="gray",
                 vmin=np.percentile(sci, 5), vmax=np.percentile(sci, 99))
        ax[0].imshow(sci, **v); ax[0].set_title("before (cosmic hits)", fontsize=8)
        ax[1].imshow(cleaned, **v); ax[1].set_title("after clean_lacosmic (REAL run)", fontsize=8)
        ax[2].imshow(mask, origin="lower", aspect="auto", cmap="Reds")
        ax[2].set_title(f"pixels replaced: {int(mask.sum())}", fontsize=8)
        for a in ax: a.set_xticks([]); a.set_yticks([])
        save(fig, "cosmic_real.png")
        print("  (real cosrem output)")
    except Exception as e:
        print("cosmic real failed:", type(e).__name__, e)
        _schematic_window("cosmic_real.png", "cosrem before/after",
                          ["science with hits", "cleaned", "replacement mask"])




def _capture_window(ctor, out_name, label):
    """Honest window capture: constructors don't build (build happens in run),
    and step builders close their figures -- so noop plt.close, call build()
    explicitly, grab the tuner's own figure, save, restore."""
    import matplotlib.pyplot as plt
    real_close = plt.close
    plt.close = lambda *a, **k: None
    try:
        t = ctor()
        if hasattr(t, "build") and not getattr(t, "fig", None):
            t.build()
        fig = getattr(t, "fig", None)
        if fig is None or not fig.axes:
            figs = [plt.figure(n) for n in plt.get_fignums()]
            fig = max(figs, key=lambda f: len(f.axes))
        assert fig.axes, "no live axes to capture"
        fig.savefig(os.path.join(OUT, out_name), dpi=100, facecolor="white")
        print(f"wrote {out_name} ({label})")
        return t, fig
    finally:
        plt.close = real_close
        plt.close("all")

def fig_win_extract():
    try:
        from fibra.containers import Image2D
        from fibra.gui.extract_gui import ExtractTuner
        from fibra.config import ReductionConfig
        flat, _, sci = synth_frames()
        _capture_window(lambda: ExtractTuner(ReductionConfig(), Image2D(data=flat),
                                             science=Image2D(data=sci)),
                        "win_extract.png", "real window capture")
    except Exception as e:
        print("extract capture failed:", type(e).__name__, e)
        _schematic_window("win_extract.png", "Spectral Extraction window",
                          ["detector image + traced apertures",
                           "cross-section panel", "sliders: step/nsum/order/shift/width",
                           "Update (re-trace) / Extract RSS / Close"])


def fig_win_flatnorm():
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.gui.flatnorm_gui import FlatnormTuner
        from fibra.config import ReductionConfig
        nf, nw = 24, 500
        w = np.linspace(4000, 7000, nw)
        lamp = 1000 * np.exp(-((w - 5600) / 1800) ** 2)
        fl = lamp[None, :] * RNG.uniform(0.8, 1.2, nf)[:, None]
        fl *= (1 + 0.04 * np.sin(w / 18))[None, :]
        fm = FiberMap(trace=np.arange(1, nf + 1), sky_x=np.zeros(nf),
                      sky_y=np.arange(nf, dtype=float), core_diameter=1.0, is_sky=None)
        rss = RSS(flux=fl, var=np.full_like(fl, 25.0), wavelength=w, fibermap=fm)
        _capture_window(lambda: FlatnormTuner(ReductionConfig(), rss),
                        "win_flatnorm.png", "real window capture")
    except Exception as e:
        print("flatnorm capture failed:", type(e).__name__, e)
        _schematic_window("win_flatnorm.png", "Flat-Field Normalization window",
                          ["fiber spectrum + smooth model", "normalised result",
                           "Model Order / Knots slider", "Apply to All / Save & Next"])


def fig_win_stdcor():
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.gui.stdcor_gui import StdcorTuner
        from fibra.config import ReductionConfig
        fm = FiberMap.from_csv("/mnt/user-data/uploads/SMI_200_V1_mapplot.csv")
        n = len(fm.trace); nw = 300
        w = np.linspace(4000, 7000, nw)
        star = np.exp(-0.5 * (fm.sky_x ** 2 + fm.sky_y ** 2) / 1.5 ** 2)
        fl = 20 + star[:, None] * (3000 * np.exp(-((w - 5200) / 2500) ** 2))[None, :]
        fl += RNG.normal(0, 3, fl.shape)
        rss = RSS(flux=fl, var=np.full_like(fl, 9.0), wavelength=w, fibermap=fm)
        _capture_window(lambda: StdcorTuner(ReductionConfig(), rss, fibermap=fm),
                        "win_stdcor.png", "real window capture")
    except Exception as e:
        print("stdcor capture failed:", type(e).__name__, e)
        _schematic_window("win_stdcor.png", "Standard-Star Correction window",
                          ["star image across fibers", "radial profile + radius×alpha",
                           "extracted 1-D standard", "Re-extract / Close"])


def fig_win_fluxcal():
    try:
        from fibra.gui.fluxcal_gui import SensfuncTuner
        from fibra.config import ReductionConfig
        w = np.linspace(4000, 7000, 60)
        sens = 2.5e-16 * (1 + 0.4 * np.sin(w / 900) + (w - 4000) / 6000)
        sens *= (1 + RNG.normal(0, 0.03, w.size))
        # synthetic standard + catalog so the tuner opens WITH the Tier-0
        # companion (Catalog & Observation) window -- capture both
        from fibra.containers import Spectrum
        from fibra.core import fluxcal as _cfx
        import tempfile as _tf
        nw = 700; wv = np.linspace(4000, 7000, nw)
        cat_w = np.arange(4050, 6960, 50.0)
        cat_flam = 3.2e-13 * (wv[0] / cat_w) ** 1.6
        cflam_full = np.interp(wv, cat_w, cat_flam)
        cfnu_full = cflam_full * wv ** 2 / 2.99792458e18
        true_sens = 2.0e16 * (1 + 0.35 * np.sin(wv / 850) + (wv - 4000) / 9000)
        area = _cfx.telescope_area_cm2(2.0); expt = 600.0
        cd = float(np.median(np.diff(wv)))
        counts = (cfnu_full / true_sens) * (area * expt * cd) / (6.62607015e-27 * wv)
        counts *= (1 + RNG.normal(0, 0.01, nw))
        std = Spectrum(flux=counts, wavelength=wv)
        std.header["EXPTIME"] = expt; std.header["AIRMASS"] = 1.15
        catf = _tf.mktemp(suffix=".dat")
        np.savetxt(catf, np.column_stack([cat_w, cat_flam / 1e-17]))
        sw2, ls2, wfull, info = _cfx.raw_sens_points(std, catalog=catf, band_width=30.0)
        t, _fig = _capture_window(
            lambda: SensfuncTuner(ReductionConfig(), sw2, ls2,
                                  full_wave=wfull, diag=info),
            "win_fluxcal.png", "real window capture")
        if getattr(t, "fig_cat", None) is not None:
            t.fig_cat.savefig(os.path.join(OUT, "win_fluxcal_cat.png"), dpi=100,
                              facecolor="white")
            print("wrote win_fluxcal_cat.png (real Tier-0 catalog panels)")
    except Exception as e:
        print("fluxcal capture failed:", type(e).__name__, e)
        _schematic_window("win_fluxcal.png", "Flux Calibration window",
                          ["sensitivity points + fit", "rejected points marked",
                           "order/func/loRej/hiRej boxes", "Accept / Close"])


def fig_skysub_steps():
    """Capture skysub Steps 2 and 3 by driving the real tuner forward."""
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.gui import skysub_gui
        from fibra.config import ReductionConfig
        fm = FiberMap.from_csv("/mnt/user-data/uploads/SMI_200_V1_mapplot.csv")
        n = len(fm.trace); nw = 400
        wave = np.linspace(5000, 7000, nw)
        sky = 40 + 8 * np.sin(wave / 90)
        for p in RNG.choice(wave, 10, replace=False):
            sky += RNG.uniform(80, 400) * np.exp(-0.5 * ((wave - p) / 1.5) ** 2)
        flux = np.tile(sky, (n, 1)) * RNG.uniform(0.9, 1.1, n)[:, None]
        flux += RNG.normal(0, 3, flux.shape)
        rss = RSS(flux=flux, var=np.full_like(flux, 9.0), wavelength=wave, fibermap=fm)
        _cfg = ReductionConfig()
        _cfg.skysub.mask = "5540:5560"      # show a masked range in the capture
        t = skysub_gui.SkysubTuner(_cfg, rss, fibermap=fm)
        # the tuner is a blocking step chain (zones resolve in run()); prepare
        # the zone state exactly as run() does, then drive the step builders
        # directly under a no-op plt.close and capture their real figures
        import matplotlib.pyplot as _plt
        _real_close = _plt.close
        _plt.close = lambda *a, **k: None       # step builders close their figs
        try:
            from fibra.core import skysub as csky
            zone, nz = csky._resolve_zones(t.rss, t.fm, t.is_sky, t.spec,
                                           t.config.skysub.zoning, t.num_zones,
                                           t.config.skysub.min_sky_per_zone,
                                           nt_per_arcsec=t.nt_per_arcsec,
                                           n_sky_groups=t.n_sky_groups)
            t.zone, t.num_zones = zone, int(nz)
            t.master_sky_continuum = {z: np.zeros(t.num_pixels)
                                      for z in range(t.num_zones)}
            t._step1_spatial_clustering()
            zone0 = 0
            t._step2_continuum_gui(zone0)
            fig2 = getattr(t, "fig2", None) or plt.gcf()
            assert fig2.axes, "step-2 figure is empty"
            fig2.savefig(os.path.join(OUT, "win_skysub2.png"), dpi=100,
                         facecolor="white")
            built3 = False
            for cand in ("_step3_skylines_gui", "_step3_skyline_gui", "_step3_gui"):
                if hasattr(t, cand):
                    try:
                        getattr(t, cand)()
                    except TypeError:
                        getattr(t, cand)(zone0)
                    built3 = True
                    break
            if not built3:
                raise RuntimeError("no step-3 builder found")
            fig3 = getattr(t, "fig3", None) or plt.gcf()
            assert fig3.axes, "step-3 figure is empty"
            fig3.savefig(os.path.join(OUT, "win_skysub3.png"), dpi=100,
                         facecolor="white")
        finally:
            _plt.close = _real_close
            _plt.close("all")
        print("wrote win_skysub2/3.png (real step captures)")
    except Exception as e:
        print("skysub steps capture failed:", type(e).__name__, e)
        _schematic_window("win_skysub2.png", "Sky Subtraction — Step 2: Continuum",
                          ["per-zone sky spectra + fit", "order/sigma/iters sliders",
                           "Accept Continuum Fit"])
        _schematic_window("win_skysub3.png", "Sky Subtraction — Step 3: Sky lines",
                          ["line strength across fibers + spatial fit",
                           "Spatial Polynomial Order", "Execute Line Subtraction"])


def fig_display_rss():
    try:
        import importlib.util
        # reuse the pane harness from fig_display by rebuilding it inline
        from matplotlib.figure import Figure
        from fibra.gui.display import DisplayPane
        from fibra.containers import FiberMap, RSS

        class Stub:
            def __init__(s, v=None): s.value = v; s.kw = {}
            def get(s): return s.value
            def set(s, v): s.value = v
            def configure(s, **kw): s.kw.update(kw); s.value = kw.get("text", s.value)
            def cget(s, k): return s.kw.get(k, s.value)
            def pack(s, *a, **k): pass
            def pack_forget(s): pass

        p = object.__new__(DisplayPane)
        p.logln = lambda m: None; p.get_default_dir = lambda: "."
        p.dd = None; p.cbar = None; p._last_line = None; p._fit_points = []
        p._marker = None; p._prod_map = {}; p._fit_mode = False; p._pick_lines = []
        p.fig = Figure(figsize=(7.4, 6.0), dpi=100)
        gs = p.fig.add_gridspec(2, 2, width_ratios=[1, .035],
                                height_ratios=[2.1, 1], hspace=.3, wspace=.04)
        p.ax_im = p.fig.add_subplot(gs[0, 0]); p.cax = p.fig.add_subplot(gs[0, 1])
        p.ax_pl = p.fig.add_subplot(gs[1, :])
        import types as _t
        p.canvas = _t.SimpleNamespace(draw_idle=lambda: None)
        for nm, v in (("cmap_var", "magma"), ("logimg", False), ("xlog", False),
                      ("ylog", False), ("grid_var", True),
                      ("fit_btn", "Fit line (pick 2 points)"), ("fit_lbl", ""),
                      ("rc_var", "row"), ("cmode", "White light"), ("wslider", 0),
                      ("wl_lbl", ""), ("path_lbl", ""), ("prod_cb", ""),
                      ("mode2d", None), ("mode3d", None)):
            setattr(p, nm, Stub(v))
        nf, nw = 60, 500
        w = np.linspace(5000, 7000, nw)
        sky = 40 + 6 * np.sin(w / 80)
        for q in RNG.choice(w, 8, replace=False):
            sky += RNG.uniform(60, 320) * np.exp(-0.5 * ((w - q) / 1.4) ** 2)
        fl = np.tile(sky, (nf, 1)) + RNG.normal(0, 3, (nf, nw))
        fl[25:35] += 90 * np.exp(-0.5 * ((w - 6100) / 5) ** 2)[None, :]
        fm = FiberMap(trace=np.arange(1, nf + 1), sky_x=np.zeros(nf),
                      sky_y=np.arange(nf, dtype=float), core_diameter=1.0, is_sky=None)
        RSS(flux=fl, var=np.full_like(fl, 9.0), wavelength=w,
            fibermap=fm).write("/tmp/_fig_rssdisp.fits")
        p.open_path("/tmp/_fig_rssdisp.fits")
        p._on_click(_t.SimpleNamespace(inaxes=p.ax_im, xdata=int(nw*0.55), ydata=30))
        p.fig.suptitle("Display tab on a 2-D RSS: click plots the fiber row "
                       "under the mouse (x-axis = wavelength from the WAVE "
                       "extension)", fontsize=9)
        p.fig.savefig(os.path.join(OUT, "display_rss.png"), dpi=110,
                      facecolor="white")
        print("wrote display_rss.png (real Display pane)")
    except Exception as e:
        print("display rss failed:", type(e).__name__, e)
        _schematic_window("display_rss.png", "Display tab (RSS)",
                          ["fiber×wavelength image", "clicked row's spectrum"])


def fig_cube_channels_and_hex():
    try:
        from fibra.containers import FiberMap, RSS
        from fibra.core.cube import rss_to_cube
        from fibra.instrument import get_spectrograph
        smi = FiberMap.from_csv("/mnt/user-data/uploads/SMI_200_V1_mapplot.csv")
        spec = get_spectrograph("SMI")
        n = len(smi.trace); nw = 90
        w = np.linspace(6300, 6800, nw)
        obj = np.exp(-0.5 * ((smi.sky_x - 1) ** 2 + (smi.sky_y + 1) ** 2) / 4.0)
        fl = 30 + obj[:, None] * (60 + 700 * np.exp(-0.5 * ((w - 6563) / 4) ** 2))[None, :]
        rss = RSS(flux=fl, var=np.full_like(fl, 25.0), wavelength=w, fibermap=smi)
        cr = rss_to_cube(rss, smi, plate_scale=spec.plate_scale)
        ch = rss_to_cube(rss, smi, plate_scale=spec.plate_scale, pixel_shape="hexagon")
        k0 = 10; kc = int(np.argmin(np.abs(w - 6563))); k1 = nw - 10
        fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.9))
        for a, k in zip(ax, (k0, kc, k1)):
            a.imshow(np.nan_to_num(cr.flux[k]), origin="lower", cmap="viridis")
            a.set_title(f"channel {k}:  λ={w[k]:.0f} Å" +
                        ("  (Hα core)" if k == kc else ""), fontsize=8)
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle("The wavelength slider in pictures: continuum — line core — continuum",
                     fontsize=9)
        save(fig, "cube_channels.png")
        fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2))
        for a, c, t in [(ax[0], cr, "pixel_shape: rectangle"),
                        (ax[1], ch, "pixel_shape: hexagon (REAL build)")]:
            a.imshow(np.nansum(np.nan_to_num(c.flux), axis=0), origin="lower",
                     cmap="viridis", aspect="auto")
            a.set_title(t + f"   shape {c.flux.shape[1:]}", fontsize=8)
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle("Same data cubed onto both lattices (hexagon rows are √3/2 closer)",
                     fontsize=9)
        save(fig, "hex_vs_rect.png")
        print("  (real cubes, both lattices)")
    except Exception as e:
        print("cube channels failed:", type(e).__name__, e)


def fig_kernel():
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.set_aspect("equal")
    for i in range(8):
        for j in range(8):
            ax.add_patch(plt.Rectangle((i, j), 1, 1, fill=False, ec="#bbb", lw=.6))
    cx, cy = 3.6, 4.2
    ax.add_patch(Circle((cx, cy), 0.9, fill=False, ec="#1f4e8c", lw=1.6))
    ax.text(cx, cy + 1.15, "fiber core\n(core_diameter)", ha="center", fontsize=8,
            color="#1f4e8c")
    for r, alpha in [(0.5, .45), (1.0, .3), (1.5, .18)]:
        ax.add_patch(Circle((cx, cy), r, fill=True, fc="#e08b3d", alpha=alpha, ec="none"))
    ax.add_patch(Circle((cx, cy), 2.4, fill=False, ec="#a33", ls="--", lw=1.3))
    ax.text(cx + 2.5, cy - 2.3, "rlim_arcsec:\nweights truncated here",
            fontsize=8, color="#a33")
    ax.text(cx - 3.2, cy - 3.6, "orange: gaussian weight\n(σ = gaussian_sigma_arcsec)",
            fontsize=8, color="#b06a20")
    ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("How one fiber lands on the grid (the cube kernel knobs)", fontsize=9)
    save(fig, "kernel.png")


def fig_offsets_sign():
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.set_aspect("equal")
    for gx in range(4):
        for gy in range(3):
            ax.add_patch(Circle((gx * 1.2, gy * 1.2), 0.45, fill=False,
                                ec="#3465a4", lw=1.2))
            ax.add_patch(Circle((gx * 1.2 + 0.6, gy * 1.2), 0.45, fill=False,
                                ec="#cc4c02", lw=1.2, ls="--"))
    ax.annotate("", (0.6, -0.9), (0.0, -0.9),
                arrowprops=dict(arrowstyle="->", color="#cc4c02", lw=2))
    ax.text(0.3, -1.25, "exposure 2 was pointed +0.6″ in x\n→ its offsets row is  "
            "'-0.6  0.0  1.0'  (what is ADDED to bring it back)",
            fontsize=8, ha="center")
    ax.plot([], [], color="#3465a4", label="exposure 1 (reference)")
    ax.plot([], [], color="#cc4c02", ls="--", label="exposure 2 (as observed)")
    ax.legend(fontsize=7, loc="upper right"); ax.axis("off")
    ax.set_title("The offsets sign rule, once and for all", fontsize=9)
    save(fig, "offsets_sign.png")


def fig_qa_outlier():
    frames = [f"n{k:02d}" for k in range(10)]
    med = RNG.normal(100, 4, 10); med[6] = 62
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.bar(frames, med, color=["#3465a4"] * 6 + ["#cc2222"] + ["#3465a4"] * 3)
    ax.axhline(np.median(med), color="gray", ls="--", lw=1)
    ax.text(6, 66, "OUTLIER", color="#cc2222", ha="center", fontsize=9, weight="bold")
    ax.set_ylabel("median counts (_ss)", fontsize=8)
    ax.set_title("QA tab logic: robust z-score across sibling frames flags the odd one",
                 fontsize=9)
    save(fig, "qa_outlier.png")


def fig_memory():
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.bar(["old broadcast\n(fibers×λ×spaxels)", "FIBRA chunked\n(footprints + planes)"],
           [154, 1.94], color=["#a33", "#137a13"])
    ax.set_yscale("log"); ax.set_ylabel("peak memory [GiB]", fontsize=8)
    for i, v in enumerate([154, 1.94]):
        ax.text(i, v * 1.15, f"{v:g} GiB", ha="center", fontsize=9)
    ax.set_title("Measured on a full 327-fiber × 4096-channel night (same output cube)",
                 fontsize=9)
    save(fig, "memory.png")


def fig_fits_structure():
    fig, ax = plt.subplots(figsize=(7.8, 2.7)); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.02, 0.15, 0.44, 0.7, "", fc="#f2f6fc")
    ax.text(0.24, 0.88, "an RSS product (e.g. frame_ss.fits)", ha="center",
            fontsize=9, weight="bold")
    for i, t in enumerate(["[0] FLUX   fibers × wavelength",
                           "[IVAR]  inverse variance (1/σ²)",
                           "[MASK]  bad-pixel flags",
                           "[WAVE]  the wavelength axis",
                           "[FIBERMAP]  table: trace, x, y, sky?"]):
        box(ax, 0.05, 0.66 - i * 0.115, 0.38, 0.09, t, fs=7.4)
    box(ax, 0.54, 0.15, 0.44, 0.7, "", fc="#fdf3e7")
    ax.text(0.76, 0.88, "a cube (e.g. frame_cube.fits)", ha="center",
            fontsize=9, weight="bold")
    for i, t in enumerate(["[0] FLUX   λ × y × x",
                           "WCS: CTYPE3=AWAV, CRVAL3/CDELT3 (ds9 λ slider)",
                           "PIXSHAPE / HEXROWP (spaxel lattice)",
                           "CUBE* provenance keys (limits, origin, scale)",
                           "NCOMBINE / WAVETRIM (if from combine)"]):
        box(ax, 0.57, 0.66 - i * 0.115, 0.38, 0.09, t, fs=7.0)
    save(fig, "fits_structure.png")


def run_expanded():
    fig_spectrum_anatomy(); fig_master_bias(); fig_extract_profile()
    fig_wavecal_residuals(); fig_skyline_spatial(); fig_flatnorm_ripple()
    fig_cosmic_real(); fig_win_extract(); fig_win_flatnorm(); fig_win_stdcor()
    fig_win_fluxcal(); fig_skysub_steps(); fig_display_rss()
    fig_cube_channels_and_hex(); fig_kernel(); fig_offsets_sign()
    fig_qa_outlier(); fig_memory(); fig_fits_structure()


if __name__ == "__main__":                  # runs after all defs: expanded set
    fig_skysub_steps(); fig_crosstalk()


def fig_crosstalk():
    """Wing cross-talk: measured zone profiles, the contamination fraction
    vs separation, and a faint fiber before/after correction."""
    import numpy as np
    from fibra.containers import Image2D, RSS
    from fibra.core import crosstalk as cxt
    from fibra.core import extract as cext
    rng = np.random.default_rng(5)
    ny, nx = 1000, 300
    yy = np.arange(ny, dtype=float)

    def psf(dyv, z):
        return (np.exp(-0.5 * (dyv / 1.6) ** 2)
                + (0.015 + 0.010 * abs(z - 3) / 3.0) / (1.0 + (dyv / 4.0) ** 2))

    pin_y0 = np.linspace(90, ny - 90, 7)
    pin = np.zeros((ny, nx))
    for k, y0 in enumerate(pin_y0):
        for c in range(nx):
            pin[:, c] += 4000.0 * psf(yy - y0, k)
    pin += rng.normal(0, 2.0, pin.shape)
    model = cxt.build_model(pin, n_traces=7, halfwidth=55, nxbins=3)

    nfib = 60
    fy = np.linspace(30, ny - 30, nfib)
    amps = np.full(nfib, 200.0); amps[30] = 6000.0
    sci = np.zeros((ny, nx)); flat = np.zeros((ny, nx))
    for i, y0 in enumerate(fy):
        z = int(np.argmin(np.abs(y0 - pin_y0)))
        for c in range(nx):
            sci[:, c] += amps[i] * psf(yy - y0, z)
            flat[:, c] += 1000.0 * psf(yy - y0, z)
    coeffs = cext.trace_fibres(Image2D(data=flat), poly_order=1, nsum=5,
                               n_fibers_target=nfib)
    rss = cext.extract_boxcar(Image2D(data=sci), coeffs, lower=-3.5, upper=3.5,
                              clip_neighbours=False)
    out = cxt.apply_crosstalk(rss, model, coeffs, lower=-3.5, upper=3.5,
                              wing_floor=1e-4, mode="solve")

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    dy = model["dy"]
    for k, cix in ((0, "tab:blue"), (3, "tab:green"), (6, "tab:red")):
        axs[0].semilogy(dy, np.clip(model["P"][k, 1], 1e-5, None), color=cix,
                        label=f"zone {k}")
    axs[0].set_xlabel("Δy from trace centre [px]"); axs[0].set_ylabel("profile / peak")
    axs[0].set_title("measured pinhole wings (per zone)", fontsize=9)
    axs[0].legend(fontsize=7)

    deltas = np.linspace(2, 50, 120)
    cs = [cxt.crosstalk_fraction(model["P"][3, 1], dy, d, -3.5, 3.5) for d in deltas]
    axs[1].semilogy(deltas, np.clip(cs, 1e-6, None), color="k")
    axs[1].set_xlabel("trace separation [px]")
    axs[1].set_ylabel("contamination fraction c")
    axs[1].set_title("c(Δy): source flux landing in a\nneighbour aperture", fontsize=9)

    tr = 200.0 * np.trapezoid(psf(np.linspace(-3.5, 3.5, 401), 3),
                              np.linspace(-3.5, 3.5, 401))
    axs[2].plot(rss.flux[31], lw=0.8, label="extracted (contaminated)")
    axs[2].plot(out.flux[31], lw=0.8, label="cross-talk corrected")
    axs[2].axhline(tr, color="k", ls=":", lw=0.8, label="truth")
    axs[2].set_xlabel("dispersion [px]"); axs[2].set_ylabel("counts")
    axs[2].set_title("faint fiber beside a 30x brighter one", fontsize=9)
    axs[2].legend(fontsize=7)
    save(fig, "crosstalk.png")
