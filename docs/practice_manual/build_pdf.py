"""Build the PDF fibra Practice Manual (XeLaTeX) from the same content as the HTML page.

Inputs: content.py, data/answers.json, data/manual_data.json and data/parts/*.json
(build_data.py). The explorers become static figures drawn here with matplotlib
from the same data; the exercises get blanks for the reader's results, and the
answers are in Appendix A.

Usage: python docs/practice_manual/build_pdf.py [output.pdf]
(default: docs/manuals/fibra_practice_manual.pdf). Needs xelatex.
"""
import base64
import html
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content as C                                                   # noqa: E402
import build_html as BH                                               # noqa: E402  (fill, formats, tolerances)

FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, FIBRA_SRC)
DATA = os.path.join(HERE, "data")
BUILD = os.path.join(HERE, "out")
FIG = os.path.join(BUILD, "fig")
os.makedirs(FIG, exist_ok=True)
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "manuals",
                                                                         "fibra_practice_manual.pdf")
A = BH.A
EX = BH.MD["explorer"]

plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                     "legend.fontsize": 9.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "axes.linewidth": 0.8, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
INK, ACC, S2, S3, MUT = "#18212c", "#b8261a", "#1f5fa8", "#2a7f62", "#7a8693"
WIDTH = 6.5           # inches, the text width


def d8(b, shape=None):
    a = np.frombuffer(base64.b64decode(b), np.uint8)
    return a.reshape(shape) if shape else a


def df(b):
    return np.frombuffer(base64.b64decode(b), np.float32).astype(float)


def nn(a):
    return np.array([np.nan if v is None else v for v in a], float)


def save(fig, name):
    path = os.path.join(FIG, name + ".pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return name


# ---------------------------------------------------------------- figures
def fig_frames():
    F = EX["frames"]
    fig, ax = plt.subplots(1, 5, figsize=(WIDTH, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 2.2]))
    for a, (k, t) in zip(ax[:4], (("flat", "flat"), ("arc", "Xe arc"), ("science", "galaxy"), ("standard", "standard"))):
        f = F[k]
        a.imshow(d8(f["thumb"], (f["th"], f["tw"])), cmap="gray", origin="lower", aspect="auto")
        a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
    f = F["science"]
    r0, r1 = f["zoom_rows"]; c0, c1 = f["zoom_cols"]
    ax[0].figure  # noqa: B018
    ax[2].add_patch(plt.Rectangle((c0 / 8, r0 / 8), (c1 - c0) / 8, (r1 - r0) / 8, fill=False, ec=ACC, lw=1.2))
    ax[4].imshow(d8(f["zoom"], (f["zh"], f["zw"])), cmap="gray", origin="lower", aspect="auto",
                 extent=(c0, c1, r0, r1))
    ax[4].set_title("galaxy, zoom", fontsize=10); ax[4].set_xlabel("column"); ax[4].set_ylabel("row")
    fig.tight_layout(w_pad=0.4)
    return save(fig, "frames")


def fig_cosmic():
    K = EX["cosmic"]
    img = d8(K["img"], (K["h"], K["w"]))
    dflt = K["default"]
    key = f"{dflt['sigclip']:g}_{dflt['contrast']:g}_{dflt['grow']}"
    m = np.unpackbits(np.frombuffer(base64.b64decode(K["masks"][key]), np.uint8))[: K["h"] * K["w"]]
    m = m.reshape(K["h"], K["w"]).astype(bool)
    r0, r1 = K["rows"]; c0, c1 = K["cols"]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
    for a in ax:
        a.imshow(img, cmap="gray", origin="lower", aspect="auto", extent=(c0, c1, r0, r1))
        a.set_xlabel("column")
    rgba = np.zeros(m.shape + (4,)); rgba[m] = (0.72, 0.15, 0.1, 0.9)
    ax[1].imshow(rgba, origin="lower", aspect="auto", extent=(c0, c1, r0, r1))
    ax[0].set_ylabel("row"); ax[0].set_title("galaxy frame", fontsize=10)
    ax[1].set_title(f"flagged: sigclip {dflt['sigclip']:g}, contrast {dflt['contrast']:g}, grow {dflt['grow']}",
                    fontsize=10)
    fig.tight_layout()
    return save(fig, "cosmic")


def fig_trace():
    T = EX["trace"]
    prof = df(T["profiles"][str(T["nsum_default"])])
    from scipy.signal import find_peaks
    pk, _ = find_peaks(np.nan_to_num(prof), prominence=T["prominence_default"], distance=T["distance_default"])
    pk = pk[(pk >= T["y_low"]) & (pk <= T["y_high"])]
    y = np.arange(prof.size)
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.6), gridspec_kw=dict(height_ratios=[1.3, 1]))
    ax[0].plot(y, prof, color=INK, lw=0.6)
    ax[0].plot(pk, prof[pk], "v", color=ACC, ms=2.5)
    ax[0].set_xlim(0, prof.size); ax[0].set_ylabel("summed flat")
    s = (y > 1880) & (y < 2130)
    ax[1].plot(y[s], prof[s], color=INK, lw=0.9)
    sp = pk[(pk > 1880) & (pk < 2130)]
    ax[1].plot(sp, prof[sp], "v", color=ACC, ms=4)
    ax[1].set_xlabel(f"row (column {T['ref_col']}, {T['nsum_default']} columns summed)"); ax[1].set_ylabel("summed flat")
    fig.tight_layout()
    return save(fig, "trace")


def fig_traceflex():
    E = EX["traceflex"]
    L, Cv = E["lines"], E["curves"]
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 4.4), gridspec_kw=dict(height_ratios=[1, 1.2]))
    ax[0].plot(L["columns"], L["offsets"], "o", color=INK, ms=4)
    ax[0].axhline(L["offset"], color=ACC, lw=1.2)
    ax[0].axhspan(L["offset"] - L["err"], L["offset"] + L["err"], color=ACC, alpha=0.12, lw=0)
    if L.get("rotation") is not None:
        xx = np.array([0, max(L["columns"]) * 1.05 + 20])
        ax[0].plot(xx, L["offset0"] + L["rotation"] * (xx - L["x0"]), color=S2, lw=1.2)
    ax[0].set_xlabel("sky-line column"); ax[0].set_ylabel("trace offset (rows)")
    ax[0].margins(x=0.05, y=0.15)
    g = np.array(Cv["offsets"])
    for m, c in (("boxcar", INK), ("optimal", S2), ("joint", S3)):
        ax[1].plot(g, 100 * np.abs(Cv[m]["effect"]), color=c, lw=1.4, label=m)
    ax[1].axvline(L["offset"], color=ACC, lw=1.0)
    ax[1].axhline(100 * E["threshold"], color=MUT, lw=0.8, ls="--")
    ax[1].set_xlabel("offset of the traces (rows)"); ax[1].set_ylabel("larger change (% of flux)")
    ax[1].legend(frameon=False, loc="upper center")
    fig.tight_layout()
    return save(fig, "traceflex")


def fig_profile():
    P = EX["profile"]
    rows = np.arange(P["rows"][0], P["rows"][1] + 1)
    prof = nn(P["prof"]); pk = P["peak"]
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    ax[0].plot(rows, prof, ".", color=INK, ms=3, label="flat")
    for k, c, lab in (("disc", ACC, "flat-topped core"), ("gaussian", S2, "Gaussian core")):
        mo = nn(P[k]["model"])
        ax[0].plot(rows, mo, color=c, lw=1.2, label=lab)
        ax[1].plot(rows, 100 * (prof - mo) / pk, color=c, lw=1.0)
    ax[1].axhline(0, color=MUT, lw=0.6, ls="--")
    ax[0].set_ylabel("flat counts"); ax[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax[1].set_ylabel("residual (% of peak)"); ax[1].set_xlabel(f"row at column {P['col']}")
    fig.tight_layout()
    return save(fig, "profile")


def fig_aper():
    E = EX["aper"]
    nf, nc = E["nfib"], E["ncut"]
    cont = nn(E["contam_map"]).reshape(nf, nc)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    cut = E["cut"]
    pr = nn(cut["prof"]); rr = np.arange(cut["r0"], cut["r0"] + pr.size)
    ax[1].plot(rr, pr, color=INK, lw=0.9)
    mu = nn(E["mu"]).reshape(nf, nc)[:, cut["k"]]
    for c in mu[(mu > rr[0]) & (mu < rr[-1])]:
        ax[1].axvspan(c + E["lower"], c + E["upper"], color=ACC, alpha=0.12, lw=0)
    ax[1].set_xlim(rr[0] + 100, rr[0] + 220); ax[1].set_xlabel(f"row (column {cut['col']})"); ax[1].set_ylabel("flat")
    im = ax[0].imshow(100 * cont, aspect="auto", origin="lower", cmap="viridis",
                      extent=(0.5, nc + 0.5, 0.5, nf + 0.5))
    fig.colorbar(im, ax=ax[0], label=f"contamination (%), half-width {E['upper']:g} px")
    ax[0].set_xlabel("cut along the dispersion"); ax[0].set_ylabel("fiber")
    fig.tight_layout()
    return save(fig, "aper")


def fig_flat():
    from fibra.core import flatnorm as cfn
    F = EX["flat"]
    k = 2
    row = df(F["rows"][k]); row = row / np.nanmedian(row)
    fit = cfn.fit_row(row, np.arange(row.size), method=F["method"], order=F["order"], sigma=F["sigma"], iters=F["iters"],
                      edge_cut=F["edge_cut"])
    fit = fit[0] if isinstance(fit, tuple) else fit
    x = np.arange(row.size)
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax[0].plot(x, row, color=INK, lw=0.6); ax[0].plot(x, fit, color=ACC, lw=1.4)
    ax[0].set_ylabel("flat / median")
    ax[1].plot(x, row / fit, color=INK, lw=0.5); ax[1].set_ylim(0.9, 1.1)
    ax[1].axhline(1, color=MUT, lw=0.6, ls="--")
    for a in ax:
        a.axvspan(0, F["edge_cut"], color=ACC, alpha=0.08, lw=0); a.axvspan(row.size - F["edge_cut"], row.size, color=ACC, alpha=0.08, lw=0)
    ax[1].set_ylabel("response"); ax[1].set_xlabel(f"column, fiber {F['fibers'][k]}")
    fig.tight_layout()
    return save(fig, "flat")


def fig_wave():
    from fibra.core.wavecal import DispSolution
    W = EX["wave"]
    spec = df(W["spec"]); pix, wav = np.array(W["pix"]), np.array(W["wav"])
    sol = DispSolution.fit(pix, wav, kind=W["kind"], order=W["order"], npix=W["npix"])
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    ax[0].plot(spec, color=INK, lw=0.6)
    top = np.nanmax(spec)
    for p_, w_ in zip(pix, wav):
        ax[0].axvline(p_, color=ACC, lw=0.6, alpha=0.6)
        ax[0].text(p_, top * 1.03, f"{w_ / 10:.1f}", rotation=90, fontsize=7.5, ha="center", va="bottom", color=ACC)
    ax[0].set_ylim(0, top * 1.35); ax[0].set_ylabel("arc counts")
    ax[1].plot(pix, wav - sol(pix), "o", color=ACC, ms=4); ax[1].axhline(0, color=MUT, lw=0.6, ls="--")
    ax[1].set_ylabel("residual (Å)"); ax[1].set_xlabel(f"column on fiber {W['ref_ap'] + 1} (labels: wavelength in nm)")
    fig.tight_layout()
    return save(fig, "wave")


def fig_sky():
    K = EX["sky"]
    nx, ny = K["ncol"], K["nfib"]
    w = np.array(K["wave"])
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for a, key, t in ((ax[0], "1_1", "1 zone"), (ax[1], f"{K['default']['num_zones']}_{K['default']['skyline_order']}",
                                                 f"{K['default']['num_zones']} zones (delivered)")):
        z = (d8(K["settings"][key]["img"], (ny, nx)).astype(float) - 127.5) / 127.5 * 5
        im = a.imshow(z, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-5, vmax=5,
                      extent=(w[0] / 10, w[-1] / 10, 0.5, ny + 0.5))
        a.set_title(t, fontsize=10); a.set_xlabel("wavelength (nm)")
    ax[0].set_ylabel("fiber")
    fig.colorbar(im, ax=ax, label="residual / photon noise", shrink=0.9)
    return save(fig, "sky")


def fig_sens():
    from fibra.core import fluxcal as cfl
    E = EX["sens"]
    x, y = nn(E["w"]), nn(E["y"])
    env, rej = cfl.sensfunc_fit(x, y, function=E["function"], order=E["order"], low_reject=E["low"],
                                high_reject=E["high"], niter=E["niter"])
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    ax[0].plot(x[~rej] / 10, y[~rej], ".", color=INK, ms=3); ax[0].plot(x[rej] / 10, y[rej], "x", color=MUT, ms=4)
    ax[0].plot(x / 10, env, color=ACC, lw=1.4); ax[0].set_ylabel("log sensitivity")
    ax[1].plot(x[~rej] / 10, (y - env)[~rej], ".", color=INK, ms=3); ax[1].axhline(0, color=MUT, lw=0.6, ls="--")
    for a in ax:
        for b0, b1 in EX["tell"]["bands"]:
            a.axvspan(b0 / 10, b1 / 10, color=ACC, alpha=0.08, lw=0)
    ax[1].set_ylabel("residual (dex)"); ax[1].set_xlabel("wavelength (nm)")
    fig.tight_layout()
    return save(fig, "sens")


def fig_tell():
    from fibra.core import telluric as ctel
    from fibra.containers import Spectrum
    E = EX["tell"]
    w, f = nn(E["w"]), nn(E["f"])
    sp = Spectrum(flux=f, wavelength=w)
    tw, tt = ctel.build_telluric_from_standard(sp, bands=[tuple(b) for b in E["bands"]], fit_order=E["fit_order"],
                                               floor=E["floor"], sky_ranges=[tuple(s) for s in E["sky"]] if E["sky_bridge"] else None)
    ts, _ = ctel.scale_transmission(tw, tt, x_sci=E["x_sci"], x_std=E["x_std"], bands=[tuple(b) for b in E["bands"]],
                                    beta_o2=E["beta_o2"], beta_h2o=E["beta_h2o"], floor=E["floor"])
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    ax[0].plot(w / 10, f / np.nanmedian(f), color=INK, lw=0.6); ax[0].set_ylabel("standard / median")
    ax[1].plot(tw / 10, tt, color=INK, lw=0.9, label=f"at the standard's airmass ({E['x_std']:.3f})")
    ax[1].plot(tw / 10, ts, color=ACC, lw=0.9, label=f"scaled to the galaxy's ({E['x_sci']:.3f})")
    ax[1].set_ylim(0, 1.12); ax[1].set_ylabel("transmission"); ax[1].set_xlabel("wavelength (nm)")
    ax[1].legend(frameon=False, loc="lower left")
    for a in ax:
        for b0, b1 in E["bands"]:
            a.axvspan(b0 / 10, b1 / 10, color=ACC, alpha=0.06, lw=0)
    fig.tight_layout()
    return save(fig, "tell")


def fig_cube():
    E = EX["cube"]
    x, y, v = nn(E["x"]), nn(E["y"]), nn(E["ha"])
    pix = E["pix"]
    gx = np.arange(x.min() - 2, x.max() + 2, pix); gy = np.arange(y.min() - 2, y.max() + 2, pix)
    X, Y = np.meshgrid(gx + pix / 2, gy + pix / 2)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True)
    for a, s in zip(ax, (0.5, E["sigma"], 1.2)):
        d2 = (X[..., None] - x) ** 2 + (Y[..., None] - y) ** 2
        wt = np.exp(-0.5 * d2 / s ** 2) * (d2 <= (3 * s) ** 2)
        img = (wt * v).sum(-1) / np.where(wt.sum(-1) > 0, wt.sum(-1), np.nan)
        img = img * (pix ** 2) / (np.pi * (E["core"] / 2) ** 2)
        a.imshow(np.sqrt(np.clip(img, 0, None)), origin="lower", cmap="magma",
                 extent=(gx[0], gx[-1] + pix, gy[0], gy[-1] + pix))
        a.set_title(f"σ = {s:g}″", fontsize=10); a.set_xlabel("x (″)")
    ax[0].set_ylabel("y (″)")
    fig.tight_layout()
    return save(fig, "cube")


FIGS = {"frames": fig_frames, "cosmic": fig_cosmic, "trace": fig_trace, "traceflex": fig_traceflex,
        "profile": fig_profile, "aper": fig_aper, "flat": fig_flat, "wave": fig_wave, "sky": fig_sky,
        "sens": fig_sens, "tell": fig_tell, "cube": fig_cube}


# ---------------------------------------------------------------- HTML fragment -> LaTeX
def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789−")
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def scripts(s):
    """Unicode super- and subscript runs to \\textsuperscript / \\textsubscript."""
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: r"\textsuperscript{" + m.group(0).translate(SUPER) + "}", s)
    return re.sub("[₀₁₂₃₄₅₆₇₈₉]+", lambda m: r"\textsubscript{" + m.group(0).translate(SUB) + "}", s)


def code_breaks(s):
    """Break points after / _ . , in mono text (escaped)."""
    return re.sub(r"(/|\\_|\.|,)", lambda m: m.group(1) + r"\allowbreak{}", s)


def tex(frag):
    """The small HTML subset of content.py to LaTeX; paragraphs become single lines."""
    s = BH.fill(frag)
    parts = re.split(r"(<[^>]+>)", s)
    out = []
    incode = False
    for p in parts:
        if p.startswith("<"):
            tag = p.strip("<>/ ").split()[0].lower()
            close = p.startswith("</")
            if tag == "p":
                out.append("\n\n" if close else "")
            elif tag == "code":
                incode = not close
                out.append("}" if close else r"\code{")
            elif tag == "em":
                out.append("}" if close else r"\emph{")
            elif tag == "strong":
                out.append("}" if close else r"\textbf{")
            elif tag == "sub":
                out.append("}" if close else r"\textsubscript{")
            elif tag == "sup":
                out.append("}" if close else r"\textsuperscript{")
            else:
                raise SystemExit(f"tag {p} not handled in the PDF")
        else:
            t = scripts(tex_escape(html.unescape(p)))
            out.append(code_breaks(t) if incode else t)
    return "".join(out).strip()


def tex_par(frag):
    return "\n\n".join(x.strip() for x in tex(frag).split("\n\n") if x.strip())


def plain(frag):
    return tex(frag).replace("\n\n", " ")


# ---------------------------------------------------------------- document
def param_rows(keys):
    rows = []
    for k in keys:
        d = BH.DEFAULT[k]
        dv = "\\textit{blank}" if d in (None, "", []) else tex_escape(json.dumps(d) if isinstance(d, (list, dict))
                                                                     else ("true" if d is True else "false" if d is False else str(d)))
        rows.append(f"\\code{{{code_breaks(tex_escape(k))}}} & {code_breaks(dv) if len(dv) > 18 else dv} & {scripts(tex_escape(BH.DESC[k]))}\\\\")
    return ("\\begin{ptab}\n" + "\n".join(rows) + "\n\\end{ptab}")


def chapter_tex(ch, exn, figs, answers):
    t = []
    if ch["num"]:
        t.append(f"\\section{{{ch['title']}}}\\label{{sec:{ch['id']}}}")
        if ch["stage"]:
            t.append(f"{{\\sffamily\\footnotesize\\color{{muted}}stage \\code{{{ch['stage']}}}}}\\par")
    else:
        t.append(f"\\section*{{{ch['title']}}}\\addcontentsline{{toc}}{{section}}{{{ch['title']}}}\\label{{sec:{ch['id']}}}")
    t.append(tex_par(ch["prose"]))
    if ch["id"] == "start":
        t.append("\\begin{tabularx}{\\textwidth}{@{}lX@{}}\\toprule\\textsf{Folder / file} & \\textsf{Content}\\\\\\midrule")
        for a, b in BH.START_TABLE:
            t.append(f"{tex(a)} & {tex(b)}\\\\")
        t.append("\\bottomrule\\end{tabularx}")
    if ch["explorer"] and ch["explorer"]["id"] in figs:
        cap = plain(ch["explorer"]["caption"])
        t.append(f"\\begin{{figure}}[h!]\\centering\\includegraphics[width=\\textwidth]{{fig/{figs[ch['explorer']['id']]}.pdf}}"
                 f"\\caption{{{cap} In the interactive manual the same view is live.}}\\label{{fig:{ch['id']}}}\\end{{figure}}")
    if ch["look"]:
        t.append("\\subsection*{What to look for}\\begin{itemize}" + "".join(f"\\item {plain(x)}" for x in ch["look"])
                 + "\\end{itemize}")
    if ch["params"]:
        t.append("\\subsection*{Parameters of this stage}" + param_rows(ch["params"]))
    for e in ch["exercises"]:
        t.append(f"\\subsection{{Exercise {exn}: {plain(e['title'])}}}")
        t.append(f"\\textit{{{plain(e['goal'])}}}")
        t.append("\\begin{enumerate}" + "".join(f"\\item {plain(s)}" for s in e["steps"]) + "\\end{enumerate}")
        for c in e["cmds"]:
            t.append("\\begin{cmd}\n" + c + "\n\\end{cmd}")
        if e["checks"]:
            t.append("\\textsf{\\textbf{Your results}}\\begin{enumerate}[label=(\\alph*)]")
            for i, c in enumerate(e["checks"]):
                unit = scripts(tex_escape(c.get("unit", ""))) if c.get("unit", "") else ""
                t.append(f"\\item {plain(c['label'])}\\hfill\\rule{{3.2cm}}{{0.4pt}}\\,{unit}")
                ans = A[c["answer"]]
                tol = 0 if c["kind"] == "choice" else BH.tol_abs(c["tol"], ans)
                a_s = BH.answer_str(ans)
                answers.append((f"{exn}({chr(97 + i)})", plain(c["label"]),
                                a_s + (f" {unit}" if unit else "") + (f" (±{tol:.3g})" if tol else "")))
            t.append("\\end{enumerate}")
        if e["see"]:
            t.append("\\textsf{\\textbf{What you should see}}\\begin{itemize}" + "".join(f"\\item {plain(s)}" for s in e["see"])
                     + "\\end{itemize}")
        exn += 1
    return "\n\n".join(t), exn


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm,top=2.2cm,bottom=2.4cm]{geometry}
\usepackage{amsmath}
\usepackage[no-math]{fontspec}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros}
\IfFontExistsTF{Noto Sans Mono}{\setmonofont{Noto Sans Mono}[Scale=0.82]}{\setmonofont{DejaVu Sans Mono}[Scale=0.80]}
\usepackage{graphicx,xcolor,longtable,array,booktabs,enumitem,titlesec,fancyhdr,tabularx,fvextra}
\usepackage[font=small,labelfont={sf,bf},margin=0.5em]{caption}
\usepackage[section]{placeins}
\usepackage[hidelinks]{hyperref}
\definecolor{accent}{HTML}{B8261A}\definecolor{muted}{HTML}{5B6774}\definecolor{codebg}{HTML}{ECEFF3}
\numberwithin{figure}{section}
\titleformat{\section}{\sffamily\Large\bfseries}{\textcolor{accent}{\thesection}}{0.8em}{}
\titleformat{\subsection}{\sffamily\normalsize\bfseries}{}{0em}{}
\setcounter{secnumdepth}{1}
\setlength{\parindent}{0pt}\setlength{\parskip}{0.5em}\setlength{\emergencystretch}{4em}
\setlist{itemsep=0.12em,topsep=0.25em}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[L]{\sffamily\footnotesize\textcolor{muted}{fibra Practice Manual}}\fancyfoot[R]{\sffamily\footnotesize\thepage}
\newcommand{\code}[1]{\texttt{#1}}
\DefineVerbatimEnvironment{cmd}{Verbatim}{breaklines=true,breakanywhere=true,fontsize=\small,frame=single,framerule=0.4pt,rulecolor=\color{muted},xleftmargin=0.5em,xrightmargin=0.5em}
\newenvironment{ptab}{\par\footnotesize\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.12\textwidth}>{\raggedright\arraybackslash}p{0.55\textwidth}@{}}\toprule\textsf{parameter} & \textsf{default} & \textsf{what it does}\\\midrule\endhead}{\bottomrule\end{longtable}\normalsize}
\begin{document}
"""


def front():
    facts = "".join(f"{a} & {tex_escape(b)}\\\\[0.2em]" for a, b in C.FACTS)
    return (r"\begin{titlepage}\sffamily\vspace*{2.8cm}" +
            f"{{\\color{{muted}}\\small\\MakeUppercase{{fibra {C.VERSION} \\textperiodcentered{{}} practice course}}}}\\par\\vspace{{0.7em}}"
            f"{{\\fontsize{{34}}{{38}}\\selectfont\\bfseries {C.TITLE}}}\\par\\vspace{{0.9em}}{{\\Large {C.SUBTITLE}}}\\par\\vspace{{2.4cm}}"
            f"\\begin{{tabular}}{{@{{}}p{{3.2cm}}p{{10.5cm}}@{{}}}}{facts}Frames & galaxy, standard star G138-31, flats, Xe and Ar arcs\\\\\\end{{tabular}}"
            r"\vfill{\color{muted}\small Companions: the \emph{fibra Beginner's Guide} (every window and control) and the "
            r"\emph{fibra User Manual} (the algorithms and every parameter). Interactive version: "
            r"\code{fibra\_practice\_manual.html}, with live explorers of the same data.}\end{titlepage}"
            "\\tableofcontents\\clearpage\n")


def build():
    figs = {k: f() for k, f in FIGS.items()}
    body, exn, answers = [], 0, []
    for ch in C.CHAPTERS:
        b, exn = chapter_tex(ch, exn, figs, answers)
        body.append(b)
        if ch["id"] in ("start",):
            body.append("\\clearpage")
    app = ["\\clearpage\\appendix\\section{Answers to the exercises}",
           f"The values below are what fibra {C.VERSION} gives on the practice data with the settings each exercise "
           "asks for. The tolerance covers rounding in what the program prints.",
           "\\begin{footnotesize}\\begin{longtable}{@{}p{0.08\\textwidth}p{0.62\\textwidth}>{\\raggedleft\\arraybackslash}p{0.24\\textwidth}@{}}"
           "\\toprule\\textsf{exercise} & \\textsf{question} & \\textsf{fibra}\\\\\\midrule\\endhead"]
    app += [f"{a} & {b} & {c}\\\\" for a, b, c in answers]
    app.append("\\bottomrule\\end{longtable}\\end{footnotesize}")
    n = sum(len(s["params"]) for s in BH.PARAMS)
    app.append("\\clearpage\\section{Parameter reference}")
    app.append(f"All {n} parameters of a fibra configuration, with the default of a new configuration and fibra's "
               f"own description (generated from the code of version {C.VERSION}). The practice configuration "
               "changes some of them for SMI-300.")
    for s in BH.PARAMS:
        app.append(f"\\subsection{{\\code{{{s['section']}}} {{\\normalfont\\color{{muted}}--- {tex_escape(s['doc'])}}}}}")
        app.append(param_rows([f"{s['section']}.{q['key']}" for q in s["params"]]))
    doc = PREAMBLE + front() + "\n\n".join(body) + "\n\n" + "\n\n".join(app) + "\n\\end{document}\n"
    src = os.path.join(BUILD, "fibra_practice_manual.tex")
    open(src, "w").write(doc)
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", os.path.basename(src)],
                           cwd=BUILD, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("xelatex failed")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.chmod(OUT, 0o644)
    shutil.copy(os.path.join(BUILD, "fibra_practice_manual.pdf"), OUT)
    warn = [l for l in open(os.path.join(BUILD, "fibra_practice_manual.log"), errors="ignore") if "Overfull" in l or "undefined" in l]
    print(f"[pdf] {OUT}: {exn} exercises, {len(answers)} answers; {len(warn)} overfull/undefined warnings")


if __name__ == "__main__":
    build()
