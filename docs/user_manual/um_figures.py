"""Figures of the user manual, drawn from the sweep outputs in data/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
FD = os.path.join(HERE, "out", "fig"); os.makedirs(FD, exist_ok=True)
J = {os.path.splitext(f)[0][3:]: json.load(open(os.path.join(D, f))) for f in os.listdir(D) if f.startswith("sw_")}
J["skytest"] = json.load(open(os.path.join(D, "skytest.json")))
SK = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/skyruns/skyruns.json")))["settings"]
INK, ACC, ACC2, GREY, WARN = "#18212c", "#1F5C7A", "#7FA7BF", "#8a95a3", "#9A4A12"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.6,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "axes.edgecolor": "#5b6774", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.labelcolor": INK, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
                     "legend.frameon": False, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False})
W = 6.3


def save(fig, name):
    fig.savefig(os.path.join(FD, name + ".pdf")); plt.close(fig); print("fig", name)


# cosmic rays ---------------------------------------------------------------------------
c = J["cosrem"]; e2 = J["extract2"]
sig = [3, 4, 5, 6, 8, 10]
fig, ax = plt.subplots(1, 3, figsize=(W, 1.9))
ax[0].plot(sig, [c["grid"][f"{s}_3"] for s in sig], "o-", c=ACC, ms=3, label="galaxy")
ax[0].plot(sig, [c["arc"][f"{s}_3"] for s in sig], "s--", c=WARN, ms=3, label="Xe arc")
ax[0].set_yscale("log"); ax[0].set_xlabel("sigclip"); ax[0].set_ylabel("flagged pixels (before growth)"); ax[0].legend()
con = [1, 2, 3, 5, 8]
ax[1].plot(con, [e2["contrast_fw3"][str(k)] for k in con], "o-", c=ACC, ms=3, label="fiber_width 3")
ax[1].plot(con, [e2["contrast_fw12"][str(k)] for k in con], "s--", c=GREY, ms=3, label="fiber_width 12")
ax[1].set_xlabel("contrast"); ax[1].set_ylabel("flagged pixels (strip)"); ax[1].legend()
g = [0, 1, 2, 3, 5, 8]
ax[2].plot(g, [c["grow"][str(k)] for k in g], "o-", c=ACC, ms=3)
ax[2].axvline(c["delivered"]["grow"], c=GREY, ls=":", lw=0.8)
ax[2].set_yscale("log"); ax[2].set_xlabel("grow"); ax[2].set_ylabel("masked pixels")
fig.tight_layout(); save(fig, "cosrem")

# trace + extraction ----------------------------------------------------------------------
t = J["trace"]; ex = J["extract"]
fig, ax = plt.subplots(1, 3, figsize=(W, 1.95))
proms = [30, 100, 300, 1000, 3000, 10000]
for nsum, col in zip((1, 5, 11, 41), (WARN, ACC, ACC2, GREY)):
    ax[0].plot(proms, [t["count"][f"{nsum}_{p}_13"] for p in proms], "o-", ms=2.5, c=col, label=f"nsum {nsum}")
ax[0].axhline(244, c=INK, ls="--", lw=0.6); ax[0].set_xscale("log"); ax[0].set_ylim(200, 270)
ax[0].set_xlabel("peak_prominence"); ax[0].set_ylabel("peaks found"); ax[0].legend(loc="lower left")
ws = [2, 3, 4, 5, 6.6, 8, 10, 13]
ax[1].plot(ws, [ex["width"][str(w)]["flux"] for w in ws], "o-", c=ACC, ms=3, label="flux")
ax[1].plot(ws, [ex["width"][str(w)]["sn"] for w in ws], "s--", c=WARN, ms=3, label="S/N (propagated)")
ax[1].axvline(6.6, c=GREY, ls=":", lw=0.8); ax[1].axvline(t["pitch"] / 2, c=GREY, ls="-.", lw=0.6)
ax[1].text(t["pitch"] / 2 + 0.2, 0.4, "pitch/2", fontsize=8, color=GREY)
ax[1].set_xlabel("half-width (rows)"); ax[1].set_ylabel("relative to ±6.6"); ax[1].legend()
labs = ["boxcar", "optimal 8.2", "optimal 12", "joint 8.2", "joint gl"]
fl = [1.0] + [e2[k]["flux"] for k in labs[1:]]; sn = [1.0] + [e2[k]["sn_emp"] for k in labs[1:]]
x = np.arange(len(labs))
ax[2].bar(x - 0.18, fl, 0.36, color=ACC, label="flux"); ax[2].bar(x + 0.18, sn, 0.36, color=ACC2, label="S/N (empirical)")
ax[2].set_xticks(x); ax[2].set_xticklabels(["boxcar", "optimal\n8.2", "optimal\n12", "legacy\njoint 8.2", "joint\nmodel"], fontsize=8)
ax[2].set_ylim(0.85, max(1.12, 1.05 * max(fl + sn))); ax[2].set_ylabel("relative to boxcar"); ax[2].legend(loc="upper center", ncol=2, fontsize=8)
fig.tight_layout(); save(fig, "extract")

# apertures -------------------------------------------------------------------------------
a = J["aper"]; w = np.array(a["widths"])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.0))
ax[0].fill_between(w, np.array(a["C"]["10"]) * 100, np.array(a["C"]["90"]) * 100, color=ACC2, alpha=0.5, lw=0)
ax[0].plot(w, np.array(a["C"]["50"]) * 100, c=ACC); ax[0].set_yscale("log")
ax[0].set_xlabel("half-width (rows)"); ax[0].set_ylabel("contamination (%)")
for tt in (1, 2, 5):
    ax[0].axhline(tt, c=GREY, lw=0.4, ls="--")
from scipy.special import ndtr  # noqa: E402
s = a["sigma_med"]
ax[1].plot(w, ndtr(w / s) - ndtr(-w / s), c=ACC, label=f"Gaussian core, σ = {s:.2f} rows")
ax[1].plot(w, np.array(a["E"]["50"]), c=WARN, ls="--", label="incl. light outside the core")
ax[1].set_xlabel("half-width (rows)"); ax[1].set_ylabel("enclosed fraction"); ax[1].legend(loc="lower right")
for axx in ax:
    axx.axvline(6.6, c=GREY, ls=":", lw=0.8)
fig.tight_layout(); save(fig, "aper")

# flat ------------------------------------------------------------------------------------
f = J["flat"]; o = [2, 3, 4, 6, 8, 10, 12, 16]
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.0))
ax.plot(o, [f["order"][str(k)]["large"] * 100 for k in o], "o-", c=ACC, ms=3, label="large-scale residual")
ax.plot(o, [f["order"][str(k)]["edge"] * 100 for k in o], "s--", c=WARN, ms=3, label="edge deviation (first 55 columns)")
ax.axvline(f["delivered"]["order"], c=GREY, ls=":", lw=0.8); ax.set_yscale("log")
ax.set_xlabel("flatnorm.order"); ax.set_ylabel("per cent"); ax.legend(fontsize=8)
fig.tight_layout(); save(fig, "flat")

# wavelength ------------------------------------------------------------------------------
wv = J["wave2"]["order"]; o = [k for k in ("1", "2", "3", "4", "5", "7") if "rms_med" in wv[k]]
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.0))
ax.plot([int(k) for k in o], [wv[k]["rms_med"] for k in o], "o-", c=ACC, ms=3, label="median rms per fiber")
ax.plot([int(k) for k in o], [wv[k]["rms_dof"] for k in o], "s--", c=WARN, ms=3, label="rms × √(n/(n−k−1))")
ax.axvline(3, c=GREY, ls=":", lw=0.8); ax.set_xlabel("wavecal.order"); ax.set_ylabel("Å"); ax.legend()
fig.tight_layout(); save(fig, "wave")

# sky -------------------------------------------------------------------------------------
st = J["skytest"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.1))
so = [0, 1, 2]
ax[0].plot(so, [SK[f"1_{k}"]["obj_line"] for k in so], "o-", c=GREY, ms=3, label="1 zone, sky fibers")
ax[0].plot(so, [SK[f"8_{k}"]["obj_line"] for k in so], "s-", c=WARN, ms=3, label="8 zones, sky fibers")
ax[0].plot([1, 2], [st["alldel_8_1"]["objline"], st["alldel_8_2"]["objline"]], "D--", c=ACC, ms=3, label="8 zones, all fibers")
ax[0].set_yscale("log"); ax[0].set_xticks(so); ax[0].set_xlabel("skyline_order"); ax[0].set_ylabel("line residual (× error)")
ax[0].legend(fontsize=8)
cats = ["1 zone", "8 zones"]
xx = np.arange(2)
for i, (lab, key, col) in enumerate((("delivered", "del", WARN), ("sky-line gray factors", "gray", ACC))):
    L = [st[f"{key}_1_1"]["left"], st[f"{key}_8_1"]["left"]]; R = [st[f"{key}_1_1"]["right"], st[f"{key}_8_1"]["right"]]
    ax[1].bar(xx + (i - 0.5) * 0.36 - 0.09, L, 0.17, color=col, label=f"{lab}: x<0")
    ax[1].bar(xx + (i - 0.5) * 0.36 + 0.09, R, 0.17, color=col, alpha=0.45, label=f"{lab}: x>0")
ax[1].axhline(0, c=INK, lw=0.5); ax[1].set_xticks(xx); ax[1].set_xticklabels(cats)
ax[1].set_ylabel("far-fiber continuum (× error)"); ax[1].legend(fontsize=8, ncol=1, loc="lower left")
fig.tight_layout(); save(fig, "sky")

# sensitivity -----------------------------------------------------------------------------
se = J["sens"]; pw = np.array(se["points"]["w"]); pl = np.array(se["points"]["ls"])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax[0].plot(pw / 10, pl, ".", ms=1.5, c=GREY)
for o_, col, ls in ((2, ACC2, "--"), (6, ACC, "-"), (16, WARN, ":")):
    ax[0].plot(pw / 10, se["fit"][f"legendre {o_}"]["env"], c=col, ls=ls, lw=1, label=f"order {o_}")
ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("log10 sensitivity"); ax[0].legend(fontsize=8)
lo, hi = np.percentile(pl, [2, 99.5]); ax[0].set_ylim(lo - 0.05, hi + 0.05)
oo = [2, 3, 4, 6, 8, 12, 16]
for fam, col, mk in (("legendre", ACC, "o"), ("spline3", WARN, "s")):
    ax[1].plot(oo, [1000 * se["fit"][f"{fam} {k}"]["rms_mag"] for k in oo], mk + "-", c=col, ms=3, label=fam)
ax[1].set_xlabel("fluxcal.order"); ax[1].set_ylabel("rms of points (mmag)"); ax[1].legend()
fig.tight_layout(); save(fig, "sens")

# cube ------------------------------------------------------------------------------------
cu = J["cube"]; sg = [0.4, 0.5, 0.7, 1.0, 1.2]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.0))
for see, col in zip((0.8, 1.2, 1.8), (WARN, ACC, GREY)):
    m = [cu["sigma"][f"{see}_{s}"]["fwhm"] for s in sg]
    lo = [cu["sigma"][f"{see}_{s}"]["fwhm_min"] for s in sg]; hi = [cu["sigma"][f"{see}_{s}"]["fwhm_max"] for s in sg]
    ax[0].fill_between(sg, lo, hi, color=col, alpha=0.18, lw=0); ax[0].plot(sg, m, "o-", c=col, ms=3, label=f"seeing {see}″")
ax[0].axvline(0.7, c=GREY, ls=":", lw=0.8); ax[0].set_xlabel("gaussian_sigma_arcsec (″)"); ax[0].set_ylabel("reconstructed FWHM (″)")
ax[0].legend(fontsize=8)
see = [0.8, 1.2, 1.8]
mt = [cu["sigma"][f"{s}_0.7"]["total"] for s in see]
ax[1].errorbar(see, mt, yerr=[[m_ - cu["sigma"][f"{s}_0.7"]["total_min"] for m_, s in zip(mt, see)],
                              [cu["sigma"][f"{s}_0.7"]["total_max"] - m_ for m_, s in zip(mt, see)]],
               fmt="o", c=ACC, ms=3, capsize=2)
ax[1].axhline(1, c=GREY, lw=0.5, ls="--"); ax[1].set_xlabel("seeing FWHM (″)"); ax[1].set_ylabel("recovered / input flux")
fig.tight_layout(); save(fig, "cube")

# trace flexure ---------------------------------------------------------------------------
TF = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/expected.json")))["traceflex"]
L, Cv = TF["lines"], TF["curves"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
ax[0].plot(L["columns"], L["offsets"], "o", c=ACC, ms=3.5)
ax[0].axhline(L["offset"], c=INK, lw=0.9)
ax[0].axhspan(L["offset"] - L["err"], L["offset"] + L["err"], color=ACC2, alpha=0.35, lw=0)
ax[0].set_xlabel("sky-line column"); ax[0].set_ylabel("trace offset (rows)")
g = np.array(Cv["offsets"])
for m, col in (("boxcar", INK), ("optimal", ACC), ("joint", WARN)):
    ax[1].plot(g, 100 * np.abs(Cv[m]["nb"]), c=col, lw=1.2, label=m)
    ax[1].plot(g, 100 * np.abs(Cv[m]["own"]), c=col, lw=1.0, ls="--")
ax[1].axvline(L["offset"], c=GREY, ls=":", lw=0.9)
ax[1].set_xlabel("offset of the traces (rows)"); ax[1].set_ylabel("change (% of the fiber's flux)")
ax[1].legend(loc="upper center")
fig.tight_layout(); save(fig, "traceflex")
