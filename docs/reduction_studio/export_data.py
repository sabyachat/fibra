"""Data for the guided reduction page (fibra Reduction Studio).

Writes data/studio_data.json with
  coach    every parameter entry of the User Manual (pdoc_a/b/c) as HTML, with
           its default and practice value; math is left as tokens for KaTeX
  eqs      the labelled equations of the User Manual chapters (LaTeX + number)
  secs     section numbers of the User Manual
  sensraw  the standard's extinction-corrected F_nu and the catalogue, so the page
           can recompute the sensitivity points for any band_width
  flex     the flexure sweep of the User Manual
Math (inline and display) is rendered to MathML afterwards by render_math.cjs.
"""
import glob
import json
import os
import re
import sys

import numpy as np
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))

UM = FIBRA_USER_MANUAL
PR = FIBRA_PRACTICE
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FIBRA_SRC)
sys.path.insert(0, UM)

SRC = {os.path.basename(p)[3:-5]: json.load(open(p)) for p in glob.glob(os.path.join(UM, "data", "sw_*.json"))}
SRC["skytest"] = json.load(open(os.path.join(UM, "data", "skytest.json")))
SRC["expected"] = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/expected.json")))
_sk = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/skyruns/skyruns.json")))
SRC["skyruns"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("img", "audit")} for k, v in _sk["settings"].items()}
PARAMS = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/params.json")))
DEFAULT = {f"{s['section']}.{q['key']}": q["default"] for s in PARAMS for q in s["params"]}
DESC = {f"{s['section']}.{q['key']}": q["desc"] for s in PARAMS for q in s["params"]}

from fibra.config import ReductionConfig  # noqa: E402
os.chdir(PR)
_pc = ReductionConfig.load("practice.yaml"); _pc.apply_target("science")
_ps = ReductionConfig.load("practice.yaml"); _ps.apply_target("standard")
os.chdir(HERE)


def practice(key):
    sec, k = key.split(".", 1)
    tgt = _ps if sec in ("stdcor",) else _pc
    return getattr(getattr(tgt, sec), k)


import pdoc_a, pdoc_b, pdoc_c, pdoc_d  # noqa: E402
PDOC = {}
for _m in (pdoc_a, pdoc_b, pdoc_c, pdoc_d):
    PDOC.update(_m.P)
assert set(PDOC) == set(DEFAULT), (set(PDOC) ^ set(DEFAULT))

# ------------------------------------------------------------------ labels
AUX = open(os.path.join(UM, "out", "fibra_user_manual.aux")).read()
LAB = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{(\d+)\}", AUX)}
SECS = {k: v[0] for k, v in LAB.items() if k.startswith("sec:")}
_titles = {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{(sec:[^}]+)\}\{\{[^}]*\}\{\d+\}\{(.*?)\}\{(?:sub)*section", AUX)}


# ------------------------------------------------------------------ placeholders (text form)
def fmtv(v, fmt):
    if fmt in ("", "s"):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return ", ".join(fmtv(x, "s") for x in v) if v else "[ ]"
        if v is None or v == "":
            return "blank"
        if isinstance(v, float) and v == int(v) and abs(v) < 1e6:
            return f"{v:g}"
        return str(v)
    v = float(v)
    if fmt.startswith("f"):
        out = f"{v:.{int(fmt[1:])}f}"
    elif fmt == "pct2":
        out = f"{100 * v:.2f}"
    elif fmt == "pct":
        out = f"{100 * v:.1f}"
    elif fmt == "dpct":
        out = f"{100 * (v - 1):+.1f}"
    elif fmt == "d":
        out = f"{int(round(v)):,}".replace(",", "\u2009")
    elif fmt == "mag":
        out = f"{1000 * v:.1f}"
    elif fmt == "g":
        out = f"{v:g}"
    else:
        raise ValueError(fmt)
    return out.replace("-", "\u2212")


def fill(m):
    body = m.group(1)
    path, _, fmt = body.partition("|")
    if path.startswith("default:"):
        v = DEFAULT[path[8:]]
    elif path.startswith("practice:"):
        v = practice(path[9:])
    else:
        parts = path.split("/")
        v = SRC[parts[0]]
        for p in parts[1:]:
            v = v[int(p)] if isinstance(v, list) else v[p]
    return fmtv(v, fmt)


# ------------------------------------------------------------------ LaTeX -> HTML
MATH = {}


def mtok(src, display=False):
    k = f"m{len(MATH)}"
    MATH[k] = {"tex": src, "display": display}
    return f"\u27e6{k}\u27e7"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def unesc_name(s):
    return s.replace("\\_", "_").replace("\\allowbreak{}", "").replace("\\allowbreak", "")


def math_fix(s):
    """User Manual math -> KaTeX-ready LaTeX."""
    s = re.sub(r"\\p\{([^{}]+)\}", lambda m: "\\texttt{" + m.group(1).replace("\\_", "\\_") + "}", s)
    s = s.replace("\\code{", "\\texttt{")
    return s


def eqref(lbl):
    num = LAB[lbl][0]
    return f'<button type="button" class="eqref" data-eq="{lbl}">Eq.&nbsp;{num}</button>'


def secref(lbl):
    return f'<span class="secref" title="User Manual, {esc(_titles.get(lbl, ""))}">§{SECS[lbl]} (User Manual)</span>'


def tex2html(t):
    t = re.sub(r"<<([^<>]+)>>", fill, t)
    t = re.sub(r"\$([^$]+)\$", lambda m: mtok(math_fix(m.group(1))), t)
    t = re.sub(r"Eqs?\.~\\ref\{(eq:[^}]+)\}", lambda m: eqref(m.group(1)), t)
    t = re.sub(r"\\ref\{(eq:[^}]+)\}", lambda m: eqref(m.group(1)), t)
    t = re.sub(r"Sections?~\\ref\{(sec:[^}]+)\}", lambda m: secref(m.group(1)), t)
    t = re.sub(r"\\ref\{(sec:[^}]+)\}", lambda m: secref(m.group(1)), t)
    t = re.sub(r"\\p\{([^{}]+)\}", lambda m: "<code>" + esc(unesc_name(m.group(1))) + "</code>", t)
    t = re.sub(r"\\code\{([^{}]+)\}", lambda m: "<code>" + esc(unesc_name(m.group(1))) + "</code>", t)
    t = re.sub(r"\\texttt\{([^{}]+)\}", lambda m: "<code>" + esc(unesc_name(m.group(1))) + "</code>", t)
    t = re.sub(r"\\emph\{([^{}]+)\}", r"<em>\1</em>", t)
    t = re.sub(r"\\textbf\{([^{}]+)\}", r"<strong>\1</strong>", t)
    t = re.sub(r"\\textit\{([^{}]+)\}", r"<em>\1</em>", t)
    for a, b in (("\\AA{}", "Å"), ("\\AA", "Å"), ("\\,", "\u2009"), ("\\%", "%"), ("\\&", "&amp;"), ("\\_", "_"),
                 ("\\allowbreak{}", ""), ("\\ldots", "…"), ("\\dots", "…"), ("---", "—"), ("--", "–"),
                 ("~", "\u00a0"), ("``", "“"), ("''", "”"), ("\\textasciitilde{}", "~"), ("\\ ", " "),
                 ("\\#", "#"), ("\\textdegree{}", "°"), ("\\textdegree", "°"), ("\\times", "×"), ("{}", "")):
        t = t.replace(a, b)
    left = re.findall(r"\\[A-Za-z]+", re.sub(r"<[^>]+>", "", t))
    assert not left, (left, t[:200])
    return t


COACH = {}
for key, e in PDOC.items():
    d = DEFAULT[key]
    try:
        pv = practice(key)
    except Exception:
        pv = None
    ent = {k: tex2html(v) for k, v in e.items()}
    ent["default"] = d
    ent["practice"] = pv
    ent["desc"] = DESC[key]
    ent["bool"] = isinstance(d, bool)
    COACH[key] = ent

# ------------------------------------------------------------------ equations
EQS = {}
for path in sorted(glob.glob(os.path.join(UM, "tex", "[0-9][0-9]_*.tex"))):
    t = open(path).read()
    for m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", t, re.S):
        body = m.group(1)
        lm = re.search(r"\\label\{(eq:[^}]+)\}", body)
        if not lm:
            continue
        src = re.sub(r"\\label\{[^}]+\}", "", body).strip()
        src = re.sub(r"<<([^<>]+)>>", fill, src)
        k = mtok(math_fix(src), display=True)
        EQS[lm.group(1)] = {"num": LAB[lm.group(1)][0], "math": k}
used = set(re.findall(r'data-eq="(eq:[^"]+)"', json.dumps(COACH)))
assert used <= set(EQS), used - set(EQS)

# ------------------------------------------------------------------ sensitivity raw data
from fibra.containers import Spectrum  # noqa: E402
from fibra.cli import _read_std  # noqa: E402
from fibra.core import fluxcal as cfx  # noqa: E402
import contextlib, io  # noqa: E402
os.chdir(PR)
P = _pc.fluxcal
sp = Spectrum(**_read_std(P.standard))
kw = dict(catalog=P.catalog, extinction=P.extinction, telescope_diameter_m=P.telescope_diameter_m,
          catalog_scale=P.catalog_scale, catalog_units=P.catalog_units, sample_step=0.0, sample_exclude="")
with contextlib.redirect_stdout(io.StringIO()):
    sw, ls, wave, info = cfx.raw_sens_points(sp, band_width=P.band_width, **kw)
cw, cfnu = info["cat_wave"], info["cat_fnu"]
sel = (cw >= wave.min() - 120) & (cw <= wave.max() + 120)
REF = {}
for bw in (5.0, 10.0, 30.0, 50.0, 100.0):
    with contextlib.redirect_stdout(io.StringIO()):
        a, b, _, _ = cfx.raw_sens_points(sp, band_width=bw, **kw)
    REF[str(bw)] = {"w": a.tolist(), "y": b.tolist()}
SENSRAW = {"wave": wave.tolist(), "fnu": np.asarray(info["f_nu_corr"], float).tolist(),
           "cat_w": cw[sel].tolist(), "cat_fnu": np.asarray(cfnu)[sel].tolist(),
           "band_width": P.band_width, "function": P.function, "order": P.order,
           "low": P.low_reject, "high": P.high_reject, "niter": P.niter}
os.chdir(HERE)

os.makedirs("data", exist_ok=True)
json.dump({"coach": COACH, "eqs": EQS, "secs": SECS, "math": MATH, "sensraw": SENSRAW,
           "flex": SRC["flex"]}, open("data/studio_data.json", "w"))
json.dump(REF, open("data/sens_ref.json", "w"))
print(f"{len(COACH)} parameter entries, {len(EQS)} equations, {len(MATH)} math snippets, "
      f"{len(SENSRAW['wave'])} std pixels, {len(SENSRAW['cat_w'])} catalogue points")
