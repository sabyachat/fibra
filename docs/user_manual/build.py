"""Build the fibra User Manual (XeLaTeX -> PDF).

Chapter sources in tex/*.tex carry placeholders that are filled here, so every
number in the text comes from a file and a missing one stops the build:

  <<sweep/path/to/value|fmt>>   a value from data/sw_<sweep>.json (or skytest,
                                expected, skyruns), path separated by '/'
  <<default:section.key>>       the default of a parameter (fibra's params.json)
  <<practice:section.key>>      its value in the practice configuration (science)
  \\p{name}                     a parameter or code name, set in mono with
                                break points after '_' and '.'

fmt: f0..f4 fixed decimals, pct (x100, 1 dp), dpct (signed (v-1) x100, 1 dp),
d (integer with thin-space thousands), s (as is), mag (x1000 -> mmag, 1 dp).
"""
import glob
import json
import os
import re
import subprocess
import sys
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex")
OUT = os.path.join(HERE, "out")
DATA = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, FIBRA_SRC)

SRC = {os.path.basename(p)[3:-5]: json.load(open(p)) for p in glob.glob(os.path.join(DATA, "sw_*.json"))}
SRC["skytest"] = json.load(open(os.path.join(DATA, "skytest.json")))
SRC["expected"] = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/expected.json")))
_sk = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/skyruns/skyruns.json")))
SRC["skyruns"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("img", "audit")} for k, v in _sk["settings"].items()}
PARAMS = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data/params.json")))
DEFAULT = {f"{s['section']}.{q['key']}": q["default"] for s in PARAMS for q in s["params"]}
DESC = {f"{s['section']}.{q['key']}": q["desc"] for s in PARAMS for q in s["params"]}

from fibra.config import ReductionConfig                     # noqa: E402
os.chdir(FIBRA_PRACTICE)
_pc = ReductionConfig.load("practice.yaml"); _pc.apply_target("science")
_ps = ReductionConfig.load("practice.yaml"); _ps.apply_target("standard")
os.chdir(HERE)


def practice(key):
    sec, k = key.split(".", 1)
    tgt = _ps if sec in ("stdcor",) else _pc
    return getattr(getattr(tgt, sec), k)


def tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def fmtv(v, fmt):
    if fmt in ("", "s"):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return ", ".join(fmtv(x, "s") for x in v) if v else "[\\,]"
        if v is None or v == "":
            return "blank"
        if isinstance(v, float) and v == int(v) and abs(v) < 1e6:
            return f"{v:g}"
        out = tex_escape(v)
        for ch in (",", "/", ":", "\\_"):
            out = out.replace(ch, ch + "\\allowbreak{}")
        return out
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
        out = f"{int(round(v)):,}".replace(",", "\\,")
    elif fmt == "mag":
        out = f"{1000 * v:.1f}"
    elif fmt == "g":
        out = f"{v:g}"
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return out.replace("-", "$-$") if out.startswith("-") else out.replace("+", "$+$") if out.startswith("+") else out


missing = []


def fill(m):
    body = m.group(1)
    path, _, fmt = body.partition("|")
    try:
        if path.startswith("default:"):
            v = DEFAULT[path[8:]]
        elif path.startswith("practice:"):
            v = practice(path[9:])
        else:
            parts = path.split("/")
            v = SRC[parts[0]]
            for p in parts[1:]:
                v = v[int(p)] if isinstance(v, list) else v[p]
        if isinstance(v, list) and fmt not in ("", "s"):
            raise ValueError("list needs fmt s")
        return fmtv(v, fmt)
    except Exception as e:
        missing.append(f"{body}: {e!r}")
        return "??"


def pname(m):
    s = m.group(1)
    s = s.replace("\\", "").replace("_", "\\_\\allowbreak{}").replace(".", ".\\allowbreak{}")
    return "\\texttt{" + s + "}"


def ptables():
    """Appendix: every parameter with its default, the practice value where it differs,
    and fibra's own description."""
    out = []
    for s in PARAMS:
        sec = s["section"]
        out.append(f"\\subsection*{{\\texttt{{{tex_escape(sec)}}}}}\\addcontentsline{{toc}}{{subsection}}{{\\texttt{{{tex_escape(sec)}}}}}")
        out.append(f"{tex_escape(s['doc'])}\n")
        out.append("\\begin{ptab}")
        for q in s["params"]:
            key = f"{sec}.{q['key']}"
            try:
                pv = practice(key)
            except Exception:
                pv = None
            d = q["default"]
            diff = pv is not None and pv != d and not (isinstance(d, (int, float)) and isinstance(pv, (int, float)) and float(pv) == float(d))
            pr = fmtv(pv, "s") if diff else "\\textcolor{muted}{=}"
            if diff and len(str(pv)) > 28:
                pr = "\\textcolor{muted}{set}"
            name = tex_escape(q["key"]).replace("\\_", "\\_\\allowbreak{}")
            dv = fmtv(d, "s")
            if len(str(d)) > 24:
                dv = "\\textcolor{muted}{(long)}"
            out.append(f"\\texttt{{{name}}} & {dv} & {pr} & {tex_escape(q['desc'])}\\\\")
        out.append("\\end{ptab}\n")
    return "\n".join(out)


sys.path.insert(0, HERE)
import pdoc_a, pdoc_b, pdoc_c, pdoc_d                          # noqa: E402
PDOC = {}
for _m in (pdoc_a, pdoc_b, pdoc_c, pdoc_d):
    assert not set(_m.P) & set(PDOC), set(_m.P) & set(PDOC)
    PDOC.update(_m.P)
_unknown = sorted(set(PDOC) - set(DEFAULT))
assert not _unknown, f"entries for parameters fibra does not have: {_unknown}"
_undoc = sorted(set(DEFAULT) - set(PDOC))
assert not _undoc, f"parameters without an entry: {_undoc}"
LABELS = (("acts", "Acts in"), ("opts", "Options"), ("up", "Raising it"), ("down", "Lowering it"),
          ("typical", "Typical values"), ("works", "Works with"), ("signs", "Signs of a poor value"),
          ("meas", "Measured"))
USED = []


def pentry(key):
    e = PDOC[key]
    d = DEFAULT[key]
    try:
        pv = practice(key)
    except Exception:
        pv = None
    same = pv is None or pv == d or (isinstance(d, (int, float)) and not isinstance(d, bool)
                                     and isinstance(pv, (int, float)) and float(pv) == float(d))
    dv = fmtv(d, "s") if len(str(d)) <= 30 else "(long)"
    pr = "same" if same else (fmtv(pv, "s") if len(str(pv)) <= 30 else "set")
    name = key.replace("_", "\\_\\allowbreak{}").replace(".", ".\\allowbreak{}")
    out = [f"\\pentry{{{name}}}{{{dv}}}{{{pr}}}", "\\begin{pdesc}"]
    isbool = isinstance(d, bool)
    for k, lab in LABELS:
        if k not in e:
            continue
        txt = e[k]
        if isbool and k in ("up", "down"):
            lab = "On" if k == "up" else "Off"
            txt = re.sub(r"^(On|Off)\b[:,]?\s*", "", txt)
            txt = txt[:1].upper() + txt[1:]
        out.append(f"\\item[{lab}] {txt}")
    out.append("\\end{pdesc}")
    USED.append(key)
    return "\n".join(out)


def pblock(m):
    spec = m.group(1)
    keys = []
    for tok in spec.split(","):
        tok = tok.strip()
        if "." in tok:
            keys.append(tok)
        else:
            keys += [k for k in PDOC if k.split(".")[0] == tok]
    return "\n\n".join(pentry(k) for k in keys)


chapters = sorted(glob.glob(os.path.join(TEX, "[0-9][0-9]_*.tex")))
body = []
for path in chapters:
    t = open(path).read()
    t = re.sub(r"%%PARAMS:([^%]+)%%", pblock, t)
    t = re.sub(r"<<([^<>]+)>>", fill, t)
    t = re.sub(r"\\code\{(fibra\.[^{}]*)\}", r"\\p{\1}", t)
    t = re.sub(r"\\p\{([^{}]+)\}", pname, t)
    body.append(t)
body = "\n".join(body).replace("%%PARAMTABLES%%", ptables())
_dup = sorted({k for k in USED if USED.count(k) > 1}); _miss = sorted(set(PDOC) - set(USED))
assert not _dup and not _miss, (_dup, _miss)
pre = open(os.path.join(TEX, "preamble.tex")).read()
doc = pre + "\n\\begin{document}\n" + body + "\n\\end{document}\n"
if missing:
    print("MISSING VALUES:\n  " + "\n  ".join(missing))
    sys.exit(1)
for line in doc.splitlines():
    pass
texp = os.path.join(OUT, "fibra_user_manual.tex")
open(texp, "w").write(doc)
for _ in range(3):
    pr = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "fibra_user_manual.tex"],
                        cwd=OUT, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stdout[-3000:]); sys.exit(1)
log = open(os.path.join(OUT, "fibra_user_manual.log"), errors="ignore").read()
pages = re.findall(r"Output written on .*?\((\d+) pages", log)
over = re.findall(r"Overfull \\hbox \(([0-9.]+)pt", log)
undef = re.findall(r"(?:Reference|Citation) `([^']+)' .*undefined", log)
nomiss = re.findall(r"Missing character: There is no (.) ", log)
print(f"pages {pages} | overfull boxes {len(over)} (max {max(map(float, over)) if over else 0:.1f} pt) | "
      f"undefined refs {sorted(set(undef))} | missing glyphs {sorted(set(nomiss))}")
