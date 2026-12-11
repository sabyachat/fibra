"""Assemble the fibra Reduction Studio: one self-contained HTML page."""
import html
import json
import os
import re
import sys
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = FIBRA_PRACTICE_MANUAL
sys.path.insert(0, MAN)
os.chdir(MAN)
import content as C  # noqa: E402
os.chdir(HERE)


def md(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<em>\1</em>", t)
    return t


EX = json.load(open(os.path.join(MAN, "data", "manual_data.json")))["explorer"]
EX.pop("sens", None); EX.pop("flex", None)
SD = json.load(open(os.path.join(HERE, "data", "studio_data.json")))
X2 = json.load(open(os.path.join(FIBRA_USER_MANUAL, "data/sw_extract2.json")))
EXP = json.load(open(os.path.join(MAN, "data", "expected.json")))
sys.path.insert(0, MAN)
import build_html as BH  # noqa: E402  (fills the {{key|fmt}} values of the Practice Manual text)
intros = {ch["id"]: [p for p in re.findall(r"<p>(.*?)</p>", BH.fill(ch["prose"]), flags=re.S)] for ch in C.CHAPTERS}
data = {"explorer": EX, "coach": SD["coach"], "eqs": SD["eqs"], "math": {k: {"html": v["html"]} for k, v in SD["math"].items()},
        "sensraw": SD["sensraw"], "flex": SD["flex"], "extract2": X2, "expected": EXP, "intros": intros}

app = open(os.path.join(MAN, "app.js")).read()
a = app.index("  // ---------------------------------------------------------------- canvas plotting")
b = app.index("  // ---------------------------------------------------------------- controls")
c = app.index("  function explorerShell(id)")
plotlib = app[a:c]
js = open(os.path.join(HERE, "studio.js")).read()
assert "/*@@PLOT@@*/" in js
js = js.replace("/*@@PLOT@@*/", plotlib)
compute = app[:app.index("// fibra practice manual: explorers")]   # FX, the browser ports of fibra's code
sensraw = open(os.path.join(HERE, "sensraw.js")).read().replace('if (typeof module !== "undefined") module.exports = { rawSensPoints };', "")
cssx = open(os.path.join(HERE, "studio.css")).read()
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>fibra Reduction Studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="A guided reduction of the SMI-300 practice set with fibra, step by step, with a coach for every parameter">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap">
<style>{cssx}</style>
</head><body>
<div class="page">
<header class="masthead">
  <div><p class="kicker">fibra 0.2.10 · guided practice</p><h1>fibra Reduction Studio</h1>
  <p class="sub">Reduce a real SMI-300 observation stage by stage, with a coach that explains each parameter as you set it.</p></div>
  <p class="obsline"><span>SALT RSS · SMI-300</span><span>MaNGA 12510-9102</span><span>2026-04-25 · PG0900</span><span>6580–7510 Å · 244 fibers</span></p>
</header>
<div class="layout">
  <nav class="rail" aria-label="Steps"><ol id="rail-list"></ol>
    <div class="rail-prog"><div class="track"><div id="rail-bar"></div></div><span id="rail-prog"></span></div></nav>
  <main id="stage" tabindex="-1"></main>
  <aside class="coach" id="coach" aria-label="Coach"><h2>Coach</h2><div id="coach-body"></div></aside>
</div>
</div>
<script id="studio-data" type="application/json">{blob}</script>
<script>{compute}</script>
<script>{sensraw}</script>
<script>{js}</script>
</body></html>
"""
out = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "manuals", "fibra_reduction_studio.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write(page)
print(f"{out}: {os.path.getsize(out) / 1e6:.2f} MB")
