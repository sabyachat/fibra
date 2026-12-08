"""Build the interactive fibra Practice Manual (a single self-contained HTML page).

Inputs: content.py (the text), data/answers.json and data/manual_data.json
(from build_data.py), style.css and app.js. Every {{key|fmt}} in the text is
filled from answers.json; a missing value stops the build.

Usage: python docs/practice_manual/build_html.py [output.html]
(default: docs/manuals/fibra_practice_manual.html)
"""
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content as C                                                   # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "manuals",
                                                                         "fibra_practice_manual.html")
A = json.load(open(os.path.join(DATA, "answers.json")))
MD = json.load(open(os.path.join(DATA, "manual_data.json")))
PARAMS = MD["params"]
DEFAULT = {f"{s['section']}.{q['key']}": q["default"] for s in PARAMS for q in s["params"]}
DESC = {f"{s['section']}.{q['key']}": q["desc"] for s in PARAMS for q in s["params"]}


def fmtval(v, f):
    if v is None:
        raise SystemExit(f"answer is None (format {f})")
    if f == "s":
        return str(v)
    if f == "d":
        n = int(round(float(v)))
        s = f"{abs(n):,}".replace(",", " ") if abs(n) >= 10000 else str(abs(n))
        return ("−" if n < 0 else "") + s
    m = re.fullmatch(r"f(\d)", f)
    if m:
        s = f"{float(v):.{int(m.group(1))}f}"
        return s.replace("-", "−") if s.startswith("-") else s
    raise SystemExit(f"unknown format {f!r}")


def fill(text):
    def rep(m):
        key, f = m.group(1), m.group(2) or "s"
        if key not in A:
            raise SystemExit(f"missing answer {key!r} in data/answers.json")
        return fmtval(A[key], f)
    out = re.sub(r"\{\{(\w+)(?:\|(\w+))?\}\}", rep, text)
    if "{{" in out:
        raise SystemExit(f"unfilled placeholder in: {out[:120]}")
    return out


def answer_str(v):
    if isinstance(v, str):
        return v
    v = float(v)
    if v == int(v) and abs(v) < 1e7:
        return str(int(v))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def tol_abs(tol, ans):
    if isinstance(tol, str) and tol.endswith("%"):
        return abs(float(ans)) * float(tol[:-1]) / 100.0
    return float(tol)


def default_cell(v):
    if v is None or v == "" or v == []:
        return "<span class='muted'>blank</span>"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (list, dict)):
        return html.escape(json.dumps(v))
    return html.escape(str(v))


def param_table(keys):
    rows = []
    for k in keys:
        if k not in DEFAULT:
            raise SystemExit(f"parameter {k!r} not in fibra's configuration")
        rows.append(f"<tr><td><code>{k}</code></td><td class='num'>{default_cell(DEFAULT[k])}</td>"
                    f"<td>{html.escape(DESC[k])}</td></tr>")
    return ("<div class='tbl'><table><thead><tr><th>parameter</th><th>default</th><th>what it does</th></tr>"
            "</thead><tbody>" + "".join(rows) + "</tbody></table></div>")


START_TABLE = [
    ("<code>practice.yaml</code>", "the configuration, with two targets: <code>standard</code> and <code>science</code>"),
    ("<code>raw/science/</code>", "galaxy MaNGA 12510-9102 (<code>…0156</code>, 900 s), Xe arc (<code>…0159</code>), "
                                  "QTH flat (<code>…0160</code>)"),
    ("<code>raw/standard/</code>", "standard star G138-31 (<code>…0165</code>, 150 s), Ar arc (<code>…0166</code>), "
                                   "QTH flat (<code>…0167</code>)"),
    ("<code>support/</code>", "line lists, fiber maps, standard-star table, extinction table"),
    ("<code>out/</code>", "created by the runs: <code>out/standard</code>, <code>out/science</code>"),
]


def exercise(e, n):
    p = [f"<article class='exercise' id='{e['id']}'><header><span class='ex-tag'>Exercise {n}</span>"
         f"<h3>{fill(e['title'])}</h3></header><p class='goal'>{fill(e['goal'])}</p>"]
    p.append("<ol class='steps'>" + "".join(f"<li>{fill(s)}</li>" for s in e["steps"]) + "</ol>")
    for c in e["cmds"]:
        p.append(f"<div class='cmd'><pre><code>{html.escape(c)}</code></pre>"
                 f"<button type='button' class='copy'>Copy</button></div>")
    if e["checks"]:
        p.append("<div class=checks>")
        for i, c in enumerate(e["checks"]):
            if c["answer"] not in A:
                raise SystemExit(f"missing answer {c['answer']!r}")
            ans = A[c["answer"]]
            cid = f"E{n}-{i}"
            tol = 0 if c["kind"] == "choice" else tol_abs(c["tol"], ans)
            p.append(f"<div class='check' data-id='{cid}' data-kind='{c['kind']}' data-answer='{html.escape(answer_str(ans))}' "
                     f"data-tol='{tol:.6g}' data-unit='{html.escape(c.get('unit', ''))}'><label for='{cid}-in'>{fill(c['label'])}</label>"
                     "<div class='check-row'>")
            if c["kind"] == "choice":
                opts = c["options"].split(",")
                if str(ans) not in opts:
                    raise SystemExit(f"{cid}: answer {ans!r} not among the options {opts}")
                p.append(f"<select id='{cid}-in'><option value=''>choose…</option>"
                         + "".join(f"<option>{html.escape(o)}</option>" for o in opts) + "</select>")
            else:
                p.append(f"<input id='{cid}-in' inputmode='decimal' autocomplete='off' placeholder='your value'>"
                         + (f"<span class=unit>{c.get('unit', '')}</span>" if c.get("unit", "") else ""))
            p.append("<button type='button' class='btn'>Check</button></div><p class='check-fb' aria-live='polite'></p></div>")
        p.append("</div>")
    if e["see"]:
        p.append("<div class=look><h4>What you should see</h4><ul>" + "".join(f"<li>{fill(s)}</li>" for s in e["see"])
                 + "</ul></div>")
    p.append("</article>")
    return "".join(p)


def chapter(ch, exn):
    h = [f"<section class='chapter' id='{ch['id']}'><header class='ch-head'>"]
    if ch["num"]:
        h.append(f"<span class='ch-num'>{ch['num']}</span>")
    h.append(f"<h2>{ch['title']}</h2>")
    if ch["stage"]:
        h.append(f"<span class='stage-pill'>{ch['stage']}</span>")
    h.append(f"</header><div class='prose'>{fill(ch['prose'])}</div>")
    if ch["id"] == "start":
        h.append("<div class='tbl'><table><thead><tr><th>Folder / file</th><th>Content</th></tr></thead><tbody>"
                 + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in START_TABLE) + "</tbody></table></div>")
    if ch["explorer"]:
        x = ch["explorer"]
        if x["id"] not in MD["explorer"]:
            raise SystemExit(f"no explorer data for {x['id']!r}")
        h.append(f"<section class='explorer' id='ex-{x['id']}' aria-label='Explorer: {html.escape(ch['title'])}'>"
                 f"<div class='ex-head'><span class='ex-kicker'>Explore with the practice data</span>"
                 f"<p>{fill(x['caption'])}</p></div><div class='ex-body'><div class='ex-fig'></div>"
                 f"<div class='ex-side'><div class='ex-ctl'></div><div class='ex-stats'></div></div></div></section>")
    if ch["look"]:
        h.append("<div class='look'><h4>What to look for</h4><ul>" + "".join(f"<li>{fill(s)}</li>" for s in ch["look"])
                 + "</ul></div>")
    if ch["params"]:
        h.append("<details class='params'><summary>Parameters of this stage <span class='muted'>(from fibra's own "
                 "descriptions)</span></summary>" + param_table(ch["params"]) + "</details>")
    for e in ch["exercises"]:
        h.append(exercise(e, exn))
        exn += 1
    h.append("</section>")
    return "".join(h), exn


def reference():
    n = sum(len(s["params"]) for s in PARAMS)
    h = [f"<section class='chapter' id='reference'><header class='ch-head'><h2>Parameter reference</h2></header>"
         f"<div class='prose'><p>All {n} parameters of a fibra configuration, with the default of a new configuration "
         f"and fibra's own description (generated from the code of version {C.VERSION}). The practice configuration "
         f"changes some of them for SMI-300.</p></div><label class='search' for='ref-search'><span>Find a parameter"
         f"</span><input id='ref-search' type='search' placeholder='e.g. sigclip, order, sky'></label>"]
    for s in PARAMS:
        h.append(f"<div class='ref-sec'><h3><code>{s['section']}</code> <span class='muted'>— {html.escape(s['doc'])}"
                 f"</span></h3>" + param_table([f"{s['section']}.{q['key']}" for q in s["params"]]) + "</div>")
    h.append("</section>")
    return "".join(h)


def build():
    toc, body, exn = [], [], 0
    for ch in C.CHAPTERS:
        num = f"<span class=toc-n>{ch['num']}</span>" if ch["num"] else ""
        toc.append(f"<li><a href='#{ch['id']}'>{num}{ch['title']}</a></li>")
        b, exn = chapter(ch, exn)
        body.append(b)
    toc.append("<li><a href='#reference'>Parameter reference</a></li>")
    body.append(reference())
    facts = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in C.FACTS)
    data = json.dumps(MD, separators=(",", ":")).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{C.TITLE}</title>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="{C.SUBTITLE}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap">
<style>
{open(os.path.join(HERE, "style.css")).read()}
</style></head><body>
<div class="page">
<header class="masthead">
  <div class="mast-inner">
    <p class="kicker">fibra {C.VERSION} · practice course</p>
    <h1>{C.TITLE}</h1>
    <p class="sub">{C.SUBTITLE}</p>
    <dl class="facts">{facts}</dl>
  </div>
  <div class="spectrum-rule" aria-hidden="true"></div>
</header>
<div class="layout">
  <nav class="toc" aria-label="Chapters">
    <p class="toc-title">Chapters</p>
    <ol>{''.join(toc)}</ol>
    <div class="progress"><div class="progress-track"><div id="progress-bar"></div></div><p id="progress"></p>
    <button type="button" id="reset-checks" class="btn-quiet">Clear my answers</button></div>
  </nav>
  <main class="content">{''.join(body)}
  <footer class="foot"><p>Practice data: SALT programme 2024-2-COM-002 (SMI-300 commissioning), right CCD, released with fibra for training.
  Every explorer runs fibra's own formulas in your browser on these data; the exercise answers are fibra {C.VERSION} runs of the practice set.</p></footer>
  </main>
</div>
</div>
<script id="manual-data" type="application/json">{data}</script>
<script>
{open(os.path.join(HERE, "app.js")).read()}
</script>
</body></html>
"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(page)
    print(f"[html] {OUT}: {len(page) / 1e6:.2f} MB, {exn} exercises")


if __name__ == "__main__":
    build()
