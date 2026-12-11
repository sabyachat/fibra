// fibra Reduction Studio: a guided reduction of the practice set with a coach.
// Uses FX (compute.js, ports of fibra checked against it) and rawSensPoints (sensraw.js).
(() => {
  "use strict";
  const D = JSON.parse(document.getElementById("studio-data").textContent);
  const EX = D.explorer, CO = D.coach, EQ = D.eqs, MA = D.math, SR = D.sensraw, FLX = D.flex, X2 = D.extract2, EXP = D.expected;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const dec8 = (b) => Uint8Array.from(atob(b), (c) => c.charCodeAt(0));
  const decF32 = (b) => { const u = dec8(b); return Array.from(new Float32Array(u.buffer)); };
  const nn = (a) => a.map((v) => (v === null ? NaN : v));
  const fmt = (v, d = 2) => (isFinite(v) ? Number(v).toFixed(d).replace("-", "−") : "–");
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const mathify = (h) => String(h || "").replace(/⟦(m\d+)⟧/g, (_, k) => (MA[k] ? MA[k].html : ""));
  const sig2 = (x) => { if (!(x > 0)) return 0; const p = Math.pow(10, Math.floor(Math.log10(x)) - 1); return Math.round(x / p) * p; };
  let redraws = [];
  const onRedraw = (f) => { redraws.push(f); f(); };

  /*@@PLOT@@*/

  // ================================================================ state
  const KEY = "fibra-studio-v1";
  const ST = { cur: 0, accepted: {}, values: {}, tasks: {}, extra: {} };
  try { Object.assign(ST, JSON.parse(localStorage.getItem(KEY) || "{}") || {}); } catch (e) { /* storage unavailable */ }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(ST)); } catch (e) { /* storage unavailable */ } };
  const practice = (k) => CO[k].practice;
  const val = (k) => (k in ST.values ? ST.values[k] : practice(k));
  const setVal = (k, v) => { ST.values[k] = v; save(); };
  const same = (a, b) => (typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < 1e-9 : JSON.stringify(a) === JSON.stringify(b));

  // ================================================================ coach
  const LABELS = [["acts", "What it does"], ["opts", "Options"], ["up", "Raising it"], ["down", "Lowering it"], ["typical", "Typical values"],
    ["works", "Works with"], ["signs", "Signs of a poor value"], ["meas", "Measured on the practice set"]];
  const COACH = { stage: null, focus: null, evals: {} };
  const showv = (v) => (v === "" || v === null || v === undefined ? "blank" : typeof v === "boolean" ? (v ? "on" : "off") : String(v));
  function coachRender() {
    const host = $("#coach-body"); if (!host) return;
    const S = STAGES[ST.cur];
    const keys = (S && S.coach) || [];
    if (!keys.length) {
      host.innerHTML = `<p class="coach-empty">${S && S.id === "done" ? "Your configuration is on the left. Every value you chose is listed with the delivered value; the coach notes from each step are repeated beside them." : "The coach explains each parameter of a step as you use it: what it does, the equation it enters, the usual range, and what too high or too low a value looks like on these data. It also checks the value you choose."}</p>`;
      return;
    }
    if (!keys.includes(COACH.focus)) COACH.focus = keys[0];
    const chips = keys.map((k) => {
      const ev = COACH.evals[k] || { level: "info" };
      return `<button type="button" class="chip lvl-${ev.level}" data-k="${k}" aria-pressed="${k === COACH.focus}"><span class="dot" aria-hidden="true"></span>${esc(k.split(".")[1])}</button>`;
    }).join("");
    const k = COACH.focus, e = CO[k], ev = COACH.evals[k];
    const cur = S.showVal ? S.showVal(k) : val(k);
    const rows = LABELS.filter(([f]) => e[f]).map(([f, lab], q) => {
      let lbl = lab;
      if (e.bool && f === "up") lbl = "On"; if (e.bool && f === "down") lbl = "Off";
      const open = f === "acts" || f === "typical" || f === "opts";
      return `<details class="cx" ${open ? "open" : ""}><summary>${lbl}</summary><div class="cx-b">${mathify(e[f])}</div></details>`;
    }).join("");
    host.innerHTML = `<div class="chips" role="group" aria-label="Parameters of this step">${chips}</div>
      <article class="centry">
        <h3><code>${esc(k)}</code></h3>
        <dl class="cvals"><div><dt>delivered</dt><dd>${esc(showv(practice(k)))}</dd></div><div><dt>fibra default</dt><dd>${esc(showv(e.default))}</dd></div><div><dt>yours</dt><dd class="yours">${esc(showv(cur))}</dd></div></dl>
        ${ev ? `<div class="verdict lvl-${ev.level}"><span class="dot" aria-hidden="true"></span><div>${ev.msg}</div></div>` : ""}
        <div class="eqbox" hidden></div>
        ${rows}
        <p class="cdesc">fibra's own description: ${esc(e.desc)}</p>
      </article>`;
    $$(".chip", host).forEach((b) => b.addEventListener("click", () => { COACH.focus = b.dataset.k; coachRender(); }));
    $$(".eqref", host).forEach((b) => b.addEventListener("click", () => showEq(b.dataset.eq)));
  }
  function showEq(lbl) {
    const box = $("#coach-body .eqbox"); const q = EQ[lbl]; if (!box || !q) return;
    if (!box.hidden && box.dataset.eq === lbl) { box.hidden = true; return; }
    box.dataset.eq = lbl; box.hidden = false;
    box.innerHTML = `<div class="eq-num">User Manual, Eq. ${q.num}</div>${mathify(q.math)}`;
  }
  const focusParam = (k) => { if (COACH.focus !== k) { COACH.focus = k; coachRender(); } };
  function tagParam(el, k) {
    if (!el) return el;
    el.dataset.param = k;
    ["pointerdown", "focusin"].forEach((t) => el.addEventListener(t, () => focusParam(k)));
    return el;
  }
  const lastChild = (host) => host.lastElementChild;
  const ok = (msg) => ({ level: "ok", msg }), warn = (msg) => ({ level: "warn", msg }), info = (msg) => ({ level: "info", msg });

  // ================================================================ stage scaffolding
  // Each stage: id, title, stage (fibra stage), intro (html), coach [keys], build(V) -> ctx,
  // evaluate(ctx) -> {key: verdict}, stats(ctx) -> [[k, v, state]], tasks [{id, text, done(ctx), note(ctx)}]
  let V = null;               // live view of the current stage
  function refresh() {
    const S = STAGES[ST.cur]; if (!S || !V) return;
    COACH.evals = S.evaluate ? S.evaluate(V.ctx) : {};
    if (S.stats) statBlock(V.stats, S.stats(V.ctx));
    (S.tasks || []).forEach((t) => {
      const id = `${S.id}.${t.id}`;
      if (!ST.tasks[id] && t.done(V.ctx)) { ST.tasks[id] = { note: t.note ? t.note(V.ctx) : "" }; save(); }
    });
    renderTasks();
    renderVerdicts();
    coachRender();
  }
  function statBlock(host, items) {
    host.innerHTML = items.map(([k, v, s]) => `<div class="stat ${s ? "is-" + s : ""}"><span class="stat-k">${k}</span><span class="stat-v">${v}</span></div>`).join("");
  }
  function renderTasks() {
    const S = STAGES[ST.cur], host = $("#tasks"); if (!host || !S.tasks) return;
    const n = S.tasks.filter((t) => ST.tasks[`${S.id}.${t.id}`]).length;
    host.innerHTML = `<h3>Try this <span class="muted">(${n} of ${S.tasks.length})</span></h3><ol>${S.tasks.map((t) => {
      const d = ST.tasks[`${S.id}.${t.id}`];
      return `<li class="${d ? "done" : ""}"><span class="tick" aria-hidden="true">${d ? "✓" : ""}</span><div><p>${t.text}</p>${d && d.note ? `<p class="note">${d.note}</p>` : ""}</div></li>`;
    }).join("")}</ol>`;
  }
  function renderVerdicts() {
    const S = STAGES[ST.cur], host = $("#verdicts"), btn = $("#accept"); if (!host || !btn) return;
    const ev = Object.entries(COACH.evals);
    const nw = ev.filter(([, e]) => e.level === "warn").length;
    host.innerHTML = ev.map(([k, e]) => `<li class="lvl-${e.level}"><span class="dot" aria-hidden="true"></span><div><button type="button" class="linkish" data-k="${k}"><code>${esc(k.split(".")[1])}</code></button> ${e.msg}</div></li>`).join("");
    $$(".linkish", host).forEach((b) => b.addEventListener("click", () => { COACH.focus = b.dataset.k; coachRender(); $("#coach").scrollIntoView({ block: "nearest" }); }));
    const isLast = ST.cur === STAGES.length - 2;
    btn.textContent = (nw ? `Accept with ${nw} warning${nw > 1 ? "s" : ""}` : "Accept these settings") + (isLast ? " and see my configuration" : " and continue");
    btn.classList.toggle("has-warn", nw > 0);
  }

  function shell(S, idx) {
    const main = $("#stage");
    const n = STAGES.length - 2;
    main.innerHTML = `
      <header class="st-head">
        <p class="kicker">Step ${idx} of ${n}${S.stage ? ` · fibra stage <code>${S.stage}</code>` : ""}</p>
        <h2>${S.title}</h2>
      </header>
      <div class="prose">${S.intro}</div>
      <section class="work" aria-label="Interactive step">
        <div class="viz"></div>
        <div class="side"><div class="ctl-host"></div><div class="stats"></div></div>
      </section>
      <section id="tasks" class="tasks" aria-label="Tasks"></section>
      <section class="acceptbar" aria-label="Accept this step">
        <h3>Before you continue</h3>
        <ul id="verdicts" class="verdicts"></ul>
        <div class="acc-row"><button type="button" id="accept" class="btn"></button>
        <button type="button" id="reset" class="btn-quiet">Reset this step to the delivered values</button></div>
      </section>`;
    return { fig: $(".viz", main), ctl: $(".ctl-host", main), stats: $(".stats", main), ctx: {} };
  }

  // ================================================================ stages
  const intro = (id) => (D.intros[id] || []).map((p) => `<p>${mathify(p)}</p>`).join("");
  const frameKeys = ["flat", "arc", "science", "standard"];

  const STAGES = [
    // ------------------------------------------------------------ 0 welcome
    { id: "welcome", title: "Reduce the practice set, step by step", render() {
      const main = $("#stage");
      main.innerHTML = `
        <header class="st-head"><p class="kicker">Before you start</p><h2>Reduce the practice set, step by step</h2></header>
        <div class="prose">
          <p>This page takes you through a reduction of a real observation with fibra: SMI-300 on SALT, galaxy MaNGA 12510-9102, the right CCD (6580–7510 Å, 244 fibers). There are thirteen steps: a step for each fibra stage and two more for the shape of a trace. In each step you set fibra's own parameters and see their effect on the data at once.</p>
          <p>Each step has four parts:</p>
          <ol class="howto">
            <li><strong>What the stage does</strong>, in a few sentences.</li>
            <li><strong>The step itself</strong>: controls named after fibra's parameters, and figures and numbers that follow them.</li>
            <li><strong>Try this</strong>: short tasks that show what a parameter does. Each task ticks itself off when you have done it and then tells you what you saw.</li>
            <li><strong>The coach</strong> (beside or below the step): for the parameter you touch, what it does, the equation it enters, its usual range and the signs of a poor value, and a verdict on the value you chose.</li>
          </ol>
          <p>When a step looks right, accept it to open the next step. The coach flags values outside the usual range, but you can still continue. At the end the page lists your choices next to the delivered ones and gives you the lines to put in <code>practice.yaml</code> and the commands that run the reduction with fibra.</p>
          <p class="fine">Every number on this page was computed by fibra on the practice set, or is computed in your browser by ports of fibra's code checked against fibra on these data (tracing, apertures, flat fit, dispersion fit, sensitivity, telluric fit and cube). The cosmic-ray, trace-flexure, profile, sky and flexure steps show the results fibra gave for each setting offered. Each step starts from the delivered reduction of the earlier steps, so your choices are collected into your configuration rather than passed from step to step. Section and equation numbers refer to the fibra User Manual (0.2.10).</p>
        </div>
        <div class="acc-row"><button type="button" id="begin" class="btn">${Object.keys(ST.accepted).length ? "Continue where I left off" : "Start with step 1"}</button>
        ${Object.keys(ST.accepted).length ? `<button type="button" id="restart" class="btn-quiet">Start over</button>` : ""}</div>`;
      $("#begin").addEventListener("click", () => go(Object.keys(ST.accepted).length ? firstOpen() : 1));
      const r = $("#restart"); if (r) r.addEventListener("click", () => { ST.accepted = {}; ST.values = {}; ST.tasks = {}; ST.extra = {}; save(); go(1); });
      V = null;
    } },

    // ------------------------------------------------------------ 1 frames
    { id: "frames", title: "Look at the raw frames", stage: "detproc", intro: intro("frames"),
      coach: ["detproc.apply_gain", "detproc.bpm_path"],
      build(S) {
        const ctx = S.ctx; ctx.which = "science"; ctx.seen = new Set(["science"]); ctx.lo = 0; ctx.hi = 255;
        S.fig.innerHTML = `<div class="frames-grid"><figure><canvas id="fr-thumb" aria-label="Whole frame"></canvas><figcaption>Whole frame, binned 8 × 8; the box marks the zoom</figcaption></figure><figure><canvas id="fr-zoom" aria-label="Zoom"></canvas><figcaption id="fr-zcap"></figcaption></figure></div>`;
        segmented(S.ctl, "fr-which", "Frame", [["flat", "Flat"], ["arc", "Arc"], ["science", "Galaxy"], ["standard", "Standard"]], ctx.which, (v) => { ctx.which = v; ctx.seen.add(v); draw(); });
        slider(S.ctl, "fr-lo", "Black point", 0, 200, 1, 0, (v) => v, (v) => { ctx.lo = v; draw(); });
        slider(S.ctl, "fr-hi", "White point", 40, 255, 1, 255, (v) => v, (v) => { ctx.hi = v; draw(); });
        const q = document.createElement("div"); q.className = "ctl quiz";
        q.innerHTML = `<label for="fr-lamp" class="ctl-label">Which lamp lit the science arc?</label><select id="fr-lamp"><option value="">choose…</option><option>Xe</option><option>Ar</option><option>ThAr</option><option>QTH1 - QTH2</option></select><p class="qfb" aria-live="polite"></p>`;
        S.ctl.appendChild(q);
        $("#fr-lamp").addEventListener("change", (e) => { ctx.lamp = e.target.value; const right = ctx.lamp === EX.frames.arc.lamp; $(".qfb", q).textContent = ctx.lamp ? (right ? "Right: the header of the arc frame says LAMPID = " + EX.frames.arc.lamp + "." : "Not this lamp; open the arc frame and read LAMPID in the panel below.") : ""; refresh(); });
        const cache = {}; const arr = (k, key) => cache[k + key] || (cache[k + key] = dec8(EX.frames[k][key]));
        function draw() {
          const F = EX.frames[ctx.which], th = arr(ctx.which, "thumb"), zm = arr(ctx.which, "zoom"), lo = ctx.lo, hi = ctx.hi;
          const map = (v) => { const t = Math.min(1, Math.max(0, (v - lo) / Math.max(1, hi - lo))); const c = Math.round(255 * t); return [c, c, c]; };
          drawImage($("#fr-thumb"), F.tw, F.th, (i, j) => th[(F.th - 1 - j) * F.tw + i], map, 1.15, (g, w, h) => {
            const sx = w / F.tw / 8, sy = h / F.th / 8; g.strokeStyle = css("--accent"); g.lineWidth = 2;
            g.strokeRect(F.zoom_cols[0] * sx, h - F.zoom_rows[1] * sy, (F.zoom_cols[1] - F.zoom_cols[0]) * sx, (F.zoom_rows[1] - F.zoom_rows[0]) * sy);
          });
          drawImage($("#fr-zoom"), F.zw, F.zh, (i, j) => zm[(F.zh - 1 - j) * F.zw + i], map, 0.5 * 1.15 * 2);
          $("#fr-zcap").textContent = `Zoom: rows ${F.zoom_rows[0]}–${F.zoom_rows[1]}, columns ${F.zoom_cols[0]}–${F.zoom_cols[1]} (about 6840–7075 Å)`;
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => { const F = EX.frames[c.which]; return [["OBJECT", F.object], ["EXPTIME", F.exptime + " s"], ["LAMPID", F.lamp], ["file", F.file]]; },
      evaluate: () => ({ "detproc.apply_gain": info("The practice frames were bias-subtracted and gain-corrected at SALT (prefix <code>mbxgp</code>, <code>BUNIT</code> electrons), so here <code>detproc</code> only starts the variance of every pixel.") }),
      tasks: [
        { id: "all", text: "Open all four frames: flat, arc, galaxy and standard.", done: (c) => c.seen.size === 4,
          note: () => "The flat lights every fiber smoothly; the arc shows vertical lines that cross all fibers at a single wavelength; in the galaxy frame the vertical lines are night-sky emission and the galaxy is a group of brighter traces; the standard star lights only a few fibers." },
        { id: "lamp", text: "Answer the question in the controls: which lamp lit the science arc?", done: (c) => c.lamp === EX.frames.arc.lamp,
          note: () => `fibra types the frames from these header cards (<code>OBJECT</code>, <code>LAMPID</code>, <code>EXPTIME</code>) and picks the line list of the lamp (here Xe for the science, Ar for the standard).` },
        { id: "stretch", text: "On the galaxy frame, move the white point down below 60 to bring out the faint fibers.", done: (c) => c.which === "science" && c.hi < 60,
          note: () => "At this stretch the galaxy fibers saturate the display, and the sky-line pattern and single bright pixels (cosmic rays, the next step) stand out across the frame." },
      ] },

    // ------------------------------------------------------------ 2 cosmic rays
    { id: "cosmic", title: "Remove cosmic rays", stage: "cosrem", intro: intro("cosmic"),
      coach: ["cosrem.sigclip", "cosrem.contrast", "cosrem.grow"],
      build(S) {
        const C = EX.cosmic, G = C.grid, img = dec8(C.img), ctx = S.ctx;
        ctx.s = val("cosrem.sigclip"); ctx.c = val("cosrem.contrast"); ctx.g = val("cosrem.grow"); ctx.show = true; ctx.seenG = new Set([ctx.g]); ctx.seenS = new Set([ctx.s]); ctx.seenC = new Set([ctx.c]);
        S.fig.innerHTML = `<canvas id="cr-img" aria-label="Galaxy frame cutout with flagged pixels in red"></canvas><p class="hint">Rows ${C.rows[0]}–${C.rows[1]}, columns ${C.cols[0]}–${C.cols[1]} of the galaxy frame (about 7030–7170 Å). Red pixels are flagged and replaced.</p>`;
        segmented(S.ctl, "cr-s", "sigclip", G.sigclip.map((v) => [v, String(v)]), ctx.s, (v) => { ctx.s = +v; ctx.seenS.add(+v); setVal("cosrem.sigclip", +v); draw(); }); tagParam(lastChild(S.ctl), "cosrem.sigclip");
        segmented(S.ctl, "cr-c", "contrast", G.contrast.map((v) => [v, String(v)]), ctx.c, (v) => { ctx.c = +v; ctx.seenC.add(+v); setVal("cosrem.contrast", +v); draw(); }); tagParam(lastChild(S.ctl), "cosrem.contrast");
        segmented(S.ctl, "cr-g", "grow", G.grow.map((v) => [v, String(v)]), ctx.g, (v) => { ctx.g = +v; ctx.seenG.add(+v); setVal("cosrem.grow", +v); draw(); }); tagParam(lastChild(S.ctl), "cosrem.grow");
        check(S.ctl, "cr-show", "Show flagged pixels", true, (v) => { ctx.show = v; draw(); });
        const cache = {};
        function mask(key) { if (cache[key]) return cache[key]; const b = dec8(C.masks[key]); const m = new Uint8Array(C.w * C.h); for (let k = 0; k < m.length; k++) m[k] = (b[k >> 3] >> (7 - (k & 7))) & 1; return (cache[key] = m); }
        function draw() {
          const key = `${ctx.s}_${ctx.c}_${ctx.g}`, mk = mask(key); ctx.key = key;
          drawImage($("#cr-img"), C.w, C.h, (i, j) => img[(C.h - 1 - j) * C.w + i], (v, i, j) => (ctx.show && mk[(C.h - 1 - j) * C.w + i] ? [220, 40, 40] : [v, v, v]), C.h / C.w);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => { const C = EX.cosmic; return [["hits in the cutout", C.hits[c.key]], ["flagged pixels", C.counts[c.key]], ["delivered settings", C.counts[`${C.default.sigclip}_${C.default.contrast}_${C.default.grow}`] + " px"]]; },
      evaluate(c) {
        const C = EX.cosmic, H = (s, cc, g) => C.hits[`${s}_${cc}_${g}`], N = (s, cc, g) => C.counts[`${s}_${cc}_${g}`];
        const e = {};
        const s = c.s, full = EXP.cosrem || {};
        e["cosrem.sigclip"] = s < 4 ? warn(`Below the usual 4–6. In this cutout the same ${H(s, c.c, c.g)} hits are found, but on the whole frame fibra flagged ${full["3"]} pixels at 3 against ${full["5"]} at 5: the extra flags are noise peaks.`)
          : s > 6 ? info(`Above the usual 4–6: faint hits near the noise are kept (${full["8"]} pixels flagged on the whole frame at 8, against ${full["5"]} at 5).`)
          : ok(`Within the usual 4–6. ${H(s, c.c, c.g)} hits in the cutout.`);
        e["cosrem.contrast"] = c.c < 2 ? warn(`Below the usual 2–5: sharp but real structure (a narrow emission line, a fiber edge) can pass the contrast test. ${H(c.s, c.c, c.g)} hits here against ${H(c.s, 3, c.g)} at 3.`)
          : c.c > 5 ? info("Above the usual 2–5: hits on a bright background can fail the contrast test and stay.")
          : ok("Within the usual 2–5.");
        const a0 = N(c.s, c.c, 0), a2 = N(c.s, c.c, 2), a5 = N(c.s, c.c, 5);
        e["cosrem.grow"] = c.g === 0 ? warn(`No growth: the faint edges of each hit stay in the data. The ${H(c.s, c.c, 0)} hits cover only ${a0} pixels at 0, ${a2} at 2.`)
          : c.g <= 2 ? ok(`Within the usual 1–2: ${N(c.s, c.c, c.g)} pixels replaced.`)
          : info(`Above the usual 1–2 (the delivered value is 5): ${N(c.s, c.c, c.g)} pixels replaced against ${a2} at 2. A wider margin is safe for the edges, at the cost of replacing more good pixels.`);
        return e;
      },
      tasks: [
        { id: "grow", text: "Set <code>grow</code> to 0 and then to 5, and compare the red areas.", done: (c) => c.seenG.has(0) && c.seenG.has(5),
          note: (c) => { const C = EX.cosmic; return `The hits are the same; only the margin changes: ${C.counts[`${c.s}_${c.c}_0`]} pixels at grow 0, ${C.counts[`${c.s}_${c.c}_5`]} at grow 5.`; } },
        { id: "sig", text: "Lower <code>sigclip</code> to 3 and raise it to 8.", done: (c) => c.seenS.has(3) && c.seenS.has(8),
          note: (c) => { const C = EX.cosmic; return `In this cutout the hits stand far above the noise: ${C.hits[`3_${c.c}_${c.g}`]} hits at 3 and ${C.hits[`8_${c.c}_${c.g}`]} at 8. On the whole frame fibra flags ${EXP.cosrem["3"]} pixels at 3 and ${EXP.cosrem["8"]} at 8 (grow 5): the threshold matters mostly for faint hits.`; } },
        { id: "con", text: "Try <code>contrast</code> 1.5 and 5.", done: (c) => c.seenC.has(1.5) && c.seenC.has(5),
          note: (c) => { const C = EX.cosmic; return `${C.hits[`${c.s}_1.5_${c.g}`]} hits at contrast 1.5, ${C.hits[`${c.s}_5_${c.g}`]} at 5. The contrast test compares a pixel's sharpness with the local fine structure (Eq. 4.2 of the User Manual).`; } },
      ] },

    // ------------------------------------------------------------ 3 tracing
    { id: "trace", title: "Find the fiber traces", stage: "extract", intro: intro("trace"),
      coach: ["extract.nsum", "extract.peak_prominence", "extract.peak_distance", "extract.n_fibers_target"],
      build(S) {
        const T = EX.trace, P = {}, ctx = S.ctx; Object.keys(T.profiles).forEach((k) => (P[k] = decF32(T.profiles[k])));
        ctx.ns = String(val("extract.nsum")); if (!P[ctx.ns]) ctx.ns = String(T.nsum_default);
        ctx.prom = val("extract.peak_prominence"); ctx.dist = val("extract.peak_distance"); ctx.pin = val("extract.n_fibers_target") > 0; ctx.r0 = 1700; ctx.min = { prom: ctx.prom, dist: ctx.dist };
        ctx.maxDist = ctx.dist; ctx.minProm = ctx.prom;
        S.fig.innerHTML = `<canvas id="tr-plot" aria-label="Cross-dispersion profile of the flat with detected peaks"></canvas><p class="hint">The flat at column ${T.ref_col}, summed over <code>nsum</code> columns; red dots are the peaks fibra would keep.</p>`;
        segmented(S.ctl, "tr-ns", "nsum", Object.keys(P).map((k) => [k, k]), ctx.ns, (v) => { ctx.ns = v; setVal("extract.nsum", +v); draw(); }); tagParam(lastChild(S.ctl), "extract.nsum");
        slider(S.ctl, "tr-prom", "peak_prominence", 0, 4, 0.01, Math.log10(Math.max(1, ctx.prom)), (v) => sig2(Math.pow(10, v)), (v) => { ctx.prom = sig2(Math.pow(10, v)); ctx.minProm = Math.min(ctx.minProm, ctx.prom); setVal("extract.peak_prominence", ctx.prom); draw(); }); tagParam(lastChild(S.ctl), "extract.peak_prominence");
        slider(S.ctl, "tr-dist", "peak_distance (rows)", 0, 25, 0.5, ctx.dist, (v) => v, (v) => { ctx.dist = v; ctx.maxDist = Math.max(ctx.maxDist, v); setVal("extract.peak_distance", v); draw(); }); tagParam(lastChild(S.ctl), "extract.peak_distance");
        check(S.ctl, "tr-pin", `n_fibers_target = ${T.target}`, ctx.pin, (v) => { ctx.pin = v; setVal("extract.n_fibers_target", v ? T.target : 0); draw(); }); tagParam(lastChild(S.ctl), "extract.n_fibers_target");
        slider(S.ctl, "tr-win", "Rows shown from", 0, 3600, 20, ctx.r0, (v) => `${v}–${v + 500}`, (v) => { ctx.r0 = v; draw(); });
        function draw() {
          const prof = P[ctx.ns]; let pk = FX.findPeaks(prof, ctx.prom, ctx.dist).filter((p) => p >= T.y_low && p <= T.y_high); ctx.nraw = pk.length;
          if (ctx.pin && pk.length > T.target) pk = pk.map((p) => [prof[p], p]).sort((a, b) => b[0] - a[0]).slice(0, T.target).map((a) => a[1]).sort((a, b) => a - b);
          const sp = FX.spacing(pk); Object.assign(ctx, { n: pk.length, pitch: sp.pitch, wide: sp.wide, close: sp.close });
          const r0 = ctx.r0, span = 500, xs = [], ys = []; for (let r = r0; r < Math.min(T.ny, r0 + span); r++) { xs.push(r); ys.push(prof[r]); }
          const inw = pk.filter((p) => p >= r0 && p < r0 + span);
          plot($("#tr-plot"), 0.42, [{ x0: r0, x1: r0 + span, y0: Math.min(0, ...ys), y1: Math.max(...ys) * 1.08, xlabel: "detector row", ylabel: `counts (sum of ${ctx.ns} columns)`,
            series: [{ x: xs, y: ys, color: css("--ink"), width: 1.1 }, { x: inw, y: inw.map((p) => prof[p]), kind: "points", color: css("--accent"), size: 3.2 }] }]);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["peaks kept", c.n, c.n === EX.trace.target ? "ok" : "warn"], ["median pitch", fmt(c.pitch, 1) + " rows"], ["gaps > 1.5 × pitch", c.wide, c.wide === 6 ? "ok" : "warn"], ["gaps < 0.6 × pitch", c.close, c.close === 0 ? "ok" : "warn"]],
      evaluate(c) {
        const T = EX.trace, e = {}, good = c.n === T.target && c.close === 0;
        e["extract.peak_prominence"] = c.nraw === T.target && c.close === 0 ? ok(`Detection alone finds all ${T.target} fibers, with no gap under 0.6 times the pitch.`)
          : c.nraw > T.target ? warn(`${c.nraw} peaks before any pinning: noise between fibers or the wings of bright fibers pass. Raise it.`)
          : warn(`${c.nraw} peaks: the faintest fibers fall below the threshold. Lower it.`);
        e["extract.peak_distance"] = c.dist > c.pitch ? warn(`Above the pitch (${fmt(c.pitch, 1)} rows): neighbouring fibers are merged into a single peak.`)
          : c.dist < 0.5 * c.pitch ? info(`Below half the pitch: it no longer stops a fiber from being found twice; the usual value is about 0.7 of the pitch (${fmt(0.7 * c.pitch, 1)} rows).`)
          : ok(`About ${fmt(c.dist / c.pitch, 2)} of the pitch.`);
        e["extract.nsum"] = +c.ns === 1 ? warn("A single column: the profile carries the full pixel noise and noise peaks compete with faint fibers. The usual range is 5–21.") : ok("Sums enough columns to lift faint fibers above the noise; the prominence threshold scales with it.");
        e["extract.n_fibers_target"] = !c.pin ? (good ? ok("Off, and detection alone gives the right count.") : info("Off: the count is what detection gives.")) : (c.nraw === T.target ? ok("Pinned to the fiber map's count, which detection also finds.") : warn(`Pinned, but detection alone finds ${c.nraw}: pinning keeps the brightest ${T.target} and hides the detection problem.`));
        return e;
      },
      tasks: [
        { id: "low", text: "Lower <code>peak_prominence</code> below 50.", done: (c) => c.minProm < 50, note: (c) => `With little prominence required, noise in the troughs and the wings of bright fibers add peaks, and the spacing check reports gaps under 0.6 times the pitch.` },
        { id: "far", text: "Raise <code>peak_distance</code> above the pitch, to 16 rows or more.", done: (c) => c.maxDist >= 16, note: () => "Two fibers closer than the distance cannot both be peaks: neighbours are merged and the count drops." },
        { id: "ok", text: `Find settings that give exactly ${EX.trace.target} peaks with <code>n_fibers_target</code> off and no close gaps.`, done: (c) => !c.pin && c.n === EX.trace.target && c.close === 0, note: (c) => `Done with nsum ${c.ns}, prominence ${c.prom}, distance ${c.dist}. The six wide gaps that remain are real gaps of the SMI-300 pseudo-slit.` },
      ] },

    // ------------------------------------------------------------ trace flexure
    { id: "traceflex", title: "Check the traces against the flat", stage: "traceflex", intro: intro("traceflex"),
      coach: ["traceflex.apply", "traceflex.threshold", "traceflex.width_tolerance"],
      build(S) {
        const E = EX.traceflex, L = E.lines, C = E.curves, ctx = S.ctx, g = C.offsets;
        ctx.apply = val("traceflex.apply"); ctx.thr = val("traceflex.threshold"); ctx.meth = E.method === "joint" || E.method === "optimal" ? E.method : "boxcar";
        ctx.applies = new Set([ctx.apply]); ctx.meths = new Set([ctx.meth]); ctx.thrs = [ctx.thr];
        S.fig.innerHTML = `<canvas id="tf-plot" aria-label="Trace offset at the sky lines and its expected effect"></canvas>
          <p class="hint">Top: the offset of the galaxy frame's traces from the flat's at each sky line. Bottom: the change that an offset causes, from the flat model (the larger of a neighbour's light and the fiber's own flux), for the method you pick; the dashed line is the threshold.</p>`;
        segmented(S.ctl, "tf-apply", "apply", ["ask", "auto", "yes", "no"].map((v) => [v, v]), ctx.apply, (v) => { ctx.apply = v; ctx.applies.add(v); setVal("traceflex.apply", v); draw(); }); tagParam(lastChild(S.ctl), "traceflex.apply");
        slider(S.ctl, "tf-thr", "threshold (%)", 0.1, 8, 0.1, 100 * ctx.thr, (v) => v.toFixed(1), (v) => { ctx.thr = v / 100; ctx.thrs.push(ctx.thr); setVal("traceflex.threshold", +(v / 100).toFixed(4)); draw(); }); tagParam(lastChild(S.ctl), "traceflex.threshold");
        segmented(S.ctl, "tf-meth", "extraction method", ["boxcar", "optimal", "joint"].map((v) => [v, v]), ctx.meth, (v) => { ctx.meth = v; ctx.meths.add(v); draw(); });
        function draw() {
          const eff = C[ctx.meth].effect.map((v) => 100 * Math.abs(v));
          ctx.eff = 0.01 * (function () { let k = 0; while (k < g.length - 2 && g[k + 1] < L.offset) k++; const t = (L.offset - g[k]) / (g[k + 1] - g[k]); return eff[k] + t * (eff[k + 1] - eff[k]); })();
          ctx.corrected = ctx.apply === "yes" || ((ctx.apply === "auto" || ctx.apply === "ask") && ctx.eff > ctx.thr);
          const lo = Math.min(...L.offsets) - 0.3, hi = Math.max(...L.offsets) + 0.3;
          plot($("#tf-plot"), 0.7, [
            { x0: 0, x1: Math.max(...L.columns) * 1.05 + 20, y0: lo, y1: hi, ylabel: "offset (rows)", xlabel: "sky-line column", xlabelAlways: true,
              hlines: [[L.offset, css("--accent")], [L.offset - L.err, css("--muted"), [3, 3]], [L.offset + L.err, css("--muted"), [3, 3]]],
              series: [{ x: L.columns, y: L.offsets, kind: "points", color: css("--ink"), size: 3.5 }] },
            { x0: g[0], x1: g[g.length - 1], y0: 0, y1: Math.max(...eff) * 1.08, xlabel: "offset of the traces (rows)", ylabel: "change (%)", h: 1.2,
              vlines: [[L.offset, css("--accent")]], hlines: [[100 * ctx.thr, css("--muted"), [4, 4]]],
              series: [{ x: g, y: eff, color: css("--ink"), width: 1.8 }] }]);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["offset", `${fmt(EX.traceflex.lines.offset, 3)} ± ${fmt(EX.traceflex.lines.err, 3)} rows`], ["sky lines", EX.traceflex.lines.columns.length],
        [`expected change (${c.meth})`, fmt(100 * c.eff, 2) + " %", c.eff > c.thr ? "warn" : "ok"], ["traces", c.corrected ? "moved by the offset" : "left at the flat's position", c.corrected === c.eff > 0.005 ? "ok" : "warn"]],
      evaluate(c) {
        const e = {};
        e["traceflex.apply"] = c.apply === "no" ? warn(`The offset changes a fiber's flux by ${fmt(100 * c.eff, 1)} % and is left uncorrected.`)
          : c.apply === "ask" ? info("fibra asks at the terminal; without a terminal it decides as auto. The practice configuration sets auto so every run gives the same result.")
          : ok(c.corrected ? "The traces are moved by the measured offset before the extraction." : "Not corrected.");
        e["traceflex.threshold"] = c.thr > c.eff ? warn(`Above the expected change (${fmt(100 * c.eff, 2)} %): an offset of ${fmt(EX.traceflex.lines.offset, 2)} rows would stay uncorrected with auto.`) : ok(`Below the expected change, so auto corrects this frame.`);
        e["traceflex.width_tolerance"] = info(`On this frame ${EX.traceflex.science.trwidnfl} fibers change their width by more than the tolerable ${fmt(100 * EX.traceflex.science.trwidtol, 1)} %, by more than twice their error: ${EX.traceflex.science.trwidfl || "none"}.`);
        return e;
      },
      tasks: [
        { id: "meth", text: "Compare the expected change for the three extraction methods.", done: (c) => c.meths.size === 3, note: () => { const C = EX.traceflex.curves, o = EX.traceflex.lines.offset, at = (m) => { const g = C.offsets; let k = 0; while (k < g.length - 2 && g[k + 1] < o) k++; const t = (o - g[k]) / (g[k + 1] - g[k]); return 100 * Math.abs(C[m].effect[k] + t * (C[m].effect[k + 1] - C[m].effect[k])); };
          return `At ${fmt(o, 2)} rows: ${fmt(at("boxcar"), 1)} % (boxcar), ${fmt(at("optimal"), 1)} % (optimal), ${fmt(at("joint"), 1)} % (joint). The profile methods keep their weight at the flat's position, and the light has moved away from it.`; } },
        { id: "thr", text: "Raise the threshold above the expected change, with <code>apply</code> on auto.", done: (c) => c.apply === "auto" && c.thr > c.eff, note: () => "Now auto leaves the traces at the flat's position: the extraction misses part of every fiber's light and gives it to the neighbours." },
        { id: "no", text: "Set <code>apply</code> to no.", done: (c) => c.applies.has("no"), note: () => "The offset is still measured and recorded in the header (TRREGOFF, TRREGXT); only the correction is skipped." },
      ] },

    // ------------------------------------------------------------ profile model
    { id: "profile", title: "Look at the profile of a trace", stage: "extract", intro: intro("profile"),
      coach: ["extract.joint_core", "extract.joint_wings", "extract.joint_halo"],
      build(S) {
        const P = EX.profile, n = P.prof.length, rows = Array.from({ length: n }, (_, q) => P.rows[0] + q), ctx = S.ctx;
        ctx.core = val("extract.joint_core"); ctx.cores = new Set([ctx.core]);
        S.fig.innerHTML = `<canvas id="pf-plot" aria-label="Flat cut with the whole-slit model"></canvas><p class="hint">The flat across nine fibers at column ${P.col} (with a gap of the slit), with fibra's whole-slit model for the core you choose, and the residual in per cent of the peak.</p>`;
        segmented(S.ctl, "pf-core", "joint_core", ["auto", "gaussian", "disc"].map((v) => [v, v]), ctx.core, (v) => { ctx.core = v; ctx.cores.add(v); setVal("extract.joint_core", v); draw(); }); tagParam(lastChild(S.ctl), "extract.joint_core");
        function draw() {
          ctx.used = ctx.core === "auto" ? (P.disc.rms < 0.8 * P.gaussian.rms ? "disc" : "gaussian") : ctx.core;
          const m = P[ctx.used].model, pk = P.peak, res = P.prof.map((v, q) => 100 * (v - m[q]) / pk), rr = Math.max(1, ...res.map(Math.abs)) * 1.1;
          plot($("#pf-plot"), 0.62, [
            { x0: rows[0], x1: rows[n - 1], y0: 0, y1: pk * 1.08, ylabel: "flat counts", h: 1.5, series: [{ x: rows, y: P.prof, kind: "points", color: css("--ink"), size: 1.8 }, { x: rows, y: m, color: css("--accent"), width: 1.6 }] },
            { x0: rows[0], x1: rows[n - 1], y0: -rr, y1: rr, xlabel: "detector row", ylabel: "residual (%)", hlines: [[0, css("--muted"), [4, 4]]], series: [{ x: rows, y: res, color: css("--accent"), width: 1.2 }] }]);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => { const P = EX.profile, q = P[c.used]; return [["core used", c.used === "disc" ? "flat-topped (disc)" : "Gaussian"], ["residual rms", fmt(100 * q.rms, 2) + " % of peak", c.used === "disc" ? "ok" : "warn"],
        ["core width σ", fmt(q.sigma, 2) + " rows"], ...(c.used === "disc" ? [["disc radius r_d", fmt(P.disc.rd, 2) + " rows"]] : []), ["pitch", fmt(P.pitch, 1) + " rows"]]; },
      evaluate(c) {
        const P = EX.profile, e = {};
        e["extract.joint_core"] = c.used === "gaussian" ? warn(`A Gaussian leaves ${fmt(100 * P.gaussian.rms, 2)} % residuals against ${fmt(100 * P.disc.rms, 2)} % for the flat-topped core: the shoulders go to the wing and f_l is driven toward zero.`)
          : ok(c.core === "auto" ? "auto fits both at the middle cut and keeps the flat-topped core here." : "The fiber face is a uniformly lit disc: its image is flat-topped.");
        e["extract.joint_wings"] = info(`Fitted on the flat with the whole slit. Per cut: ${P.percut.map((p) => `f_l ${fmt(p.fl, 3)}, γ ${fmt(p.gamma, 1)}`).join("; ")}. Where f_l is near zero the fit has moved the wing's light into the halo.`);
        e["extract.joint_halo"] = ok("The scattered-light halo is part of the whole-slit model.");
        return e;
      },
      tasks: [
        { id: "g", text: "Set <code>joint_core</code> to gaussian and look at the residual.", done: (c) => c.cores.has("gaussian"), note: () => "The residual oscillates at every trace: a Gaussian is too pointed at the top and too wide at the shoulders of a flat-topped profile." },
        { id: "a", text: "Set it back to auto.", done: (c) => c.cores.has("gaussian") && c.core === "auto", note: () => `auto fits both cores at the middle cut and keeps the flat-topped core when it lowers the residual by more than 20 %; here it gives ${fmt(100 * EX.profile.disc.rms, 2)} % against ${fmt(100 * EX.profile.gaussian.rms, 2)} %.` },
      ] },

    // ------------------------------------------------------------ 4 apertures and extraction
    { id: "aper", title: "Choose the apertures and the extraction method", stage: "extract", intro: intro("aper"),
      coach: ["extract.upper", "extract.lower", "extract.method", "extract.aperture_file"],
      showVal: (k) => (k === "extract.aperture_file" ? (ST.extra.aperMode === "contamination" ? `apertures for ${fmt(100 * (ST.extra.aperT || 0.02), 1)} % (fibra contam)` : "") : val(k)),
      build(S) {
        const A = EX.aper, nf = A.nfib, nc = A.ncut, ctx = S.ctx;
        const rs = (a) => Array.from({ length: nf }, (_, i) => nn(a.slice(i * nc, (i + 1) * nc)));
        const m = { nfib: nf, ncut: nc, nneigh: A.nneigh, mu: rs(A.mu), sigma: rs(A.sigma), amp: rs(A.amp), const: rs(A.const), f_core: A.f_core };
        const slit = nn(A.slit), order = slit.map((v, i) => [v, i]).filter((a) => isFinite(a[0])).sort((a, b) => a[0] - b[0]).map((a) => a[1]);
        ctx.mode = ST.extra.aperMode || "width"; ctx.W = val("extract.upper"); ctx.T = ST.extra.aperT || 0.02; ctx.method = val("extract.method"); ctx.maxW = ctx.W; ctx.modes = new Set([ctx.mode]); ctx.methods = new Set([ctx.method]);
        const k = A.cut.k, r0 = A.cut.r0, prof = nn(A.cut.prof);
        S.fig.innerHTML = `<div class="aper-grid"><figure><canvas id="ap-map" aria-label="Map over slit position and wavelength"></canvas><div id="ap-cbar" class="cbar-wrap"></div><figcaption>Rows: fibers by slit position; columns: the 15 cuts along the dispersion (6580 Å left, 7510 Å right).</figcaption></figure><figure><canvas id="ap-cut" aria-label="Flat cross-section with apertures"></canvas><figcaption>The flat near row 1950 at column ${A.cut.col}: data (dark), fitted Gaussian cores (red), apertures (shaded).</figcaption></figure></div>`;
        const segM = segmented(S.ctl, "ap-mode", "You set", [["width", "half-width"], ["contamination", "contamination"]], ctx.mode, (v) => { ctx.mode = v; ctx.modes.add(v); ST.extra.aperMode = v; save(); draw(); }); tagParam(lastChild(S.ctl), "extract.aperture_file");
        const sw = slider(S.ctl, "ap-w", "half-width = upper = −lower (rows)", 2, 12, 0.05, ctx.W, (v) => v.toFixed(2), (v) => { ctx.W = v; ctx.maxW = Math.max(ctx.maxW, v); ctx.mode = "width"; ctx.modes.add("width"); ST.extra.aperMode = "width"; segM.set("width"); setVal("extract.upper", +v.toFixed(2)); setVal("extract.lower", -(+v.toFixed(2))); draw(); }); tagParam(lastChild(S.ctl), "extract.upper");
        slider(S.ctl, "ap-t", "contamination limit (%)", 0.5, 10, 0.1, 100 * ctx.T, (v) => v.toFixed(1), (v) => { ctx.T = v / 100; ctx.mode = "contamination"; ctx.modes.add("contamination"); ST.extra.aperMode = "contamination"; ST.extra.aperT = ctx.T; save(); segM.set("contamination"); draw(); }); tagParam(lastChild(S.ctl), "extract.aperture_file");
        segmented(S.ctl, "ap-meth", "method", [["boxcar", "boxcar"], ["optimal", "optimal"], ["joint", "joint"]], ctx.method, (v) => { ctx.method = v; ctx.methods.add(v); setVal("extract.method", v); if (v !== "boxcar") setVal("extract.profile", "flat"); draw(); }); tagParam(lastChild(S.ctl), "extract.method");
        function bisectW(i, kk, t) {
          let a = 1, b = 12; const ca = FX.contamAt(m, i, kk, a); if (!isFinite(ca)) return NaN; if (ca >= t) return a;
          if (FX.contamAt(m, i, kk, b) < t) return b;
          for (let it = 0; it < 18; it++) { const c = 0.5 * (a + b); if (FX.contamAt(m, i, kk, c) < t) a = c; else b = c; }
          return a;
        }
        function draw() {
          let Wc = null, C, E;
          if (ctx.mode === "width") ({ C, E } = FX.fractions(m, -ctx.W, ctx.W, true));
          else {
            Wc = m.mu.map((row, i) => row.map((_, kk) => bisectW(i, kk, ctx.T)));
            C = Wc.map((row, i) => row.map((w, kk) => (isFinite(w) ? FX.contamAt(m, i, kk, w) : NaN)));
            E = Wc.map((row, i) => row.map((w, kk) => { const sg = m.sigma[i][kk]; return FX.ndtr(w / sg) - FX.ndtr(-w / sg); }));
          }
          const xs = prof.map((_, q) => r0 + q), fibs = [];
          for (let i = 0; i < nf; i++) if (m.mu[i][k] > r0 && m.mu[i][k] < r0 + prof.length) fibs.push(i);
          const model = xs.map((y) => fibs.reduce((s, i) => { const sg = m.sigma[i][k]; return isFinite(sg) ? s + m.amp[i][k] * Math.exp(-0.5 * Math.pow((y - m.mu[i][k]) / sg, 2)) : s; }, 0));
          const bands = fibs.map((i, q) => { const w = ctx.mode === "width" ? ctx.W : Wc[i][k]; return [m.mu[i][k] - w, m.mu[i][k] + w, q % 2 ? css("--band") : css("--band2")]; });
          plot($("#ap-cut"), 0.34, [{ x0: r0, x1: r0 + prof.length, y0: 0, y1: Math.max(...prof.filter(isFinite)) * 1.08, xlabel: "detector row", ylabel: "counts", bands,
            series: [{ x: xs, y: prof, color: css("--ink"), width: 1.1 }, { x: xs, y: model, color: css("--accent"), width: 1.2, alpha: 0.85 }] }]);
          const ny = order.length, nx = nc; let vfun, cm, lo, hi, lab, mid;
          if (ctx.mode === "width") { vfun = (i, j) => 100 * C[order[j]][i]; const t = 2; cm = (v) => CMAP.div(v <= t ? 0.5 * v / t : 0.5 + 0.5 * Math.min(1, (v - t) / (2 * t))); lo = "0%"; mid = "2%"; hi = "≥ 6%"; lab = `contamination at ±${ctx.W.toFixed(2)} rows (white = 2 %)`; }
          else { vfun = (i, j) => Wc[order[j]][i]; cm = (v) => CMAP.viridis((v - 4) / 6); lo = "4 rows"; hi = "10 rows"; lab = `half-width that keeps the contamination ≤ ${(100 * ctx.T).toFixed(1)} %`; }
          drawImage($("#ap-map"), nx, ny, (i, j) => vfun(i, ny - 1 - j), (v) => cm(v), 0.5);
          colorbar($("#ap-cbar"), ctx.mode === "width" ? (t) => cm(t * 6) : (t) => cm(4 + 6 * t), lo, hi, lab, mid);
          const flat = (a) => a.flat().filter(isFinite);
          ctx.cM = FX.median(flat(C)); ctx.eM = FX.median(flat(E)); ctx.c90 = (() => { const s = flat(C).sort((a, b) => a - b); return s[Math.floor(0.9 * (s.length - 1))]; })();
          ctx.wM = Wc ? FX.median(flat(Wc)) : ctx.W; ctx.sig = FX.median(flat(m.sigma));
          refresh();
        }
        onRedraw(draw);
      },
      stats(c) {
        const r = X2[c.method === "boxcar" ? "boxcar" : `${c.method} flat`];
        return [[c.mode === "width" ? "half-width" : "median half-width", fmt(c.wM, 2) + " rows"], ["median contamination", fmt(100 * c.cM, 2) + " %", c.cM <= 0.02 ? "ok" : c.cM <= 0.05 ? "" : "warn"],
          ["90th percentile", fmt(100 * c.c90, 2) + " %"], ["Gaussian core enclosed (median)", fmt(100 * c.eM, 1) + " %"],
          ["flux / boxcar (measured)", fmt(r.flux, 3)], ["S/N / boxcar (measured)", fmt(r.sn_emp, 3)]];
      },
      evaluate(c) {
        const e = {}, pc = (v) => fmt(100 * v, 1) + " %";
        const wtxt = c.mode === "width" ? `±${fmt(c.W, 2)} rows` : `a median of ±${fmt(c.wM, 2)} rows`;
        e["extract.upper"] = c.cM <= 0.02 ? ok(`${wtxt}: median contamination ${pc(c.cM)}, within the usual 1–2 %; ${pc(c.eM)} of the Gaussian core enclosed.`)
          : c.cM <= 0.05 ? info(`${wtxt}: median contamination ${pc(c.cM)}, above the usual 1–2 %; the aperture collects more of the neighbours' light for a small gain in the fiber's own core (${pc(c.eM)} enclosed).`)
          : warn(`${wtxt}: median contamination ${pc(c.cM)}. The aperture reaches well into the neighbouring fibers (pitch about 14.5 rows).`);
        if (c.mode === "width" && c.W < 1.25 * c.sig) e["extract.upper"] = warn(`±${fmt(c.W, 2)} rows is below 1.25 times the core σ (${fmt(c.sig, 2)} rows): only ${pc(c.eM)} of the Gaussian core is enclosed, so small trace errors change the flux.`);
        e["extract.lower"] = info("Set together with <code>upper</code> here (a symmetric aperture).");
        e["extract.aperture_file"] = c.mode === "contamination" ? info(`Per-fiber widths for a ${fmt(100 * c.T, 1)} % limit; fibra writes them to an aperture table with <code>fibra contam … --apply</code> (the command is in your configuration at the end).`) : info("Off: the same half-width for every fiber.");
        const r = X2[c.method === "boxcar" ? "boxcar" : `${c.method} flat`];
        e["extract.method"] = c.method === "boxcar" ? ok("The delivered method; the cross-talk and aperture-loss corrections work with it.")
          : info(`Measured with the flat's profiles (<code>profile: flat</code>, set with it): ${fmt(r.flux, 3)} of the boxcar flux at ${fmt(r.sn_emp, 3)} of its signal-to-noise ratio. On this sky-dominated frame the profile weighting gains no signal-to-noise.`);
        return e;
      },
      tasks: [
        { id: "wide", text: "Widen the aperture to ±9 rows or more and watch the map and the contamination.", done: (c) => c.maxW >= 9, note: () => "The map turns red where the aperture collects the cores of the neighbouring fibers; the enclosed light rises slowly once the aperture passes about 2σ of the profile." },
        { id: "mode", text: "Switch to setting the contamination, and ask for 2 %.", done: (c) => c.mode === "contamination" && Math.abs(c.T - 0.02) < 0.0015, note: (c) => `fibra would give each fiber the width that keeps its contamination at 2 %: a median of ±${fmt(c.wM, 2)} rows, wider at the slit gaps where a fiber has a single neighbour.` },
        { id: "meth", text: "Compare the three extraction methods.", done: (c) => c.methods.size === 3, note: () => `Measured on the galaxy frame: optimal ${fmt(X2["optimal flat"].flux, 3)} of the boxcar flux at ${fmt(X2["optimal flat"].sn_emp, 3)} of its signal-to-noise ratio; the optimal method with a Gaussian core leaves out the light outside it. The joint method removes the diffuse level of the slit gaps before the solve, so its totals are lower (${fmt(X2["joint gl"].flux, 3)}), but the galaxy's own light, with the sky fibers' level subtracted, is ${fmt(X2["joint gl"].galaxy, 2)} times the boxcar's at ${fmt(X2["joint gl"].noise, 2)} times its noise: the wing light and the light the aperture gives to the neighbours come back to each fiber.` },
      ] },

    // ------------------------------------------------------------ 5 flat
    { id: "flat", title: "Normalise the flat field", stage: "flatfield", intro: intro("flat"),
      coach: ["flatnorm.order", "flatnorm.sigma", "flatnorm.edge_cut"],
      build(S) {
        const F = EX.flat, rows = F.rows.map(decF32), ctx = S.ctx;
        ctx.fi = 0; ctx.order = val("flatnorm.order"); ctx.sigma = val("flatnorm.sigma"); ctx.ec = val("flatnorm.edge_cut"); ctx.orders = new Set([ctx.order]); ctx.fibs = new Set([ctx.fi]);
        S.fig.innerHTML = `<canvas id="fl-plot" aria-label="Flat spectrum, continuum fit and response"></canvas>`;
        segmented(S.ctl, "fl-fib", "Fiber", F.fibers.map((f, q) => [q, String(f)]), ctx.fi, (v) => { ctx.fi = +v; ctx.fibs.add(+v); draw(); });
        slider(S.ctl, "fl-order", "order", 1, 20, 1, ctx.order, (v) => v, (v) => { ctx.order = v; ctx.orders.add(v); setVal("flatnorm.order", v); draw(); }); tagParam(lastChild(S.ctl), "flatnorm.order");
        slider(S.ctl, "fl-sigma", "sigma", 1, 6, 0.5, ctx.sigma, (v) => v, (v) => { ctx.sigma = v; setVal("flatnorm.sigma", v); draw(); }); tagParam(lastChild(S.ctl), "flatnorm.sigma");
        slider(S.ctl, "fl-edge", "edge_cut (columns)", 0, 300, 10, ctx.ec, (v) => v, (v) => { ctx.ec = v; setVal("flatnorm.edge_cut", v); draw(); }); tagParam(lastChild(S.ctl), "flatnorm.edge_cut");
        ctx.rmsAt = (order, fi, ec, sigma) => {
          const row = rows[fi], med = FX.median(row.filter(isFinite)), r = row.map((v) => v / med);
          const { fit, rejected } = FX.fitRow(r, order, ec, sigma, F.iters);
          const resp = r.map((v, q) => v / fit[q]), inner = resp.filter((_, q) => q >= ec && q < r.length - ec && isFinite(resp[q]));
          const mu = inner.reduce((a, b) => a + b, 0) / inner.length;
          // large-scale residual: rms of the response smoothed over 101 columns
          const sm = []; for (let q = 0; q < inner.length; q += 51) { const seg = inner.slice(q, q + 101); if (seg.length > 20) sm.push(FX.median(seg)); }
          const lrms = Math.sqrt(sm.reduce((a, b) => a + (b - 1) * (b - 1), 0) / sm.length);
          return { r, fit, rejected, resp, rms: Math.sqrt(inner.reduce((a, b) => a + (b - mu) * (b - mu), 0) / inner.length), lrms };
        };
        function draw() {
          const R = ctx.rmsAt(ctx.order, ctx.fi, ctx.ec, ctx.sigma), r = R.r, x = r.map((_, q) => q);
          Object.assign(ctx, { rms: R.rms, lrms: R.lrms, nrej: R.rejected.filter(Boolean).length });
          ctx.lrmsAll = F.fibers.map((_, q) => ctx.rmsAt(ctx.order, q, ctx.ec, ctx.sigma).lrms);
          const rx = [], ry = []; R.rejected.forEach((b, q) => { if (b) { rx.push(q); ry.push(r[q]); } });
          const lo = Math.min(...r.filter(isFinite)), hi = Math.max(...r.filter(isFinite));
          plot($("#fl-plot"), 0.6, [
            { x0: 0, x1: r.length, y0: lo * 0.95, y1: hi * 1.05, ylabel: "flat / median", h: 1.4, bands: [[0, ctx.ec, css("--band")], [r.length - ctx.ec, r.length, css("--band")]],
              series: [{ x, y: r, color: css("--ink"), width: 1 }, { x: rx, y: ry, kind: "x", color: css("--muted"), size: 2.2 }, { x, y: Array.from(R.fit), color: css("--accent"), width: 1.8 }] },
            { x0: 0, x1: r.length, y0: 0.9, y1: 1.1, xlabel: "column", ylabel: "response", hlines: [[1, css("--muted"), [4, 4]]], series: [{ x, y: R.resp, color: css("--ink"), width: 1 }] }]);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["fiber", EX.flat.fibers[c.fi]], ["response rms", fmt(100 * c.rms, 2) + " %"], ["large-scale residual (101-column medians)", fmt(100 * c.lrms, 2) + " %", c.lrms < 0.004 ? "ok" : "warn"], ["rejected", c.nrej + " px"]],
      evaluate(c) {
        const e = {}, worst = Math.max(...c.lrmsAll), pc = (v) => fmt(100 * v, 2) + " %";
        e["flatnorm.order"] = c.order < 5 ? warn(`Too few terms for the lamp shape: the response keeps broad bumps (large-scale residual up to ${pc(worst)} over the six fibers shown), which the science would inherit.`)
          : c.order > 12 ? warn(`Many terms: the fit starts to follow structure that belongs in the response, and the ends can swing (large-scale residual up to ${pc(worst)}). The usual range is 6–10.`)
          : worst > 0.004 ? info(`Within the usual 6–10, but a large-scale residual of ${pc(worst)} remains on a fiber shown.`)
          : ok(`Within the usual 6–10; large-scale residual at most ${pc(worst)} on the six fibers shown.`);
        e["flatnorm.sigma"] = c.sigma < 2 ? warn("Rejects ordinary pixels as outliers: the fit is made from fewer points and follows the remaining ones.") : c.sigma > 4.5 ? info("Keeps most outliers in the fit (the usual value is 3).") : ok("Rejects bad pixels and keeps the rest.");
        e["flatnorm.edge_cut"] = c.ec < 30 ? warn("The falling ends of the flat enter the fit and pull it; the response bends at the edges.") : c.ec > 200 ? info("A wide margin: the fit is extrapolated over many columns at each end.") : ok("Leaves out the falling ends of the flat.");
        return e;
      },
      tasks: [
        { id: "lo", text: "Set <code>order</code> to 3 and look at the response.", done: (c) => c.orders.has(3), note: (c) => `Broad bumps appear: at order 3 the large-scale residual on this fiber is ${fmt(100 * c.rmsAt(3, c.fi, c.ec, c.sigma).lrms, 2)} %, at the delivered 8 it is ${fmt(100 * c.rmsAt(8, c.fi, c.ec, c.sigma).lrms, 2)} %.` },
        { id: "hi", text: "Set <code>order</code> to 15 or more.", done: (c) => [...c.orders].some((o) => o >= 15), note: () => "The pixel-scale response hardly changes, but the fit has the freedom to bend at the ends where it is poorly constrained." },
        { id: "gap", text: "Look at the fibers beside a gap of the slit (122, 123) and at the end of the slit (244).", done: (c) => [...c.fibs].some((q) => [122, 123, 244].includes(EX.flat.fibers[q])), note: () => "Fainter flats give noisier responses; their division adds more noise to those fibers." },
      ] },

    // ------------------------------------------------------------ 6 wavelength
    { id: "wave", title: "Calibrate the wavelengths", stage: "wavecal", intro: intro("wave"),
      coach: ["wavecal.order", "wavecal.identify_method", "wavecal.linelist"],
      build(S) {
        const Wv = EX.wave, spec = decF32(Wv.spec), npix = Wv.npix, ctx = S.ctx;
        ctx.order = val("wavecal.order"); ctx.use = Wv.pix.map(() => true); ctx.orders = new Set([ctx.order]); ctx.dropped = new Set();
        S.fig.innerHTML = `<canvas id="wv-plot" aria-label="Arc spectrum with identified lines and fit residuals"></canvas><p class="hint">Click a line marker (or a residual point) to leave that line out of the fit.</p>`;
        slider(S.ctl, "wv-order", "order", 1, 6, 1, ctx.order, (v) => v, (v) => { ctx.order = v; ctx.orders.add(v); setVal("wavecal.order", v); draw(); }); tagParam(lastChild(S.ctl), "wavecal.order");
        const btn = document.createElement("button"); btn.type = "button"; btn.className = "btn-quiet"; btn.textContent = "Use all lines";
        btn.addEventListener("click", () => { ctx.use.fill(true); draw(); }); S.ctl.appendChild(btn);
        let geo = null;
        $("#wv-plot").addEventListener("click", (e) => {
          if (!geo) return; const rect = e.target.getBoundingClientRect(), x = e.clientX - rect.left;
          const P = geo[0]; let best = -1, bd = 12;
          Wv.pix.forEach((p, q) => { const d = Math.abs(P.X(p) - x); if (d < bd) { bd = d; best = q; } });
          if (best >= 0) { ctx.use[best] = !ctx.use[best]; if (!ctx.use[best]) ctx.dropped.add(best); draw(); }
        });
        function draw() {
          const r = FX.dispFit(Wv.pix, Wv.wav, ctx.order, npix, ctx.use);
          const x = spec.map((_, q) => q), smax = Math.max(...spec), res = Wv.pix.map((p, q) => Wv.wav[q] - r.model(p));
          let lastX = -1e9, lev = 0;
          const lab = Wv.pix.map((p, q) => { lev = p - lastX < 60 ? (lev + 1) % 3 : 0; lastX = p; return [p, smax * (1.21 - 0.08 * lev), Wv.wav[q].toFixed(0), ctx.use[q] ? css("--accent") : css("--muted")]; });
          const used = Wv.pix.filter((_, q) => ctx.use[q]), unused = Wv.pix.filter((_, q) => !ctx.use[q]), rm = Math.max(0.4, ...res.map(Math.abs)) * 1.2;
          geo = plot($("#wv-plot"), 0.62, [
            { x0: 0, x1: npix, y0: 0, y1: smax * 1.27, ylabel: "arc counts", h: 1.3, labels: lab,
              series: [{ x, y: spec, color: css("--ink"), width: 1 }, { x: used, y0: 0, y1: smax * 1.02, kind: "ticks", color: css("--accent"), width: 1.4, alpha: 0.7 }, { x: unused, y0: 0, y1: smax * 1.02, kind: "ticks", color: css("--muted"), width: 1, alpha: 0.6 }] },
            { x0: 0, x1: npix, y0: -rm, y1: rm, xlabel: `column on fiber ${Wv.ref_ap}`, ylabel: "residual (Å)", hlines: [[0, css("--muted"), [4, 4]]],
              series: [{ x: used, y: res.filter((_, q) => ctx.use[q]), kind: "points", color: css("--accent"), size: 3.5 }, { x: unused, y: res.filter((_, q) => !ctx.use[q]), kind: "x", color: css("--muted"), size: 3.5 }] }]);
          const n = r.nused, dof = n - (ctx.order + 1);
          Object.assign(ctx, { rms: r.rms, n, dof, srms: dof > 0 ? r.rms * Math.sqrt(n / dof) : NaN, w0: r.model(0), w1: r.model(npix - 1) });
          ctx.edgeDropped = !ctx.use[0] || !ctx.use[ctx.use.length - 1];
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["rms", fmt(c.rms, 3) + " Å"], ["rms scaled for the free parameters", fmt(c.srms, 3) + " Å"], ["lines used", `${c.n} of ${EX.wave.pix.length}`], ["range", `${fmt(c.w0, 0)}–${fmt(c.w1, 0)} Å`]],
      evaluate(c) {
        const e = {}, cap = Math.floor(c.n / 3);
        e["wavecal.order"] = c.order <= 2 ? warn(`Too low for this grating: the residuals show a curve (rms ${fmt(c.rms, 3)} Å, ${fmt(c.srms, 3)} Å scaled).`)
          : c.order > cap ? warn(`Above a third of the ${c.n} lines used: fibra fits the reference fiber at order ${cap} at most, and a high order can swing between and beyond the lines.`)
          : c.order >= 5 ? info(`The scaled rms is ${fmt(c.srms, 3)} Å; with ${c.n} lines the gain over order 3–4 is small and the ends are less constrained.`)
          : ok(`Within the usual 3–4; rms ${fmt(c.rms, 3)} Å (${fmt(c.srms, 3)} Å scaled), about a tenth of the line width.`);
        e["wavecal.identify_method"] = info("<code>rascal</code> on the practice set; this step starts from its 15 identified Xe lines.");
        e["wavecal.linelist"] = info("The Xe list of the practice set (<code>support/</code>).");
        return e;
      },
      tasks: [
        { id: "o1", text: "Set <code>order</code> to 1.", done: (c) => c.orders.has(1), note: () => "A straight line leaves a curved pattern in the residuals: the dispersion changes along the detector." },
        { id: "o6", text: "Set <code>order</code> to 6 and compare the scaled rms with order 3.", done: (c) => c.orders.has(6) && c.orders.has(3), note: () => "The raw rms falls with every extra term; the rms scaled for the free parameters stops falling once the order describes the optics." },
        { id: "edge", text: "Leave out the bluest or the reddest line, at order 5 or more.", done: (c) => c.edgeDropped && c.order >= 5, note: () => "Without the end line, a high order is free to swing at that end of the detector; the residuals of the other lines do not show it." },
      ] },

    // ------------------------------------------------------------ 7 flexure
    { id: "flexure", title: "Correct the wavelength flexure", stage: "flexure", intro: intro("flexure"),
      coach: ["flexure.search", "flexure.max_shift", "flexure.use_sky_only"],
      build(S) {
        const ctx = S.ctx, sv = Object.keys(FLX.search).map(Number).sort((a, b) => a - b);
        ctx.search = sv.includes(val("flexure.search")) ? val("flexure.search") : 4; ctx.seen = new Set([ctx.search]);
        S.fig.innerHTML = `<canvas id="fx-plot" aria-label="Offsets of the sky lines"></canvas><p class="hint">Offset of each sky line from its catalogue wavelength on the delivered reduction; the stage applies their median.</p>`;
        segmented(S.ctl, "fx-s", "search (Å)", sv.map((v) => [v, String(v)]), ctx.search, (v) => { ctx.search = +v; ctx.seen.add(+v); setVal("flexure.search", +v); draw(); }); tagParam(lastChild(S.ctl), "flexure.search");
        function draw() {
          const L = FLX.per_line, x = L.map((l) => l.line), y = L.map((l) => l.d), sh = FLX.search[String(ctx.search)].shift;
          plot($("#fx-plot"), 0.4, [{ x0: 6580, x1: 7510, y0: -0.2, y1: 0.8, xlabel: "wavelength (Å)", ylabel: "offset (Å)", hlines: [[sh, css("--accent"), [5, 4]], [0, css("--muted"), [2, 3]]],
            series: [{ x, y, kind: "points", color: css("--ink"), size: 4 }] }]);
          ctx.shift = sh; ctx.n = FLX.search[String(ctx.search)].n; refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["shift applied", fmt(c.shift, 3) + " Å"], ["lines used", c.n], ["spread of the lines", `${fmt(Math.min(...FLX.per_line.map((l) => l.d)), 2)} to ${fmt(Math.max(...FLX.per_line.map((l) => l.d)), 2)} Å`]],
      evaluate(c) {
        const e = {};
        e["flexure.search"] = c.search < 2 ? info(`A window of ±${c.search} Å: enough for this night's shift (${fmt(c.shift, 3)} Å), but a larger flexure would fall outside it.`)
          : c.search > 6 ? info(`A window of ±${c.search} Å: wider than needed; a neighbouring bright line could be picked instead.`)
          : ok(`±${c.search} Å, two to several times the expected shift: ${fmt(c.shift, 3)} Å from ${c.n} lines.`);
        e["flexure.max_shift"] = info(`Lines whose offset exceeds ${val("flexure.max_shift")} Å are dropped before the median.`);
        e["flexure.use_sky_only"] = info("On: the sky spectrum is the median of the sky fibers, free of the galaxy's lines.");
        return e;
      },
      tasks: [
        { id: "range", text: "Try <code>search</code> 1 and 8.", done: (c) => c.seen.has(1) && c.seen.has(8), note: () => `${fmt(FLX.search["1"].shift, 3)} Å at 1 and ${fmt(FLX.search["8"].shift, 3)} Å at 8. The shift is a zero point; its spread over the lines (about half a resampled pixel) is not modelled.` },
      ] },

    // ------------------------------------------------------------ 8 sky
    { id: "sky", title: "Subtract the sky", stage: "skysub", intro: intro("sky"),
      coach: ["skysub.num_zones", "skysub.skyline_order", "skysub.method"],
      build(S) {
        const K = EX.sky, ctx = S.ctx;
        ctx.nz = [1, 2, 4, 8].includes(val("skysub.num_zones")) ? val("skysub.num_zones") : 8; ctx.so = [0, 1, 2].includes(val("skysub.skyline_order")) ? val("skysub.skyline_order") : 1; ctx.before = false;
        ctx.seen = new Set([`${ctx.nz}_${ctx.so}`]);
        S.fig.innerHTML = `<canvas id="sk-img" aria-label="Sky-subtraction residuals"></canvas><div id="sk-cbar" class="cbar-wrap"></div>`;
        segmented(S.ctl, "sk-nz", "num_zones", [1, 2, 4, 8].map((v) => [v, String(v)]), ctx.nz, (v) => { ctx.nz = +v; ctx.seen.add(`${ctx.nz}_${ctx.so}`); setVal("skysub.num_zones", +v); draw(); }); tagParam(lastChild(S.ctl), "skysub.num_zones");
        segmented(S.ctl, "sk-so", "skyline_order", [0, 1, 2].map((v) => [v, String(v)]), ctx.so, (v) => { ctx.so = +v; ctx.seen.add(`${ctx.nz}_${ctx.so}`); setVal("skysub.skyline_order", +v); draw(); }); tagParam(lastChild(S.ctl), "skysub.skyline_order");
        check(S.ctl, "sk-before", "Show the spectra before subtraction", false, (v) => { ctx.before = v; draw(); });
        const cache = {}; const get = (key) => cache[key] || (cache[key] = dec8(key === "before" ? K.before : K.settings[key].img));
        function draw() {
          const key = `${ctx.nz}_${ctx.so}`, a = get(ctx.before ? "before" : key), nx = K.ncol, ny = K.nfib, w = K.wave; ctx.st = K.settings[key];
          drawImage($("#sk-img"), nx, ny, (i, j) => a[(ny - 1 - j) * nx + i], (v, i, j) => (K.is_sky[ny - 1 - j] && i < 3 ? [200, 60, 60] : CMAP.div(v / 255)), 0.55);
          colorbar($("#sk-cbar"), CMAP.div, ctx.before ? "−sky" : "−5σ", ctx.before ? "+sky" : "+5σ", ctx.before ? "spectra before subtraction (scaled)" : `residual / photon noise, ${w[0].toFixed(0)}–${w[w.length - 1].toFixed(0)} Å; red marks on the left = sky fibers`, "0");
          refresh();
        }
        onRedraw(draw);
      },
      stats(c) {
        const st = c.st, sg = (v) => (v > 0 ? "+" : "") + fmt(v, 2) + " σ";
        return [["zones made", st.zones], ["audit: sky fibers, continuum", fmt(st.sky_cont, 2) + " × photon", st.sky_cont < 1.15 ? "ok" : "warn"], ["audit: sky fibers, lines", fmt(st.sky_line, 2) + " × photon", st.sky_line < 1.15 ? "ok" : "warn"],
          ["object fibers, sky-line residual", fmt(st.obj_line, 2) + " σ", st.obj_line < 1.3 ? "ok" : "warn"], ["far object fibers, x < 0", sg(st.off_left), Math.abs(st.off_left) < 0.6 ? "ok" : "warn"], ["far object fibers, x > 0", sg(st.off_right), Math.abs(st.off_right) < 0.6 ? "ok" : "warn"]];
      },
      evaluate(c) {
        const e = {}, st = c.st, K = EX.sky.settings, one = K[`1_${c.so}`];
        e["skysub.num_zones"] = c.nz === 1 ? warn(`A single sky for all fibers: the sky fibers keep ${fmt(st.sky_cont, 2)} times their photon noise in the continuum and ${fmt(st.sky_line, 2)} at the lines.`)
          : ok(`${st.zones} zones: sky-fiber audit ${fmt(st.sky_cont, 2)} (continuum) and ${fmt(st.sky_line, 2)} (lines), against ${fmt(one.sky_cont, 2)} and ${fmt(one.sky_line, 2)} with a single zone. The far object fibers sit at ${fmt(st.off_left, 2)} σ and ${fmt(st.off_right, 2)} σ on the two halves: the sky fibers' throughput after the flat field, not the zoning (User Manual §11.5).`);
        e["skysub.skyline_order"] = c.so >= 2 ? warn(`The line model is fitted on a few sky fibers that sit in a few rows of each zone and extrapolated to the object fibers: their sky-line residual is ${fmt(st.obj_line, 2)} σ, against ${fmt(K[`${c.nz}_0`].obj_line, 2)} σ at order 0.`)
          : ok(`Order ${c.so}: object-fiber sky-line residual ${fmt(st.obj_line, 2)} σ.`);
        e["skysub.method"] = info("<code>zones</code>: the sky comes from the sky fibers. <code>sky_frame</code> subtracts a separate sky exposure; the practice set has none.");
        return e;
      },
      tasks: [
        { id: "z", text: "Compare 1 zone with 8 zones.", done: (c) => [...c.seen].some((k) => k.startsWith("1_")) && [...c.seen].some((k) => k.startsWith("8_")), note: (c) => `With 8 zones the sky fibers' residuals drop towards their photon noise (${fmt(EX.sky.settings[`8_${c.so}`].sky_line, 2)} at the lines, against ${fmt(EX.sky.settings[`1_${c.so}`].sky_line, 2)} with a single zone).` },
        { id: "o", text: "Set <code>skyline_order</code> to 2 and read the object fibers' sky-line residual.", done: (c) => [...c.seen].some((k) => k.endsWith("_2")), note: (c) => `The object fibers get worse (${fmt(EX.sky.settings[`${c.nz}_2`].obj_line, 2)} σ at order 2, against ${fmt(EX.sky.settings[`${c.nz}_0`].obj_line, 2)} σ at order 0), while the audit of the sky fibers moves from ${fmt(EX.sky.settings[`${c.nz}_0`].sky_line, 2)} to ${fmt(EX.sky.settings[`${c.nz}_2`].sky_line, 2)}: the audit measures the fibers that built the model.` },
        { id: "b", text: "Show the spectra before subtraction.", done: (c) => c.before, note: () => "The vertical stripes are the OH sky lines; after subtraction they should be gone from every fiber, the object fibers included." },
      ] },

    // ------------------------------------------------------------ 9 flux calibration
    { id: "sens", title: "Calibrate the flux", stage: "fluxcal", intro: intro("sens"),
      coach: ["fluxcal.band_width", "fluxcal.order", "fluxcal.low_reject", "fluxcal.high_reject", "fluxcal.sample_step"],
      build(S) {
        const ctx = S.ctx; ctx.bw = val("fluxcal.band_width"); ctx.order = val("fluxcal.order"); ctx.low = val("fluxcal.low_reject"); ctx.high = val("fluxcal.high_reject");
        ctx.bws = new Set([ctx.bw]); ctx.orders = new Set([ctx.order]);
        S.fig.innerHTML = `<canvas id="se-plot" aria-label="Sensitivity points and fit"></canvas><p class="hint">Each point is log₁₀ of the catalogue flux over the standard's flux (corrected for exposure time, telescope area and extinction), the standard taken as the median over the band. The shaded ranges are the telluric bands.</p>`;
        slider(S.ctl, "se-bw", "band_width (Å)", 2, 200, 1, ctx.bw, (v) => v, (v) => { ctx.bw = v; ctx.bws.add(v); setVal("fluxcal.band_width", v); draw(); }); tagParam(lastChild(S.ctl), "fluxcal.band_width");
        slider(S.ctl, "se-order", "order", 2, 20, 1, ctx.order, (v) => v, (v) => { ctx.order = v; ctx.orders.add(v); setVal("fluxcal.order", v); draw(); }); tagParam(lastChild(S.ctl), "fluxcal.order");
        slider(S.ctl, "se-low", "low_reject (σ)", 1, 5, 0.1, ctx.low, (v) => v.toFixed(1), (v) => { ctx.low = v; setVal("fluxcal.low_reject", +v.toFixed(1)); draw(); }); tagParam(lastChild(S.ctl), "fluxcal.low_reject");
        slider(S.ctl, "se-high", "high_reject (σ)", 1, 5, 0.1, ctx.high, (v) => v.toFixed(1), (v) => { ctx.high = v; setVal("fluxcal.high_reject", +v.toFixed(1)); draw(); }); tagParam(lastChild(S.ctl), "fluxcal.high_reject");
        const bands = EX.tell.bands.map(([a, b]) => [a, b, css("--band")]);
        const fitAt = (bw, order) => { const P = rawSensPoints(SR, bw); const r = FX.sensFit(P.w, P.y, order, ctx.low, ctx.high, SR.niter); return { P, r }; };
        ctx.ref = null;
        function draw() {
          const { P, r } = fitAt(ctx.bw, ctx.order), x = P.w, y = P.y;
          if (!ctx.ref || ctx.ref.order !== ctx.order || ctx.ref.low !== ctx.low || ctx.ref.high !== ctx.high) { const R = fitAt(SR.band_width, ctx.order); ctx.ref = { order: ctx.order, low: ctx.low, high: ctx.high, x: R.P.w, env: Array.from(R.r.env) }; }
          const kx = [], ky = [], rx = [], ry = []; x.forEach((v, q) => (r.rejected[q] ? (rx.push(v), ry.push(y[q])) : (kx.push(v), ky.push(y[q]))));
          const res = y.map((v, q) => v - r.env[q]), keep = res.filter((_, q) => !r.rejected[q]);
          const rms = Math.sqrt(keep.reduce((a, b) => a + b * b, 0) / keep.length);
          // curve relative to the delivered band width, on a common grid
          const grid = []; for (let wv = 6600; wv <= 7490; wv += 5) grid.push(wv);
          const interp = (xs, ys, t) => { if (t <= xs[0]) return ys[0]; if (t >= xs[xs.length - 1]) return ys[ys.length - 1]; let a = 0, b = xs.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (xs[m] <= t) a = m; else b = m; } return ys[a] + (ys[b] - ys[a]) * (t - xs[a]) / (xs[b] - xs[a]); };
          const ratio = grid.map((t) => Math.pow(10, interp(x, Array.from(r.env), t) - interp(ctx.ref.x, ctx.ref.env, t)));
          const sr = ratio.slice().sort((a, b) => a - b);
          Object.assign(ctx, { n: x.length, nrej: rx.length, rms, rmed: FX.median(ratio), r1: sr[Math.floor(0.01 * (sr.length - 1))], r99: sr[Math.floor(0.99 * (sr.length - 1))], spacing: FX.median(x.slice(1).map((v, q) => v - x[q])) });
          const lo = Math.min(...y), hi = Math.max(...y), pad = (hi - lo) * 0.08;
          plot($("#se-plot"), 0.78, [
            { x0: 6580, x1: 7510, y0: lo - pad, y1: hi + pad, ylabel: "log sensitivity", h: 1.4, bands,
              series: [{ x: kx, y: ky, kind: "points", color: css("--ink"), size: 1.8, alpha: 0.75 }, { x: rx, y: ry, kind: "x", color: css("--muted"), size: 2.4 }, { x, y: Array.from(r.env), color: css("--accent"), width: 2 }] },
            { x0: 6580, x1: 7510, y0: 0.94, y1: 1.06, ylabel: `fit / fit at ${SR.band_width} Å`, h: 0.8, bands, hlines: [[1, css("--muted"), [4, 4]]],
              series: [{ x: grid, y: ratio, color: css("--accent"), width: 1.6 }] },
            { x0: 6580, x1: 7510, y0: -0.25, y1: 0.25, xlabel: "wavelength (Å)", ylabel: "residual (dex)", h: 0.8, bands, hlines: [[0, css("--muted"), [4, 4]]],
              series: [{ x: kx, y: keep, kind: "points", color: css("--ink"), size: 1.4, alpha: 0.7 }] }]);
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["points", c.n], ["rejected", c.nrej], ["rms of kept points", fmt(1000 * c.rms, 1) + " mdex"], [`fitted curve / delivered ${SR.band_width} Å, median`, fmt(c.rmed, 3)], ["… 1st–99th percentile", `${fmt(c.r1, 3)}–${fmt(c.r99, 3)}`]],
      evaluate(c) {
        const e = {};
        const ov = Math.round(c.bw / c.spacing);
        e["fluxcal.band_width"] = c.bw < 10 ? warn(`A narrow band averages few pixels: the points scatter more (rms ${fmt(1000 * c.rms, 1)} mdex) and more are rejected (${c.nrej}).`)
          : info(`The catalogue is tabulated every ${fmt(c.spacing, 1)} Å, so each ${c.bw} Å band overlaps about ${ov} neighbouring points: the points form a running median and the fitted curve moves by ${fmt(100 * (c.r1 - 1), 1)} to ${fmt(100 * (c.r99 - 1), 1)} % from the delivered value. For independent points set <code>sample_step</code> ≥ <code>band_width</code> in fibra.`);
        e["fluxcal.order"] = c.order < 4 ? warn(`Below the usual 4–8: the curve cannot follow the sensitivity over the CCD (rms ${fmt(1000 * c.rms, 1)} mdex).`) : c.order > 10 ? warn("Above the usual 4–8: the curve starts to follow the telluric bands and the noise of the points.") : ok(`Within the usual 4–8; rms ${fmt(1000 * c.rms, 1)} mdex.`);
        e["fluxcal.low_reject"] = c.low < 2 ? warn(`Rejects ${c.nrej} points, including good ones.`) : c.low > 3.5 ? info("Points in the telluric bands, which lie low, can stay in the fit.") : ok(`${c.nrej} points rejected in total.`);
        e["fluxcal.high_reject"] = c.high < 2 ? warn("Rejects good points above the curve.") : ok("Within the usual 2–3.");
        e["fluxcal.sample_step"] = info("0: a point per catalogue wavelength (this page). A step resamples the catalogue on a regular grid.");
        return e;
      },
      tasks: [
        { id: "bw", text: "Set <code>band_width</code> to 10 Å and then to 100 Å; watch the points, the number rejected, and the middle panel.", done: (c) => [...c.bws].some((b) => b <= 10) && [...c.bws].some((b) => b >= 100), note: () => "Narrow bands give noisier points; wide bands smooth them. Because neighbouring points share most of their pixels, the fitted curve moves by a few per cent at most." },
        { id: "o", text: "Set <code>order</code> to 2 and to 14.", done: (c) => c.orders.has(2) && [...c.orders].some((o) => o >= 14), note: () => "Order 2 leaves a pattern in the residuals; order 14 bends through the telluric bands." },
      ] },

    // ------------------------------------------------------------ 10 telluric
    { id: "tell", title: "Correct the telluric absorption", stage: "telluric", intro: intro("tell"),
      coach: ["telluric.fit_order", "telluric.sky_bridge", "telluric.floor"],
      build(S) {
        const E = EX.tell, w = nn(E.w), f = nn(E.f), ctx = S.ctx;
        ctx.fo = val("telluric.fit_order"); ctx.bridge = val("telluric.sky_bridge"); ctx.fos = new Set([ctx.fo]); ctx.bridges = new Set([ctx.bridge]);
        S.fig.innerHTML = `<canvas id="te-plot" aria-label="Standard star continuum and telluric transmission"></canvas>`;
        slider(S.ctl, "te-order", "fit_order", 1, 10, 1, ctx.fo, (v) => v, (v) => { ctx.fo = v; ctx.fos.add(v); setVal("telluric.fit_order", v); draw(); }); tagParam(lastChild(S.ctl), "telluric.fit_order");
        check(S.ctl, "te-bridge", "sky_bridge", ctx.bridge, (v) => { ctx.bridge = v; ctx.bridges.add(v); setVal("telluric.sky_bridge", v); draw(); }); tagParam(lastChild(S.ctl), "telluric.sky_bridge");
        const bands = E.bands.map(([a, b]) => [a, b, css("--band")]);
        function draw() {
          const r = FX.telluric(w, f, E.bands, ctx.fo, E.floor, ctx.bridge ? E.sky : null), med = FX.median(f.filter(isFinite));
          const fn = f.map((v) => v / med), cn = r.cont.map((v) => v / med);
          plot($("#te-plot"), 0.6, [
            { x0: w[0], x1: w[w.length - 1], y0: 0, y1: Math.max(...fn.filter(isFinite)) * 1.06, ylabel: "standard / median", h: 1.4, bands, series: [{ x: w, y: fn, color: css("--ink"), width: 1 }, { x: w, y: cn, color: css("--accent"), width: 1.8 }] },
            { x0: w[0], x1: w[w.length - 1], y0: 0, y1: 1.1, xlabel: "wavelength (Å)", ylabel: "transmission", bands, hlines: [[1, css("--muted"), [4, 4]]], series: [{ x: w, y: r.T, color: css("--accent"), width: 1.3 }] }]);
          const inB = (a, b) => r.T.filter((_, q) => w[q] >= a && w[q] <= b);
          // continuum residual outside the bands
          const out = f.map((v, q) => (r.inBand[q] || !isFinite(v) ? NaN : v / r.cont[q] - 1)).filter(isFinite);
          Object.assign(ctx, { B: FX.median(inB(6860, 6960)), A2: FX.median(inB(7160, 7340)), nfloor: r.T.filter((t) => t <= E.floor + 1e-9).length, crms: Math.sqrt(out.reduce((a, b) => a + b * b, 0) / out.length) });
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["B band, median transmission", fmt(c.B, 3)], ["7160–7340 Å, median", fmt(c.A2, 3)], ["continuum rms outside the bands", fmt(100 * c.crms, 2) + " %"], ["pixels at the floor", c.nfloor, c.nfloor ? "warn" : "ok"]],
      evaluate(c) {
        const e = {};
        e["telluric.fit_order"] = c.fo < 3 ? warn(`Too stiff for the star's continuum: rms ${fmt(100 * c.crms, 2)} % outside the bands, and the error enters the transmission.`) : c.fo > 6 ? warn("Free enough to bend into the gaps between the bands; the continuum under the bands becomes uncertain.") : ok(`Within the usual 3–6; continuum rms ${fmt(100 * c.crms, 2)} % outside the bands.`);
        e["telluric.sky_bridge"] = c.bridge ? ok("Sky-line residuals of the standard inside the bands are bridged, so they do not enter the transmission.") : warn("Off: residuals of sky lines that fall inside the bands enter the transmission as false absorption or emission.");
        e["telluric.floor"] = info(`The transmission is not allowed below ${EX.tell.floor}, which limits the gain where the absorption is saturated.`);
        return e;
      },
      tasks: [
        { id: "o", text: "Set <code>fit_order</code> to 1 and to 9.", done: (c) => c.fos.has(1) && c.fos.has(9), note: () => "At 1 the continuum misses the star's shape; at 9 it bends between the bands. The transmission inherits either error." },
        { id: "b", text: "Switch <code>sky_bridge</code> off and on.", done: (c) => c.bridges.has(true) && c.bridges.has(false), note: () => "With the bridge off, narrow features from imperfect sky subtraction of the standard appear in the B-band transmission." },
      ] },

    // ------------------------------------------------------------ 11 cube
    { id: "cube", title: "Build the data cube", stage: "cube", intro: intro("cube"),
      coach: ["cube.gaussian_sigma_arcsec", "cube.rlim_arcsec", "cube.out_arcsec_per_pixel"],
      build(S) {
        const E = EX.cube, x = nn(E.x), y = nn(E.y), v = nn(E.ha), ctx = S.ctx;
        // fiber pitch: median nearest-neighbour distance
        ctx.pitch = FX.median(x.map((xi, i) => Math.min(...x.map((xj, j) => (i === j ? Infinity : Math.hypot(xj - xi, y[j] - y[i]))))));
        ctx.sigma = val("cube.gaussian_sigma_arcsec"); ctx.rlim = val("cube.rlim_arcsec"); ctx.pix = [0.25, 0.5, 1.0].includes(val("cube.out_arcsec_per_pixel")) ? val("cube.out_arcsec_per_pixel") : 0.5; ctx.dots = false;
        ctx.sigs = new Set([ctx.sigma]);
        S.fig.innerHTML = `<div class="cube-grid"><canvas id="cu-map" aria-label="H-alpha map"></canvas><div id="cu-cbar" class="cbar-wrap"></div><p class="hint" id="cu-hint"></p></div>`;
        const sr = { set() {} };
        slider(S.ctl, "cu-sig", "gaussian_sigma_arcsec (″)", 0.3, 2.0, 0.05, ctx.sigma, (q) => q.toFixed(2), (q) => { ctx.sigma = +q.toFixed(2); ctx.sigs.add(ctx.sigma); setVal("cube.gaussian_sigma_arcsec", ctx.sigma); draw(); }); tagParam(lastChild(S.ctl), "cube.gaussian_sigma_arcsec");
        slider(S.ctl, "cu-rlim", "rlim_arcsec (″)", 0.5, 6, 0.1, ctx.rlim, (q) => q.toFixed(1), (q) => { ctx.rlim = +q.toFixed(1); setVal("cube.rlim_arcsec", ctx.rlim); draw(); }); tagParam(lastChild(S.ctl), "cube.rlim_arcsec");
        segmented(S.ctl, "cu-pix", "out_arcsec_per_pixel (″)", [[0.25, "0.25"], [0.5, "0.5"], [1.0, "1.0"]], ctx.pix, (q) => { ctx.pix = +q; setVal("cube.out_arcsec_per_pixel", +q); draw(); }); tagParam(lastChild(S.ctl), "cube.out_arcsec_per_pixel");
        check(S.ctl, "cu-dots", "Show fiber centres", false, (q) => { ctx.dots = q; draw(); });
        const x0 = Math.min(...x) - 2, x1 = Math.max(...x) + 2, y0 = Math.min(...y) - 2, y1 = Math.max(...y) + 2;
        { const cn = nn(E.cont), half = (sel) => { const h = v.filter((_, q) => sel(x[q])), c = cn.filter((_, q) => sel(x[q])); return { neg: h.filter((t) => t < 0).length / h.length, c: FX.median(c) }; };
          const L = half((t) => t < 0), R = half((t) => t > 0);
          $("#cu-hint").innerHTML = `Hα (${E.lam} Å) minus the local continuum, per fiber of the delivered reduction; x increases to the right. On the x &gt; 0 half ${fmt(100 * R.neg, 0)} % of the fibers have negative Hα and the median continuum is ${fmt(R.c, 2)} (x &lt; 0: ${fmt(100 * L.neg, 0)} % and ${fmt(L.c, 2)}, in 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹). There the sky, with the OH line at 6912.6 Å inside the Hα window, appears over-subtracted; step 8 traces the sky offset to the throughput of the sky fibers after the flat field (User Manual §11.5).`; }
        function draw() {
          const nx = Math.ceil((x1 - x0) / ctx.pix), ny = Math.ceil((y1 - y0) / ctx.pix);
          const r = FX.cubeMap(x, y, v, { pix: ctx.pix, sigma: ctx.sigma, rlim: ctx.rlim, core: E.core, x0, y0, nx, ny });
          const vals = Array.from(r.img).filter(isFinite), vmax = Math.max(...vals), vmin = Math.min(...vals);
          const neg = (q) => { const t = Math.min(1, -q / Math.max(1e-9, -vmin)); return [Math.round(lerp(60, 70, t)), Math.round(lerp(78, 130, t)), Math.round(lerp(110, 215, t))]; };
          drawImage($("#cu-map"), nx, ny, (i, j) => r.img[(ny - 1 - j) * nx + i], (q) => (q < 0 ? neg(q) : CMAP.magma(Math.sqrt(Math.max(0, q) / vmax))), ny / nx, (g, W_, H) => {
            if (!ctx.dots) return; g.fillStyle = css("--dot");
            x.forEach((xx, q) => { g.beginPath(); g.arc((xx - x0) / (x1 - x0) * W_, H - (y[q] - y0) / (y1 - y0) * H, 1.6, 0, 2 * Math.PI); g.fill(); });
          });
          colorbar($("#cu-cbar"), CMAP.magma, "0", fmt(vmax, 0), "Hα per spaxel, 10⁻¹⁷ erg s⁻¹ cm⁻² (square-root scale); below zero in blue");
          Object.assign(ctx, { vmax, nneg: vals.filter((q) => q < 0).length, nvals: vals.length, nx, ny });
          refresh();
        }
        onRedraw(draw);
      },
      stats: (c) => [["fiber pitch (nearest neighbour)", fmt(c.pitch, 2) + "″"], ["peak spaxel", fmt(c.vmax, 1)], ["spaxels below zero", `${c.nneg} of ${c.nvals}`, c.nneg ? "warn" : "ok"], ["grid", `${c.nx} × ${c.ny}`]],
      evaluate(c) {
        const e = {}, f = c.sigma / c.pitch;
        e["cube.gaussian_sigma_arcsec"] = f < 0.35 ? warn(`${fmt(f, 2)} of the fiber pitch: the kernel is narrower than the fiber spacing and the fiber pattern shows in the map.`)
          : f > 0.7 ? info(`${fmt(f, 2)} of the pitch: a smooth map with a broader point-spread function.`) : ok(`${fmt(f, 2)} of the fiber pitch (${fmt(c.pitch, 2)}″), within the usual 0.4–0.6.`);
        e["cube.rlim_arcsec"] = c.rlim < 2.5 * c.sigma || c.rlim < c.pitch ? warn(`Below about 3σ (${fmt(3 * c.sigma, 1)}″) or the pitch: the kernel is cut off and spaxels between fibers may get no or few contributors.`) : ok(`About ${fmt(c.rlim / c.sigma, 1)}σ, at least the pitch.`);
        const p = c.pix / c.pitch;
        e["cube.out_arcsec_per_pixel"] = p > 0.6 ? warn(`${fmt(p, 2)} of the pitch: coarser than the fiber sampling; detail is lost.`) : p < 0.25 ? info(`${fmt(p, 2)} of the pitch: finer than needed; neighbouring spaxels are strongly correlated and the cube is large.`) : ok(`${fmt(p, 2)} of the pitch, between a third and a half.`);
        return e;
      },
      tasks: [
        { id: "s", text: "Set <code>gaussian_sigma_arcsec</code> to 0.4″ and to 1.2″ or more.", done: (c) => [...c.sigs].some((s) => s <= 0.4) && [...c.sigs].some((s) => s >= 1.2), note: () => "At 0.4″ the fiber pattern shows; at 1.2″ the map is smooth but the galaxy's structure is blurred." },
        { id: "d", text: "Show the fiber centres.", done: (c) => c.dots, note: () => "Each spaxel is a weighted mean of the fibers within rlim; between fibers the map is an interpolation." },
      ] },

    // ------------------------------------------------------------ 12 done
    { id: "done", title: "Your configuration", render() { renderDone(); } },
  ];

  // ================================================================ final page
  const CONTROLLED = new Set(["cosrem.sigclip", "cosrem.contrast", "cosrem.grow", "extract.nsum", "extract.peak_prominence", "extract.peak_distance",
    "extract.n_fibers_target", "extract.upper", "extract.lower", "extract.method", "flatnorm.order", "flatnorm.sigma", "flatnorm.edge_cut", "wavecal.order",
    "flexure.search", "skysub.num_zones", "skysub.skyline_order", "fluxcal.band_width", "fluxcal.order", "fluxcal.low_reject", "fluxcal.high_reject",
    "telluric.fit_order", "telluric.sky_bridge", "cube.gaussian_sigma_arcsec", "cube.rlim_arcsec", "cube.out_arcsec_per_pixel"]);
  function renderDone() {
    const main = $("#stage");
    const rows = [], yaml = {};
    STAGES.forEach((S) => (S.coach || []).forEach((k) => {
      if (!CONTROLLED.has(k)) return;
      const v = val(k), p = practice(k);
      rows.push([S, k, p, v]);
      if (!same(v, p)) { const [sec, key] = k.split("."); (yaml[sec] = yaml[sec] || []).push([key, v]); }
    }));
    if (ST.values["extract.profile"] && ST.values["extract.method"] && ST.values["extract.method"] !== "boxcar") { (yaml.extract = yaml.extract || []).push(["profile", "flat"]); }
    const yv = (v) => (typeof v === "string" ? (v === "" ? '""' : v) : typeof v === "boolean" ? String(v) : String(v));
    const ytxt = Object.keys(yaml).length ? Object.entries(yaml).map(([sec, kv]) => `${sec}:\n${kv.map(([k, v]) => `  ${k}: ${yv(v)}`).join("\n")}`).join("\n") : "# no changes: your values are the delivered ones";
    const contam = ST.extra.aperMode === "contamination" ? `\nfibra contam practice.yaml --contamination ${fmt(100 * (ST.extra.aperT || 0.02), 1)} --apply` : "";
    const cmds = `fibra run practice.yaml --target standard\nfibra run practice.yaml --target science${contam}`;
    const accN = STAGES.filter((S) => S.coach && ST.accepted[S.id]).length, total = STAGES.filter((S) => S.coach).length;
    const warnRows = STAGES.filter((S) => S.coach && ST.accepted[S.id] && ST.accepted[S.id].warns && ST.accepted[S.id].warns.length);
    main.innerHTML = `
      <header class="st-head"><p class="kicker">Finish</p><h2>Your configuration</h2></header>
      <div class="prose">
        <p>You accepted ${accN} of ${total} steps. Below are the values you chose next to the delivered ones in <code>practice.yaml</code>, and the lines to change in that file to reduce the practice set your way with fibra.</p>
      </div>
      ${warnRows.length ? `<section class="warnsum"><h3>Accepted with warnings</h3><ul>${warnRows.map((S) => `<li><button type="button" class="linkish" data-go="${STAGES.indexOf(S)}">${S.title}</button>: ${ST.accepted[S.id].warns.map((w) => `<span>${w}</span>`).join("; ")}</li>`).join("")}</ul></section>` : ""}
      <div class="tbl"><table><thead><tr><th>step</th><th>parameter</th><th>delivered</th><th>yours</th></tr></thead><tbody>
      ${rows.map(([S, k, p, v]) => `<tr class="${same(v, p) ? "" : "changed"}"><td>${S.title}</td><td><code>${k}</code></td><td class="num">${esc(showv(p))}</td><td class="num">${esc(showv(v))}</td></tr>`).join("") || `<tr><td colspan="4" class="muted">Nothing set yet.</td></tr>`}
      </tbody></table></div>
      <h3>1. Change these lines at the top of <code>practice.yaml</code></h3>
      <p>The file's active target is <code>science</code>, so its top-level values are the ones a science run uses (fibra 0.2.10; the run log lists any saved value under <code>targets: science:</code> that it replaces). Edit the keys in their sections; do not paste a second copy of a section.</p>
      <div class="cmd"><pre><code id="yaml-out">${esc(ytxt)}</code></pre><button type="button" class="copy" data-copy="yaml-out">Copy</button></div>
      <h3>2. Run the reduction</h3>
      <p>The standard first, because the science run reads its 1-D spectrum.${contam ? " The <code>fibra contam</code> line writes your per-fiber apertures and points <code>extract.aperture_file</code> at them; run it before the science." : ""}</p>
      <div class="cmd"><pre><code id="cmd-out">${esc(contam ? `fibra run practice.yaml --target standard${contam}\nfibra run practice.yaml --target science` : cmds)}</code></pre><button type="button" class="copy" data-copy="cmd-out">Copy</button></div>
      <p class="fine">The cube is written to <code>out/science/mbxgpP202604250156_cube.fits</code>. To look up any parameter later, the fibra User Manual has the same entries the coach showed, and the Practice Manual has exercises with reference answers.</p>
      <div class="acc-row"><button type="button" id="back1" class="btn-quiet">Back to step 1</button></div>`;
    $$("[data-copy]", main).forEach((b) => b.addEventListener("click", () => {
      const t = $("#" + b.dataset.copy).textContent;
      const done = () => { b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1500); };
      try { navigator.clipboard.writeText(t).then(done, () => selectText(b.dataset.copy)); } catch (e) { selectText(b.dataset.copy); }
    }));
    $$("[data-go]", main).forEach((b) => b.addEventListener("click", () => go(+b.dataset.go)));
    $("#back1").addEventListener("click", () => go(1));
    V = null;
  }
  function selectText(id) { const r = document.createRange(); r.selectNodeContents($("#" + id)); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }

  // ================================================================ navigation
  const firstOpen = () => { for (let i = 1; i < STAGES.length - 1; i++) if (!ST.accepted[STAGES[i].id]) return i; return STAGES.length - 1; };
  const unlocked = (i) => i <= 1 || i === 0 || STAGES.slice(1, i).every((S) => ST.accepted[S.id]) || ST.accepted[STAGES[i].id];
  function rail() {
    const host = $("#rail-list");
    host.innerHTML = STAGES.map((S, i) => {
      const acc = ST.accepted[S.id], open = unlocked(i), cur = i === ST.cur;
      const state = acc ? (acc.warns && acc.warns.length ? "warn" : "done") : open ? "open" : "locked";
      const num = i === 0 ? "·" : i === STAGES.length - 1 ? "✓" : String(i).padStart(2, "0");
      return `<li><button type="button" class="rail-b st-${state}" data-i="${i}" ${open ? "" : "disabled"} ${cur ? 'aria-current="step"' : ""}><span class="rn">${num}</span><span class="rt">${i === 0 ? "Start" : S.title}</span>${S.stage ? `<span class="rs">${S.stage}</span>` : ""}</button></li>`;
    }).join("");
    $$(".rail-b", host).forEach((b) => b.addEventListener("click", () => go(+b.dataset.i)));
    const n = STAGES.length - 2, a = STAGES.filter((S) => S.coach && ST.accepted[S.id]).length;
    $("#rail-prog").textContent = `${a} of ${n} steps accepted`;
    $("#rail-bar").style.width = `${100 * a / n}%`;
  }
  function go(i) {
    if (!unlocked(i)) return;
    ST.cur = i; save(); redraws = []; COACH.focus = null; COACH.evals = {};
    const S = STAGES[i];
    if (S.render) { S.render(); }
    else {
      V = shell(S, i);
      S.build(V);
      $("#accept").addEventListener("click", () => {
        const warns = Object.entries(COACH.evals).filter(([, e]) => e.level === "warn").map(([k]) => k.split(".")[1]);
        ST.accepted[S.id] = { warns }; save();
        go(i + 1 < STAGES.length - 1 ? i + 1 : STAGES.length - 1);
      });
      $("#reset").addEventListener("click", () => {
        (S.coach || []).forEach((k) => delete ST.values[k]);
        if (S.id === "aper") { delete ST.extra.aperMode; delete ST.extra.aperT; delete ST.values["extract.profile"]; }
        save(); go(i);
      });
      refresh();
    }
    rail(); coachRender();
    $("#stage").focus({ preventScroll: true });
    const top = $("#stage").getBoundingClientRect().top + window.scrollY - 12;
    if (window.scrollY > top) window.scrollTo({ top, behavior: "auto" });
  }

  // ================================================================ boot
  let rt = null;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => redraws.forEach((f) => f()), 120); });
  try { matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redraws.forEach((f) => f())); } catch (e) { /* old browser */ }
  new MutationObserver(() => redraws.forEach((f) => f())).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  go(unlocked(ST.cur) ? ST.cur : 0);
})();
