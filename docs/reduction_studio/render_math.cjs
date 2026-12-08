// Render the math snippets of data/studio_data.json to MathML (no fonts or CSS needed).
const fs = require("fs");
const katex = require("katex");
const D = JSON.parse(fs.readFileSync("data/studio_data.json", "utf8"));
const macros = { "\\dd": "\\mathrm{d}" };
let bad = [];
for (const [k, m] of Object.entries(D.math)) {
  try {
    m.html = katex.renderToString(m.tex, { output: "mathml", displayMode: m.display, throwOnError: true, macros, strict: "ignore", trust: false });
  } catch (e) { bad.push(`${k}: ${e.message.slice(0, 160)} :: ${m.tex.slice(0, 120)}`); }
}
if (bad.length) { console.error(bad.join("\n")); process.exit(1); }
fs.writeFileSync("data/studio_data.json", JSON.stringify(D));
console.log(`rendered ${Object.keys(D.math).length} snippets`);
