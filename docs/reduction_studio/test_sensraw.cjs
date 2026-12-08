const fs = require("fs"), assert = require("assert");
const { rawSensPoints } = require("./sensraw.js");
const D = JSON.parse(fs.readFileSync("data/studio_data.json", "utf8")), R = JSON.parse(fs.readFileSync("data/sens_ref.json", "utf8"));
let worst = 0;
for (const [bw, ref] of Object.entries(R)) {
  const r = rawSensPoints(D.sensraw, +bw);
  assert.strictEqual(r.w.length, ref.w.length, `bw ${bw}: ${r.w.length} vs ${ref.w.length} points`);
  r.y.forEach((v, k) => { assert(Math.abs(r.w[k] - ref.w[k]) < 1e-9); worst = Math.max(worst, Math.abs(v - ref.y[k])); });
}
assert(worst < 1e-9, worst);
console.log(`sensitivity points match fibra for band widths ${Object.keys(R).join(", ")} A (max |d log S| ${worst.toExponential(1)})`);
