const { chromium } = require("playwright");
const fs = require("fs");
(async () => {
  const body = fs.readFileSync("out/fibra_reduction_studio.html", "utf8");
  fs.writeFileSync("out/_wrap.html", `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>${body}</body></html>`);
  const browser = await chromium.launch();
  const mode = process.argv[2] || "light", width = +(process.argv[3] || 1440);
  const ctx = await browser.newContext({ viewport: { width, height: 1000 }, colorScheme: mode, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const errs = [];
  page.on("pageerror", (e) => errs.push("pageerror: " + e.message));
  page.on("console", (m) => { if (m.type() === "error") errs.push("console: " + m.text()); });
  await page.goto("file://" + process.cwd() + "/out/_wrap.html");
  await page.waitForTimeout(800);
  fs.mkdirSync("shots", { recursive: true });
  await page.screenshot({ path: `shots/${mode}-${width}-00.png`, fullPage: true });
  await page.click("#begin");
  for (let i = 1; i <= 11; i++) {
    await page.waitForTimeout(500);
    await page.screenshot({ path: `shots/${mode}-${width}-${String(i).padStart(2, "0")}.png`, fullPage: true });
    const hasAcc = await page.$("#accept");
    if (!hasAcc) { errs.push(`no accept at step ${i}`); break; }
    await page.click("#accept");
  }
  await page.waitForTimeout(500);
  await page.screenshot({ path: `shots/${mode}-${width}-12.png`, fullPage: true });
  const ow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  console.log(JSON.stringify({ errs, overflowX: ow }));
  await browser.close();
})();
