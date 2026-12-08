const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
  const errs = []; page.on("pageerror", (e) => errs.push(e.message));
  await page.goto("file://" + process.cwd() + "/out/_wrap.html"); await page.waitForTimeout(500);
  await page.click("#begin"); await page.waitForTimeout(300);
  await page.click("#fr-which-arc"); await page.click("#fr-which-flat"); await page.click("#fr-which-standard");
  await page.selectOption("#fr-lamp", "Xe");
  const setR = async (id, v) => page.evaluate(([id, v]) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event("input")); }, [id, v]);
  await page.click("#fr-which-science"); await setR("fr-hi", 50);
  const t1 = await page.$$eval("#tasks li.done", (l) => l.length);
  await page.click("#accept"); await page.waitForTimeout(300);
  await page.click("#cr-g-0"); await page.click("#cr-g-5"); await page.click("#cr-s-4");
  const t2 = await page.$$eval("#tasks li.done .note", (l) => l.map((x) => x.textContent));
  await page.click("#accept"); await page.waitForTimeout(300);
  await setR("tr-prom", 1.5); const prom = await page.$eval("#tasks", (e) => e.textContent.includes("✓"));
  await setR("tr-prom", Math.log10(300));
  await page.click("#accept"); await page.waitForTimeout(300);
  await setR("ap-w", 5.5);
  const apv = await page.$eval("#verdicts", (e) => e.textContent.slice(0, 200));
  for (let i = 0; i < 5; i++) { await page.click("#accept"); await page.waitForTimeout(300); }
  await setR("se-bw", 10); await setR("se-bw", 100); await setR("se-bw", 40);
  const sens = await page.$eval(".stats", (e) => e.textContent);
  const sensTask = await page.$$eval("#tasks li.done .note", (l) => l.length);
  for (let i = 0; i < 3; i++) { await page.click("#accept"); await page.waitForTimeout(300); }
  const yaml = await page.$eval("#yaml-out", (e) => e.textContent);
  await page.reload(); await page.waitForTimeout(500);
  const after = await page.$eval("#stage h2", (e) => e.textContent);
  console.log(JSON.stringify({ errs, t1, t2, prom, apv, sens: sens.slice(0, 220), sensTask, yaml, after }, null, 1));
  await browser.close();
})();
