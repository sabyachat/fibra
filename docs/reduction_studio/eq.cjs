const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1100 } })).newPage();
  await page.goto("file://" + process.cwd() + "/out/_wrap.html"); await page.waitForTimeout(500);
  await page.evaluate(() => localStorage.clear()); await page.reload(); await page.waitForTimeout(400);
  await page.click("#begin"); for (let i = 0; i < 3; i++) { await page.click("#accept"); await page.waitForTimeout(250); }
  await page.click('.chip[data-k="extract.lower"]'); await page.waitForTimeout(100);
  await page.click('#coach-body .eqref'); await page.waitForTimeout(200);
  const coach = await page.$("#coach"); await coach.screenshot({ path: "shots/coach-eq.png" });
  await browser.close();
})();
