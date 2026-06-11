const { chromium } = require("playwright");
const fs = require("fs");

const URL = "http://localhost:8501"; // change to 5174 if needed
const OUT = "screenshots";

const wait = ms => new Promise(res => setTimeout(res, ms));

function safeName(text) {
  return text
    .toLowerCase()
    .replace(/[^\w]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 60);
}

async function screenshot(page, name) {
  await page.screenshot({
    path: `${OUT}/${safeName(name)}.png`,
    fullPage: true
  });
  console.log("Saved:", name);
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });

  const browser = await chromium.launch({ headless: false });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 }
  });

  await page.goto(URL, { waitUntil: "networkidle" });
  await wait(2000);

  await screenshot(page, "00-home");

  const mainTabs = [
    "Multi-Expiry",
    "American Pricer",
    "TVR Model",
    "NIRV Model",
    "OMEGA",
    "OMEGA 2.0"
  ];

  for (const tab of mainTabs) {
    try {
      await page.getByText(tab, { exact: false }).first().click();
      await wait(1500);
      await screenshot(page, `tab-${tab}`);
    } catch {
      console.log("Could not capture tab:", tab);
    }
  }

  const sidebarItems = [
    "OMEGA v6 Feature Flags",
    "Connection & Settings",
    "Upstox",
    "Telegram",
    "Settings",
    "AI Assistant Status"
  ];

  for (const item of sidebarItems) {
    try {
      await page.getByText(item, { exact: false }).first().click();
      await wait(1500);
      await screenshot(page, `sidebar-${item}`);
    } catch {
      console.log("Could not capture sidebar item:", item);
    }
  }

  const expanders = [
    "Runtime OMEGA",
    "Saved Model Artifact",
    "Last Historical Training Run",
    "Prediction Store"
  ];

  for (const expander of expanders) {
    try {
      await page.getByText(expander, { exact: false }).first().click();
      await wait(1000);
      await screenshot(page, `expanded-${expander}`);
    } catch {
      console.log("Could not capture expander:", expander);
    }
  }

  const buttons = await page.locator("button").all();

  for (let i = 0; i < buttons.length; i++) {
    try {
      const button = buttons[i];
      const text = await button.innerText().catch(() => `button-${i}`);

      if (!text || text.length > 40) continue;

      await button.click();
      await wait(1000);
      await screenshot(page, `button-${i}-${text}`);
    } catch {
      console.log("Skipped button:", i);
    }
  }

  await browser.close();
  console.log("Done. Check the screenshots folder.");
})();
