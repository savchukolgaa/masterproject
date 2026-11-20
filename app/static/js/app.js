// Entry point: i18n, hash router, section modules.
import * as i18n from "./i18n.js";
import { initCalculator } from "./calculator.js";
import { initCompare, initRecommend } from "./compare.js";

// Sections from docs/design.md. A later issue fills a section's markup in index.html
// and registers its init function here (called once, on first show).
const SECTIONS = {
  calculator: initCalculator,
  compare: initCompare,
  recommend: initRecommend,
  retrain: null,
  about: null,
};
const started = new Set();

function show() {
  const id = location.hash.slice(1);
  const name = id in SECTIONS ? id : "calculator";
  for (const key of Object.keys(SECTIONS)) {
    document.getElementById(key).hidden = key !== name;
    const link = document.querySelector(`nav a[data-section="${key}"]`);
    link.classList.toggle("on", key === name);
    if (key === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (SECTIONS[name] && !started.has(name)) {
    started.add(name);
    SECTIONS[name]();
  }
}

await i18n.init();
window.addEventListener("hashchange", show);
show();
