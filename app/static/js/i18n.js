// uk/en dictionaries from /static/i18n/<lang>.json. UI text lives only there.

const LANGS = ["uk", "en"];
const DEFAULT = "uk"; // the app UI is Ukrainian by default (CLAUDE.md)
const STORAGE_KEY = "lang";
const dicts = {};
const listeners = [];
let current = DEFAULT;

function readStored() {
  try { return localStorage.getItem(STORAGE_KEY); } catch { return null; }
}

function store(lang) {
  try { localStorage.setItem(STORAGE_KEY, lang); } catch { /* private mode */ }
}

function initialLang() {
  const fromUrl = new URLSearchParams(location.search).get("lang");
  for (const lang of [fromUrl, readStored()]) if (LANGS.includes(lang)) return lang;
  return DEFAULT;
}

async function load(lang) {
  if (!dicts[lang]) {
    const res = await fetch(`/static/i18n/${lang}.json`);
    dicts[lang] = res.ok ? await res.json() : {};
  }
  return dicts[lang];
}

export const lang = () => current;
export const locale = () => (current === "uk" ? "uk-UA" : "en-US");

export function has(key) {
  return key in (dicts[current] || {}) || key in (dicts.en || {});
}

// t("warn.few_runs", {n: 12}) -> text with {n} replaced; falls back to en, then to the key.
export function t(key, params = {}) {
  const text = (dicts[current] || {})[key] ?? (dicts.en || {})[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (m, name) => (name in params ? String(params[name]) : m));
}

export function apply(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.documentElement.lang = current;
  document.querySelectorAll(".lang button").forEach((b) => {
    b.classList.toggle("on", b.dataset.lang === current);
    b.setAttribute("aria-pressed", String(b.dataset.lang === current));
  });
}

export function onChange(fn) { listeners.push(fn); }

export async function setLang(next) {
  if (!LANGS.includes(next)) return;
  await Promise.all([load(next), load("en")]);
  current = next;
  store(next);
  apply();
  listeners.forEach((fn) => fn(next));
}

export async function init() {
  document.querySelectorAll(".lang button").forEach((b) => {
    b.addEventListener("click", () => setLang(b.dataset.lang));
  });
  await setLang(initialLang());
}
