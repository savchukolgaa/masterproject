// Calculator section: form from GET /meta, results from POST /predict.
// No model logic: options come from the training ranges in /meta, and every number shown
// (value, band, metrics, success rate) is taken from the API response as is.
import { ApiError, getMeta, predict } from "./api.js";
import * as i18n from "./i18n.js";

const $ = (sel) => document.querySelector(sel);
const FIELDS = ["model", "task_type", "prompt_length", "num_ctx", "concurrent_requests", "cold_start"];
const KPI_ORDER = ["total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb", "cpu_mean"];
const BAND_TARGETS = ["total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb"];
const DIGITS = { s: 1, MB: 0, "%": 0 };
const SHAP_TOP = 5; // features shown as bars; the rest are summed into one "other" bar

let meta = null;
let last = null; // {config, result} of the last successful prediction
let lastErrors = [];
const charts = [];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

function fmt(value, unit) {
  const digits = DIGITS[unit] ?? 2;
  return new Intl.NumberFormat(i18n.locale(), {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  }).format(value);
}

const withUnit = (value, unit) => `${fmt(value, unit)} ${i18n.t(`unit.${unit}`)}`;

// Translated label for a categorical value, raw value if there is no key.
function optionLabel(field, value) {
  const key = `opt.${field}.${value}`;
  return i18n.has(key) ? i18n.t(key) : String(value);
}

// ---- form ---------------------------------------------------------------------------

// Values offered for an integer field: the measured ones, plus (for num_ctx) the powers
// of two between the measured min and max, which the API accepts with an
// `interpolated` warning. Excluded values (num_ctx 512) are never offered.
function numericOptions(field) {
  const range = meta.training_ranges[field];
  const measured = new Set(range.values);
  const excluded = new Set(field === "num_ctx" ? meta.snapshot.excluded_num_ctx : []);
  const values = new Set(range.values);
  if (field === "num_ctx") {
    for (let v = 1; v <= range.max; v *= 2) if (v >= range.min) values.add(v);
  } else {
    for (let v = range.min; v <= range.max; v += 1) values.add(v);
  }
  return [...values].filter((v) => !excluded.has(v)).sort((a, b) => a - b)
    .map((v) => ({ value: v, measured: measured.has(v) }));
}

function fillSelect(field) {
  const select = $(`#f-${field}`);
  const keep = select.value;
  select.replaceChildren();
  const ranges = meta.training_ranges[field];
  if ("min" in ranges) {
    for (const { value, measured } of numericOptions(field)) {
      const text = measured ? fmt(value, "") : i18n.t("opt.interpolated", { value });
      select.append(el("option", { value: String(value) }, measured ? String(value) : text));
    }
  } else {
    for (const value of ranges.values) select.append(el("option", { value }, optionLabel(field, value)));
  }
  if (keep && [...select.options].some((o) => o.value === keep)) select.value = keep;
}

function renderForm() {
  for (const field of ["model", "task_type", "prompt_length", "num_ctx", "concurrent_requests"]) {
    fillSelect(field);
  }
  const excluded = meta.snapshot.excluded_num_ctx;
  $("#calc-hint").textContent = excluded.length
    ? i18n.t("calc.hint_excluded", { values: excluded.join(", ") }) : "";
  renderLimits();
}

function renderLimits() {
  const r = meta.training_ranges;
  const items = [
    i18n.t("limits.models", { models: meta.models.join(", ") }),
    i18n.t("limits.no_transfer"),
    i18n.t("limits.num_ctx", { min: r.num_ctx.min, max: r.num_ctx.max,
      measured: r.num_ctx.values.join(", ") }),
    i18n.t("limits.concurrency", { min: r.concurrent_requests.min, max: r.concurrent_requests.max,
      measured: r.concurrent_requests.values.join(", ") }),
    i18n.t("limits.snapshot", { rows: meta.snapshot.rows_used, groups: meta.snapshot.groups_used }),
  ];
  $("#limits-list").replaceChildren(...items.map((text) => el("li", {}, text)));
}

function readConfig() {
  return {
    model: $("#f-model").value,
    task_type: $("#f-task_type").value,
    prompt_length: $("#f-prompt_length").value,
    num_ctx: Number.parseInt($("#f-num_ctx").value, 10),
    concurrent_requests: Number.parseInt($("#f-concurrent_requests").value, 10),
    cold_start: $("#f-cold_start").checked ? 1 : 0,
  };
}

// ---- errors -------------------------------------------------------------------------

function errorText(e) {
  const key = `err.${e.code}`;
  return i18n.has(key) ? i18n.t(key, { field: fieldLabel(e.field) }) : e.msg;
}

const fieldLabel = (field) => (field && i18n.has(`field.${field}`) ? i18n.t(`field.${field}`) : field || "");

function renderErrors() {
  document.querySelectorAll("#calc-form .err").forEach((node) => { node.textContent = ""; });
  document.querySelectorAll("#calc-form select").forEach((node) => node.removeAttribute("aria-invalid"));
  for (const e of lastErrors) {
    const known = e.field && FIELDS.includes(e.field);
    const slot = $(`[data-err="${known ? e.field : "_general"}"]`);
    slot.textContent = [slot.textContent, errorText(e)].filter(Boolean).join("; ");
    if (known) $(`#f-${e.field}`).setAttribute("aria-invalid", "true");
  }
}

// ---- results ------------------------------------------------------------------------

function kpiCard(name, target) {
  const label = i18n.t(`target.${name}`);
  const quality = i18n.t("kpi.quality", { r2: fmt(target.r2, "r2"), mae: withUnit(target.mae, target.unit) });
  if (target.range_only || target.value === null) {
    return el("div", { class: "card kpi warn" },
      el("span", { class: "k" }, label),
      el("b", {}, `${fmt(target.low, target.unit)}–${withUnit(target.high, target.unit)}`),
      el("span", { class: "pm" }, i18n.t("kpi.range_only")),
      el("span", { class: "q" }, quality));
  }
  return el("div", { class: "card kpi" },
    el("span", { class: "k" }, label),
    el("b", {}, withUnit(target.value, target.unit)),
    el("span", { class: "pm" }, `± ${withUnit(target.mae, target.unit)}`),
    el("span", { class: "q" }, quality));
}

function renderSuccess(config, strict) {
  const bar = $("#success-bar i");
  if (!strict) {
    bar.style.width = "0";
    $("#success-text").textContent = i18n.t("success.none");
    return;
  }
  const pct = Math.round(strict.rate * 100);
  bar.style.width = `${pct}%`;
  $("#success-text").textContent = i18n.t("success.text", {
    pct, model: config.model, task: optionLabel("task_type", config.task_type), n: strict.n,
  });
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// Draws the predicted value as a dot on the band (a mixed bar+line chart does not
// place points correctly on a horizontal index axis).
function valueDot(value, fill, stroke) {
  return {
    id: "valueDot",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea } = chart;
      const x = chart.scales.x.getPixelForValue(value);
      const y = (chartArea.top + chartArea.bottom) / 2;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.5;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    },
  };
}

// One small horizontal chart per target: floating bar [low, high] and a dot at the value.
function renderBands(targets) {
  charts.splice(0).forEach((c) => c.destroy());
  const rows = BAND_TARGETS.filter((n) => targets[n] && targets[n].value !== null);
  const box = $("#bands");
  box.replaceChildren();
  if (!window.Chart) {
    box.append(el("p", { class: "sub" }, i18n.t("chart.unavailable")));
    return;
  }
  const [acc, acc2, ink, mute, line] = ["--acc", "--acc2", "--ink", "--mute", "--line"].map(cssVar);
  for (const name of rows) {
    const t = targets[name];
    const canvas = el("canvas", { role: "img",
      "aria-label": `${i18n.t(`target.${name}`)}: ${withUnit(t.low, t.unit)} – ${withUnit(t.high, t.unit)}` });
    box.append(el("div", { class: "band" },
      el("span", {}, `${i18n.t(`target.${name}`)}, ${i18n.t(`unit.${t.unit}`)}`),
      el("div", { class: "chart" }, canvas)));
    const pad = Math.max(t.mae, t.value * 0.05);
    charts.push(new window.Chart(canvas, {
      type: "bar",
      data: {
        labels: [""],
        datasets: [
          { data: [[t.low, t.high]], backgroundColor: acc2, borderColor: acc,
            borderWidth: 1, borderSkipped: false, barPercentage: 0.9, categoryPercentage: 1 },
        ],
      },
      plugins: [valueDot(t.value, acc, ink)],
      options: {
        indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false }, tooltip: { enabled: false } },
        scales: {
          x: { min: Math.max(0, t.low - pad), max: t.high + pad,
            ticks: { color: mute, maxTicksLimit: 5,
              callback: (v) => fmt(v, t.unit) },
            grid: { color: line } },
          y: { display: false },
        },
      },
    }));
  }
}

// Input value as shown next to a feature name (translated where a key exists).
function featureValue(feature, value) {
  if (feature === "cold_start") return i18n.t(value ? "opt.yes" : "opt.no");
  return typeof value === "string" ? optionLabel(feature, value) : String(value);
}

// One horizontal bar chart per explained target: SHAP contribution of each input
// feature, as returned by /predict (base_value + sum of contributions = value).
function renderShap(targets) {
  const rows = BAND_TARGETS.filter((n) => targets[n] && targets[n].explanation);
  const box = $("#shap");
  box.replaceChildren();
  $("#shap-card").hidden = rows.length === 0;
  if (!rows.length) return;
  if (!window.Chart) {
    box.append(el("p", { class: "sub" }, i18n.t("chart.unavailable")));
    return;
  }
  const [pos, negc, ink, mute, line] = ["--neg", "--acc", "--ink", "--mute", "--line"].map(cssVar);
  for (const name of rows) {
    const t = targets[name];
    const { base_value: base, features } = t.explanation;
    const shown = features.slice(0, SHAP_TOP);
    const rest = features.slice(SHAP_TOP);
    const labels = shown.map((f) => `${fieldLabel(f.feature)} = ${featureValue(f.feature, f.value)}`);
    const values = shown.map((f) => f.contribution);
    if (rest.length) {
      labels.push(i18n.t("shap.other", { n: rest.length }));
      values.push(rest.reduce((sum, f) => sum + f.contribution, 0));
    }
    const caption = i18n.t("shap.caption", {
      target: i18n.t(`target.${name}`), base: withUnit(base, t.unit), value: withUnit(t.value, t.unit),
    });
    const canvas = el("canvas", { role: "img", "aria-label": caption });
    box.append(el("div", { class: "shap-item" },
      el("span", {}, caption),
      el("div", { class: "chart", style: `height: ${labels.length * 26 + 40}px` }, canvas)));
    charts.push(new window.Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [{ data: values, backgroundColor: values.map((v) => (v >= 0 ? pos : negc)),
          barPercentage: 0.8, categoryPercentage: 1 }],
      },
      options: {
        indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: {
            label: (c) => `${c.raw >= 0 ? "+" : "−"}${withUnit(Math.abs(c.raw), t.unit)}`,
          } },
        },
        scales: {
          x: { ticks: { color: mute, maxTicksLimit: 6, callback: (v) => fmt(v, t.unit) },
            grid: { color: (c) => (c.tick.value === 0 ? ink : line) } },
          y: { ticks: { color: ink }, grid: { display: false } },
        },
      },
    }));
  }
}

function warningText(w, config, result) {
  const key = `warn.${w.code}`;
  if (!i18n.has(key)) return w.message;
  return i18n.t(key, {
    field: fieldLabel(w.field), value: w.field in config ? config[w.field] : "",
    n: result.strict_success ? result.strict_success.n : "",
    target: i18n.has(`target.${w.field}`) ? i18n.t(`target.${w.field}`) : w.field,
  });
}

function renderWarnings(config, result) {
  const items = result.warnings.map((w) => el("li", {},
    el("b", {}, w.code), ` — ${warningText(w, config, result)}`));
  $("#warnings").replaceChildren(...items);
  $("#warnings-card").hidden = items.length === 0;
}

function renderResult() {
  if (!last) return;
  const { config, result } = last;
  const names = [...KPI_ORDER.filter((n) => n in result.targets),
    ...Object.keys(result.targets).filter((n) => !KPI_ORDER.includes(n))];
  $("#kpis").replaceChildren(...names.map((n) => kpiCard(n, result.targets[n])));
  renderSuccess(config, result.strict_success);
  renderBands(result.targets); // destroys the previous charts, so it runs first
  renderShap(result.targets);
  renderWarnings(config, result);
  $("#calc-empty").hidden = true;
  $("#calc-results").hidden = false;
}

// ---- wiring -------------------------------------------------------------------------

async function onSubmit(event) {
  event.preventDefault();
  const button = $("#calc-form .go");
  button.disabled = true;
  const config = readConfig();
  try {
    const result = await predict(config);
    last = { config, result };
    lastErrors = [];
    renderResult();
  } catch (err) {
    lastErrors = err instanceof ApiError ? err.errors
      : [{ field: null, code: "network", msg: String(err) }];
  } finally {
    renderErrors();
    button.disabled = false;
  }
}

function rerender() {
  if (!meta) return;
  renderForm();
  renderErrors();
  renderResult(); // same data, new language; no new request
}

export async function initCalculator() {
  $("#calc-form").addEventListener("submit", onSubmit);
  i18n.onChange(rerender);
  try {
    meta = await getMeta();
  } catch (err) {
    lastErrors = [{ field: null, code: "meta", msg: String(err.message || err) }];
    renderErrors();
    return;
  }
  renderForm();
}
