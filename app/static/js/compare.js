// Comparison and Recommendation sections: GET /compare and POST /recommend (#26).
// No model logic: rows, ranking and the excluded reasons come from the API as is. The page
// only formats numbers and converts the success limit from percent to a fraction.
import { ApiError, getCompare, getMeta, recommend } from "./api.js";
import * as i18n from "./i18n.js";

const $ = (sel) => document.querySelector(sel);
const CONSTRAINTS = ["max_ram_mb", "max_time_s", "min_strict_success"];

let taskTypes = null; // from /meta, shared by both sections
let compareData = null;
let compareError = null;
let chart = null;
let recData = null;
let recErrors = [];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

const num = (value, digits) => new Intl.NumberFormat(i18n.locale(), {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
}).format(value);
const pct = (rate) => `${num(rate * 100, 1)}%`;
const pair = (stat, digits) => `${num(stat.median, digits)} / ${num(stat.p90, digits)}`;
const taskLabel = (v) => (i18n.has(`opt.task_type.${v}`) ? i18n.t(`opt.task_type.${v}`) : v);
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function errorText(e) {
  for (const key of [`rec.err.${e.code}`, `err.${e.code}`]) if (i18n.has(key)) return i18n.t(key);
  return e.msg || i18n.t("err.network");
}

const asErrors = (err) => (err instanceof ApiError ? err.errors
  : [{ field: null, code: "network", msg: String(err) }]);

async function loadTaskTypes() {
  if (!taskTypes) taskTypes = (await getMeta()).training_ranges.task_type.values;
  return taskTypes;
}

function fillTaskSelect(select) {
  const keep = select.value;
  select.replaceChildren(el("option", { value: "" }, i18n.t("opt.task_type.all")),
    ...(taskTypes || []).map((v) => el("option", { value: v }, taskLabel(v))));
  select.value = keep;
}

// ---- comparison ---------------------------------------------------------------------

function renderCompare() {
  fillTaskSelect($("#cmp-task"));
  $("#cmp-err").textContent = compareError ? errorText(compareError) : "";
  const rows = compareData ? compareData.models : [];
  $("#cmp-table tbody").replaceChildren(...rows.map((m) => el("tr", {},
    el("td", {}, m.model), el("td", {}, String(m.n)), el("td", {}, pct(m.strict_success)),
    el("td", {}, pair(m.time_s, 1)), el("td", {}, pair(m.ram_mb, 0)),
    el("td", {}, num(m.gpu_mem_mb.median, 0)), el("td", {}, num(m.cpu_mean.median, 0)),
    el("td", {}, num(m.success_per_s, 3)))));
  renderChart(rows);
}

function renderChart(rows) {
  if (chart) { chart.destroy(); chart = null; }
  const canvas = $("#cmp-chart");
  if (!window.Chart || !rows.length) return;
  const [acc, mute, line] = ["--acc", "--mute", "--line"].map(cssVar);
  canvas.setAttribute("aria-label", rows.map((m) => `${m.model}: ${num(m.success_per_s, 3)}`)
    .join("; "));
  chart = new window.Chart(canvas, {
    type: "bar",
    data: { labels: rows.map((m) => m.model),
      datasets: [{ data: rows.map((m) => m.success_per_s), backgroundColor: acc }] },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => num(c.parsed.x, 3) } } },
      scales: {
        x: { beginAtZero: true, ticks: { color: mute, callback: (v) => num(v, 2) },
          grid: { color: line } },
        y: { ticks: { color: mute }, grid: { display: false } },
      },
    },
  });
}

async function loadCompare() {
  try {
    compareData = await getCompare($("#cmp-task").value || null);
    compareError = null;
  } catch (err) {
    compareData = null;
    [compareError] = asErrors(err);
  }
  renderCompare();
}

export async function initCompare() {
  i18n.onChange(renderCompare);
  $("#cmp-task").addEventListener("change", loadCompare);
  try { await loadTaskTypes(); } catch { /* the select keeps only "all task types" */ }
  fillTaskSelect($("#cmp-task"));
  await loadCompare();
}

// ---- recommendation -----------------------------------------------------------------

function readConstraints() {
  const form = $("#rec-form");
  const body = {};
  for (const name of CONSTRAINTS) {
    const raw = form.elements[name].value.trim();
    if (raw === "") continue;
    const value = Number(raw);
    // The form asks for percent; the API takes a fraction. Invalid input is sent as is
    // so the API answers with its own error.
    body[name] = Number.isFinite(value) && name === "min_strict_success" ? value / 100
      : Number.isFinite(value) ? value : raw;
  }
  const task = form.elements.task_type.value;
  if (task) body.task_type = task;
  return body;
}

function renderRecErrors() {
  const byField = {};
  for (const e of recErrors) {
    const field = e.field && CONSTRAINTS.concat("task_type").includes(e.field) ? e.field : "_general";
    (byField[field] ||= []).push(errorText(e));
  }
  $("#rec-form").querySelectorAll("[data-err]").forEach((span) => {
    span.textContent = (byField[span.dataset.err] || []).join(" ");
  });
}

function failedText(name) {
  return i18n.has(`rec.failed.${name}`) ? i18n.t(`rec.failed.${name}`) : name;
}

function renderRec() {
  fillTaskSelect($("#rec-task"));
  renderRecErrors();
  const has = Boolean(recData);
  const recommended = has ? recData.recommended : [];
  const excluded = has ? recData.excluded : [];
  $("#rec-empty").hidden = has;
  $("#rec-none").hidden = !has || recommended.length > 0;
  $("#rec-list").hidden = !recommended.length;
  $("#rec-excluded").hidden = !excluded.length;
  $("#rec-list .ranked").replaceChildren(...recommended.map((m) => el("li", {},
    el("b", {}, m.model), " — ",
    i18n.t("rec.row", { success: pct(m.strict_success), time: pair(m.time_s, 1),
      ram: pair(m.ram_mb, 0), sps: num(m.success_per_s, 3) }))));
  $("#rec-excluded .excluded").replaceChildren(...excluded.map((e) => el("li", {},
    el("b", {}, e.model), " — ", e.failed.map(failedText).join("; "))));
}

async function onRecSubmit(event) {
  event.preventDefault();
  const button = $("#rec-form .go");
  button.disabled = true;
  try {
    recData = await recommend(readConstraints());
    recErrors = [];
  } catch (err) {
    recData = null;
    recErrors = asErrors(err);
  } finally {
    renderRec();
    button.disabled = false;
  }
}

export async function initRecommend() {
  i18n.onChange(renderRec);
  $("#rec-form").addEventListener("submit", onRecSubmit);
  try { await loadTaskTypes(); } catch { /* the select keeps only "all task types" */ }
  renderRec();
}
