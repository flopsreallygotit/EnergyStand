import { createTrajectoryView } from "./trajectory.js";

const $ = id => document.getElementById(id);
const methods = {
  TH: "Опорный термостат",
  RULE: "Управление по расписанию",
  MOCK: "Имитация ответов",
};
const modeLabels = { baselines: "Базовые стратегии", mock: "Имитация ответов" };
const splitLabels = { dev: "отладочная выборка", test: "проверочная выборка" };
const scenarioNames = {
  "steady-draw": "Постоянный расход горячей воды",
  "two-peaks": "Два пика расхода горячей воды",
  "long-idle": "Длительный простой",
  "intense-draw": "Интенсивный расход горячей воды",
  "high-loss": "Повышенные теплопотери",
  "variable-temperatures": "Переменные температуры среды",
};
const reasons = {
  service: "Недогрев при расходе горячей воды",
  terminal_temperature: "Разность конечных температур превышает допуск",
  overheat: "Перегрев",
  power: "Мощность выходит за допустимые пределы",
  invalid_json: "Нарушены правила записи ответа",
  invalid_schedule: "Ответ не соответствует заданной структуре",
  timeout: "Истекло время ожидания ответа",
};
const outcomeLabels = {
  feasible: "Осуществимы",
  physical: "Физические нарушения",
  invalid_json: "Нарушены правила записи",
  invalid_schedule: "Нарушена структура ответа",
  timeout: "Истекло время ожидания",
  other: "Прочие отказы",
};
const artifactNames = {
  "case_metrics.csv": "Таблица показателей по условиям",
  "aggregate_metrics.csv": "Сводная таблица",
  "scenario_manifest.json": "Исходные данные",
  "config.resolved.json": "Параметры расчёта",
  "environment.json": "Сведения о вычислительной среде",
  "prompts.jsonl": "Запросы к модели",
  "responses.jsonl": "Ответы модели",
  "candidate_actions.jsonl": "Проверяемые расписания",
};
const form = $("launch-form");
const history = $("history");
const number = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const signed = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const calendar = new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "medium" });
const secondsPerHour = 3600;

let run;
let scenarioId;
let candidateKey;
let runRequest = 0;
let traceRequest = 0;
let launching = false;

const scoped = (runId, suffix = "") => `/api/runs/${encodeURIComponent(runId)}${suffix}`;
const keyOf = item => `${item.method}:${item.replicate}`;
const quantity = (value, unit, withSign = false) =>
  value == null ? "—" : `${(withSign ? signed : number).format(value)} ${unit}`;
const chart = createTrajectoryView({ number, quantity });
const labelOf = scenario => scenarioNames[scenario.family] ?? scenario.description;
const caseLabel = item => item.method === "MOCK" ? `Имитация ответа № ${item.replicate}` : methods[item.method];
const statusText = item => item.feasible ? "Осуществимо" : "Неосуществимо";
const text = (id, value) => { $(id).textContent = value; };
const element = (tag, label, className) => {
  const node = document.createElement(tag);
  if (label !== undefined) node.textContent = label;
  if (className) node.className = className;
  return node;
};

async function request(url, options) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const error = new Error(`Ошибка запроса (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function notice(message, level = "success") {
  const node = $("notice");
  node.textContent = message;
  node.hidden = !message;
  node.dataset.level = level;
}

function runLabel(item) {
  const timestamp = item.run_id.match(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z-/);
  const date = timestamp
    ? new Date(`${timestamp[1]}-${timestamp[2]}-${timestamp[3]}T${timestamp[4]}:${timestamp[5]}:${timestamp[6]}Z`)
    : null;
  const moment = date && Number.isFinite(date.getTime()) ? calendar.format(date) : "время неизвестно";
  return `${modeLabels[item.mode]} · ${splitLabels[item.split] ?? "все расчётные условия"} · ${moment}`;
}

async function refresh(preferred) {
  const items = await request("/api/runs");
  history.replaceChildren(...items.map(item => new Option(runLabel(item), item.run_id)));
  const selected = items.find(item => item.run_id === preferred) ?? items[0];
  if (selected) {
    history.value = selected.run_id;
    await openRun(selected.run_id);
  } else {
    $("workspace").hidden = true;
    $("empty").hidden = false;
  }
}

async function openRun(id) {
  const sequence = ++runRequest;
  const details = await request(scoped(id));
  if (sequence !== runRequest) return;
  run = details;
  scenarioId = details.scenarios.find(item => item.family === "long-idle")?.scenario_id
    ?? details.scenarios[0].scenario_id;
  candidateKey = "RULE:0";
  $("empty").hidden = true;
  $("workspace").hidden = false;
  buildSummary();
  buildOutcomes();
  buildFiles();
  renderScenario();
}

function buildSummary() {
  $("summary").replaceChildren(...run.aggregates.map(row => {
    const card = element("article", undefined, "method-card");
    const header = element("header");
    header.append(element("strong", methods[row.method]), element("small", "Осуществимость"));
    const feasible = element("b", `${row.n_feasible} / ${row.n}`);
    const finding = element("p");
    finding.append(feasible, ` · ${quantity(100 * row.feasibility_rate, "%")}`);
    const energy = row.median_saving_feasible_pct == null
      ? "Медианная экономия —"
      : `Медианная подтверждённая экономия ${quantity(row.median_saving_feasible_pct, "%", true)}`;
    card.append(header, finding, element("p", energy, "secondary-summary"));
    if (row.n_parse_ok != null) {
      card.append(element("p",
        `Ответы в требуемой форме — ${row.n_parse_ok} из ${row.n}. Численные прогнозы — ${row.n_numeric_claims} из ${row.n}.`,
        "secondary-summary"));
    }
    return card;
  }));
}

function buildFiles() {
  $("file-links").replaceChildren(...run.artifacts.map(file => {
    const link = element("a", artifactNames[file] ?? "Скачать файл расчёта");
    link.href = scoped(run.run_id, `/artifacts/${encodeURIComponent(file)}`);
    return link;
  }));
}

function buildOutcomes() {
  const mock = run.cases.filter(item => item.method === "MOCK");
  $("outcomes").hidden = mock.length === 0;
  if (!mock.length) return;
  const counts = Object.fromEntries(Object.keys(outcomeLabels).map(key => [key, 0]));
  for (const item of mock) {
    const outcome = item.feasible ? "feasible" : item.parse_ok ? "physical" : item.failure_reason;
    counts[Object.hasOwn(counts, outcome) ? outcome : "other"]++;
  }
  text("outcome-count", `Всего попыток — ${number.format(mock.length)}`);
  $("outcome-bar").replaceChildren();
  $("outcome-list").replaceChildren();
  for (const [key, value] of Object.entries(counts)) {
    if (!value) continue;
    const segment = element("span");
    segment.dataset.outcome = key;
    segment.style.flexGrow = value;
    $("outcome-bar").append(segment);
    const row = element("li");
    row.dataset.outcome = key;
    row.append(element("i"), element("span", outcomeLabels[key]), element("b", number.format(value)));
    $("outcome-list").append(row);
  }
}

function showScenarioRows() {
  $("scenario-count").textContent = number.format(run.scenarios.length);
  $("scenario-rows").replaceChildren(...run.scenarios.map(scenario => {
    const row = element("tr");
    const active = scenario.scenario_id === scenarioId;
    row.toggleAttribute("data-active", active);
    const button = element("button", labelOf(scenario));
    button.type = "button";
    button.setAttribute("aria-pressed", String(active));
    row.insertCell().append(button);
    const cases = run.cases.filter(item => item.scenario_id === scenario.scenario_id);
    for (const method of ["TH", "RULE"]) {
      const item = cases.find(item => item.method === method);
      const cell = row.insertCell();
      cell.textContent = item?.E_candidate_kWh == null ? "—" : number.format(item.E_candidate_kWh);
      if (item && !item.feasible) cell.append(element("span", "Есть нарушения", "table-warning"));
    }
    row.addEventListener("click", event => {
      const restoreFocus = event.target === button;
      scenarioId = scenario.scenario_id;
      renderScenario();
      if (restoreFocus) $("scenario-rows").querySelector("tr[data-active] button")?.focus();
    });
    return row;
  }));
}

function renderScenario() {
  showScenarioRows();
  const candidates = run.cases.filter(item => item.scenario_id === scenarioId && item.method !== "TH");
  const picker = $("candidate");
  picker.replaceChildren(...candidates.map(item => new Option(
    `${caseLabel(item)}${item.parse_ok === false ? " · без расчёта" : ""}`, keyOf(item)
  )));
  if (!candidates.some(item => keyOf(item) === candidateKey)) candidateKey = keyOf(candidates[0]);
  picker.value = candidateKey;
  showCase();
}

function showCase() {
  const scenario = run.scenarios.find(item => item.scenario_id === scenarioId);
  const item = run.cases.find(item => item.scenario_id === scenarioId && keyOf(item) === candidateKey);
  text("detail-heading", labelOf(scenario));
  text("scenario-meta", `${quantity(scenario.horizon_s / secondsPerHour, "ч")} · шаг ${run.simulation.step_s} с · ${splitLabels[scenario.split]}`);
  text("case-status", statusText(item));
  $("case-status").toggleAttribute("data-warning", !item.feasible);
  text("case-energy", quantity(item.E_candidate_kWh, "кВт·ч"));
  text("case-saving", quantity(item.saving_feasible_pct, "%", true));
  text("case-terminal", quantity(item.terminal_delta_C, "°С", true));
  const tolerance = run.simulation.terminal_tolerance_c;
  text("case-tolerance", `Допуск ±${quantity(tolerance, "°С")}`);
  $("case-tolerance").hidden = item.terminal_delta_C == null;
  $("case-terminal").toggleAttribute("data-warning", Math.abs(item.terminal_delta_C) > tolerance);
  text("case-underheat", quantity(item.service_violation_minutes, "мин"));
  $("case-underheat").toggleAttribute("data-warning", item.service_violation_minutes > 0);
  $("claim-row").hidden = item.method !== "MOCK";
  text("case-claim", `${quantity(item.claimed_saving_pct, "%", true)} / ${quantity(item.claim_abs_error_pp, "п.п.")}`);
  const failure = item.failure_reason?.split(",")
    .map(reason => reasons[reason] ?? "Неустановленная причина отказа").join(" · ");
  $("case-reason").hidden = !failure;
  text("case-reason", failure ?? "");
  loadTraces(scenario, item);
}

async function loadTraces(scenario, item) {
  const sequence = ++traceRequest;
  const runId = run.run_id;
  const trajectory = (method, replicate) => request(scoped(runId,
    `/scenarios/${encodeURIComponent(scenario.scenario_id)}/trajectory?` + new URLSearchParams({ method, replicate })
  ));
  chart.clear();
  $("plot-status").hidden = false;
  text("plot-status", "Загружаются результаты расчёта…");
  try {
    const [reference, candidate] = await Promise.all([
      trajectory("TH", 0),
      item.E_candidate_kWh == null ? null : trajectory(item.method, item.replicate),
    ]);
    if (sequence !== traceRequest) return;
    $("plot-status").hidden = Boolean(candidate);
    if (!candidate) {
      text("plot-status", "Ответ не позволил провести расчёт. Приведены результаты опорного термостата.");
    }
    chart.show({ scenario, reference, candidate, label: caseLabel(item) });
  } catch {
    if (sequence !== traceRequest) return;
    text("plot-status", "Не удалось загрузить графики. Повторно выберите расчётное условие.");
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (launching) return;
  launching = true;
  const payload = Object.fromEntries(new FormData(form));
  for (const control of form.elements) control.disabled = true;
  text("launch-button", "Расчёт…");
  notice("Расчёт выполняется.", "busy");
  try {
    const result = await request("/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    try {
      await refresh(result.run_id);
      notice("Расчёт завершён. Результаты доступны для просмотра.");
    } catch {
      notice("Расчёт сохранён. Обновите страницу для просмотра результатов.", "error");
    }
  } catch (error) {
    notice(error.status === 409
      ? "Выполняется другой расчёт. Повторите запрос позднее."
      : "Не удалось выполнить расчёт. Подробности приведены в журнале работы приложения.", "error");
  } finally {
    for (const control of form.elements) control.disabled = false;
    text("launch-button", "Начать расчёт");
    launching = false;
  }
});

history.addEventListener("change", () => {
  openRun(history.value).catch(() => notice("Не удалось открыть выбранный расчёт.", "error"));
});
$("reload").addEventListener("click", () => {
  refresh(run?.run_id).catch(() => notice("Не удалось обновить список расчётов.", "error"));
});
$("candidate").addEventListener("change", event => {
  candidateKey = event.target.value;
  showCase();
});
refresh().catch(() => notice("Не удалось загрузить список расчётов.", "error"));
