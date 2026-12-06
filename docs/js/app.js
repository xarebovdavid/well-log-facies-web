// Главный сценарий сайта: загрузка файла → расчёт → планшет, интервалы, сравнение с керном.
import { FACIES, FACIES_IDS, FEATURES, FIELD_HELP, faciesLabel, isNear } from "./facies.js?v=4";
import { predict, prepareModel } from "./model.js?v=4";
import { FIELDS, REQUIRED, buildDataset, guessMapping, missingFields, parseCSV, readFile, toCSV } from "./parse.js?v=5";
import { createPlot, tooltipHTML } from "./plot.js?v=section1";

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const pct = (v) => Math.round(v * 100) + "%";
const num = (v, digits = 1) => v.toLocaleString("ru-RU", { maximumFractionDigits: digits, useGrouping: false });
// «1 точка замера», «3 точки замера», «569 точек замера»
const points = (n) => {
  const d = n % 10, dd = n % 100;
  const word = d === 1 && dd !== 11 ? "точка" : d >= 2 && d <= 4 && (dd < 12 || dd > 14) ? "точки" : "точек";
  return `${n} ${word} замера`;
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  source: null, // { table, fileName, mapping, logRes } — то, что сейчас на экране
  wells: [], current: 0,
  pickingSection: false, sectionStart: null,
  threshold: 0.5, zoom: 1, filter: "all", plot: null,
};

// Версия в адресе: после обновления модели браузер не возьмёт старые файлы из кэша.
const VERSION = "?v=cross1";
// В некоторых сетях github.io отвечает очень медленно. Если основной адрес не успел
// за пару секунд, тот же файл параллельно запрашивается с запасного — берём первый ответ.
const MIRROR = "https://raw.githubusercontent.com/xarebovdavid/well-log-facies-web/main/docs/";

function fetchText(path) {
  const attempt = (url, delay) => new Promise((resolve, reject) => {
    const control = new AbortController();
    setTimeout(() => fetch(url, { signal: control.signal })
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(r.status))))
      .then((text) => resolve({ text, control }), reject), delay);
    attempts.push(control);
  });
  const attempts = [];
  const timeout = new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), 90000));
  return Promise.race([Promise.any([attempt(path + VERSION, 0), attempt(MIRROR + path, 2500)]), timeout])
    .then(({ text, control }) => { attempts.forEach((c) => c !== control && c.abort()); return text; });
}

const variants = {
  base: { name: "CatBoost", dir: "model" },
  weighted: { name: "CatBoost с весами", dir: "model/weighted" },
};
const cache = new Map();
function modelAsset(id, file) {
  const path = variants[id].dir + "/" + file + ".json";
  if (!cache.has(path)) {
    cache.set(path, fetchText(path).then(JSON.parse)
      .then(data => file === "model" ? prepareModel(data) : data)
      .catch(error => { cache.delete(path); throw error; }));
  }
  return cache.get(path);
}

let selected = "base";
let busy = false;
for (const place of ["home", "work"]) {
  const target = $("#choice-" + place);
  target.append($("#choice-table").content.cloneNode(true));
  for (const radio of target.querySelectorAll("input")) radio.name = "model-" + place;
}
async function showModelInfo(id) {
  try {
    const info = await modelAsset(id, "info");
    if (selected === id) renderModelView(info);
  } catch { if (selected === id) toast("Не удалось загрузить описание модели.", "error"); }
}
showModelInfo(selected);
$("#choice-home").addEventListener("change", e => {
  selected = e.target.value;
  showModelInfo(selected);
});
const modelDialog = $("#model-dialog");
$("#change-model").addEventListener("click", () => {
  $("#choice-work input[value=" + selected + "]").checked = true;
  $("#edit-warning").hidden = !state.wells.some(w => w.final);
  modelDialog.returnValue = "";
  modelDialog.showModal();
});
modelDialog.addEventListener("close", async () => {
  const id = $("#choice-work :checked").value;
  if (modelDialog.returnValue !== "apply" || selected === id || busy) return;
  setBusy(true);
  try { await compute(state.source, id); } finally { setBusy(false); }
});

// ---------- загрузка данных ----------
async function openFile(file) {
  if (busy) return;
  try {
    setBusy(true);
    const table = await readFile(file);
    await startWith(table, file.name);
  } catch (e) {
    toast(`Не удалось прочитать «${file.name}»: ${e.message}`, "error");
  } finally { setBusy(false); }
}

async function openExample() {
  if (busy) return;
  try {
    setBusy(true);
    const text = await fetchText("data/example.csv");
    // глубины в датасете Hugoton–Panoma записаны в футах
    await startWith({ ...parseCSV(text), depthUnit: "фут" }, "Пример: CROSS H CATTLE");
  } catch { toast("Не удалось загрузить пример.", "error"); } finally { setBusy(false); }
}

function startWith(table, fileName) {
  const guess = guessMapping(table.columns);
  const source = { table, fileName, mapping: guess.mapping, logRes: guess.logRes, unit: table.depthUnit ?? "м" };
  if (missingFields(guess.mapping).length) openMapping(source);
  else return compute(source); // ждём расчёт, чтобы индикатор загрузки не погас раньше времени
}

async function compute(source, id = selected) {
  try {
    const [model, info] = await Promise.all([modelAsset(id, "model"), modelAsset(id, "info")]);
    const activeWell = source === state.source ? well()?.name : null;
    const fallbackWell = source.fileName.replace(/\.[^.]+$/, "") || "Скважина";
    const data = buildDataset(source.table, source.mapping, { logRes: source.logRes, fallbackWell, unit: source.unit });
    state.wells = data.wells.map((w) => {
      const result = predict(model, w.x);
      const well = { ...w, ...result, final: null, unit: "м" };
      well.intervals = buildIntervals(well);
      return well;
    });
    Object.assign(state, { source, current: 0, filter: "all", zoom: 1 });

    state.current = Math.max(0, state.wells.findIndex(w => w.name === activeWell));
    selected = id;
    $("#choice-home input[value=" + id + "]").checked = true;
    renderModelView(info);
    $("#source").textContent = source.fileName + " · " + variants[id].name;
    $("#notes").innerHTML = data.notes.map((n) => `<p class="note">${esc(n)}</p>`).join("");
    if (!history.state?.wellWorkspace) history.pushState({ wellWorkspace: true }, "");
    showWellPage(true);
    renderWells();
    renderWell(true);
  } catch (e) {
    toast(e.message, "error");
  }
}

function setBusy(on) {
  busy = on;
  document.body.classList.toggle("busy", on);
  $("main").inert = on;
}

// ---------- скважина ----------
const well = () => state.wells[state.current];

function renderWells() {
  const el = $("#wells");
  el.hidden = state.wells.length < 2;
  el.innerHTML = state.wells.map((w, i) =>
    `<button class="chip${i === state.current ? " active" : ""}" role="tab" data-i="${i}">${esc(w.name)}<small>${w.depth.length}</small></button>`).join("");
}

function renderWell(animate) {
  state.pickingSection = false;
  state.sectionStart = null;
  renderMetrics();
  renderPlot(animate);
  renderSectionControls();
  renderComposition();
  renderIntervals();
}

function doubtfulShare(w) {
  let low = 0;
  for (const c of w.conf) if (c < state.threshold) low++;
  return low / w.conf.length;
}

function renderMetrics() {
  const w = well(), n = w.depth.length;
  const cards = [
    { key: "depth", label: `Глубины, ${w.unit}`, text: `${num(w.depth[0], 2)}–${num(w.depth[n - 1], 2)}` },
    { key: "points", label: "Точек замера", value: n, format: (v) => num(Math.round(v), 0), sub: `шаг по глубине ${num(w.step, 4)} ${w.unit}` },
    { key: "conf", label: "Средняя уверенность модели", value: w.conf.reduce((a, b) => a + b, 0) / n, format: pct, sub: "среднее по всем точкам замера" },
    { key: "doubt", label: "Сомнительных точек", value: doubtfulShare(w), format: pct, tone: "warn", sub: "уверенность ниже порога" },
  ];
  if (w.truth) {
    let exact = 0, near = 0;
    for (let i = 0; i < n; i++) { if (w.truth[i] === w.pred[i]) exact++; if (isNear(w.truth[i], w.pred[i])) near++; }
    cards.push({ key: "match", label: "Совпадение с керном", value: exact / n, format: pct, tone: "good", sub: `с точностью до соседней фации: ${pct(near / n)}` });
  }
  $("#metrics").innerHTML = cards.map(metricCard).join("");

}

const metricCard = (c, i) => `
  <div class="metric ${c.tone ?? ""}" data-key="${c.key}" style="--i:${i}" ${c.hint ? `title="${c.hint}"` : ""}>
    <div class="metric-label">${c.label}</div>
    <div class="metric-value">${c.text ?? c.format(c.value)}</div>
    ${c.sub ? `<div class="metric-sub">${c.sub}</div>` : ""}
  </div>`;

function renderPlot(animate) {
  const w = well();
  const span = w.depth[w.depth.length - 1] - w.depth[0] + w.step;
  const base = Math.min(Math.max(w.depth.length * 2.6, 640), 3600) / span;
  state.plot = createPlot($("#plot"), w, {
    threshold: state.threshold,
    pxPerMeter: base * state.zoom,
    animate: animate && !reducedMotion,
    onHover: showTip,
    onSelectDepth: selectSectionDepth,
  });
  showSectionOnPlot();
}

/** Перерисовать планшет, сохранив место, на которое смотрит пользователь. */
function redrawPlotKeepingPlace() {
  const body = $("#plot .plot-body");
  const before = body.getBoundingClientRect();
  const anchor = (innerHeight / 2 - before.top) / before.height; // доля высоты планшета в центре экрана
  renderPlot(false);
  if (anchor > 0 && anchor < 1) {
    const after = $("#plot .plot-body").getBoundingClientRect();
    window.scrollBy(0, after.top + after.height * anchor - innerHeight / 2);
  }
}

const tip = $("#tip");
let tipIndex = -1;
function showTip(i, e) {
  if (i < 0) { tip.classList.remove("show"); tipIndex = -1; return; }
  if (i !== tipIndex) { tip.innerHTML = tooltipHTML(well(), i, state.threshold); tipIndex = i; }
  const pad = 18, { offsetWidth: tw, offsetHeight: th } = tip;
  const left = e.clientX + pad + tw > innerWidth ? e.clientX - pad - tw : e.clientX + pad;
  const top = Math.min(Math.max(e.clientY - th / 2, 8), innerHeight - th - 8);
  tip.style.transform = `translate(${Math.max(left, 8)}px, ${top}px)`;
  tip.classList.add("show");
}

function renderComposition() {
  const w = well(), counts = Object.fromEntries(FACIES_IDS.map((k) => [k, 0]));
  const classes = w.final ?? w.pred;
  const [from, to] = w.section ?? [0, classes.length - 1];
  for (let i = from; i <= to; i++) counts[classes[i]]++;
  const total = to - from + 1;
  const scope = w.section ? `${num(w.depth[from], 6)}–${num(w.depth[to], 6)} м · ${points(total)}` : "Вся скважина";
  $("#composition-scope").textContent = `${scope}. Доли фаций ${w.final ? "с учётом правок" : "по прогнозу"}`;
  $("#clear-section").hidden = !w.section;
  $("#edit-section").hidden = !w.section;
  const max = Math.max(...Object.values(counts));
  $("#composition").innerHTML = FACIES_IDS.map((k) => `
    <li class="${counts[k] ? "" : "absent"}" title="${esc(faciesLabel(k))}">
      <i style="background:${FACIES[k].color}"></i>
      <span class="comp-name"><b>${FACIES[k].code}</b> ${FACIES[k].name}</span>
      <span class="comp-value">${pct(counts[k] / total)}</span>
      <span class="comp-bar"><i style="width:${(counts[k] / max) * 100}%;background:${FACIES[k].color}"></i></span>
    </li>`).join("");
}

function showSectionOnPlot() {
  const start = state.sectionStart;
  state.plot.showSection(start === null ? well().section : [start, start], state.pickingSection);
}

function renderSectionControls() {
  const w = well();
  const [from, to] = w.section ?? [0, w.depth.length - 1];
  $("#section-from").value = w.depth[from];
  $("#section-to").value = w.depth[to];
  $("#pick-section").setAttribute("aria-pressed", String(state.pickingSection));
  $("#open-section-summary").hidden = !w.section || state.pickingSection;
  $("#section-status").textContent = state.pickingSection
    ? (state.sectionStart === null ? "Укажите первую границу на планшете." : "Укажите вторую границу на планшете.")
    : "";
}

function applySection(indices) {
  well().section = indices;
  well().scopeIntervals = Boolean(indices);
  state.pickingSection = false;
  state.sectionStart = null;
  showSectionOnPlot();
  renderSectionControls();
  renderComposition();
  renderIntervals();
}

$("#open-section-summary").addEventListener("click", () => {
  $("#section-summary-scope").textContent = $("#composition-scope").textContent;
  $("#section-summary-list").replaceChildren(...[...$("#composition").children].map(item => item.cloneNode(true)));
  $("#section-summary-dialog").showModal();
});

function selectSectionDepth(index) {
  if (state.sectionStart === null) {
    state.sectionStart = index;
    showSectionOnPlot();
    renderSectionControls();
    return;
  }
  applySection([Math.min(state.sectionStart, index), Math.max(state.sectionStart, index)]);
}

$("#pick-section").addEventListener("click", () => {
  state.pickingSection = !state.pickingSection;
  state.sectionStart = null;
  showSectionOnPlot();
  renderSectionControls();
});

$("#section-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const { depth } = well();
  const a = $("#section-from").valueAsNumber, b = $("#section-to").valueAsNumber;
  const lo = Math.min(a, b), hi = Math.max(a, b);
  const from = depth.findIndex(d => d >= lo);
  const to = depth.findLastIndex(d => d <= hi);
  if (from < 0 || to < from) {
    $("#section-status").textContent = "В указанном диапазоне нет точек замера.";
    return;
  }
  applySection([from, to]);
});

$("#clear-section").addEventListener("click", () => {
  applySection(null);
  $("#section-summary").focus({ preventScroll: true });
});

// ---------- интервалы ----------
function buildIntervals(w, from = 0, to = w.depth.length - 1) {
  const { depth, pred, conf, step } = w;
  const final = w.final ?? pred;
  const intervals = [];
  let start = from, sum = 0;
  for (let i = from; i <= to; i++) {
    sum += conf[i];
    if (i === to || pred[i] !== pred[i + 1] || final[i] !== final[i + 1] || depth[i + 1] - depth[i] > step * 1.5) {
      intervals.push({ from: start, to: i, value: pred[i], final: final[i], conf: sum / (i - start + 1) });
      start = i + 1;
      sum = 0;
    }
  }
  return intervals;
}

function editBounds(w, from, to) {
  return w.section ? [Math.max(from, w.section[0]), Math.min(to, w.section[1])] : [from, to];
}

function renderIntervals() {
  const w = well();
  const isDoubt = (r) => r.conf < state.threshold;
  const isChanged = (r) => r.final !== r.value;
  const scoped = Boolean(w.section && w.scopeIntervals);
  $("#interval-scope").hidden = !w.section;
  $("#interval-section").checked = scoped;
  const intervals = scoped
    ? buildIntervals(w, ...w.section)
    : w.intervals;
  const filters = [
    ["all", "Все", intervals],
    ["doubt", "Ниже порога", intervals.filter(isDoubt)],
    ["changed", "С правками", intervals.filter(isChanged)],
  ];
  for (const [key, label, rows] of filters) {
    const filter = $("#interval-filter");
    let button = filter.querySelector(`[data-filter="${key}"]`);
    if (!button) {
      button = document.createElement("button");
      button.type = "button";
      button.dataset.filter = key;
      filter.append(button);
    }
    const active = state.filter === key;
    button.className = active ? "chip active" : "chip";
    button.setAttribute("aria-pressed", String(active));
    button.innerHTML = `${label}<small>${rows.length}</small>`;
  }

  const rows = filters.find(([key]) => key === state.filter)[2];
  $("#intervals").innerHTML = rows.map(r => {
    const top = w.depth[r.from], bottom = w.depth[r.to] + w.step;
    const range = `${num(top, 2)}–${num(bottom, 2)}`;
    const f = FACIES[r.final];
    const [editFrom, editTo] = editBounds(w, r.from, r.to);
    const changed = isChanged(r), doubt = isDoubt(r);
    return `
      <tr data-from="${r.from}" data-to="${r.to}" class="${doubt ? "doubt" : ""} ${changed ? "changed" : ""}">
        <td><button type="button" class="interval-depth mono" title="Показать на планшете" aria-label="Показать на планшете: ${range} м">${range}</button>
          <span class="interval-detail">${num(bottom - top, 2)} м</span></td>
        <td><span class="facies-chip" aria-label="${esc(f.name)}" title="${esc(f.name)}"><i style="background:${f.color}"></i><b>${f.code}</b></span>
          <span class="facies-name">${esc(f.name)}</span>
          ${changed ? `<span class="interval-detail">Прогноз: ${FACIES[r.value].code}</span>` : ""}</td>
        <td><span class="mono">${pct(r.conf)}</span>${doubt ? '<span class="interval-detail">Ниже порога</span>' : ""}</td>
        <td><button type="button" class="btn ghost small interval-edit" ${editFrom > editTo ? 'disabled title="Вне выбранного участка"' : ""} aria-label="Изменить фацию на глубине ${range} м">Изменить</button></td>
      </tr>`;
  }).join("") || '<tr class="empty"><td colspan="4">Таких интервалов нет</td></tr>';

  const changed = w.intervals.filter(isChanged).length;
  $("#download-depth").textContent = changed ? `Скачать результат · правок: ${changed}` : "Скачать результат";
}

function applyEdit(from, to, value) {
  const w = well();
  const final = w.final ?? Int8Array.from(w.pred);
  if (value === "reset") final.set(w.pred.subarray(from, to + 1), from);
  else final.fill(Number(value), from, to + 1);
  w.final = final.some((facies, i) => facies !== w.pred[i]) ? final : null;
  w.intervals = buildIntervals(w);
  redrawPlotKeepingPlace();
  renderComposition();
  renderIntervals();
}

function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function downloadDepth() {
  const w = well(), k = w.k, final = w.final ?? w.pred;
  const header = ["Well Name", "Depth_m", ...FEATURES, ...(w.truth ? ["Facies"] : []), "Predicted_Facies", "Confidence",
    ...FACIES_IDS.map((id) => `P_${id}`), "Geologist_Facies", "Doubtful", "Model"];
  const rows = Array.from(w.depth, (d, i) => [w.name, d, ...w.x[i], ...(w.truth ? [w.truth[i]] : []), w.pred[i], w.conf[i],
    ...Array.from(w.proba.subarray(i * k, i * k + k)), final[i], w.conf[i] < state.threshold ? 1 : 0, variants[selected].name]);
  download(`${w.name}_фации.csv`, toCSV(header, rows, state.source.table.format));
}

function downloadIntervals() {
  const w = well();
  const header = [`Кровля, ${w.unit}`, `Подошва, ${w.unit}`, `Мощность, ${w.unit}`, "Прогноз", "Уверенность", "Сомнительно", "Решение геолога", "Модель"];
  const rows = w.intervals.map((r) => {
    const top = w.depth[r.from], bottom = w.depth[r.to] + w.step;
    return [top, bottom, bottom - top, faciesLabel(r.value), r.conf, r.conf < state.threshold ? "да" : "нет", faciesLabel(r.final), variants[selected].name];
  });
  download(`${w.name}_интервалы.csv`, toCSV(header, rows, state.source.table.format));
}

// ---------- матрица ошибок модели ----------
function renderMatrix(el, cm) {
  const head = `<span class="mx-corner">керн ↓ · прогноз →</span>` + FACIES_IDS.map((k) => `<span class="mx-head" title="${esc(faciesLabel(k))}">${FACIES[k].code}</span>`).join("");
  const body = cm.map((row, r) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return `<span class="mx-head row" title="${esc(faciesLabel(r + 1))}"><i style="background:${FACIES[r + 1].color}"></i>${FACIES[r + 1].code}</span>` +
      row.map((v, c) => `<span class="mx-cell${r === c ? " diag" : ""}${v ? "" : " zero"}" style="--v:${(v / total).toFixed(3)};--d:${r + c}"
        title="Керн ${FACIES[r + 1].code}, прогноз ${FACIES[c + 1].code}: ${v} (${pct(v / total)})">${v || "·"}</span>`).join("");
  }).join("");
  el.innerHTML = head + body;
}

// ---------- раздел «О модели» ----------
function renderModelView(info) {
  const h = info.holdout;
  $("#model-lead").textContent = `Выбрана модель ${variants[selected].name}. В обучающей выборке ${info.train_wells.length} скважин (${points(info.training_rows)}). Ниже — результаты на отдельной скважине CROSS H CATTLE: 501 замер, восемь фаций по керну.`;
  const cards = [
    { key: "acc", label: "Точное совпадение с керном", text: pct(h.accuracy) },
    { key: "adj", label: "С точностью до соседней фации", text: pct(h.accuracy_adjacent), tone: "good", sub: "соседние фации геологически близки" },
    { key: "f1", label: "Macro F1", text: h.macro_f1.toFixed(2).replace(".", ","), sub: "среднее по восьми фациям контрольной скважины" },
  ];
  $("#model-metrics").innerHTML = cards.map(metricCard).join("");
  renderMatrix($("#model-matrix"), h.confusion_matrix);
  if (h.confidence_bins) renderCalibration(h.confidence_bins);

  const importance = Object.entries(info.feature_importance).sort((a, b) => b[1] - a[1]);
  const top = importance[0][1];
  $("#model-importance").innerHTML = importance.map(([name, v], i) => `
    <li style="--i:${i}"><span class="bar-label"><b>${name}</b> ${FIELD_HELP[name]}</span>
      <span class="bar-value">${num(v, 1)}</span><span class="bar"><i style="--w:${(v / top) * 100}%"></i></span></li>`).join("");

  $("#model-recall").innerHTML = FACIES_IDS.map((k, i) => {
    const v = h.recall[k];
    return `<li style="--i:${i}"><span class="bar-label"><i style="background:${FACIES[k].color}"></i><b>${FACIES[k].code}</b> ${FACIES[k].name}</span>
      <span class="bar-value">${v == null ? "нет замеров" : pct(v)}</span><span class="bar"><i style="--w:${(v ?? 0) * 100}%;background:${FACIES[k].color}"></i></span></li>`;
  }).join("");
}

/** Как уверенность модели связана с точностью — по проверочным скважинам. */
function renderCalibration(bins) {
  const sum = (list, key) => list.reduce((a, b) => a + b[key], 0);
  const share = (list, key) => sum(list, key) / sum(list, "n");
  const below = bins.filter((b) => b.to <= 0.5), above = bins.filter((b) => b.from >= 0.5), top = bins[bins.length - 1];

  $("#calibration-lead").textContent = `Уверенность плохо предсказывает точное совпадение с керном, но хорошо отделяет грубые ошибки. При уверенности ниже 50% прогноз попадает в ту же или соседнюю фацию в ${pct(share(below, "near"))} точек замера, при уверенности от 50% — в ${pct(share(above, "near"))}.`;
  $("#calibration").innerHTML = `
    <span class="cal-head">Уверенность модели</span><span class="cal-head">Точек замера</span>
    <span class="cal-head">Точное совпадение с керном</span><span class="cal-head">С точностью до соседней фации</span>` +
    bins.map((b, i) => {
      const label = b.from === 0 ? `ниже ${pct(b.to)}` : b.to === 1 ? `от ${pct(b.from)}` : `${Math.round(b.from * 100)}–${pct(b.to)}`;
      const bar = (v, cls) => `<span class="cal-bar ${cls}"><span class="bar"><i style="--w:${v * 100}%;--i:${i}"></i></span><b>${pct(v)}</b></span>`;
      return `<span class="cal-label${b.to <= 0.5 ? " low" : ""}">${label}</span><span class="mono">${b.n}</span>${bar(b.exact / b.n, "exact")}${bar(b.near / b.n, "near")}`;
    }).join("");

  // те же цифры — в справке «Как читать планшет»
  $("#guide-threshold").textContent = `На CROSS H CATTLE при уверенности ниже 50% прогноз попадал в ту же или соседнюю фацию в ${pct(share(below, "near"))} точек замера, а при уверенности от 50% — в ${pct(share(above, "near"))}.`;
  $("#guide-caveat").textContent = `На CROSS H CATTLE даже при уверенности от ${pct(top.from)} точное совпадение с керном было только в ${pct(top.exact / top.n)} точек (с точностью до соседней фации — в ${pct(top.near / top.n)}).`;
}

function renderFormatView() {
  const groups = [
    { title: "Нужны для расчёта", note: "Без этих столбцов модель не посчитает прогноз.", fields: [
      ["Depth"], ["GR"],
      ["ILD_log10", "Можно дать сопротивление в Ом·м (столбец ILD или RT) — логарифм посчитается сам."],
      ["DeltaPHI"], ["PHIND"], ["PE"], ["NM_M"],
      ["RELPOS", "Если его нет, достаточно столбца с пластом — положение посчитается."],
    ] },
    { title: "По желанию", note: "Расчёт работает и без них.", fields: [
      ["Well Name", "Нужен, если в файле несколько скважин."],
      ["Facies", "Если есть, сайт сравнит прогноз с керном."],
      ["Formation", "Нужен только чтобы посчитать RELPOS."],
    ] },
  ];
  $("#format-fields").innerHTML = groups.map((g) => `
    <div>
      <h2>${g.title}</h2>
      <p class="muted">${g.note}</p>
      <dl class="field-list">${g.fields.map(([f, extra]) => `
        <div><dt><code>${f}</code></dt><dd>${FIELD_HELP[f]}${extra ? `<span>${extra}</span>` : ""}</dd></div>`).join("")}
      </dl>
    </div>`).join("");
}

// ---------- сопоставление столбцов ----------
const dialog = $("#mapping");
let mappingSource = null;
function openMapping(source) {
  mappingSource = source;
  const options = (selected) => [`<option value="">— нет —</option>`, ...source.table.columns.map((c) =>
    `<option${c === selected ? " selected" : ""}>${esc(c)}</option>`)].join("");
  $("#mapping-fields").innerHTML = FIELDS.map((f) => `
    <label class="field"><span><b>${f}</b>${REQUIRED.includes(f) ? "" : "<em>необязательно</em>"}</span>
      <small>${FIELD_HELP[f]}</small>
      <select data-field="${f}">${options(source.mapping[f])}</select></label>`).join("");
  $("#mapping-log").checked = source.logRes;
  $("#mapping-unit").value = source.unit;
  updateMappingStatus();
  dialog.showModal();
}
const readMapping = () => Object.fromEntries($$("#mapping-fields select").map((s) => [s.dataset.field, s.value]));
function updateMappingStatus() {
  const missing = missingFields(readMapping());
  $$("#mapping-fields .field").forEach((el) => el.classList.toggle("missing", missing.includes($("select", el).dataset.field)));
  $("#mapping-status").innerHTML = missing.length
    ? `Не удалось найти столбцы: <b>${missing.join(", ")}</b>. Укажите, где они в вашем файле.`
    : "Все нужные столбцы найдены. Проверьте соответствие и нажмите «Применить».";
  $("#mapping-status").classList.toggle("error", missing.length > 0);
  $("#mapping-apply").disabled = missing.length > 0;
}
$("#mapping-fields").addEventListener("change", updateMappingStatus);
dialog.addEventListener("close", () => {
  if (dialog.returnValue !== "apply") return;
  setBusy(true);
  compute({ ...mappingSource, mapping: readMapping(), logRes: $("#mapping-log").checked, unit: $("#mapping-unit").value })
    .finally(() => setBusy(false));
});

// ---------- навигация и события ----------
function showView(name) {
  $$(".view").forEach((view) => {
    const selected = view.id === "view-" + name;
    view.classList.toggle("entered", selected);
    view.classList.toggle("active", selected);
  });
  $$(".tab").forEach((tab) => {
    const selected = tab.dataset.view === name;
    tab.classList.toggle("active", selected);
    if (selected) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
}
$$(".tab").forEach((t) => t.addEventListener("click", () => { showView(t.dataset.view); window.scrollTo({ top: 0 }); }));
$$("[data-goto]").forEach((b) => b.addEventListener("click", () => { showView(b.dataset.goto); window.scrollTo({ top: 0 }); }));

// Запись страницы загрузки находится перед результатом в истории вкладки.
history.replaceState({ wellWorkspace: false }, "");

function showWellPage(workspace) {
  $("#landing").hidden = workspace;
  $("#workspace").hidden = !workspace;
  showView("analysis");
  showTip(-1);
  window.scrollTo({ top: 0, behavior: "instant" });
}

addEventListener("popstate", (event) => {
  const workspace = Boolean(event.state?.wellWorkspace && state.wells.length);
  showWellPage(workspace);
  if (!workspace) $("#dropzone").focus({ preventScroll: true });
});

$("#back-to-upload").addEventListener("click", () => history.back());

const fileInput = $("#file");
const pickFile = () => fileInput.click();
fileInput.addEventListener("change", () => { if (fileInput.files[0]) openFile(fileInput.files[0]); fileInput.value = ""; });
$("#dropzone").addEventListener("click", pickFile);
$("#dropzone").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickFile(); } });
$("#new-file").addEventListener("click", pickFile);
$("#try-example").addEventListener("click", openExample);
$("#open-mapping").addEventListener("click", () => openMapping(state.source));
$("#open-guide").addEventListener("click", () => $("#guide").showModal());

// перетаскивание файла в любое место страницы
let dragDepth = 0;
const veil = $("#drag-veil");
addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { dragDepth++; veil.classList.add("show"); } });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; veil.classList.remove("show"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0; veil.classList.remove("show");
  if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
});

$("#wells").addEventListener("click", (e) => {
  const chip = e.target.closest("[data-i]");
  if (!chip) return;
  state.current = +chip.dataset.i; state.filter = "all";
  renderWells(); renderWell(true);
});

$("#threshold").addEventListener("input", (e) => {
  state.threshold = +e.target.value;
  $("#threshold-out").textContent = pct(state.threshold);
  state.plot.setThreshold(state.threshold);
  $('#metrics [data-key="doubt"] .metric-value').textContent = pct(doubtfulShare(well()));
  renderIntervals();
});

// при прокрутке страницы подсказка у курсора больше не актуальна
addEventListener("scroll", () => { showTip(-1); $(".plot-body.hover")?.classList.remove("hover"); }, { passive: true });

const zoom = (factor) => { state.zoom = Math.min(Math.max(state.zoom * factor, 0.5), 6); redrawPlotKeepingPlace(); };
$("#zoom-in").addEventListener("click", () => zoom(1.5));
$("#zoom-out").addEventListener("click", () => zoom(1 / 1.5));

$("#interval-filter").addEventListener("click", (e) => {
  const chip = e.target.closest("[data-filter]");
  if (chip) { state.filter = chip.dataset.filter; renderIntervals(); }
});
$("#interval-section").addEventListener("change", (e) => {
  well().scopeIntervals = e.target.checked;
  renderIntervals();
});
const intervalDialog = $("#interval-edit");
function openFaciesEditor(from, to, trigger) {
  const w = well();
  const classes = w.final ?? w.pred;
  const current = classes.subarray(from, to + 1);
  const sameFacies = current.every(value => value === current[0]);
  const select = $("#interval-facies");
  select.replaceChildren(new Option("Выберите фацию", ""), ...FACIES_IDS.map(k => new Option(faciesLabel(k), k)),
    new Option("Вернуть прогноз модели", "reset"));
  select.required = true;
  select.value = sameFacies ? String(current[0]) : "";
  intervalDialog.dataset.from = from;
  intervalDialog.dataset.to = to;
  intervalDialog.dataset.trigger = trigger;
  $("#interval-edit-info").textContent = `Глубины ${num(w.depth[from], 6)}–${num(w.depth[to], 6)} м · ${points(to - from + 1)}`;
  intervalDialog.showModal();
}

$("#edit-section").addEventListener("click", () => openFaciesEditor(...well().section, "section"));
$("#intervals").addEventListener("click", (e) => {
  const button = e.target.closest("button");
  if (!button || button.disabled) return;
  const { from, to } = button.closest("tr").dataset;
  if (button.matches(".interval-depth")) {
    state.plot.focus(+from, +to);
    return;
  }
  const bounds = editBounds(well(), +from, +to);
  if (bounds[0] <= bounds[1]) openFaciesEditor(...bounds, "row");
});
intervalDialog.querySelector("form").addEventListener("submit", (event) => {
  if (event.submitter?.value !== "save") return;
  event.preventDefault();
  const { from, to, trigger } = intervalDialog.dataset;
  const value = $("#interval-facies").value;
  intervalDialog.close();
  applyEdit(+from, +to, value);
  const target = trigger === "section" ? $("#edit-section") :
    $(`#intervals [data-from="${from}"] .interval-edit`) ?? $('#interval-filter [aria-pressed="true"]');
  target.focus({ preventScroll: true });
});
$("#download-depth").addEventListener("click", downloadDepth);
$("#download-intervals").addEventListener("click", downloadIntervals);

function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = "toast " + type;
  el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => { el.classList.add("out"); el.addEventListener("animationend", () => el.remove()); }, 6000);
}

// Небольшой сдвиг печатной иллюстрации относительно неподвижной рамки.
const plate = $(".plate");
const motion = matchMedia("(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)");
function movePlate(event) {
  if (!motion.matches) return;
  const bounds = plate.getBoundingClientRect();
  const x = (event.clientX - bounds.left) / bounds.width - 0.5;
  const y = (event.clientY - bounds.top) / bounds.height - 0.5;
  plate.style.setProperty("--dx", (x * 8).toFixed(2) + "px");
  plate.style.setProperty("--dy", (y * 6).toFixed(2) + "px");
}
plate.addEventListener("pointermove", movePlate);
plate.addEventListener("pointerleave", () => {
  plate.style.removeProperty("--dx");
  plate.style.removeProperty("--dy");
});
renderFormatView();
