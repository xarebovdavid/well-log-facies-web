// Расчет модели CatBoost в браузере.
// Деревья и параметры предобработки выгружает export_context_model.py.

/** raw — содержимое model.json. */
export function prepareModel(raw) {
  return {
    fillValues: raw.fillValues,
    emptyFeatures: raw.emptyFeatures,
    classes: raw.classes,
    scale: raw.scale,
    bias: raw.bias,
    trees: raw.trees.map((t) => ({
      f: Int8Array.from(t.f),
      b: Float32Array.from(t.b), // CatBoost сравнивает числа одинарной точности
      v: Float64Array.from(t.v),
    })),
  };
}

// Как в facies_project: окно из пяти отсчетов, ограниченное границами
// пласта, повторяющимися глубинами и разрывами больше 0,51 фута.
const WINDOW_RADIUS = 2;
const MAX_STEP_FEET = 0.51;

function* depthSegments(depthFeet, formation) {
  let start = 0;
  for (let i = 1; i < depthFeet.length; i++) {
    const step = depthFeet[i] - depthFeet[i - 1];
    if (step <= 0 || step > MAX_STEP_FEET || formation[i] !== formation[i - 1]) {
      yield [start, i];
      start = i;
    }
  }
  yield [start, depthFeet.length];
}

export function predict(model, { x: rows, depthFeet, formation }) {
  const n = rows.length;
  const k = model.classes.length;
  const proba = new Float64Array(n * k);
  const pred = new Int8Array(n);
  const conf = new Float64Array(n);
  const second = new Int8Array(n);
  const secondConf = new Float64Array(n);
  const width = model.fillValues.length;
  const prepared = rows.map(row => Float32Array.from(row, (value, col) => {
    if (model.emptyFeatures[col]) return 0;
    return Number.isFinite(value) ? value : model.fillValues[col];
  }));
  const x = new Float32Array(width * (2 * WINDOW_RADIUS + 1));
  const sum = new Float64Array(k);

  for (const [start, end] of depthSegments(depthFeet, formation)) {
    for (let r = start; r < end; r++) {
      for (let offset = -WINDOW_RADIUS; offset <= WINDOW_RADIUS; offset++) {
        const index = Math.max(start, Math.min(r + offset, end - 1));
        x.set(prepared[index], width * (offset + WINDOW_RADIUS));
      }
      sum.fill(0);
      for (const t of model.trees) {
        let leaf = 0;
        for (let i = 0; i < t.f.length; i++) if (x[t.f[i]] > t.b[i]) leaf |= 1 << i;
        const at = leaf * k;
        for (let c = 0; c < k; c++) sum[c] += t.v[at + c];
      }
      // softmax
      let top = -Infinity;
      for (let c = 0; c < k; c++) {
        sum[c] = sum[c] * model.scale + model.bias[c];
        if (sum[c] > top) top = sum[c];
      }
      let total = 0;
      for (let c = 0; c < k; c++) total += sum[c] = Math.exp(sum[c] - top);
      let best = 0;
      for (let c = 0; c < k; c++) {
        const p = sum[c] / total;
        proba[r * k + c] = p;
        if (p > proba[r * k + best]) best = c;
      }
      pred[r] = model.classes[best];
      conf[r] = proba[r * k + best];
      // При равных вероятностях CatBoost-пайплайн сохраняет порядок классов.
      let runnerUp = -1;
      for (let c = 0; c < k; c++) {
        if (c === best) continue;
        if (runnerUp === -1 || proba[r * k + c] > proba[r * k + runnerUp]) runnerUp = c;
      }
      second[r] = model.classes[runnerUp];
      secondConf[r] = proba[r * k + runnerUp];
    }
  }
  return { pred, conf, second, secondConf, proba, k };
}
