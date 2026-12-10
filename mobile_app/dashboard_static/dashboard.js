"use strict";

const byId = id => document.getElementById(id);
const labels = {
  received: "Receive request",
  prepared: "Prepare image",
  inference: "Send image and prompt to Qwen",
  extracted: "Read and validate model output",
  review: "Re-read printed row amounts",
  verified: "Verify bill arithmetic",
  rendered: "Draw highlights and group items",
  finished: "Return scan result",
};
const outcomes = {
  completed: "Completed", unreadable: "Unreadable", rejected: "Rejected", error: "Error",
  readable: "Fields extracted", MATCH: "Amounts matched", MISMATCH: "Amounts differ",
  INSUFFICIENT_DATA: "Insufficient data",
};
const steps = {
  input: [
    "Prepare the receipt photo",
    "ReceiptLens decodes the photo and corrects its orientation. Qwen’s own image processor then resizes it to dimensions divisible by 28.",
    "An uploaded photo or a sample receipt",
    "An oriented RGB image and a receipt schema prompt",
  ],
  encoder: [
    "Encode image patches",
    "Qwen splits the processed image into 14 × 14 pixel patches. Its vision transformer uses mostly windowed attention, with some global attention, to turn patches into features.",
    "Patches from the processed image",
    "Visual features with spatial context",
  ],
  merger: [
    "Merge neighboring features",
    "A two-layer projection combines each spatial 2 × 2 group of patch features into one visual token that fits the language model.",
    "Four nearby patch features per group",
    "A sequence of visual tokens",
  ],
  decoder: [
    "Generate the receipt JSON",
    "The decoder reads image tokens and the written prompt together. Multimodal rotary position embeddings represent image placement. The decoder then predicts one output token at a time.",
    "Visual tokens and instructions for receipt fields",
    "Generated text with values and requested bounding boxes",
  ],
  checks: [
    "Validate and verify the result",
    "ReceiptLens parses the JSON, checks item amounts against printed totals, and can ask Qwen to re-read suspicious amounts. Valid coordinates are used to highlight fields on the photo.",
    "Model-generated text",
    "Structured lines, arithmetic status, and receipt highlights",
  ],
};
const fields = {
  has_merchant: "Merchant", has_date: "Date", has_subtotal: "Subtotal",
  has_tax: "Tax", has_total: "Total",
};
const formatSeconds = n => n < 0.1 ? `${Math.round(n * 1000)} ms` : `${n.toFixed(1)} s`;
const formatNumber = n => n.toLocaleString();
const timeLabel = n => new Date(n * 1000).toLocaleTimeString();
const metric = (row, key) => typeof row?.metrics?.[key] === "number" ? row.metrics[key] : null;

let rows = [];
let selectedStep = "input";
let pickerSignature = "";
let updated = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function setStep(step) {
  if (step === selectedStep) return;
  selectedStep = step;
  ["title", "description", "input", "output"].forEach((part, index) => {
    byId(`step-${part}`).textContent = steps[step][index];
  });
  for (const button of byId("architecture-flow").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.step === step));
  }
}

function renderBars(id, series, formatter) {
  const maximum = Math.max(1, ...series.map(([, value]) => value));
  byId(id).replaceChildren(...series.map(([name, value]) => {
    const row = element("li");
    const label = element("span", name, "bar-label");
    const track = element("span", undefined, "bar-track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("span", undefined, "bar-fill");
    fill.style.setProperty("--bar-share", `${100 * value / maximum}%`);
    track.append(fill);
    row.append(label, track, element("span", formatter(value), "bar-value"));
    return row;
  }));
}

function stageDetail(event) {
  const prefix = outcomes[event.outcome] || "";
  if (event.stage === "prepared") {
    const width = metric(event, "width");
    const height = metric(event, "height");
    if (width !== null && height !== null) return `${width} × ${height} px decoded`;
  }
  if (event.stage === "rendered") {
    const count = metric(event, "grounded_fields");
    if (count !== null) return `${count} highlighted fields`;
    if (/^\d+$/.test(event.outcome)) return `${event.outcome} highlighted fields`;
  }
  return prefix;
}

function measurePhases(events, end) {
  const phases = [];
  const interval = (name, start, stop) => {
    if (start && stop && stop.elapsed >= start.elapsed) phases.push([name, stop.elapsed - start.elapsed]);
  };
  interval("Decode and prepare", events.received, events.prepared);
  interval("Prepare model request", events.prepared, events.inference);
  const requestMs = metric(events.extracted, "request_ms");
  const parseMs = metric(events.extracted, "parse_ms");
  if (requestMs !== null && parseMs !== null) {
    phases.push(["Model request", requestMs / 1000], ["Parse model output", parseMs / 1000]);
  } else {
    interval("Model + parsing", events.inference, events.extracted || end);
  }
  interval("Initial arithmetic check", events.extracted, events.review);
  interval(events.review ? "Re-read and verify" : "Verify arithmetic",
    events.review || events.extracted, events.verified || (events.review ? end : null));
  interval("Build highlights", events.verified, events.rendered);
  interval("Prepare response", events.rendered, events.finished);
  return phases;
}

function renderInspector(scan, scanActive) {
  const events = Object.fromEntries((scan || []).map(event => [event.stage, event]));
  const latest = scan?.at(-1);
  const liveElapsed = scanActive
    ? latest.elapsed + Math.max(0, Date.now() / 1000 - latest.observed)
    : null;
  const end = liveElapsed === null ? null : {elapsed: liveElapsed};
  const modelInProgress = scanActive && ["inference", "review"].includes(latest.stage);
  const modelTime = events.extracted && events.inference
    ? events.extracted.elapsed - events.inference.elapsed : null;
  byId("selected").textContent = latest
    ? `Scan ${latest.scan}, ${scanActive ? "In progress" : events.finished ? stageDetail(events.finished) : "Interrupted"}`
    : "Waiting for a receipt scan.";
  byId("scan-time").textContent = latest ? formatSeconds(liveElapsed ?? latest.elapsed) : "—";
  byId("model-time").textContent = modelTime !== null ? formatSeconds(modelTime) : modelInProgress ? "Running" : "—";
  const rowCount = metric(events.rendered, "rows");
  const groupCount = metric(events.rendered, "grouped_rows");
  byId("item-count").textContent = rowCount === null ? "—" : formatNumber(rowCount);
  const legacyCount = /^\d+$/.test(events.rendered?.outcome || "") ? Number(events.rendered.outcome) : null;
  const groundedCount = metric(events.rendered, "grounded_fields") ?? legacyCount;
  byId("grounded-count").textContent = groundedCount === null ? "—" : formatNumber(groundedCount);

  const activeSteps = modelInProgress ? ["encoder", "merger", "decoder"]
    : latest && ["received", "prepared"].includes(latest.stage) && scanActive ? ["input"]
    : latest && (events.extracted || events.verified) ? ["checks"] : [];
  for (const button of byId("architecture-flow").querySelectorAll("button")) {
    button.closest(".stage").classList.toggle("stage-live", activeSteps.includes(button.dataset.step));
  }
  byId("pipeline").replaceChildren(...Object.entries(labels)
    .filter(([stage]) => stage !== "review" || events.review)
    .map(([stage, name]) => {
      const event = events[stage];
      const row = element("li", undefined, scanActive && latest?.stage === stage ? "current" : "");
      const annotation = event ? stageDetail(event) : "";
      const description = element("span", name, "stage-label");
      if (annotation) description.append(element("small", annotation));
      row.append(description, element("span", event ? formatSeconds(event.elapsed) : "—", "event-time"));
      return row;
    }));

  const phases = measurePhases(events, end);
  byId("phase-caption").textContent = phases.length
    ? scanActive ? "The current stage can still be running." : "Elapsed on the Mac, excluding phone and relay transit."
    : "Stage durations appear as the scan runs.";
  renderBars("phases", phases, formatSeconds);

  const tokens = [["Input, including image", "prompt_tokens"], ["Generated output", "completion_tokens"]]
    .map(([name, key]) => [name, metric(events.extracted, key)]).filter(([, value]) => value !== null);
  byId("token-caption").textContent = tokens.length
    ? "Reported for the first inference request."
    : "Usage appears when the inference runtime reports it.";
  renderBars("tokens", tokens, formatNumber);

  const fieldPresence = Object.entries(fields)
    .map(([key, label]) => [label, metric(events.rendered, key)]).filter(([, value]) => value !== null);
  byId("field-caption").textContent = fieldPresence.length
    ? `${fieldPresence.filter(([, value]) => value === 1).length} of ${fieldPresence.length} tracked fields populated.`
    : "Field presence appears after a new scan.";
  byId("fields").replaceChildren(...fieldPresence.map(([label, value]) => {
    const chip = element("li", undefined, value ? "field-present" : "");
    chip.append(label, element("span", value ? "Read" : "Unavailable"));
    return chip;
  }));

  const status = events.verified?.outcome;
  const resultStatus = byId("result-status");
  resultStatus.textContent = outcomes[status] || "Waiting for verification";
  resultStatus.dataset.outcome = status || "";
  const checks = metric(events.verified, "checks_total");
  const passed = metric(events.verified, "checks_passed");
  const accepted = metric(events.verified, "review_accepted");
  byId("result-detail").textContent = [
    checks !== null && passed !== null ? `${passed} of ${checks} arithmetic checks passed.` : "",
    accepted === 1 ? "The re-read corrected line amounts." : accepted === 0 ? "The original extraction was retained after re-reading." : "",
    rowCount !== null && groupCount !== null && rowCount !== groupCount
      ? `${rowCount} printed rows were grouped into ${groupCount} displayed items.` : "",
  ].filter(Boolean).join(" ");
}

const modelLabels = {local: "Qwen2.5-VL 3B · Mac", cloud: "Qwen3-VL Plus · API", legacy: "Older scans"};
const modelLabel = model => modelLabels[model] || modelLabels.legacy;
const KEY_FIELDS = ["merchant", "date", "subtotal", "tax", "total"];
// Measured pipeline phases: [label, start stage, end stage]. Elapsed times are seconds since received.
const PHASES = [
  ["Prepare image", "received", "inference"],
  ["Model pass", "inference", "extracted"],
  ["Verify (and re-read)", "extracted", "verified"],
  ["Draw highlights", "verified", "rendered"],
  ["Send reply", "rendered", "finished"],
];

const average = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;

function medianTime(times) {
  const sorted = times.slice().sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (!sorted.length) return null;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function stageMetrics(scan, stage) {
  return scan.find(row => row.stage === stage)?.metrics || {};
}

// Computer-vision results for one finished scan, from the telemetry the scanner records.
function scanVision(scan) {
  const extracted = stageMetrics(scan, "extracted");
  const verified = stageMetrics(scan, "verified");
  const rendered = scan.find(row => row.stage === "rendered");
  const metrics = rendered?.metrics || {};
  const hasFields = KEY_FIELDS.every(field => `has_${field}` in metrics);
  return {
    inputPixels: extracted.input_width && extracted.input_height ? extracted.input_width * extracted.input_height : null,
    inputSize: extracted.input_width ? `${extracted.input_width} × ${extracted.input_height}` : null,
    modelSec: extracted.request_ms ? extracted.request_ms / 1000 : null,
    fieldsFound: hasFields ? KEY_FIELDS.reduce((sum, field) => sum + metrics[`has_${field}`], 0) : null,
    highlighted: "grounded_fields" in metrics ? metrics.grounded_fields : null,
    lineItems: "rows" in metrics ? metrics.rows : null,
    checksPassed: verified.checks_passed ?? null,
    checksTotal: verified.checks_total ?? null,
    reread: scan.some(row => row.stage === "review"),
    status: scan.find(row => row.stage === "verified")?.outcome || null,
  };
}

function scanPhases(scan) {
  const at = Object.fromEntries(scan.map(row => [row.stage, row.elapsed]));
  return PHASES.map(([, start, end]) => (start in at && end in at ? Math.max(0, at[end] - at[start]) : 0));
}

const finishedScans = scans => scans.filter(scan => scan.at(-1).stage === "finished" && scan.at(-1).outcome !== "rejected");
const fixed = (value, digits = 1) => (value === null || value === undefined ? "—" : value.toFixed(digits));

function renderScanLog(scans) {
  const finished = finishedScans(scans);
  byId("scan-log-count").textContent = `${finished.length} ${finished.length === 1 ? "scan" : "scans"}`;
  byId("scan-log-empty").hidden = finished.length > 0;
  byId("scan-log").replaceChildren(...finished.slice(0, 20).map(scan => {
    const last = scan.at(-1);
    const vision = scanVision(scan);
    const bill = last.outcome !== "completed" ? outcomes[last.outcome] || last.outcome
      : vision.status ? outcomes[vision.status] || vision.status : "—";
    const row = element("tr");
    row.dataset.model = last.model || "legacy";
    const time = element("time", timeLabel(scan[0].observed));
    time.dateTime = new Date(scan[0].observed * 1000).toISOString();
    const timeCell = element("td");
    timeCell.append(time);
    const billCell = element("td");
    const chip = element("span", bill, "bill-chip");
    chip.dataset.outcome = last.outcome === "completed" ? vision.status || "" : last.outcome;
    billCell.append(chip);
    row.append(timeCell, element("td", scan[0].scan), element("td", modelLabel(last.model)),
      element("td", formatSeconds(last.elapsed)),
      element("td", vision.modelSec === null ? "—" : formatSeconds(vision.modelSec)),
      element("td", vision.inputSize || "—"),
      element("td", vision.fieldsFound === null ? "—" : `${vision.fieldsFound} / 5`),
      element("td", vision.highlighted === null ? "—" : formatNumber(vision.highlighted)),
      element("td", vision.lineItems === null ? "—" : formatNumber(vision.lineItems)),
      element("td", vision.checksTotal ? `${vision.checksPassed} / ${vision.checksTotal}` : "—"),
      billCell);
    return row;
  }));
}

function legendItem(label, className) {
  const item = element("li");
  item.append(element("span", undefined, `legend-swatch ${className}`), element("span", label));
  return item;
}

// Stacked bar per model: median time in each measured phase.
function renderPhaseChart(byModel) {
  const rows = [];
  const series = [...byModel].filter(([key, group]) => key !== "legacy" && group.length);
  const medians = series.map(([key, group]) => [key, PHASES.map((_, index) => medianTime(group.map(scan => scanPhases(scan)[index])) || 0)]);
  const maximum = Math.max(1, ...medians.map(([, parts]) => parts.reduce((a, b) => a + b, 0)));
  for (const [key, parts] of medians) {
    const total = parts.reduce((a, b) => a + b, 0);
    const row = element("li", undefined, "stack-row");
    const track = element("span", undefined, "stack-track");
    track.setAttribute("role", "img");
    track.setAttribute("aria-label", `${modelLabel(key)}: ${PHASES.map(([label], i) => `${label} ${formatSeconds(parts[i])}`).join(", ")}`);
    parts.forEach((value, index) => {
      if (!value) return;
      const part = element("span", undefined, `stack-part phase-${index}`);
      part.style.width = `${100 * value / maximum}%`;
      part.title = `${PHASES[index][0]}: ${formatSeconds(value)}`;
      track.append(part);
    });
    row.append(element("span", modelLabel(key), "bar-label"), track, element("span", formatSeconds(total), "bar-value"));
    rows.push(row);
  }
  byId("phase-chart").replaceChildren(...rows);
  byId("phase-legend").replaceChildren(...PHASES.map(([label], index) => legendItem(label, `phase-${index}`)));
  byId("phase-chart-empty").hidden = rows.length > 0;
}

// Recent scans as vertical bars, coloured by model, oldest on the left.
function renderTimeline(finished) {
  const recent = finished.filter(scan => scan.at(-1).outcome === "completed").slice(0, 16).reverse();
  const maximum = Math.max(1, ...recent.map(scan => scan.at(-1).elapsed));
  byId("time-chart").replaceChildren(...recent.map(scan => {
    const last = scan.at(-1);
    const column = element("li", undefined, "time-column");
    column.dataset.model = last.model || "legacy";
    const bar = element("span", undefined, "time-bar");
    bar.style.height = `${100 * last.elapsed / maximum}%`;
    column.title = `${timeLabel(scan[0].observed)} · ${modelLabel(last.model)} · ${formatSeconds(last.elapsed)}`;
    column.setAttribute("aria-label", column.title);
    column.append(element("span", formatSeconds(last.elapsed), "time-value"), bar);
    return column;
  }));
  byId("time-legend").replaceChildren(legendItem(modelLabels.local, "model-local"), legendItem(modelLabels.cloud, "model-cloud"));
  byId("time-chart-empty").hidden = recent.length > 0;
}

// How many of each model's newest scans the comparison covers (0: every scan).
const SCOPES = {latest: 1, recent: 5, all: 0};
const SCOPE_KEY = "receiptlens-comparison-scope";
let scope = "latest";
try {
  const savedScope = localStorage.getItem(SCOPE_KEY);
  if (savedScope && Object.hasOwn(SCOPES, savedScope)) scope = savedScope;
} catch { /* Storage can be unavailable; the default still works. */ }

function setScope(next) {
  scope = next;
  try { localStorage.setItem(SCOPE_KEY, scope); } catch { /* Keep the choice for this visit only. */ }
}

// While "Run both models" is working: the last event before it started, otherwise null.
let runningSince = null;

// Head-to-head measures: [label, stat key, formatter, higher is better (null: no winner), maximum for the bar]
const MEASURES = [
  ["Scan time", "scanTime", formatSeconds, false],
  ["Model pass", "modelTime", formatSeconds, false],
  ["Key fields found (of 5)", "fields", value => `${fixed(value)} / 5`, true, 5],
  ["Fields highlighted with a box", "highlighted", value => fixed(value), true, 5],
  ["Line items read", "items", value => fixed(value), null],   // more rows is not automatically more correct
  ["Bill checks passed", "checksPct", value => `${Math.round(value)}%`, true, 100],
  ["Bills that add up", "matchedPct", value => `${Math.round(value)}%`, true, 100],
];

function modelStats(group, failedCount) {
  const vision = group.map(scanVision);
  const pick = name => vision.map(v => v[name]).filter(value => value !== null);
  const passed = pick("checksPassed").reduce((a, b) => a + b, 0);
  const checked = pick("checksTotal").reduce((a, b) => a + b, 0);
  const verified = vision.filter(v => v.status).length;
  const pixels = medianTime(pick("inputPixels"));
  return {
    count: group.length,
    failed: failedCount,
    scanTime: medianTime(group.map(scan => scan.at(-1).elapsed)),
    modelTime: medianTime(pick("modelSec")),
    megapixels: pixels ? pixels / 1e6 : null,
    fields: average(pick("fieldsFound")),
    highlighted: average(pick("highlighted")),
    items: average(pick("lineItems")),
    checksPct: checked ? 100 * passed / checked : null,
    matchedPct: verified ? 100 * vision.filter(v => v.status === "MATCH").length / verified : null,
    matched: vision.filter(v => v.status === "MATCH").length,
    verified,
  };
}

function renderModelCards(stats) {
  const cards = ["local", "cloud"].map(key => {
    const stat = stats.get(key);
    const card = element("article", undefined, `model-card model-card-${key}`);
    const running = runningSince !== null && (stat?.newestId || 0) <= runningSince;
    card.classList.toggle("is-running", running);
    const head = element("div", undefined, "model-card-head");
    head.append(element("span", undefined, `legend-swatch model-${key}`), element("h3", modelLabel(key)));
    const big = element("p", stat?.count ? formatSeconds(stat.scanTime) : "—", "model-card-big");
    const timing = scope === "latest" ? "latest scan" : "median scan time";
    const caption = element("p", stat?.count ? timing : stat?.failed ? "receipt could not be read" : "no scans yet", "model-card-caption");
    if (running) {
      big.textContent = "Scanning…";
      caption.textContent = "values update when this model finishes";
    } else if (stat?.newest) caption.append(` · last scan ${timeLabel(stat.newest)}`);
    const facts = element("dl", undefined, "model-card-facts");
    const fact = (label, value) => {
      const wrap = element("div");
      wrap.append(element("dt", label), element("dd", value));
      facts.append(wrap);
    };
    fact("Scans", stat ? formatNumber(stat.count) : "0");
    fact("Model pass", stat?.modelTime ? formatSeconds(stat.modelTime) : "—");
    fact("Image seen", stat?.megapixels ? `${fixed(stat.megapixels, 2)} MP` : "—");
    fact("Unreadable", stat ? formatNumber(stat.failed) : "0");
    card.append(head, big, caption, facts);
    return card;
  });
  byId("model-cards").replaceChildren(...cards);
}

function renderHeadToHead(stats) {
  const models = ["local", "cloud"].filter(key => stats.get(key)?.count);
  byId("head-to-head-empty").hidden = models.length > 0;
  byId("head-to-head").replaceChildren(...MEASURES.map(([label, key, format, higherBetter, cap]) => {
    const values = models.map(model => stats.get(model)[key]).filter(value => value !== null && value !== undefined);
    const maximum = cap || Math.max(1e-9, ...values);
    // Values that read the same on screen are a tie, so neither is marked.
    const distinct = new Set(values.map(format)).size > 1;
    const best = distinct && higherBetter !== null ? (higherBetter ? Math.max(...values) : Math.min(...values)) : null;
    const group = element("div", undefined, "h2h-row");
    group.append(element("p", label, "h2h-label"));
    for (const model of models) {
      const value = stats.get(model)[key];
      const line = element("div", undefined, "h2h-line");
      const track = element("span", undefined, "h2h-track");
      const fill = element("span", undefined, `h2h-fill model-${model}`);
      fill.style.width = value === null || value === undefined ? "0%" : `${Math.min(100, 100 * value / maximum)}%`;
      track.append(fill);
      const shown = value === null || value === undefined ? "—" : format(value);
      const valueText = element("span", shown, "h2h-value");
      if (best !== null && value === best) {
        valueText.classList.add("is-best");
        valueText.title = higherBetter ? "Higher is better" : "Lower is better";
      }
      line.append(element("span", modelLabel(model).split(" · ")[0], "h2h-model"), track, valueText);
      group.append(line);
    }
    return group;
  }));
}

function renderModelComparison(scans) {
  const finished = finishedScans(scans);
  const limit = SCOPES[scope];
  const taken = new Map();
  const newest = new Map();
  const newestId = new Map();
  const byModel = new Map(Object.keys(modelLabels).map(key => [key, []]));
  const failed = new Map(Object.keys(modelLabels).map(key => [key, 0]));
  for (const scan of finished) {
    const key = byModel.has(scan.at(-1).model) ? scan.at(-1).model : "legacy";
    newestId.set(key, Math.max(newestId.get(key) || 0, scan.at(-1).id));
    newest.set(key, Math.max(newest.get(key) || 0, scan.at(-1).observed));
    if (limit && (key === "legacy" || (taken.get(key) || 0) >= limit)) continue;
    taken.set(key, (taken.get(key) || 0) + 1);
    if (scan.at(-1).outcome === "completed") byModel.get(key).push(scan);
    else failed.set(key, failed.get(key) + 1);
  }
  const stats = new Map([...byModel].map(([key, group]) => [key, {...modelStats(group, failed.get(key)), newest: newest.get(key), newestId: newestId.get(key)}]));
  for (const button of byId("comparison-scope").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.scope === scope));
  }
  renderModelCards(stats);
  renderHeadToHead(stats);
  const rows = [];
  for (const [key, stat] of stats) {
    if (key === "legacy" && !stat.count && !stat.failed) continue;
    const row = element("tr");
    const heading = element("th", modelLabel(key));
    heading.scope = "row";
    row.append(heading,
      element("td", formatNumber(stat.count)),
      element("td", stat.scanTime === null ? "—" : formatSeconds(stat.scanTime)),
      element("td", stat.modelTime === null ? "—" : formatSeconds(stat.modelTime)),
      element("td", stat.megapixels ? `${fixed(stat.megapixels, 2)} MP` : "—"),
      element("td", stat.fields === null ? "—" : `${fixed(stat.fields)} / 5`),
      element("td", stat.highlighted === null ? "—" : fixed(stat.highlighted)),
      element("td", stat.items === null ? "—" : fixed(stat.items)),
      element("td", stat.checksPct === null ? "—" : `${Math.round(stat.checksPct)}%`),
      element("td", stat.verified ? `${stat.matched} / ${stat.verified}` : "—"),
      element("td", formatNumber(stat.failed)));
    rows.push(row);
  }
  byId("model-comparison").replaceChildren(...rows);
  renderPhaseChart(byModel);
  renderTimeline(finished);
  renderScanLog(scans);
}

function update(data) {
  const groups = new Map();
  for (const row of data) {
    if (!groups.has(row.scan)) groups.set(row.scan, []);
    groups.get(row.scan).push(row);
  }
  const scans = [...groups.values()].reverse();
  const picker = byId("scan-picker");
  const saved = picker.value;
  const choices = scans.slice(0, 30);
  if (saved && groups.has(saved) && !choices.some(scan => scan[0].scan === saved)) choices.push(groups.get(saved));
  const signature = choices.map(scan => scan.at(-1).id).join(",");
  if (!updated || pickerSignature !== signature) {
    pickerSignature = signature;
    picker.replaceChildren(new Option("Follow live", ""), ...choices.map(scan => {
      const last = scan.at(-1);
      return new Option(`${timeLabel(scan[0].observed)}, ${scan[0].scan}, ${last.stage === "finished" ? stageDetail(last) : "Processing"}`, scan[0].scan);
    }));
    picker.value = groups.has(saved) ? saved : "";
  }
  updated = true;
  const isActive = scan => scan?.at(-1).stage !== "finished"
    && Date.now() / 1000 - scan?.at(-1).observed < 300;
  const current = groups.get(picker.value) || scans.find(isActive) || scans[0];
  renderInspector(current, Boolean(current && isActive(current)));
  renderModelComparison(scans);

  const finished = data.filter(row => row.stage === "finished" && row.outcome === "completed");
  const median = medianTime(finished.map(row => row.elapsed));
  byId("latency-caption").textContent = finished.length
    ? `${finished.length} completed scans, median ${formatSeconds(median)}`
    : "Completed scans appear here.";
  renderBars("chart", finished.slice(-8).reverse().map(row => [timeLabel(row.observed), row.elapsed]), formatSeconds);
  renderBars("outcomes", ["MATCH", "MISMATCH", "INSUFFICIENT_DATA"].map(status => [
    outcomes[status], data.filter(row => row.stage === "verified" && row.outcome === status).length,
  ]), formatNumber);

  const visible = picker.value ? groups.get(picker.value) || [] : data;
  byId("log-scope").textContent = picker.value ? "Events for the selected scan." : "Latest events across all scans.";
  byId("log-count").textContent = `${visible.length} ${visible.length === 1 ? "event" : "events"}`;
  byId("log-empty").hidden = visible.length > 0;
  byId("events").replaceChildren(...visible.slice(-16).reverse().map(event => {
    const item = element("li");
    const time = element("time", timeLabel(event.observed), "event-time");
    time.dateTime = new Date(event.observed * 1000).toISOString();
    item.append(element("code", event.scan), element("span", [modelLabel(event.model), labels[event.stage], stageDetail(event)].filter(Boolean).join(", ")), time);
    return item;
  }));
}

byId("architecture-flow").addEventListener("click", event => {
  const button = event.target.closest("button[data-step]");
  if (button) setStep(button.dataset.step);
});
byId("scan-picker").addEventListener("change", () => update(rows));
byId("comparison-scope").addEventListener("click", event => {
  const button = event.target.closest("button[data-scope]");
  if (!button) return;
  setScope(button.dataset.scope);
  update(rows);
});

async function refresh() {
  try {
    const response = await fetch("/events", {cache: "no-store", signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error("Dashboard unavailable");
    rows = await response.json();
    update(rows);
    byId("connection").textContent = "Live";
  } catch {
    byId("connection").textContent = "Connection lost, retrying";
  }
}

async function poll() {
  await refresh();
  setTimeout(poll, runningSince === null ? 2000 : 500);
}
poll();

// -------------------- Compare both models --------------------

const comparePhoto = byId("compare-photo");
const compareSample = byId("compare-sample");

async function loadCompareSamples() {
  try {
    const response = await fetch("/samples", {cache: "no-store"});
    const {samples = []} = await response.json();
    compareSample.append(...samples.map(sample => new Option(`${sample.label} (${sample.sub})`, sample.filename)));
  } catch {
    // Examples are optional; a photo still works.
  }
}

comparePhoto.addEventListener("change", () => { if (comparePhoto.files.length) compareSample.value = ""; });
compareSample.addEventListener("change", () => { if (compareSample.value) comparePhoto.value = ""; });

function compareCard(result, fastest) {
  const card = element("article", null, "compare-card");
  const head = element("div", null, "compare-card-head");
  head.append(element("h3", modelLabel(result.model)));
  const chip = element("span", result.ok ? outcomes[result.status] || "No check" : "Failed", "bill-chip");
  chip.dataset.outcome = result.ok ? result.status || "" : "error";
  head.append(chip);
  card.append(head);
  const facts = element("dl", null, "compare-facts");
  const fact = (label, value) => {
    const wrap = element("div");
    wrap.append(element("dt", label), element("dd", value ?? "—"));
    facts.append(wrap);
  };
  fact("Scan time", `${formatSeconds(result.wall_sec)}${result.model === fastest ? " · faster" : ""}`);
  fact("Total", result.total);
  fact("Merchant", result.merchant);
  fact("Line items", result.ok ? formatNumber(result.items.length) : null);
  fact("Fields highlighted", result.ok ? formatNumber(result.grounded_count ?? 0) : null);
  fact("Checks passed", result.checks_total ? `${result.checks_passed} / ${result.checks_total}` : null);
  card.append(facts);
  if (result.error && !result.ok) card.append(element("p", result.error, "compare-error"));
  if (result.items.length) {
    const list = element("ol", null, "compare-items");
    list.append(...result.items.map(item => {
      const li = element("li");
      li.append(element("span", `${item.qty && item.qty !== 1 ? `${item.qty}× ` : ""}${item.name || "Item"}`),
        element("span", item.total_price === null ? "—" : formatNumber(item.total_price), "bar-value"));
      return li;
    }));
    card.append(list);
  }
  if (result.grounded_image) {
    const img = element("img", null, "compare-image");
    img.src = result.grounded_image;
    img.alt = `${modelLabel(result.model)} highlights on the receipt`;
    img.loading = "lazy";
    card.append(img);
  }
  return card;
}

function compareVerdict(results) {
  const [local, cloud] = ["local", "cloud"].map(model => results.find(result => result.model === model));
  if (!local?.ok || !cloud?.ok) return "";
  const parts = [];
  const faster = local.wall_sec < cloud.wall_sec ? local : cloud;
  const slower = faster === local ? cloud : local;
  parts.push(`${modelLabel(faster.model)} was ${formatSeconds(slower.wall_sec - faster.wall_sec)} faster`);
  const amount = value => String(value ?? "").replace(/[^0-9]/g, "");
  parts.push(amount(local.total) && amount(local.total) === amount(cloud.total) ? "both read the same total" : "the totals differ");
  parts.push(local.items.length === cloud.items.length ? `both found ${local.items.length} line items`
    : `${local.items.length} vs ${cloud.items.length} line items`);
  return `${parts.join(", ")}.`;
}

byId("compare-form").addEventListener("submit", async event => {
  event.preventDefault();
  const body = new FormData();
  if (comparePhoto.files[0]) body.append("image", comparePhoto.files[0]);
  else if (compareSample.value) body.append("sample_name", compareSample.value);
  else {
    byId("compare-status").textContent = "Choose a photo or an example receipt first.";
    return;
  }
  const button = byId("compare-run");
  button.disabled = true;
  byId("compare-status").textContent = "Scanning with both models…";
  byId("compare-verdict").hidden = true;
  const started = performance.now();
  await refresh();
  runningSince = rows.reduce((newest, row) => Math.max(newest, row.id), 0);
  setScope("latest");
  update(rows);
  try {
    const response = await fetch("/compare", {method: "POST", body});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Comparison failed");
    const okTimes = data.results.filter(result => result.ok);
    const fastest = okTimes.length === 2 ? okTimes.reduce((a, b) => (a.wall_sec <= b.wall_sec ? a : b)).model : null;
    byId("compare-results").replaceChildren(...data.results.map(result => compareCard(result, fastest)));
    byId("compare-results").hidden = false;
    const verdict = compareVerdict(data.results);
    byId("compare-verdict").textContent = verdict;
    byId("compare-verdict").hidden = !verdict;
    byId("compare-status").textContent = `Finished in ${formatSeconds((performance.now() - started) / 1000)}. Both models ran at the same time.`;
  } catch (error) {
    byId("compare-status").textContent = error.message || "Comparison failed. Check that the scanner is running.";
  } finally {
    runningSince = null;
    await refresh();
    button.disabled = false;
  }
});

loadCompareSamples();
