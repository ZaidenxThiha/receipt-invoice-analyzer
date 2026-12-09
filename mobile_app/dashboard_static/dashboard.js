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

  const finished = data.filter(row => row.stage === "finished" && row.outcome === "completed");
  const times = finished.map(row => row.elapsed).sort((a, b) => a - b);
  const middle = Math.floor(times.length / 2);
  const median = times.length % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2;
  byId("latency-caption").textContent = times.length
    ? `${times.length} completed scans, median ${formatSeconds(median)}`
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
    item.append(element("code", event.scan), element("span", [labels[event.stage], stageDetail(event)].filter(Boolean).join(", ")), time);
    return item;
  }));
}

byId("architecture-flow").addEventListener("click", event => {
  const button = event.target.closest("button[data-step]");
  if (button) setStep(button.dataset.step);
});
byId("scan-picker").addEventListener("change", () => update(rows));

async function poll() {
  try {
    const response = await fetch("/events", {cache: "no-store", signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error("Dashboard unavailable");
    rows = await response.json();
    update(rows);
    byId("connection").textContent = "Live";
  } catch {
    byId("connection").textContent = "Connection lost, retrying";
  } finally {
    setTimeout(poll, 2000);
  }
}
poll();
