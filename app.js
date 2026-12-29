const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const predictButton = document.querySelector("#predictButton");
const mapId = document.querySelector("#mapId");
const showInvalidMask = document.querySelector("#showInvalidMask");
const trialRanking = document.querySelector("#trialRanking");
const trialNote = document.querySelector("#trialNote");
const defaultTrialNote = trialNote.textContent.trim();
const trialLabel = document.querySelector("#trialLabel");
const weTuned = document.querySelector("#weTuned");
const weTunedControl = document.querySelector("#weTunedControl");
const fieldGrid = document.querySelector("#fieldGrid");
const fieldGridControl = document.querySelector("#fieldGridControl");
const lockedHybrid = document.querySelector("#lockedHybrid");
const hybridControl = document.querySelector("#hybridControl");
const hybridInfo = document.querySelector("#hybridInfo");
const hybridRoute = document.querySelector("#hybridRoute");
const hybridAvailable = document.documentElement.dataset.hybrid === "available";
const nextRingModes = [lockedHybrid, weTuned, fieldGrid, trialRanking];
const weModel = document.querySelector("#weModel");
const firstRing = document.querySelector("#firstRing");
const fileName = document.querySelector("#fileName");
const statusBox = document.querySelector("#statusBox");
const previewImage = document.querySelector("#previewImage");
const resultImage = document.querySelector("#resultImage");
const emptyState = document.querySelector("#emptyState");
const cropInfo = document.querySelector("#cropInfo");
const ringList = document.querySelector("#ringList");
const predictionList = document.querySelector("#predictionList");
const analysisList = document.querySelector("#analysisList");
const comparisonList = document.querySelector("#comparisonList");
const candidateList = document.querySelector("#candidateList");
const resultLists = [cropInfo, ringList, predictionList, analysisList, comparisonList, candidateList];
const weBacktest = document.querySelector("#weBacktest");
const hasBacktest = renderBacktest();

let activeFile = null;
let activeJob = null;
let previewUrl = null;
const clearButton = document.querySelector("#clearButton");
clearButton.addEventListener("click", clearImage);
window.addEventListener("pagehide", clearImage);
let hasPrediction = false;
const steps = ["crop", "detect", "predict"];
updateButtons(mapId);

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  if (file) {
    setImageFile(file);
  }
});

document.addEventListener("paste", (event) => {
  const items = Array.from(event.clipboardData?.items || []);
  const imageItem = items.find((item) => item.type.startsWith("image/"));
  if (!imageItem) {
    return;
  }

  const file = imageItem.getAsFile();
  if (file) {
    setImageFile(file, "clipboard-screenshot.png");
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("is-dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("is-dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");

  const file = Array.from(event.dataTransfer.files).find((item) => item.type.startsWith("image/"));
  if (file) {
    setImageFile(file);
  }
});

predictButton.addEventListener("click", runSequence);
for (const control of [firstRing, mapId, ...nextRingModes, showInvalidMask]) {
  control.addEventListener("change", () => {
    updateButtons(control);
    if (hasPrediction) runSequence();
  });
}

function clearImage() {
  activeJob?.cancel();
  activeJob = null;
  activeFile = null;
  hasPrediction = false;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewImage.removeAttribute("src");
  previewImage.classList.remove("is-visible");
  emptyState.hidden = false;
  fileName.textContent = "Choose an image";
  statusBox.textContent = "Waiting for screenshot.";
  for (const list of resultLists) list.replaceChildren();
  resultImage.removeAttribute("src");
  resultImage.classList.remove("is-visible");
  updateButtons();
}

function setImageFile(file, forcedName = null) {
  clearImage();
  if (file.size > 24 * 1024 * 1024) {
    statusBox.textContent = "Choose an image smaller than 24 MB.";
    return;
  }
  activeFile = file;
  fileName.textContent = forcedName || file.name || "screenshot.png";
  emptyState.hidden = true;
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewImage.classList.add("is-visible");
  statusBox.textContent = "Ready. Select Predict to crop the map, detect rings and predict.";
  updateButtons();
}

async function runSequence() {
  if (!activeFile || activeJob) return;
  // The same run owns all three stages. A replacement image or Clear cancels
  // the current request and prevents a late response starting the next one.
  const run = { cancel: () => run.request?.cancel() };
  activeJob = run;
  hasPrediction = false;
  updateButtons();
  resultImage.classList.remove("is-visible");
  resultImage.removeAttribute("src");
  previewImage.classList.add("is-visible");
  for (const list of resultLists) list.replaceChildren();
  const input = {
    file: activeFile, firstRing: Number(firstRing.value),
    mapId: mapId.value, showInvalidMask: showInvalidMask.checked,
  };
  let stage;
  try {
    for (stage of steps) {
      const progress = message => {
        if (activeJob === run) statusBox.textContent = message;
      };
      progress(stageStatus(stage));
      run.request = analyzeScreenshot({
        ...input, stage, trialRanking: stage === "predict" && trialRanking.checked,
        weTuned: stage === "predict" && weTuned.checked,
        fieldGrid: stage === "predict" && fieldGrid.checked,
        lockedHybrid: stage === "predict" && lockedHybrid.checked,
      }, progress);
      const result = await run.request.result;
      if (activeJob !== run) return;
      if (result.overlay) {
        resultImage.src = result.overlay;
        resultImage.classList.add("is-visible");
        previewImage.classList.remove("is-visible");
      }
      if (result.crop) renderCropInfo(result.crop, result.mask);
      if (!result.ok) {
        progress(result.error || `${stageLabel(stage)} failed.`);
        return;
      }
      if (stage === "crop") continue;
      if (result.rings?.length !== 2) {
        progress("Check the visible ring pair and try a full, unzoomed map.");
        return;
      }
      renderMetricList(ringList, result.rings);
      if (stage === "detect") continue;

      const predictions = result.predictions || [];
      if (lockedHybrid.checked && (result.model !== "Locked Hybrid" || result.route !== hybridRoute.textContent)) {
        progress("Hybrid version mismatch. Reload the page and try again.");
        return;
      }
      if (!predictions.length) {
        progress("No next ring to predict.");
        return;
      }
      renderMetricList(predictionList, predictions);
      if (result.analysis) renderAnalysis(result.model, result.analysis);
      if (!result.analysis || result.candidates?.length) renderCandidateList(candidateList, result.candidates);
      hasPrediction = true;
      const first = "R" + predictions[0].number;
      const range = predictions.length === 1 ? first : first + "–R" + predictions.at(-1).number;
      let summary = `Predicted ${range}`;
      if (trialRanking.checked) summary = `Trial prediction: ${first} only`;
      if (weTuned.checked) summary = `Predicted ${first} only · ${result.model || weModel.textContent}`;
      if (fieldGrid.checked) summary = `Predicted ${first} only · Direction field (experimental)`;
      if (lockedHybrid.checked) summary = `Predicted ${first} only · Locked Hybrid · ${result.route}`;
      progress(`${summary}. Check the two detected rings.`);
    }
  } catch (error) {
    if (activeJob !== run) return;
    statusBox.textContent = error.name === "AbortError"
      ? `${stageLabel(stage)} timed out.`
      : `${stageLabel(stage)} failed: ${error.message}`;
  } finally {
    if (activeJob === run) {
      activeJob = null;
      updateButtons();
    }
  }
}

function renderCropInfo(crop, mask) {
  cropInfo.innerHTML = "";
  const row = document.createElement("div");
  row.className = "metric-row";
  row.innerHTML = `
    <strong>${crop.mode === "detected-map" ? "Map" : "Fallback"}</strong>
    <span>${crop.width} x ${crop.height}</span>
    <span>${crop.x}, ${crop.y}</span>
  `;
  cropInfo.appendChild(row);

  if (mask) {
    const maskRow = document.createElement("div");
    maskRow.className = "metric-row";
    maskRow.innerHTML = `
      <strong>Mask</strong>
      <span>${mask.name || "No mask"}</span>
      <span>${mask.enabled ? `${mask.invalidZoneCount} invalid` : "off"}</span>
    `;
    cropInfo.appendChild(maskRow);
    const build = mask.sourceBuild;
    if (mask.enabled && build?.date) {
      const buildRow = document.createElement("div");
      buildRow.className = "metric-row";
      const label = document.createElement("strong");
      label.textContent = "ALS build";
      const version = document.createElement("span");
      version.textContent = build.season
        ? `S${build.season.number} · Split ${build.season.split}`
        : build.game_version;
      const date = document.createElement("span");
      date.textContent = build.date;
      buildRow.append(label, version, date);
      cropInfo.appendChild(buildRow);
    }
  }
}


function renderMetricList(container, rings) {
  container.innerHTML = "";

  if (!rings || rings.length === 0) {
    container.innerHTML = "<div class=\"metric-row muted\">None</div>";
    return;
  }

  for (const ring of rings) {
    const row = document.createElement("div");
    row.className = "metric-row";
    const source = ring.source?.startsWith("prediction:")
      ? ring.source.replace("prediction:", "").replaceAll("-", " ")
      : "";
    const detail = typeof ring.gap === "number"
      ? `r ${Math.round(ring.radius)} g ${Math.round(ring.gap)}`
      : `r ${Math.round(ring.radius)}`;
    row.innerHTML = `
      <strong>R${ring.number}</strong>
      <span>${Math.round(ring.cropX)}, ${Math.round(ring.cropY)}</span>
      <span>${source ? `${detail} ${source}` : detail}</span>
    `;
    container.appendChild(row);
  }
}

function renderAnalysis(model, analysis) {
  function addRow(container, label, ...values) {
    const row = document.createElement("div");
    row.className = "metric-row";
    for (const [index, value] of [label, ...values].entries()) {
      const cell = document.createElement(index === 0 ? "strong" : "span");
      cell.textContent = value;
      row.appendChild(cell);
    }
    container.appendChild(row);
  }
  const { contact, gapPx, gapPct, rule, compared } = analysis;
  addRow(analysisList, contact, `${gapPx.toFixed(1)} px`, `${gapPct.toFixed(1)}%`);
  addRow(analysisList, model, rule.replaceAll("_", " "));
  for (const pick of compared || []) {
    if (pick.name === model) continue;
    addRow(comparisonList, pick.name,
      `${Math.round(pick.cropX)}, ${Math.round(pick.cropY)}`, `r ${Math.round(pick.radius)}`);
  }
}

function renderCandidateList(container, candidates) {
  container.innerHTML = "";

  const visible = (candidates || []).filter((candidate) => !candidate.source.startsWith("prediction"));
  if (visible.length === 0) {
    container.innerHTML = "<div class=\"metric-row muted\">None</div>";
    return;
  }

  for (const candidate of visible) {
    const row = document.createElement("div");
    row.className = "metric-row";
    const source = candidate.source.replaceAll("-", " ");
    const detail = typeof candidate.gap === "number"
      ? `g ${Math.round(candidate.gap)}`
      : `s ${candidate.score.toFixed(2)}`;
    row.innerHTML = `
      <strong>${source}</strong>
      <span>R${candidate.number} ${Math.round(candidate.cropX)}, ${Math.round(candidate.cropY)}</span>
      <span>${detail}</span>
    `;
    container.appendChild(row);
  }
}

function renderBacktest() {
  // The build embeds aggregate scores. Live screenshots never enter this table.
  const data = document.querySelector("#weBacktestData").textContent.trim();
  if (!data) return false;
  try {
    const { matches, overall, rounds } = JSON.parse(data);
    const rows = document.querySelector("#backtestRows");
    for (const { round, n, before, after } of [overall, ...rounds]) {
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = round ? `R${round}` : "All";
      row.appendChild(heading);
      for (const value of [n, `${before.toFixed(2)}%`, `${after.toFixed(2)}%`]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      }
      const change = document.createElement("td");
      const delta = Math.round((after - before) * 100) / 100;
      change.textContent = `${delta > 0 ? "+" : ""}${delta.toFixed(2)} pp`;
      change.className = delta > 0 ? "gain" : delta < 0 ? "loss" : "";
      row.appendChild(change);
      rows.appendChild(row);
    }
    document.querySelector("#backtestMatches").textContent = matches;
    return true;
  } catch {
    // An unavailable historical report must not block prediction.
    return false;
  }
}

function updateButtons(changed) {
  const isRunning = Boolean(activeJob);
  clearButton.hidden = !activeFile;
  mapId.disabled = firstRing.disabled = showInvalidMask.disabled = isRunning;
  const map = mapId.selectedOptions[0];
  const supportsTrial = map.hasAttribute("data-trial");
  const supportsField = map.hasAttribute("data-field-grid");
  const isWE = map.hasAttribute("data-we-tuned");
  const supportsHybrid = hybridAvailable && map.hasAttribute("data-hybrid");
  const isED = map.dataset.hybrid === "ED";
  if (isED || map.value === "none") {
    showInvalidMask.disabled = true;
    showInvalidMask.checked = false;
  }
  if (changed === mapId) {
    weTuned.checked = isWE;
    lockedHybrid.checked = fieldGrid.checked = trialRanking.checked = false;
  } else if (nextRingModes.includes(changed) && changed.checked) {
    for (const mode of nextRingModes) mode.checked = mode === changed;
  }
  weBacktest.hidden = !isWE || !hasBacktest || lockedHybrid.checked;
  hybridControl.hidden = !supportsHybrid;
  hybridInfo.hidden = !hybridAvailable;
  lockedHybrid.disabled = isRunning || !supportsHybrid;
  weTunedControl.hidden = !isWE;
  weTuned.disabled = isRunning || !isWE;
  fieldGridControl.hidden = !supportsField;
  fieldGrid.disabled = isRunning || !supportsField;
  trialRanking.disabled = isRunning || !supportsTrial;
  const target = Number(firstRing.value) + 2;
  const isSP = map.dataset.hybrid === "SP";
  hybridRoute.textContent = isSP ? "Hybrid2" : target === 5 ? "Faxer V2" : "Upgraded";
  weModel.textContent = target === 3 ? "Gap V2" : "V5";
  trialLabel.textContent = isWE ? "Legacy trial · next ring" : "Trial next-ring weights";
  trialNote.textContent = defaultTrialNote;
  if (lockedHybrid.checked) {
    trialNote.textContent = `One prediction for R${target}. ` + (isSP
      ? "Uses the original Storm Point model on every round."
      : "Loads public Faxer V2 data from GitHub. Your screenshot stays in this tab.");
  } else if (isED) {
    trialNote.textContent = supportsHybrid
      ? "Classic uses geometry only. Choose Locked Hybrid for a single next-ring estimate."
      : "Classic uses geometry only. No invalid-zone mask is available.";
  } else if (fieldGrid.checked) {
    trialNote.textContent = `Estimates R${target} only using aggregate movement from past matches. R3 performed best in historical tests. New games may differ.`;
  } else if (isWE) {
    trialNote.textContent = weTuned.checked || trialRanking.checked
      ? `Estimates R${target} only. Uncheck the selected mode for the classic full chain.`
      : "Classic mode predicts through R5. Select a next-ring mode for a single estimate.";
  }
  predictButton.disabled = !activeFile || isRunning;
  predictButton.setAttribute("aria-busy", String(isRunning));
  const single = nextRingModes.some(mode => mode.checked);
  predictButton.textContent = isRunning ? "Working…" : single ? `Predict R${target} only` : "Predict";
}

function stageStatus(stage) {
  if (stage === "crop") return "1 of 3 · Cropping map…";
  if (stage === "detect") return "2 of 3 · Detecting rings…";
  return nextRingModes.some(mode => mode.checked)
    ? "3 of 3 · Predicting the next ring…" : "3 of 3 · Predicting rings…";
}

function stageLabel(stage) {
  if (stage === "crop") {
    return "Crop";
  }
  if (stage === "detect") {
    return "Detection";
  }
  return "Prediction";
}
