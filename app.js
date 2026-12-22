const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const predictButton = document.querySelector("#predictButton");
const mapId = document.querySelector("#mapId");
const showInvalidMask = document.querySelector("#showInvalidMask");
const trialRanking = document.querySelector("#trialRanking");
const firstRing = document.querySelector("#firstRing");
const fileName = document.querySelector("#fileName");
const statusBox = document.querySelector("#statusBox");
const previewImage = document.querySelector("#previewImage");
const resultImage = document.querySelector("#resultImage");
const emptyState = document.querySelector("#emptyState");
const cropInfo = document.querySelector("#cropInfo");
const ringList = document.querySelector("#ringList");
const predictionList = document.querySelector("#predictionList");
const candidateList = document.querySelector("#candidateList");

let activeFile = null;
let activeJob = null;
let previewUrl = null;
const clearButton = document.querySelector("#clearButton");
clearButton.addEventListener("click", clearImage);
window.addEventListener("pagehide", clearImage);
let hasPrediction = false;
const steps = ["crop", "detect", "predict"];
updateButtons();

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
for (const control of [firstRing, mapId, trialRanking, showInvalidMask]) {
  control.addEventListener("change", () => {
    updateButtons();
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
  cropInfo.innerHTML = "";
  ringList.innerHTML = "";
  predictionList.innerHTML = "";
  candidateList.innerHTML = "";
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
  for (const list of [cropInfo, ringList, predictionList, candidateList]) list.replaceChildren();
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
      if (!predictions.length) {
        progress("No next ring to predict.");
        return;
      }
      renderMetricList(predictionList, predictions);
      renderCandidateList(candidateList, result.candidates);
      hasPrediction = true;
      const first = "R" + predictions[0].number;
      const range = predictions.length === 1 ? first : first + "–R" + predictions.at(-1).number;
      progress(trialRanking.checked
        ? `Trial prediction: ${first} only. Check the two detected rings.`
        : `Predicted ${range}. Check the two detected rings.`);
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

function updateButtons() {
  const isRunning = Boolean(activeJob);
  clearButton.hidden = !activeFile;
  mapId.disabled = firstRing.disabled = showInvalidMask.disabled = isRunning;
  const supportsTrial = mapId.selectedOptions[0]?.hasAttribute("data-trial");
  if (!supportsTrial) trialRanking.checked = false;
  trialRanking.disabled = isRunning || !supportsTrial;
  predictButton.disabled = !activeFile || isRunning;
  predictButton.setAttribute("aria-busy", String(isRunning));
  predictButton.textContent = isRunning ? "Working…" : "Predict";
}

function stageStatus(stage) {
  if (stage === "crop") return "1 of 3 · Cropping map…";
  if (stage === "detect") return "2 of 3 · Detecting rings…";
  return "3 of 3 · Predicting rings…";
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
