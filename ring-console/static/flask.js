// Local development only. This adapter is never included in the Pages build.
function analyzeScreenshot({file, stage, firstRing, mapId, showInvalidMask, trialRanking, weTuned, fieldGrid}) {
  const controller = new AbortController();
  return {
    cancel: () => controller.abort(),
    result: postImage(controller, file, stage, firstRing, mapId, showInvalidMask, trialRanking, weTuned, fieldGrid),
  };
}

async function postImage(controller, file, stage, firstRing, mapId, showInvalidMask, trialRanking, weTuned, fieldGrid) {
  const form = new FormData();
  form.append("image", file, file.name || "screenshot.png");
  form.append("firstRing", firstRing);
  form.append("mapId", mapId);
  form.append("showInvalidMask", showInvalidMask ? "true" : "false");
  form.append("trialRanking", trialRanking ? "true" : "false");
  form.append("weTuned", weTuned ? "true" : "false");
  form.append("fieldGrid", fieldGrid ? "true" : "false");
  form.append("stage", stage);

  const timeoutMs = stage === "crop" ? 5000 : stage === "predict" ? 25000 : 15000;
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });

    return await response.json();
  } finally {
    window.clearTimeout(timeoutId);
  }
}
