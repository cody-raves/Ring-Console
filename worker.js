// Only static URLs. No screenshot data, map choice or coordinates in requests.
import { loadPyodide } from "./runtime/pyodide.mjs";

// Read the public inputs directly; locked_inputs verifies their digests before
// parsing. No third-party code is loaded. Failure must not select another model.
const snapshot = "https://raw.githubusercontent.com/Faxer07/Ring-PredictV2-Apex/f952a5f9be44fd2132be50171ae9c79b982b5e7a/";
async function loadHistory(py) {
  const dir = "/app/ring_console/data/faxer";
  const names = ["maps.json", "recordedGames.json", "zoneStats.json"];
  const files = await Promise.all(names.map(async name => {
    const response = await fetch(snapshot + name, {
      credentials: "omit", referrerPolicy: "no-referrer", redirect: "error",
      signal: AbortSignal.timeout(20000),
    });
    if (!response.ok) throw new Error("History unavailable");
    return new Uint8Array(await response.arrayBuffer());
  }));
  py.FS.mkdirTree(dir);
  files.forEach((data, i) => py.FS.writeFile(dir + "/" + names[i], data));
  py.runPython("from ring_console import locked_inputs; locked_inputs.inputs('WE'); locked_inputs.inputs('ED'); None");
}

async function loadEngine() {
  const runtime = new URL("./runtime/", import.meta.url).href;
  const py = await loadPyodide({ indexURL: runtime, packageBaseUrl: runtime });
  self.postMessage({ type: "loading", message: "Loading OpenCV and map data…" });
  await py.loadPackage(["numpy", "opencv-python"]);
  const archive = new URL("./engine.zip", import.meta.url);
  archive.search = new URL(import.meta.url).search;
  const response = await fetch(archive);
  if (!response.ok) throw new Error("Missing detector files.");
  py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: "/app" });
  const analyze = py.runPython(`
import sys, json
sys.path.insert(0, "/app")
from ring_console import vision, invalid_zones

# Do not generate the desktop app's debug screenshots, even in memory.
vision.save_debug_image = lambda *_: None
for map_id in invalid_zones.MAP_OPTIONS:
    layer = invalid_zones.load_invalid_zone_layer(map_id)
    if not layer or not layer.invalid_zones or layer.map_id != map_id:
        raise ValueError("Missing invalid-zone data")

def analyze(buffer, first_ring, stage, map_id, show_mask, trial_ranking, we_tuned, field_grid, locked):
    try:
        result = vision.analyze_image_bytes(
            buffer.to_py().tobytes(), first_ring, stage, map_id, show_mask,
            trial_ranking=trial_ranking, we_tuned=we_tuned, field_grid=field_grid,
            locked_hybrid=locked,
        )
    except ValueError as exc:
        if not locked:
            raise
        result = {"ok": False, "error": str(exc)}
    return json.dumps(result, default=float)

analyze
`);
  return { py, analyze };
}

try {
  const { py, analyze } = await loadEngine();
  let historyLoaded = false;
  self.onmessage = async ({ data }) => {
    const { file, stage, firstRing, mapId, showInvalidMask,
      trialRanking = false, weTuned = false, fieldGrid = false, lockedHybrid = false } = data;
    if (lockedHybrid && stage === "predict" && !historyLoaded &&
        (mapId === "mp_rr_desertlands_hu" || mapId === "edistrict")) {
      self.postMessage({ type: "loading", message: "Loading and verifying Faxer V2 history…" });
      try {
        await loadHistory(py);
        historyLoaded = true;
      } catch {
        self.postMessage({ type: "error", message: "Could not load or verify the public V2 data. Retry or uncheck Locked Hybrid." });
        return;
      }
      self.postMessage({ type: "loading", message: "Calculating Locked Hybrid…" });
    }
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const result = JSON.parse(analyze(bytes, firstRing, stage, mapId, showInvalidMask, trialRanking, weTuned, fieldGrid, lockedHybrid));
      self.postMessage({ type: "result", result });
    } catch (error) {
      console.error(error);
      self.postMessage({ type: "error", message: "Try a full-map PNG or JPEG screenshot." });
    }
  };
  self.postMessage({ type: "ready" });
} catch (error) {
  console.error(error);
  self.postMessage({ type: "error", message: "Could not load the detector. Check your connection and retry." });
}
