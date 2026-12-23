// The only network resources this worker needs are fixed files from the site.
import { loadPyodide } from "./runtime/pyodide.mjs";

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
  return py.runPython(`
import sys, json
sys.path.insert(0, "/app")
from ring_console import vision, invalid_zones

# Do not generate the desktop app's debug screenshots, even in memory.
vision.save_debug_image = lambda *_: None
for map_id in invalid_zones.MAP_OPTIONS:
    layer = invalid_zones.load_invalid_zone_layer(map_id)
    if not layer or not layer.invalid_zones or layer.map_id != map_id:
        raise ValueError("Missing invalid-zone data")

def analyze(buffer, first_ring, stage, map_id, show_mask, trial_ranking, we_tuned, field_grid):
    result = vision.analyze_image_bytes(
        buffer.to_py().tobytes(), first_ring, stage, map_id, show_mask,
        trial_ranking=trial_ranking, we_tuned=we_tuned, field_grid=field_grid,
    )
    return json.dumps(result, default=float)

analyze
`);
}

try {
  const analyze = await loadEngine();
  self.onmessage = async ({ data }) => {
    const { file, stage, firstRing, mapId, showInvalidMask,
      trialRanking = false, weTuned = false, fieldGrid = false } = data;
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const result = JSON.parse(analyze(bytes, firstRing, stage, mapId, showInvalidMask, trialRanking, weTuned, fieldGrid));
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
