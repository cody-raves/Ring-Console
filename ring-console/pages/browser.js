// Each tab owns one worker. Screenshots are structured-cloned locally, never posted via HTTP.
// Keep the adapter, worker and engine on the same Pages cache revision.
const workerUrl = new URL("./worker.js", document.baseURI);
document.documentElement.dataset.hybrid = "available";
workerUrl.search = new URL(document.currentScript.src).search;
let engine = null;
let ready = false;

document.querySelector("#clearButton").addEventListener("click", disposeEngine);
window.addEventListener("pagehide", disposeEngine);

function disposeEngine() {
  engine?.terminate();
  engine = null;
  ready = false;
}

function analyzeScreenshot(request, progress) {
  let cancel;
  const result = new Promise((resolve, reject) => {
    let timeout;
    function fail(message) {
      clearTimeout(timeout);
      disposeEngine();
      reject(new Error(message));
    }
    cancel = () => fail("Cancelled.");
    if (!engine) {
      engine = new Worker(workerUrl, { type: "module" });
    }
    const worker = engine;
    function start() {
      clearTimeout(timeout);
      timeout = setTimeout(() => fail("Analysis timed out. Try a smaller screenshot."), 90000);
      progress(stageStatus(request.stage));
      worker.postMessage(request);
    }
    worker.onerror = () => fail("The detector could not start. Reload and try again.");
    worker.onmessage = ({ data }) => {
      if (worker !== engine) return;
      if (data.type === "loading") {
        progress(data.message);
      } else if (data.type === "ready") {
        ready = true;
        start();
      } else if (data.type === "result") {
        clearTimeout(timeout);
        worker.onmessage = worker.onerror = null;
        resolve(data.result);
      } else {
        fail(data.message || "Analysis failed.");
      }
    };
    if (ready) start();
    else {
      progress("Starting the local detector… First download: about 27 MB.");
      timeout = setTimeout(() => fail("Download timed out. Check your connection and retry."), 120000);
    }
  });
  return { result, cancel };
}
