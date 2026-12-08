import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const STARTER_SEED_KEY = "Anima.StudioStarterSeeded.v1";
const STUDIO_IDS = new Set([
  "a120f8e4-5c31-4b9a-9e72-120000c12dc0",
  "b120f8e4-5c31-4b9a-9e72-100000b10dc0",
]);

let cachedStarterPayload = null;
let fetchPromise = null;

async function fetchStarterPayload() {
  if (cachedStarterPayload) return cachedStarterPayload;
  if (!fetchPromise) {
    fetchPromise = (async () => {
      try {
        const resp = await (api?.fetchApi
          ? api.fetchApi("/anima/starter_workflow", { cache: "no-store" })
          : fetch("/anima/starter_workflow", { cache: "no-store" }));
        if (!resp || !resp.ok) return null;
        const data = await resp.json();
        if (data && data.ok && data.workflow) {
          cachedStarterPayload = data;
          // Override ComfyUI's stock SD 1.5 defaultGraph so "Load Default" always loads Anima Studio!
          if (window.comfyAPI?.defaultGraph) {
            window.comfyAPI.defaultGraph.defaultGraph = data.workflow;
            window.comfyAPI.defaultGraph.defaultGraphJSON = JSON.stringify(data.workflow);
          }
          return data;
        }
      } catch (err) {
        console.warn("[Anima Studio] Starter workflow probe skipped:", err);
      }
      return null;
    })();
  }
  return fetchPromise;
}

function getGraphNodes(graph) {
  if (!graph) return [];
  if (Array.isArray(graph._nodes)) return graph._nodes;
  if (Array.isArray(graph.nodes)) return graph.nodes;
  return [];
}

function getNodeWidgetsValues(node) {
  if (Array.isArray(node?.widgets_values)) return node.widgets_values;
  if (Array.isArray(node?.widgets)) return node.widgets.map((w) => w?.value);
  return [];
}

function shouldAutoLoadStarter(currentApp, payload) {
  if (!payload || !payload.workflow) return false;
  const graph = currentApp?.graph;
  const nodes = getGraphNodes(graph);

  // 1. Blank canvas -> load starter immediately
  if (nodes.length === 0) return true;

  // 2. ComfyUI's stock SD 1.5 default placeholder (`v1-5-pruned-emaonly...`) -> replace with Anima Studio
  const hasStockSd15 = nodes.some((n) =>
    getNodeWidgetsValues(n).some(
      (v) => typeof v === "string" && v.toLowerCase().includes("v1-5-pruned-emaonly")
    )
  );
  if (hasStockSd15) return true;

  // 3. First time opening Anima Local Studio in this browser profile
  let seeded = null;
  try {
    seeded = window.localStorage.getItem(STARTER_SEED_KEY);
  } catch {}
  if (!seeded) return true;

  // 4. Auto-heal unmodified Studio starter graph if current canvas references models absent in this deployment
  const serialized = typeof graph.serialize === "function" ? graph.serialize() : null;
  const graphId = serialized?.id || graph?.id || "";
  if (STUDIO_IDS.has(graphId)) {
    const isDefaultCoastalPrompt = nodes.some((n) =>
      n?.type === "CLIPTextEncode" &&
      getNodeWidgetsValues(n).some(
        (v) => typeof v === "string" && v.includes("sunlit coastal railing")
      )
    );
    if (isDefaultCoastalPrompt) {
      const hasInvalidNoneLora =
        !payload.has_loras &&
        nodes.some(
          (n) =>
            n?.type === "LoraLoaderModelOnly" &&
            getNodeWidgetsValues(n)[0] === "none"
        );
      const hasMissingUpscalerNode =
        !payload.has_upscaler &&
        nodes.some((n) => n?.type === "UpscaleModelLoader");
      const availUnets = Array.isArray(payload.available_unets) ? payload.available_unets : [];
      const hasMissingUnet =
        availUnets.length > 0 &&
        nodes.some((n) => {
          if (n?.type !== "UNETLoader") return false;
          const chosen = getNodeWidgetsValues(n)[0];
          return typeof chosen === "string" && !availUnets.includes(chosen);
        });
      if (hasInvalidNoneLora || hasMissingUpscalerNode || hasMissingUnet) {
        return true;
      }
    }
  }

  return false;
}

app.registerExtension({
  name: "Anima.StudioStarterWorkflow",
  async init() {
    await fetchStarterPayload();
  },
  async setup() {
    const payload = await fetchStarterPayload();
    if (!payload || !payload.workflow) return;

    // Wait briefly for ComfyUI Frontend 1.59+ async tab/storage restore to settle before checking canvas
    await new Promise((resolve) => setTimeout(resolve, 380));

    if (!shouldAutoLoadStarter(app, payload)) return;

    try {
      const wfClone = JSON.parse(JSON.stringify(payload.workflow));
      const cleanTitle = (payload.primary_filename || "Anima-Turbo-v1.2-Studio").replace(/\.json$/i, "");
      await app.loadGraphData(wfClone, true, true, cleanTitle);
      try {
        window.localStorage.setItem(STARTER_SEED_KEY, payload.variant_id || "1");
      } catch {}
      console.info(
        `[Anima Studio] Auto-loaded tailored starter workflow: ${payload.primary_filename} (${payload.variant_summary})`
      );
    } catch (err) {
      console.warn("[Anima Studio] Failed to auto-load starter workflow:", err);
    }
  },
});
