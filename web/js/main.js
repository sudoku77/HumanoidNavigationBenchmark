import loadMujoco from "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.16.0/mujoco.js";
import { Controller } from "./controller.js";
import { Renderer } from "./render.js";
import { Sim } from "./sim.js";

const $ = (id) => document.getElementById(id);

async function bytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

function mkdirs(fs, path) {
  let current = "";
  for (const part of path.split("/").filter(Boolean)) {
    current += `/${part}`;
    try { fs.mkdir(current); } catch (_) { /* already exists */ }
  }
}

async function main() {
  const assetRoot = new URL("../assets/01/", import.meta.url);
  const cfg = await (await fetch(new URL("config.json", assetRoot))).json();
  const wasm = await bytes(new URL("../vendor/mujoco.wasm", import.meta.url));
  const mujoco = await loadMujoco({ wasmBinary: wasm.buffer });
  for (const file of cfg.files) {
    const content = await bytes(new URL(file, assetRoot));
    const path = `/hnb/${file}`;
    mkdirs(mujoco.FS, path.split("/").slice(0, -1).join("/"));
    mujoco.FS.writeFile(path, content);
  }

  const sim = new Sim(mujoco, cfg);
  sim.load(`/hnb/${cfg.scene}`);
  const controller = new Controller(sim, cfg);
  const renderer = new Renderer($("view"));
  renderer.build(sim.model, cfg);
  $("loading").hidden = true;

  let paused = false;
  let last = performance.now();
  let remainder = 0;
  let busy = false;
  let stopped = false;
  let frameId = 0;
  $("pause").addEventListener("click", () => { paused = !paused; });
  $("reset").addEventListener("click", () => controller.reset());

  const frame = async (now) => {
    if (stopped) return;
    frameId = requestAnimationFrame(frame);
    if (busy) return;
    busy = true;
    try {
      if (!paused && !document.hidden) {
        const elapsed = Math.min((now - last) / 1000, 0.05);
        const stepCount = Math.min(50, Math.floor((elapsed + remainder) / sim.dt));
        remainder = elapsed + remainder - stepCount * sim.dt;
        for (let step = 0; step < stepCount; step++) {
          if (stopped) break;
          await controller.beforeStep();
          sim.step();
          controller.afterStep();
        }
      }
      if (stopped) return;
      last = now;
      renderer.update(sim.data);
      renderer.render();
      const state = sim.taskState();
      $("status").textContent = `random policy · episode ${controller.episode} · ${sim.time.toFixed(2)} s · z ${state.root[2].toFixed(2)} m · goal ${state.goalDistance.toFixed(2)} m · ${controller.lastOutcome}`;
    } finally {
      busy = false;
    }
  };
  frameId = requestAnimationFrame(frame);

  const stop = () => {
    if (stopped) return;
    stopped = true;
    cancelAnimationFrame(frameId);
    controller.dispose();
    renderer.dispose();
    sim.dispose();
  };
  addEventListener("pagehide", stop, { once: true });
  window.__hnb = { sim, controller, renderer, stop };
}

main().catch((error) => {
  console.error(error);
  $("loading").textContent = `Failed: ${error.message || error}`;
});
