// Browser version of `./run_sim2sim.sh --auto`: MuJoCo (WASM) + the g1_ctrl Velocity policy (ONNX).
import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.16.0/mujoco.js';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.wasm.bundle.min.mjs';
import { Sim } from './sim.js';
import { Controller } from './controller.js';
import { Input } from './input.js';
import { Renderer } from './render.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const TEST = params.has('test');      // headless check: run fast, script the stick, post a log

const ui = {
  loading: $('loading'), loadText: $('load-text'), loadBar: $('load-bar'),
  state: $('fsm-state'), time: $('sim-time'), rtf: $('sim-rtf'), cmd: $('cmd-readout'),
  scene: $('scene-select'), reset: $('btn-reset'), pause: $('btn-pause'), follow: $('btn-follow'),
  scan: $('opt-scan'), contacts: $('opt-contacts'), goal: $('opt-goal'), error: $('error'),
  vaultHint: $('vault-hint'),
};

function setProgress(text, frac) {
  ui.loadText.textContent = text;
  if (frac != null) ui.loadBar.style.width = `${Math.round(frac * 100)}%`;
}

function fail(err) {
  console.error(err);
  ui.loading.hidden = false;
  ui.error.hidden = false;
  ui.error.textContent = `The demo could not start: ${err.message || err}. Reload the page to try again.`;
  if (TEST) postLog(`ERROR ${err.stack || err}`);
}

function postLog(text) {
  return fetch('__log', { method: 'POST', body: text }).catch(() => {});
}

async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

function mkdirs(FS, path) {
  let cur = '';
  for (const part of path.split('/').filter(Boolean)) {
    cur += `/${part}`;
    try { FS.mkdir(cur); } catch (_) { /* exists */ }
  }
}

async function main() {
  setProgress('Loading configuration', 0.02);
  const assetRoot = new URL('../../assets/01/', import.meta.url);
  const vendorRoot = new URL('../../vendor/', import.meta.url);
  const cfg = await (await fetch(new URL('acp-config.json', assetRoot))).json();
  cfg.files = ['scene.xml', ...(
    await (await fetch(new URL('config.json', assetRoot))).json()
  ).files.filter((f) => f.includes('/meshes/'))];
  cfg.scene = 'scene.xml';
  cfg.scenes = [{ file: 'scene.xml', label: 'Humanoid Navigation Benchmark', onnx: 'policy/policy.onnx' }];
  cfg.policy.onnx = 'policy/policy.onnx';

  setProgress('Loading physics engine and policy runtime', 0.05);
  const [mjWasm, ortWasm] = await Promise.all([
    fetchBytes(new URL('mujoco.wasm', vendorRoot)),
    fetchBytes(new URL('ort-wasm-simd-threaded.wasm', vendorRoot)),
  ]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmBinary = ortWasm;
  const mujoco = await loadMujoco({ wasmBinary: mjWasm.buffer });

  // robot model, scenes and meshes into MuJoCo's virtual file system
  let done = 0;
  const files = cfg.files;
  const queue = files.slice();
  const worker = async () => {
    while (queue.length) {
      const f = queue.shift();
      const bytes = await fetchBytes(new URL(f, assetRoot));
      mkdirs(mujoco.FS, `/demo/${f.split('/').slice(0, -1).join('/')}`);
      mujoco.FS.writeFile(`/demo/${f}`, bytes);
      done++;
      setProgress(`Loading robot model (${done}/${files.length} files)`, 0.1 + 0.7 * done / files.length);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));

  // policies: the default one (cfg.policy.onnx) plus per-scene overrides (scene.onnx), loaded on first use
  const sessions = new Map();
  const getSession = async (onnx) => {
    if (!sessions.has(onnx)) {
      sessions.set(onnx, ort.InferenceSession.create(await fetchBytes(new URL(onnx, assetRoot)), { executionProviders: ['wasm'] }));
    }
    return sessions.get(onnx);
  };
  const sceneOnnx = (file) => cfg.scenes.find((s) => s.file === file)?.onnx ?? cfg.policy.onnx;
  setProgress('Loading policy', 0.85);
  await getSession(cfg.policy.onnx);

  const sim = new Sim(mujoco, cfg);
  const renderer = new Renderer($('view'));
  const input = new Input($('sticks'), { turnKeys: cfg.joystick.turn_enabled !== false && cfg.joystick.touch_turn_keys !== false });
  if (cfg.joystick.turn_enabled === false) for (const id of ['legend-turn', 'legend-turn-dd']) document.getElementById(id)?.remove();
  let ctrl = null;

  // scenes with hidden: true are left out of the picker; ?scene= still opens them
  let saved = null;
  try { saved = localStorage.getItem('g1demo.scene'); } catch (_) { /* storage blocked */ }
  const requested = params.get('scene');
  const shown = cfg.scenes.filter((s) => !s.hidden);
  const pick = cfg.scenes.find((s) => s.file === requested || s.file === `g1/${requested}`)
    || shown.find((s) => s.file === saved) || shown[0];
  for (const s of cfg.scenes) {
    if (s.hidden && s !== pick) continue;
    const o = document.createElement('option');
    o.value = s.file; o.textContent = s.label;
    ui.scene.appendChild(o);
  }
  ui.scene.value = pick.file;
  ui.scene.closest('label').hidden = ui.scene.options.length < 2;   // no picker for a single course

  // per-scene config overrides (scene.config), merged over the shared config for that scene only
  const merge = (a, b) => {
    if (b == null || typeof b !== 'object' || Array.isArray(b)) return b === undefined ? a : b;
    const out = { ...a };
    for (const k of Object.keys(b)) out[k] = merge(a?.[k], b[k]);
    return out;
  };
  const sceneCfg = (file) => merge(cfg, cfg.scenes.find((s) => s.file === file)?.config);
  let warming = false;
  const loadScene = async (file) => {
    const session = await getSession(sceneOnnx(file));
    setProgress('Building scene', 0.92);
    const scfg = sceneCfg(file);
    sim.cfg = scfg;                 // per-scene height scan settings (e.g. delay_s)
    sim.load(`/demo/${file}`);
    renderer.build(mujoco, sim.model);
    ctrl = new Controller(scfg, sim, session, ort);
    // page start and scene change: run the start-up sequence once unseen (no real-time stepping
    // meanwhile) until the policy has run, then reset (like pressing Reset), so the visible start
    // is the one after a reset
    if (!TEST) {
      setProgress('Warming up', 0.96);
      warming = true;
      try {
        while (ctrl.state !== 'velocity' && sim.time < 20) { await ctrl.beforeStep(); sim.step(); }
        for (const end = sim.time + 2 * scfg.policy.step_dt; sim.time < end;) { await ctrl.beforeStep(); sim.step(); }
        ctrl.onSimReset(); renderer.resetCamera();
      } finally { warming = false; }
    }
    renderer.setFollow(true);
    ui.follow.setAttribute('aria-pressed', 'true');
  };
  await loadScene(pick.file);
  ui.loading.hidden = true;
  if (innerWidth < 1100) document.querySelector('.legend').open = false;

  // ---- controls ----
  let paused = false;
  const stepBtn = document.getElementById('btn-step');
  const setPaused = (p) => {
    paused = p; ui.pause.textContent = p ? 'Resume' : 'Pause'; ui.pause.setAttribute('aria-pressed', String(p));
    stepBtn.hidden = !p;
  };
  // while paused: advance by one policy step (0.02 s) per Step click or "." key
  let stepping = false;
  const stepOnce = async () => {
    if (!paused || stepping || tutorial.isOpen) return;
    stepping = true;
    try { await window.__demo.advance(cfg.policy.step_dt); } finally { stepping = false; }
  };
  stepBtn.addEventListener('click', stepOnce);
  // The benchmark page intentionally has no tutorial overlay. Keep this small
  // compatibility object for the pause/step guard used by the ACP loop.
  const tutorial = { isOpen: false };
  const toggleFollow = () => {
    renderer.setFollow(!renderer.follow);
    ui.follow.setAttribute('aria-pressed', String(renderer.follow));
  };
  const simReset = () => { ctrl.onSimReset(); renderer.resetCamera(); };
  let alignYaw = false;     // hold R: swing the camera behind the robot's heading
  addEventListener('keyup', (e) => { if (e.code === 'KeyR') alignYaw = false; });
  addEventListener('blur', () => { alignYaw = false; });
  ui.reset.addEventListener('click', simReset);
  ui.pause.addEventListener('click', () => setPaused(!paused));
  ui.follow.addEventListener('click', toggleFollow);
  ui.scene.addEventListener('change', () => {
    try { localStorage.setItem('g1demo.scene', ui.scene.value); } catch (_) { /* storage blocked */ }
    ui.scene.disabled = true;
    loadScene(ui.scene.value).finally(() => { ui.scene.disabled = false; ui.scene.blur(); });
  });
  addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLSelectElement || e.repeat || tutorial.isOpen) return;
    if (e.code === 'KeyR') alignYaw = true;
    if (e.code === 'Backspace') { e.preventDefault(); simReset(); }
    else if (e.code === 'Space') { e.preventDefault(); setPaused(!paused); }
    else if (e.code === 'Period') stepOnce();
    else if (e.code === 'KeyC') toggleFollow();
    else if (e.code === 'KeyF') ctrl.key('f');
    else if (e.code === 'KeyV') ctrl.key('v');
    else if (e.code === 'KeyP') ctrl.key('p');
  });

  const stateLabel = { none: 'Starting', passive: 'Passive', fixstand: 'FixStand', velocity: 'Policy' };

  // ---- headless test: as fast as possible, stick forward after 8 s, log like ref_sim.py ----
  if (TEST) {
    const seconds = Number(params.get('seconds') || 16), walk = Number(params.get('walk') || 0.8);
    const walkFrom = Number(params.get('walkfrom') ?? 8);
    const lines = [`scene=${pick.file} policy=${sceneOnnx(pick.file)} mujoco=${mujoco.mj_versionString ? mujoco.mj_versionString() : '?'}`];
    const t0 = performance.now();
    let nextLog = 0, steps = 0;
    const resetAt = params.has('resetat') ? Math.round(Number(params.get('resetat')) / sim.dt) : -1;
    while (sim.time < seconds) {
      if (steps === resetAt) { ctrl.onSimReset(); nextLog = 0; lines.push(`-- reset at step ${steps}: state ${ctrl.state}`); }
      ctrl.raw = { lx: 0, ly: sim.time > walkFrom ? walk : 0, rx: 0 };
      await ctrl.beforeStep();
      sim.step(); steps++;
      if (sim.time >= nextLog - 1e-9) {
        const s = sim.imu(), q = s.quat;
        const up = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
        lines.push(`t=${sim.time.toFixed(2).padStart(5)} ${(ctrl.state + (ctrl.state === 'velocity' && ctrl.standingUp ? '*' : '') + (ctrl.stalled || ctrl.vaultStalled ? '#' : '')).padEnd(9)} base=(${s.pos[0].toFixed(2).padStart(6)},${s.pos[1].toFixed(2).padStart(5)},${s.pos[2].toFixed(2)}) up=${up.toFixed(2).padStart(5)} heading_cmd=${(ctrl.env.heading * 180 / Math.PI).toFixed(1).padStart(6)}`);
        nextLog += 0.5;
        if (Math.abs(sim.time % 2) < 0.01) postLog(`progress t=${sim.time.toFixed(1)} wall=${((performance.now() - t0) / 1000).toFixed(1)}s state=${ctrl.state}`);
      }
    }
    if (params.has('dumpobs')) await postLog('FIRSTOBS ' + JSON.stringify(Array.from(ctrl.env.firstObs, (v) => +v.toFixed(5))));
    const ms = performance.now() - t0;
    lines.push(`obs size ${ctrl.env.lastObsSize}; ${steps} steps in ${(ms / 1000).toFixed(1)} s wall (${(steps * sim.dt * 1000 / ms).toFixed(1)}x real time)`);
    renderer.update(sim, ctrl, { scan: true, contacts: true, goal: true }, 0.016);
    renderer.render();
    await postLog(lines.join('\n'));
    document.title = 'TEST_DONE';
    return;
  }

  // ---- real-time loop ----
  let last = performance.now(), busy = false, rtfEma = 1, lastHud = 0;
  const frame = async (now) => {
    requestAnimationFrame(frame);
    if (busy || warming) return;      // nothing drawn during the unseen start-up
    busy = true;
    try {
      const wall = Math.min((now - last) / 1000, 0.1);
      last = now;
      if (!paused && !window.__demo?.hold) {
        ctrl.raw = input.read();
        const target = sim.time + wall;
        const maxSteps = Math.ceil(0.05 / sim.dt);   // stay responsive on slow machines
        const simStart = sim.time;
        let n = 0;
        while (!warming && sim.time < target - 1e-9 && n < maxSteps) {
          await ctrl.beforeStep();
          sim.step();
          n++;
        }
        if (sim.time < simStart) rtfEma = 1;
        else if (wall > 0) rtfEma = 0.95 * rtfEma + 0.05 * ((sim.time - simStart) / wall);
      }
      renderer.update(sim, ctrl, { scan: ui.scan.checked, contacts: ui.contacts.checked, goal: ui.goal.checked, alignYaw }, wall);
      renderer.render();
      if (now - lastHud > 100) {
        lastHud = now;
        ui.state.textContent = stateLabel[ctrl.state] + (ctrl.resetHoldUntil !== null ? ' (reset hold)' : '');
        ui.state.dataset.state = ctrl.state;
        // facing a vault wall: "hold forward" hint, lit while forward is held
        ui.vaultHint.hidden = !ctrl.vaultAhead;
        ui.vaultHint.toggleAttribute('data-held', ctrl.raw.ly > 0.5);
        document.querySelector('.tkeys-left .tkey')?.toggleAttribute('data-hint', !!ctrl.vaultAhead);
        ui.time.textContent = `${sim.time.toFixed(1)} s`;
        ui.rtf.textContent = paused ? 'paused' : `${rtfEma.toFixed(2)}x`;
        const j = ctrl.visJoy, h = ctrl.env.heading * 180 / Math.PI;
        ui.cmd.textContent = ctrl.inputLocked ? 'controls unlock once the robot is standing' : `stick fwd ${j.ly.toFixed(2)}  side ${(-j.lx).toFixed(2)}  turn ${(-j.rx).toFixed(2)}  ·  heading ${h.toFixed(0)}°`;
      }
    } catch (e) {
      fail(e);
      paused = true;
    } finally {
      busy = false;
    }
  };
  requestAnimationFrame(frame);
  // __demo.hold stops real-time stepping; __demo.advance(dt) then steps the sim by dt (used to
  // record the tutorial clips frame by frame)
  window.__demo = {
    sim, get ctrl() { return ctrl; }, renderer, mujoco, cfg, hold: false,
    async advance(dt) {
      ctrl.raw = input.read();
      const target = sim.time + dt;
      while (sim.time < target - 1e-9) { await ctrl.beforeStep(); sim.step(); }
      renderer.update(sim, ctrl, { scan: ui.scan.checked, contacts: ui.contacts.checked, goal: ui.goal.checked, alignYaw }, dt);
      renderer.render();
    },
  };
}

main().catch(fail);
