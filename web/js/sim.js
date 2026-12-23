// MuJoCo world + the unitree_mujoco bridge (unitree_sdk2_bridge.h), in the browser.
//
// Per physics step the bridge turns the motor commands (29 hardware slots, like LowCmd) into
// actuator torques:  ctrl = tau + kp * (q_des - q) + kd * (dq_des - dq),
// reads joint state / IMU / base position from the same MuJoCo sensors, and samples the height
// scan around the base pose from `delay_s` ago (world geoms only, like the C++ bridge).

export class Sim {
  constructor(mujoco, cfg) {
    this.mj = mujoco;
    this.cfg = cfg;
    this.model = null;
    this.data = null;
    const hs = cfg.height_scan;
    this.nx = Math.round((hs.x_max - hs.x_min) / hs.resolution) + 1;  // 17
    this.ny = Math.round((hs.y_max - hs.y_min) / hs.resolution) + 1;  // 11
    this.scanZ = new Float64Array(this.nx * this.ny);
    this.scanPose = null;           // pose the last scan was sampled at (for drawing)
    this.cmd = {
      q: new Float64Array(29), dq: new Float64Array(29),
      kp: new Float64Array(29), kd: new Float64Array(29), tau: new Float64Array(29),
    };
  }

  load(path) {
    const mj = this.mj;
    if (this.data) { this.data.delete(); this.data = null; }
    if (this.model) { this.model.delete(); this.model = null; }
    const m = mj.MjModel.from_xml_path(path);
    this.model = m;
    this.data = new mj.MjData(m);
    this.nu = m.nu;
    this.dt = m.opt.timestep;

    // actuator i -> hardware motor slot, by name (G1 23 DoF: wrist slots stay unused)
    const names = this.cfg.motor_names;
    this.slot = [];
    for (let i = 0; i < m.nu; i++) {
      const n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR.value, i);
      const s = names.indexOf(n);
      if (s < 0) throw new Error(`actuator ${n} is not a G1 motor`);
      this.slot.push(s);
    }
    const sensorAdr = (n) => {
      const id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR.value, n);
      if (id < 0) throw new Error(`sensor ${n} missing`);
      return m.sensor_adr[id];
    };
    this.adrQuat = sensorAdr('imu_quat');
    this.adrGyro = sensorAdr('imu_gyro');
    this.adrPos = sensorAdr('frame_pos');

    // Height scan rays only see world geoms: move them to group 2, as the C++ bridge does.
    const group = m.geom_group, body = m.geom_bodyid;
    for (let g = 0; g < m.ngeom; g++) if (body[g] === 0) group[g] = 2;

    const tb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, 'target_sphere');
    this.targetMocap = tb >= 0 ? m.body_mocapid[tb] : -1;
    this.pelvisId = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, 'pelvis');

    if (!this.rayGeom) {
      this.rayGeom = new mj.IntBuffer(1);
      this.rayNormal = new mj.DoubleBuffer(3);
    }
    for (const k in this.cmd) this.cmd[k].fill(0);
    this.poseHist = [];
    this.applySpawn();
    mj.mj_forward(m, this.data);
    this.pushPose();
    this.ladders = this.findLadders();
    this.walls = this.findWalls();
    // robot geoms: 2 = foot (the ankle roll links), 1 = any other robot geom, 0 = scene
    const root = this.pelvisId >= 0 ? m.body_rootid[this.pelvisId] : -1;
    const feet = ['left_ankle_roll_link', 'right_ankle_roll_link'].map((n) => mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, n));
    this.robotGeom = new Uint8Array(m.ngeom);
    for (let g = 0; g < m.ngeom; g++) {
      const b = m.geom_bodyid[g];
      if (m.body_rootid[b] === root) this.robotGeom[g] = feet.includes(b) ? 2 : 1;
    }
  }

  // Robot contacts with the scene: feet (a foot on anything) and other (any other robot geom on
  // anything: hands, knees, ...).
  robotContacts() {
    const d = this.data, cs = d.contact, rg = this.robotGeom;
    let feet = false, other = false;
    for (let i = 0; i < d.ncon; i++) {
      const c = cs.get(i), g1 = c.geom1, g2 = c.geom2;
      c.delete?.();
      const a = rg[g1], b = rg[g2];
      if (a && b) continue;              // self contact
      const r = a || b;
      if (r === 2) feet = true; else if (r === 1) other = true;
    }
    return { feet, other };
  }

  // Per-scene start pose (cfg.spawn {pos, quat}) for the robot's free joint instead of the one in
  // g1_29dof.xml (face down); joints stay at the model's default.
  applySpawn() {
    const sp = this.cfg.spawn, m = this.model;
    if (!sp || this.pelvisId < 0) return;
    const a = m.jnt_qposadr[m.body_jntadr[this.pelvisId]], q = this.data.qpos;
    if (sp.pos) for (let i = 0; i < 3; i++) q[a + i] = sp.pos[i];
    if (sp.quat) for (let i = 0; i < 4; i++) q[a + 3 + i] = sp.quat[i];
  }

  // Ladders in the scene (geoms ladder_<k>_rung_<i>): climbing direction (first to top rung, in the
  // floor plane), its yaw, the rungs' span along it (s0..s1) and half width (rung half length).
  findLadders() {
    const mj = this.mj, m = this.model, xp = this.data.geom_xpos, rungs = new Map();
    for (let g = 0; g < m.ngeom; g++) {
      const hit = /^ladder_(\d+)_rung_(\d+)$/.exec(mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM.value, g) ?? '');
      if (!hit) continue;
      if (!rungs.has(hit[1])) rungs.set(hit[1], []);
      rungs.get(hit[1]).push({ i: +hit[2], x: xp[3 * g], y: xp[3 * g + 1], half: m.geom_size[3 * g + 1] });
    }
    const out = [];
    for (const list of rungs.values()) {
      list.sort((a, b) => a.i - b.i);
      const a = list[0], b = list[list.length - 1];
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1, ux = (b.x - a.x) / len, uy = (b.y - a.y) / len;
      out.push({ x0: a.x, y0: a.y, ux, uy, yaw: Math.atan2(uy, ux), s0: 0, s1: len, half: Math.max(...list.map((r) => r.half)) });
    }
    return out;
  }

  // Vault walls in the scene (geoms vault_wall_<k>): centre, horizontal normal (box x axis), half
  // thickness and half length.
  findWalls() {
    const mj = this.mj, m = this.model, xp = this.data.geom_xpos, xm = this.data.geom_xmat, out = [];
    for (let g = 0; g < m.ngeom; g++) {
      if (!/^vault_wall_\d+$/.test(mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM.value, g) ?? '')) continue;
      const nx = xm[9 * g], ny = xm[9 * g + 3], n = Math.hypot(nx, ny) || 1;
      out.push({ x: xp[3 * g], y: xp[3 * g + 1], nx: nx / n, ny: ny / n, thick: m.geom_size[3 * g], half: m.geom_size[3 * g + 1] });
    }
    return out;
  }

  get time() { return this.data.time; }

  reset() {
    this.mj.mj_resetData(this.model, this.data);
    this.applySpawn();
    this.mj.mj_forward(this.model, this.data);
    this.poseHist = [];
    this.pushPose();
  }

  // Joint state in hardware slot order (LowState.motor_state)
  motorState(q, dq) {
    const nu = this.nu;
    for (let i = 0; i < nu; i++) {
      const joint = this.model.actuator_trnid[2 * i];
      q[this.slot[i]] = this.data.qpos[this.model.jnt_qposadr[joint]];
      dq[this.slot[i]] = this.data.qvel[this.model.jnt_dofadr[joint]];
    }
  }

  imu() {
    const sd = this.data.sensordata;
    const a = this.adrQuat, g = this.adrGyro, p = this.adrPos;
    return {
      quat: [sd[a], sd[a + 1], sd[a + 2], sd[a + 3]],
      gyro: [sd[g], sd[g + 1], sd[g + 2]],
      pos: [sd[p], sd[p + 1], sd[p + 2]],
    };
  }

  // Euler yaw of the IMU quaternion (what the C++ bridge uses for the scan and contact frame)
  static eulerYaw(q) {
    const [w, x, y, z] = q;
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  pose() {
    const s = this.imu();
    return { t: this.data.time, x: s.pos[0], y: s.pos[1], z: s.pos[2], yaw: Sim.eulerYaw(s.quat) };
  }

  pushPose() {
    const p = this.pose(), h = this.poseHist;
    if (h.length && p.t < h[h.length - 1].t) h.length = 0;      // sim reset
    if (!h.length || p.t > h[h.length - 1].t) h.push(p);
    const delay = this.cfg.height_scan.delay_s;
    while (h.length > 1 && h[1].t <= p.t - delay + 1e-9) h.shift();
  }

  applyCtrl() {
    const ctrl = this.data.ctrl, nu = this.nu, c = this.cmd;
    for (let i = 0; i < nu; i++) {
      const s = this.slot[i];
      // The ACP reference MJCF exposes joint position/velocity sensors in actuator
      // order. HNB's custom scene does not, so read the actuator's joint directly.
      const joint = this.model.actuator_trnid[2 * i];
      const q = this.data.qpos[this.model.jnt_qposadr[joint]];
      const dq = this.data.qvel[this.model.jnt_dofadr[joint]];
      ctrl[i] = c.tau[s] + c.kp[s] * (c.q[s] - q) + c.kd[s] * (c.dq[s] - dq);
    }
  }

  step() {
    this.applyCtrl();
    this.mj.mj_step(this.model, this.data);
    this.pushPose();
  }

  // Sample the height scan (z of the first world geom below each grid point), yaw-aligned
  // around the delayed base pose. Fills this.scanZ in row-major [y][x] order.
  heightScan() {
    const hs = this.cfg.height_scan, mj = this.mj, m = this.model, d = this.data;
    const pose = hs.delay_s > 0 ? this.poseHist[0] : this.pose();
    this.scanPose = pose;
    const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
    const z0 = pose.z + hs.ray_offset;
    const down = [0, 0, -1], groups = [0, 0, 1, 0, 0, 0];
    let k = 0;
    for (let yi = 0; yi < this.ny; yi++) {
      const yl = hs.y_min + yi * hs.resolution;
      for (let xi = 0; xi < this.nx; xi++) {
        const xl = hs.x_min + xi * hs.resolution;
        const pnt = [pose.x + c * xl - s * yl, pose.y + s * xl + c * yl, z0];
        const dist = mj.mj_ray(m, d, pnt, down, groups, true, -1, this.rayGeom, this.rayNormal);
        this.scanZ[k++] = z0 - dist;
      }
    }
    return this.scanZ;
  }

  // Target sphere as the bridge publishes it (rt/target_position: y forced to 0)
  targetPosition() {
    if (this.targetMocap < 0) return [1e9, 0, 0];
    const mp = this.data.mocap_pos, i = this.targetMocap * 3;
    return [mp[i], 0, mp[i + 2]];
  }
}
