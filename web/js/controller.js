// g1_ctrl (g1_rsl_cpp) in the browser: FSM (Passive / FixStand / Velocity), the
// run_sim2sim.sh --auto timeline, the sim-reset sequence, and the Velocity policy
// (observation manager with history, velocity_commands_global_heading, JointPositionAction).

const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

// unitree_joystick.hpp Axis: deadzone, then first-order smoothing at the update rate
// Web demo (reverse_via_zero): forward <-> backward and left <-> right go back to zero first; the
// opposite command only starts once the axis is below the deadzone.
export class Joystick {
  constructor(cfg) {
    this.smooth = cfg.smooth; this.deadzone = cfg.deadzone; this.viaZero = cfg.reverse_via_zero === true;
    this.lx = 0; this.ly = 0; this.rx = 0;
  }
  update(raw) {
    for (const k of ['lx', 'ly', 'rx']) {
      let x = raw[k] || 0;
      if (Math.abs(x) < this.deadzone) x = 0;
      if (this.viaZero && k !== 'rx' && x * this[k] < 0 && Math.abs(this[k]) >= this.deadzone) x = 0;
      this[k] = this[k] * (1 - this.smooth) + x * this.smooth;
    }
  }
}

// One observation term with its history buffer (manager_term_cfg.h): oldest first.
class ObsTerm {
  constructor(cfg, fn) {
    this.name = cfg.name; this.fn = fn;
    this.h = cfg.history_length; this.scale = cfg.scale; this.clip = cfg.clip;
    this.buf = [];
  }
  reset(v) { this.buf = []; for (let i = 0; i < this.h; i++) this.add(v); }
  add(v) { this.buf.push(v); if (this.buf.length > this.h) this.buf.shift(); }
  get(out) {
    for (const v of this.buf) {
      for (let j = 0; j < v.length; j++) {
        let x = v[j];
        if (this.clip) x = clamp(x, this.clip[0], this.clip[1]);
        if (this.scale) x *= this.scale[j];
        out.push(x);
      }
    }
  }
}

class PolicyEnv {
  constructor(cfg, sim, session, ort, joystick) {
    const p = cfg.policy;
    this.cfg = cfg; this.p = p; this.sim = sim; this.session = session; this.ort = ort; this.joy = joystick;
    this.map = p.joint_ids_map;
    this.n = this.map.length;
    this.default = Float32Array.from(this.map, (j) => p.default_joint_pos[j]);
    this.scale = Float32Array.from(this.map, (_, i) => p.action_scale[i]);
    this.raw = new Float32Array(this.n);
    this.processed = Float32Array.from(this.default);
    this.contacts = null;                       // planner_contacts, base-yaw frame
    this.q29 = new Float64Array(29); this.dq29 = new Float64Array(29);
    // velocity_commands_global_heading state (manager_based_rl_env.h)
    this.heading = 0; this.headingInit = false; this.yawWasActive = false; this.lastBase = null;
    this.goalVis = { x: 0, y: 0, heading: 0 };   // for the goal marker
    const fns = {
      base_ang_vel: () => this.s.gyro,
      projected_gravity: () => this.s.grav,
      joint_pos_rel: () => this.s.jp.map((v, i) => v - this.default[i]),
      joint_vel_rel: () => this.s.jv,
      last_action: () => Float32Array.from(this.raw),
      height_scan: () => this.heightScanObs(),
      velocity_commands_global_heading: () => this.headingCommand(false),
      // older policies (walk_all_*): the stick's yaw rate passed through, vx / vy in the heading frame
      velocity_commands_global: () => this.headingCommand(true),
    };
    this.terms = p.observations.map((o) => {
      if (!fns[o.name]) throw new Error(`observation term ${o.name} not implemented`);
      return new ObsTerm(o, fns[o.name]);
    });
    this.hp = p.observations.find((o) => o.name.startsWith('velocity_commands_global'))?.params || {};
  }

  // robot->update(): joint state in action order, IMU, base position, scan
  update() {
    const sim = this.sim;
    sim.motorState(this.q29, this.dq29);
    const imu = sim.imu();
    const [w, x, y, z] = imu.quat;
    // gravity (0,0,-1) rotated into the body frame: R^T * g = -(third row of R)
    const grav = [-(2 * (x * z - w * y)), -(2 * (y * z + w * x)), -(1 - 2 * (x * x + y * y))];
    this.s = {
      quat: imu.quat, gyro: Float32Array.from(imu.gyro), grav: Float32Array.from(grav), base: imu.pos,
      jp: Float32Array.from(this.map, (j) => this.q29[j]),
      jv: Float32Array.from(this.map, (j) => this.dq29[j]),
      scanZ: Float64Array.from(sim.heightScan()),
    };
  }

  heightScanObs() {
    const hs = this.cfg.height_scan, sim = this.sim, s = this.s;
    const baseZ = s.base[2];
    const goal = sim.targetPosition();
    const gdx = s.base[0] - goal[0], gdy = s.base[1] - goal[1];
    const nearGoal = gdx * gdx + gdy * gdy < 0.5;
    // Web demo: without a forward command (sideways and turn commands do not count) and with the
    // base low (on the ground, not on a box), give the policy a flat scan. The drawn scan points
    // are unaffected.
    const noForward = this.joy.ly < (hs.idle_flat_cmd ?? 0.05);
    this.flatScan = nearGoal || (noForward && baseZ < (hs.idle_flat_below_m ?? 1.0));
    const center = s.scanZ[Math.floor(sim.ny / 2) * sim.nx + Math.floor(sim.nx / 2)];
    const out = new Float32Array(sim.nx * sim.ny * 3);
    let k = 0;
    for (let yi = 0; yi < sim.ny; yi++) {
      for (let xi = 0; xi < sim.nx; xi++) {
        out[3 * k] = hs.x_min + xi * hs.resolution;
        out[3 * k + 1] = hs.y_min + yi * hs.resolution;
        // Web demo: behind the robot on a ladder platform, nothing lower than the platform (flatBehindZ)
        let z = s.scanZ[k];
        if (this.flatBehindZ != null && out[3 * k] < 0 && z < this.flatBehindZ) z = this.flatBehindZ;
        out[3 * k + 2] = this.flatScan ? baseZ - center - hs.obs_offset : baseZ - z - hs.obs_offset;
        k++;
      }
    }
    return out;
  }

  // Joystick goal command (observations.h velocity_commands_global_heading; with yawPassThrough
  // velocity_commands_global: the yaw command is the stick's yaw rate, not the heading error)
  headingCommand(yawPassThrough) {
    const r = this.p.command_ranges, hp = this.hp, joy = this.joy;
    const vx = clamp(joy.ly, r.lin_vel_x[0], r.lin_vel_x[1]);
    const vy = clamp(-joy.lx, r.lin_vel_y[0], r.lin_vel_y[1]);
    const wzMin = r.ang_vel_z[0], wzMax = r.ang_vel_z[1];
    const wzStick = clamp(-joy.rx * Math.max(Math.abs(wzMin), Math.abs(wzMax)), wzMin, wzMax);  // full stick = range end
    const k = hp.heading_control_stiffness ?? 0.5;
    const initFromRobot = hp.init_heading_w === 'robot';
    const initHeading = initFromRobot ? 0 : Number(hp.init_heading_w ?? 0);
    const resetJump = hp.reset_jump_m ?? 0.5;
    const yawLim = hp.yaw_rate_limit != null ? Math.abs(hp.yaw_rate_limit) : Math.max(Math.abs(wzMin), Math.abs(wzMax));
    const uprightMin = hp.upright_min_cos ?? 0.7;

    // heading that stays defined when lying down: horizontal part of x_b - x_b.z * z_b
    const [w, x, y, z] = this.s.quat;
    const xb = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)];
    const zb = [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
    const f = [xb[0] - xb[2] * zb[0], xb[1] - xb[2] * zb[1]];
    const robotYaw = Math.hypot(f[0], f[1]) > 1e-3 ? Math.atan2(f[1], f[0]) : this.heading;
    const upright = zb[2] > uprightMin;

    const base = this.s.base;
    if (this.lastBase && Math.hypot(base[0] - this.lastBase[0], base[1] - this.lastBase[1]) > resetJump) {
      this.headingInit = false; this.yawWasActive = false; this.clAnchor = null;
    }
    this.lastBase = base.slice();
    if (!this.headingInit) {
      if (!initFromRobot) { this.heading = wrap(initHeading); this.headingInit = true; }
      else { this.heading = robotYaw; this.headingInit = upright; }
    }
    if (this.ladderYaw != null) { this.heading = this.ladderYaw; this.yawWasActive = false; }
    let wz = 0;
    if (!upright) {
      this.yawWasActive = false;
    } else {
      const active = Math.abs(wzStick) > 0.05;
      if (active) this.heading = wrap(this.heading + wzStick * this.p.step_dt);
      else if (this.yawWasActive) this.heading = robotYaw;
      this.yawWasActive = active;
      // Web demo: the heading may lead the robot by at most yaw_rate_limit / stiffness only while a
      // turn command is given; otherwise it stays put (e.g. after a fall the robot turns back to it).
      const maxLead = yawLim / Math.max(k, 1e-3);
      let lead = wrap(this.heading - robotYaw);
      if (active) { lead = clamp(lead, -maxLead, maxLead); this.heading = wrap(robotYaw + lead); }
      wz = clamp(k * lead, -yawLim, yawLim);
    }
    const ch = Math.cos(this.heading), sh = Math.sin(this.heading);

    // Web demo centerline: a line through clAnchor along the commanded heading. Without a
    // sideways command the goal's sideways position snaps to the line (command = -gain * the
    // robot's sideways offset from it), so the goal does not sway with the robot. The line starts
    // at the robot's position after a reset (the spawn) and does not follow the robot while it
    // stands up; while a sideways or turn command is given it moves with the robot's position and
    // stays where it is once those commands stop. Its direction is the commanded heading, which
    // turns with the turn command and snaps to the robot's yaw on release. No correction while
    // the robot is not upright.
    let vyCmd = vy;
    const cl = this.cfg.joystick?.centerline;
    if (cl?.enabled !== false) {
      const lateralActive = Math.abs(joy.lx) > 0.05, yawActive = Math.abs(wzStick) > 0.05;
      if (!this.clAnchor || lateralActive || yawActive) this.clAnchor = [base[0], base[1]];
      if (upright && !lateralActive) {
        const d = -sh * (base[0] - this.clAnchor[0]) + ch * (base[1] - this.clAnchor[1]);
        vyCmd = clamp(-(cl?.gain ?? 1.0) * d, r.lin_vel_y[0], r.lin_vel_y[1]);
      }
    }
    const vxw = ch * vx - sh * vyCmd, vyw = sh * vx + ch * vyCmd;
    const cr = Math.cos(robotYaw), sr = Math.sin(robotYaw);
    // goal marker: the user's forward command without a stall (visJoy); the policy gets vx
    const vxShown = this.visJoy ? clamp(this.visJoy.ly, r.lin_vel_x[0], r.lin_vel_x[1]) : vx;
    this.goalVis = { x: ch * vxShown - sh * vyCmd, y: sh * vxShown + ch * vyCmd, heading: this.heading };
    return Float32Array.from([cr * vxw + sr * vyw, -sr * vxw + cr * vyw, yawPassThrough ? wzStick : wz]);
  }

  // env->reset(): zero last action, re-seed heading, fill every history with the current obs
  reset() {
    this.raw.fill(0);
    this.headingInit = false; this.yawWasActive = false; this.lastBase = null; this.clAnchor = null;
    this.update();
    for (const t of this.terms) t.reset(t.fn());
  }

  // env->step(): update, compute obs, run the policy, process actions
  async step() {
    this.update();
    const obs = [];
    for (const t of this.terms) { t.add(t.fn()); t.get(obs); }
    if (!this.firstObs) this.firstObs = obs.slice();
    const input = new this.ort.Tensor('float32', Float32Array.from(obs), [1, obs.length]);
    const out = await this.session.run({ planner_obs: input });
    const act = out.actions.data;
    for (let i = 0; i < this.n; i++) {
      this.raw[i] = act[i];
      this.processed[i] = act[i] * this.scale[i] + this.default[i];
    }
    this.contacts = out.planner_contacts ? Float32Array.from(out.planner_contacts.data) : null;
    this.lastObsSize = obs.length;
  }
}

export class Controller {
  constructor(cfg, sim, session, ort) {
    this.cfg = cfg; this.sim = sim;
    this.joy = new Joystick(cfg.joystick);
    this.visJoy = new Joystick(cfg.joystick);
    this.env = new PolicyEnv(cfg, sim, session, ort, this.joy);
    this.env.visJoy = this.visJoy;
    this.raw = { lx: 0, ly: 0, rx: 0 };     // stick input from the page
    this.q29 = new Float64Array(29); this.dq29 = new Float64Array(29);
    this.restartAuto();
  }

  restartAuto() {
    this.state = 'none';      // controller not connected yet: zero commands
    this.auto = true;
    this.resetHoldUntil = null;
    this.pendingKey = null;
    for (const k in this.sim.cmd) this.sim.cmd[k].fill(0);
  }

  // Sim reset button / Backspace: like main.cpp, a reset while the policy runs goes to FixStand
  // from the pose the robot was reset to, holds reset_hold_s, then runs the policy again.
  onSimReset() {
    this.sim.reset();
    this.feetAt = this.dynamicUntil = null; this.dynamic = false;
    if (this.state === 'velocity' || this.resetHoldUntil !== null) {
      this.enterFixStand();
      this.resetHoldUntil = this.sim.time + this.cfg.fsm.reset_hold_s;
    } else {
      this.restartAuto();
    }
  }

  key(k) { this.pendingKey = k; }   // 'f' | 'v' | 'p', like the controller terminal

  enterPassive() {
    const c = this.sim.cmd, kd = this.cfg.fsm.passive_kd;
    for (let i = 0; i < 29; i++) { c.kp[i] = 0; c.kd[i] = kd[i]; c.dq[i] = 0; c.tau[i] = 0; }
    this.state = 'passive';
  }

  enterFixStand() {
    const c = this.sim.cmd, f = this.cfg.fsm;
    this.sim.motorState(this.q29, this.dq29);
    for (let i = 0; i < 29; i++) {
      c.kp[i] = f.fixstand_kp[i]; c.kd[i] = f.fixstand_kd[i]; c.dq[i] = 0; c.tau[i] = 0;
      c.q[i] = this.q29[i];
    }
    this.fsQ0 = Float64Array.from(this.q29);
    this.fsT0 = this.sim.time;
    this.state = 'fixstand';
  }

  enterVelocity() {
    const c = this.sim.cmd, p = this.cfg.policy;
    for (let i = 0; i < 29; i++) { c.kp[i] = p.stiffness[i]; c.kd[i] = p.damping[i]; c.dq[i] = 0; c.tau[i] = 0; }
    this.env.reset();
    this.policyCountdown = 0;     // first policy step right away, like the policy thread
    this.resetHoldUntil = null;
    this.state = 'velocity';
    // Web demo: let the policy stand the robot up before accepting stick commands
    this.standupUntil = this.sim.time + (this.cfg.fsm.standup_lock_s ?? 2.0);
    this.standupDeadline = this.sim.time + (this.cfg.fsm.standup_lock_max_s ?? 6.0);
    this.standingUp = true;
    this.joy.lx = this.joy.ly = this.joy.rx = 0;
    this.visJoy.lx = this.visJoy.ly = this.visJoy.rx = 0;
  }

  // Stand-up lock ends once standup_lock_s has passed and the base is upright (tilt < ~25 deg),
  // or after standup_lock_max_s if the robot does not get up.
  updateStandup(t) {
    if (!this.standingUp) return;
    const q = this.sim.imu().quat;
    const upright = 1 - 2 * (q[1] * q[1] + q[2] * q[2]) > 0.9;
    if ((t >= this.standupUntil && upright) || t >= this.standupDeadline) this.standingUp = false;
  }

  // Web demo stall (joystick.stall_on_top): the forward / backward command is held at zero until the
  // robot stands (upright and the base at least stand_height_m above the surface under it, for
  // stand_hold_s in a row) after
  //  - arriving on top of something while not fully upright: the height scan under the base
  //    (|x|, |y| <= 0.2 m) goes from the floor to all above min_height_m (it has left once all of it
  //    is below again; leaving ends this stall). Leaning over the far edge does not start one.
  //  - landing after a jump down: the scan under the base is flat (spread < 0.1 m), the robot is on
  //    it (base within stand_height_m + 0.35 m), and it is at least land_drop_m below the last such
  //    surface.
  // and, at an edge, for edge_wait_s: standing on a flat surface, the lowest scan point ahead
  // (x 0.3..edge_ahead_m, |y| <= 0.3 m) is more than edge_drop_m below it, and no stepping stones
  // ahead (a drop and then the surface level again further out along a scan row). Once per edge
  // (re-armed only after leaving that edge: the base more than 0.5 m from where the wait started,
  // or the robot on a surface more than 0.1 m higher or lower; shifting towards the edge to jump,
  // which makes the scan under the base uneven, does not count); it waits for a stall above to
  // end first.
  updateStall(fullyUpright) {
    const st = this.cfg.joystick.stall_on_top, z = this.env.s?.scanZ;
    if (!st || st.enabled === false || !z || this.state !== 'velocity') {
      this.stalled = false; this.onTop = false; this.level = null; this.edgeDone = false; return;
    }
    const hs = this.cfg.height_scan, nx = this.sim.nx, ny = this.sim.ny;
    let lo = Infinity, hi = -Infinity, ahead = Infinity;
    for (let yi = 0; yi < ny; yi++) {
      const yl = Math.abs(hs.y_min + yi * hs.resolution);
      if (yl > 0.3 + 1e-6) continue;
      for (let xi = 0; xi < nx; xi++) {
        const xl = hs.x_min + xi * hs.resolution, h = z[yi * nx + xi];
        if (xl >= 0.3 - 1e-6 && xl <= (st.edge_ahead_m ?? 0.8) + 1e-6) ahead = Math.min(ahead, h);
        else if (Math.abs(xl) <= 0.2 + 1e-6 && yl <= 0.2 + 1e-6) { lo = Math.min(lo, h); hi = Math.max(hi, h); }
      }
    }
    // stepping stones ahead: along a row (x 0.3 m to the end of the scan) a drop, then the surface
    // level again further out; then there is no edge wait
    let stones = false;
    for (let yi = 0; yi < ny && !stones; yi++) {
      if (Math.abs(hs.y_min + yi * hs.resolution) > 0.3 + 1e-6) continue;
      let low = false;
      for (let xi = 0; xi < nx; xi++) {
        const xl = hs.x_min + xi * hs.resolution, h = z[yi * nx + xi];
        if (xl < 0.3 - 1e-6) continue;
        if (h < hi - (st.edge_drop_m ?? 0.3)) low = true;
        else if (low && Math.abs(h - hi) < 0.1) { stones = true; break; }
      }
    }
    const stall = (kind) => { this.stalled = true; this.stallKind = kind; this.standSince = null; this.stallSince = this.sim.time; };
    // on top: arrives when everything under the base is high, leaves when everything is low again
    // (so drifting over a side edge of a narrow platform does not count as leaving it)
    const th = st.min_height_m ?? 0.3;
    const onTop = this.onTop ? hi > th : lo > th;
    if (onTop && !this.onTop && !fullyUpright) { stall('top'); this.topAtLadder = this.nearLadderTop(); }
    if (!onTop && this.stalled && this.stallKind === 'top') this.stalled = false;
    // landing: over a flat surface clearly lower than the last flat one, and standing on it (base
    // within stand_height_m + 0.35 m of it; e.g. on stepping stones the scan between the stones sees
    // the lower base under them, which the robot is not standing on)
    const near = this.env.s.base[2] - hi < (st.stand_height_m ?? 0.65) + 0.35;
    if (hi - lo < 0.1 && near) {
      const level = 0.5 * (lo + hi);
      if (this.level != null && level < this.level - (st.land_drop_m ?? 0.3)) stall('land');
      this.level = level;
    }
    // an edge wait ends after edge_wait_s, or at once when stepping stones come into view
    if (this.stalled && this.stallKind === 'edge' && (this.sim.time >= this.edgeUntil || stones)) this.stalled = false;
    // edge: wait edge_wait_s once per drop ahead, after any other stall has ended
    // (edge_wait_s 0: no edge wait)
    const drop = (st.edge_wait_s ?? 0.5) > 0 && hi - lo < 0.1 && near && !stones && hi - ahead > (st.edge_drop_m ?? 0.3);
    if (this.edgeDone) {
      const b = this.env.s.base, e = this.edgeAt;
      if (Math.hypot(b[0] - e[0], b[1] - e[1]) > 0.5 || (this.level != null && Math.abs(this.level - e[2]) > 0.1)) this.edgeDone = false;
    }
    if (drop && !this.edgeDone && !this.stalled) {
      stall('edge'); this.edgeUntil = this.sim.time + (st.edge_wait_s ?? 0.5); this.edgeDone = true;
      this.edgeAt = [this.env.s.base[0], this.env.s.base[1], hi];
    }
    // top_release_s: a stall on top of a ladder platform ends that long after getting on top, while
    // the robot stands up (on top of anything else it ends by standing, below)
    if (this.stalled && this.stallKind === 'top' && this.topAtLadder && st.top_release_s != null &&
        this.sim.time - this.stallSince >= st.top_release_s) this.stalled = false;
    if (this.stalled && this.stallKind !== 'edge') {
      // released once the robot has stood (upright, base high enough) for stand_hold_s without a break
      const standing = fullyUpright && this.env.s.base[2] - hi > (st.stand_height_m ?? 0.65);
      if (!standing) this.standSince = null;
      else if (this.standSince == null) this.standSince = this.sim.time;
      // top_stand_hold_s: the standing time for a stall on top (default stand_hold_s)
      else if (this.sim.time - this.standSince >= ((this.stallKind === 'top' ? st.top_stand_hold_s : null) ?? st.stand_hold_s ?? 0.8)) this.stalled = false;
    }
    this.onTop = onTop;
  }

  // Web demo vault stall (joystick.vault_stall): after the base crosses a vault wall (from one side
  // of it to the other, within its length), once the robot has landed (base more than clear_m past
  // the wall face, the scan under the base flat and the robot on it) the forward / backward command
  // is held at zero until it has stood (upright, base at least stand_height_m above the surface)
  // for stand_hold_s in a row.
  updateVaultStall(fullyUpright) {
    const vc = this.cfg.joystick.vault_stall, z = this.env.s?.scanZ, walls = this.sim.walls;
    if (!vc || vc.enabled === false || !z || !walls?.length || this.state !== 'velocity') {
      this.vaultStalled = false; this.vaultFrom = null; this.wallSide = null; return;
    }
    const b = this.env.s.base, hs = this.cfg.height_scan, nx = this.sim.nx, ny = this.sim.ny;
    let lo = Infinity, hi = -Infinity;
    for (let yi = 0; yi < ny; yi++) {
      if (Math.abs(hs.y_min + yi * hs.resolution) > 0.2 + 1e-6) continue;
      for (let xi = 0; xi < nx; xi++) {
        if (Math.abs(hs.x_min + xi * hs.resolution) > 0.2 + 1e-6) continue;
        const h = z[yi * nx + xi]; lo = Math.min(lo, h); hi = Math.max(hi, h);
      }
    }
    const standH = vc.stand_height_m ?? 0.65;
    // which side of each wall the base is on (only near it); a change of side is a vault
    this.wallSide ??= walls.map(() => 0);
    walls.forEach((w, i) => {
      const dx = b[0] - w.x, dy = b[1] - w.y, d = dx * w.nx + dy * w.ny, l = -dx * w.ny + dy * w.nx;
      if (Math.abs(l) > w.half + 0.3 || Math.abs(d) > 1.5) { this.wallSide[i] = 0; return; }
      const side = Math.sign(d);
      if (this.wallSide[i] && side && side !== this.wallSide[i]) this.vaultFrom = i;
      if (side) this.wallSide[i] = side;
    });
    if (this.vaultFrom != null) {
      const w = walls[this.vaultFrom];
      const d = Math.abs((b[0] - w.x) * w.nx + (b[1] - w.y) * w.ny);
      if (d > w.thick + (vc.clear_m ?? 0.3) && hi - lo < 0.1 && b[2] - hi < standH + 0.35) {
        this.vaultStalled = true; this.vaultFrom = null; this.vaultStandSince = null;
      }
    }
    if (this.vaultStalled) {
      const standing = fullyUpright && b[2] - hi > standH;
      if (!standing) this.vaultStandSince = null;
      else if (this.vaultStandSince == null) this.vaultStandSince = this.sim.time;
      else if (this.sim.time - this.vaultStandSince >= (vc.stand_hold_s ?? 0.5)) this.vaultStalled = false;
    }
  }

  // Web demo dynamic lock (joystick.dynamic_lock): while the robot is in a dynamic move (no foot on
  // anything for more than air_s, or any other part of it touching the scene: climbing, vaulting,
  // a fall) and for release_s after, only forward is allowed: no backward, turn or sideways command.
  // The same applies while there is a drop ahead (drop_ahead): standing on a flat surface (scan
  // under the base, |x|, |y| <= 0.2 m, spread < 0.1 m, base within 1 m of it), the lowest scan point
  // ahead (x 0.3..ahead_m, |y| <= 0.3 m) is more than drop_m below it.
  updateDynamic() {
    const dc = this.cfg.joystick.dynamic_lock, t = this.sim.time;
    if (!dc || dc.enabled === false || this.state !== 'velocity') {
      this.dynamic = this.dropAhead = false; this.feetAt = this.dynamicUntil = null; return;
    }
    const { feet, other } = this.sim.robotContacts();
    if (feet || this.feetAt == null) this.feetAt = t;
    if (other || t - this.feetAt > (dc.air_s ?? 0.1)) this.dynamicUntil = t + (dc.release_s ?? 0.3);
    this.dynamic = this.dynamicUntil != null && t < this.dynamicUntil;
    const da = dc.drop_ahead, z = this.env.s?.scanZ;
    this.dropAhead = false;
    if (!da || da.enabled === false || !z) return;
    const hs = this.cfg.height_scan, nx = this.sim.nx, ny = this.sim.ny;
    let lo = Infinity, hi = -Infinity, ahead = Infinity;
    for (let yi = 0; yi < ny; yi++) {
      const yl = Math.abs(hs.y_min + yi * hs.resolution);
      if (yl > 0.3 + 1e-6) continue;
      for (let xi = 0; xi < nx; xi++) {
        const xl = hs.x_min + xi * hs.resolution, h = z[yi * nx + xi];
        if (xl >= 0.3 - 1e-6 && xl <= (da.ahead_m ?? 0.5) + 1e-6) ahead = Math.min(ahead, h);
        else if (Math.abs(xl) <= 0.2 + 1e-6 && yl <= 0.2 + 1e-6) { lo = Math.min(lo, h); hi = Math.max(hi, h); }
      }
    }
    this.dropAhead = hi - lo < 0.1 && this.env.s.base[2] - hi < 1.0 && hi - ahead > (da.drop_m ?? 0.3);
  }

  // Web demo vault hint (joystick.vault_hint): the robot faces a vault wall (heading within
  // max_angle_deg of square to it) with the near face less than distance_m ahead.
  updateVaultHint() {
    const vh = this.cfg.joystick.vault_hint, walls = this.sim.walls, s = this.env.s;
    this.vaultAhead = false;
    if (!vh || vh.enabled === false || !walls?.length || !s || this.state !== 'velocity' || this.standingUp) return;
    const yaw = this.sim.constructor.eulerYaw(s.quat), fx = Math.cos(yaw), fy = Math.sin(yaw);
    const cosMax = Math.cos((vh.max_angle_deg ?? 30) * Math.PI / 180);
    this.vaultAhead = walls.some((w) => {
      const dx = s.base[0] - w.x, dy = s.base[1] - w.y, d = dx * w.nx + dy * w.ny, l = -dx * w.ny + dy * w.nx;
      const toward = -Math.sign(d) * (fx * w.nx + fy * w.ny);   // heading component toward the wall
      return Math.abs(l) <= w.half && Math.abs(d) - w.thick < (vh.distance_m ?? 1.0) && toward > cosMax;
    });
  }

  // Web demo (joystick.ladder): the ladder the robot is on, if any: its base within
  // before_m ahead of the first rung .. after_m past the top rung, and within the rung half length
  // + side_m sideways. There turning is off and the heading is held square to the rungs.
  onLadder() {
    const lc = this.cfg.joystick.ladder, s = this.env.s;
    if (!lc || lc.enabled === false || !s || !this.sim.ladders) return null;
    for (const L of this.sim.ladders) {
      const dx = s.base[0] - L.x0, dy = s.base[1] - L.y0;
      const a = dx * L.ux + dy * L.uy, l = -dx * L.uy + dy * L.ux;
      if (a >= L.s0 - (lc.before_m ?? 0.8) && a <= L.s1 + (lc.after_m ?? 0.3) && Math.abs(l) <= L.half + (lc.side_m ?? 0.3)) return L;
    }
    return null;
  }

  // the base at the top of a ladder: from its top rung to 1.5 m past it, within the rung half
  // length + 0.5 m sideways
  nearLadderTop() {
    const s = this.env.s;
    return (this.sim.ladders ?? []).some((L) => {
      const dx = s.base[0] - L.x0, dy = s.base[1] - L.y0;
      const a = dx * L.ux + dy * L.uy, l = -dx * L.uy + dy * L.ux;
      return a > L.s1 - 0.3 && a < L.s1 + 1.5 && Math.abs(l) < L.half + 0.5;
    });
  }

  // Web demo (joystick.ladder.hide_rungs_on_top): once the robot stands on a ladder platform (on top,
  // no climb-up stall, base past the top rung), the policy's height scan shows nothing behind the
  // robot lower than the platform: no rungs and no drop to the floor (heightScanObs, flatBehindZ).
  // The drawn scan points are unaffected.
  pastLadderTop() {
    const lc = this.cfg.joystick.ladder, s = this.env.s;
    if (!lc || lc.enabled === false || lc.hide_rungs_on_top === false || !s || !this.sim.ladders) return false;
    if (!this.onTop || (this.stalled && this.stallKind === 'top')) return false;
    return this.sim.ladders.some((L) => {
      const dx = s.base[0] - L.x0, dy = s.base[1] - L.y0;
      const a = dx * L.ux + dy * L.uy, l = -dx * L.uy + dy * L.ux;
      return a > L.s1 && a < L.s1 + 5 && Math.abs(l) < L.half + 1.5;
    });
  }

  // Stick input is ignored until the policy runs and the robot has stood up
  get inputLocked() { return this.state !== 'velocity' || this.standingUp; }

  // Called once before every physics step.
  async beforeStep() {
    const t = this.sim.time, f = this.cfg.fsm;
    // joystick axes are updated at 1 kHz in the controller
    const n = Math.max(1, Math.round(this.sim.dt * this.cfg.joystick.update_hz));
    // Web demo only: no lateral command while a forward/backward or turn command is given.
    // joystick.turn_enabled false: Q / E, the arrows and the right stick send no turn command;
    // neither do they unless the base is fully upright (cos tilt > joystick.turn_min_upright:
    // standing or walking, not lying, getting up or climbing)
    const q = this.env.s?.quat, upMin = this.cfg.joystick.turn_min_upright;
    const fullyUpright = upMin == null || (q != null && 1 - 2 * (q[1] * q[1] + q[2] * q[2]) > upMin);
    const ladder = this.onLadder();
    this.env.ladderYaw = ladder ? ladder.yaw : null;   // heading held square to the rungs
    this.updateDynamic();
    const turnOff = this.cfg.joystick.turn_enabled === false || !fullyUpright || ladder != null || this.dynamic || this.dropAhead;
    this.updateStall(fullyUpright);
    this.updateVaultStall(fullyUpright);
    this.updateVaultHint();
    this.env.flatBehindZ = this.pastLadderTop() ? this.level : null;
    // joystick.lateral_enabled false: A / D and the left stick's sideways axis send nothing
    let user = this.inputLocked ? { lx: 0, ly: 0, rx: 0 } : (turnOff ? { ...this.raw, rx: 0 } : this.raw);
    if (this.cfg.joystick.lateral_enabled === false) user = { ...user, lx: 0 };
    if (this.dynamic || this.dropAhead) user = { lx: 0, ly: Math.max(0, user.ly), rx: 0 };
    const raw = this.stalled || this.vaultStalled ? { ...user, ly: 0 } : user;
    const dropLateral = (r) => ((Math.abs(r.ly) > 0.05 || Math.abs(r.rx) > 0.05) ? { ...r, lx: 0 } : r);
    const stick = dropLateral(raw), shown = dropLateral(user);
    // visJoy: the same stick without the stall, only for drawing the goal
    for (let i = 0; i < n; i++) { this.joy.update(stick); this.visJoy.update(shown); }

    // manual keys (f / v / p) take over from the auto timeline
    const k = this.pendingKey; this.pendingKey = null;
    if (k) {
      this.auto = false; this.resetHoldUntil = null;
      if (k === 'p' && this.state !== 'passive') this.enterPassive();
      else if (k === 'f' && (this.state === 'passive' || this.state === 'velocity' || this.state === 'none')) this.enterFixStand();
      else if (k === 'v' && this.state === 'fixstand') this.enterVelocity();
    }
    if (this.auto) {
      if (this.state === 'none' && t >= f.auto_passive_at) this.enterPassive();
      if (this.state === 'passive' && t >= f.auto_fixstand_at) this.enterFixStand();
      if (this.state === 'fixstand' && this.resetHoldUntil === null && t >= f.auto_velocity_at) this.enterVelocity();
    }
    if (this.state === 'fixstand' && this.resetHoldUntil !== null && t >= this.resetHoldUntil) this.enterVelocity();
    if (this.state === 'velocity') this.updateStandup(t);

    const c = this.sim.cmd;
    if (this.state === 'passive') {
      this.sim.motorState(this.q29, this.dq29);
      c.q.set(this.q29);
    } else if (this.state === 'fixstand') {
      const T = f.fixstand_ts[f.fixstand_ts.length - 1];
      const a = T > 0 ? clamp((t - this.fsT0) / T, 0, 1) : 1;
      for (let i = 0; i < 29; i++) c.q[i] = this.fsQ0[i] * (1 - a) + f.fixstand_q[i] * a;
    } else if (this.state === 'velocity') {
      if (this.policyCountdown <= 0) {
        await this.env.step();
        this.policyCountdown = Math.round(this.cfg.policy.step_dt / this.sim.dt);
      }
      this.policyCountdown--;
      const map = this.env.map;
      for (let i = 0; i < map.length; i++) c.q[map[i]] = this.env.processed[i];
    }
  }
}
