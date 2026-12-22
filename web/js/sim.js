export class Sim {
  constructor(mujoco, cfg) {
    this.mj = mujoco;
    this.cfg = cfg;
    this.model = null;
    this.data = null;
    this.actuatorIds = [];
    this.effortLimits = [];
  }

  load(path) {
    this.model = this.mj.MjModel.from_xml_path(path);
    this.data = new this.mj.MjData(this.model);
    this.dt = this.model.opt.timestep;
    this.freeBody = this.findObject(this.mj.mjtObj.mjOBJ_BODY.value, "pelvis");
    this.rootBody = this.findObject(this.mj.mjtObj.mjOBJ_BODY.value, "torso_link");
    this.rootJoint = this.model.body_jntadr[this.freeBody];
    this.rootQpos = this.model.jnt_qposadr[this.rootJoint];
    this.actuatorIds = this.cfg.action_joints.map((name) => {
      const id = this.findObject(this.mj.mjtObj.mjOBJ_ACTUATOR.value, name, false);
      if (id >= 0) return id;
      const joint = this.findObject(this.mj.mjtObj.mjOBJ_JOINT.value, name);
      for (let actuator = 0; actuator < this.model.nu; actuator++) {
        if (this.model.actuator_trnid[2 * actuator] === joint) return actuator;
      }
      throw new Error(`No actuator found for ${name}`);
    });
    this.effortLimits = this.actuatorIds.map((id) => Math.max(
      Math.abs(this.model.actuator_ctrlrange[2 * id]),
      Math.abs(this.model.actuator_ctrlrange[2 * id + 1]),
    ));
    this.reset();
  }

  findObject(type, name, required = true) {
    const id = this.mj.mj_name2id(this.model, type, name);
    if (required && id < 0) throw new Error(`MuJoCo object not found: ${name}`);
    return id;
  }

  reset() {
    this.mj.mj_resetData(this.model, this.data);
    this.data.qpos.set(this.cfg.initial_qpos);
    this.data.ctrl.fill(0);
    this.mj.mj_forward(this.model, this.data);
  }

  setTorques(action) {
    for (let i = 0; i < this.actuatorIds.length; i++) {
      this.data.ctrl[this.actuatorIds[i]] = action[i];
    }
  }

  step() {
    this.mj.mj_step(this.model, this.data);
  }

  get time() {
    return this.data.time;
  }

  rootPosition() {
    const p = 3 * this.rootBody;
    return [this.data.xpos[p], this.data.xpos[p + 1], this.data.xpos[p + 2]];
  }

  taskState() {
    const root = this.rootPosition();
    const dx = this.cfg.goal[0] - root[0];
    const dy = this.cfg.goal[1] - root[1];
    return {
      root,
      goalDistance: Math.hypot(dx, dy),
      fallen: root[2] < this.cfg.fall_height,
    };
  }

  dispose() {
    if (this.data) this.data.delete();
    if (this.model) this.model.delete();
    this.data = null;
    this.model = null;
  }
}
