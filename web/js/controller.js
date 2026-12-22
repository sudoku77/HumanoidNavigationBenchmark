// ACP-style control loop: Controller.beforeStep() asks an asynchronous policy
// for a new action at policy rate, then holds it for the physics substeps.

class RandomPolicy {
  constructor(cfg) {
    this.state = cfg.seed >>> 0;
    this.fraction = cfg.effort_fraction;
  }

  random() {
    this.state = (1664525 * this.state + 1013904223) >>> 0;
    return this.state / 0x100000000;
  }

  async infer(sim) {
    const action = new Float64Array(sim.effortLimits.length);
    for (let i = 0; i < action.length; i++) {
      action[i] = (2 * this.random() - 1) * sim.effortLimits[i] * this.fraction;
    }
    return action;
  }
}

export class Controller {
  constructor(sim, cfg) {
    this.sim = sim;
    this.cfg = cfg;
    this.policy = new RandomPolicy(cfg.random_policy);
    this.action = new Float64Array(cfg.action_joints.length);
    this.policyCountdown = 0;
    this.controlSteps = 0;
    this.episode = 1;
    this.lastOutcome = "running";
  }

  async beforeStep() {
    if (this.policyCountdown <= 0) {
      this.action = await this.policy.infer(this.sim);
      this.policyCountdown = Math.max(1, Math.round(this.cfg.random_policy.step_dt / this.sim.dt));
    }
    this.policyCountdown--;
    this.sim.setTorques(this.action);
  }

  afterStep() {
    this.controlSteps++;
    if (this.controlSteps % this.cfg.decimation !== 0) return;
    const state = this.sim.taskState();
    let outcome = null;
    if (state.goalDistance < this.cfg.goal_radius) outcome = "goal";
    else if (state.fallen) outcome = "fallen";
    else if (this.sim.time >= this.cfg.episode_length_s) outcome = "timeout";
    if (outcome) this.reset(outcome);
  }

  reset(outcome = "manual") {
    this.lastOutcome = outcome;
    this.episode++;
    this.controlSteps = 0;
    this.policyCountdown = 0;
    this.action.fill(0);
    this.sim.reset();
  }

  dispose() {
    this.action.fill(0);
    this.sim.setTorques(this.action);
  }
}
