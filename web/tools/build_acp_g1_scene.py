"""Replace the exported HNB robot with ACP's public G1-29DoF MuJoCo robot."""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as et
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "01"
ACP = ASSETS / "acp_g1" / "g1_29dof.xml"

# ACP's policy-default G1 pose, indexed by its 29 hardware motor slots.  Wrist
# slots are welded in g1_29dof.xml; only its 23 named actuators receive values.
DEFAULT_Q = {
    "left_hip_pitch": -0.30,
    "left_hip_roll": 0.0,
    "left_hip_yaw": 0.0,
    "left_knee": 0.62,
    "left_ankle_pitch": -0.33,
    "left_ankle_roll": 0.0,
    "right_hip_pitch": -0.30,
    "right_hip_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_knee": 0.62,
    "right_ankle_pitch": -0.33,
    "right_ankle_roll": 0.0,
    "waist_yaw": 0.0,
    "waist_roll": 0.0,
    "waist_pitch": 0.0,
    "left_shoulder_pitch": 0.35,
    "left_shoulder_roll": 0.16,
    "left_shoulder_yaw": 0.0,
    "left_elbow": 0.30,
    "right_shoulder_pitch": 0.35,
    "right_shoulder_roll": -0.16,
    "right_shoulder_yaw": 0.0,
    "right_elbow": 0.30,
}


def main() -> None:
    scene_path = ASSETS / "scene.xml"
    config_path = ASSETS / "config.json"
    config = json.loads(config_path.read_text())
    scene = et.parse(scene_path)
    acp = et.parse(ACP).getroot()
    root = scene.getroot()

    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", "acp_g1/meshes")

    world = root.find("worldbody")
    assert world is not None
    for body in list(world.findall("body")):
        if body.get("name") == "pelvis":
            world.remove(body)

    old_contact = root.find("contact")
    if old_contact is not None:
        root.remove(old_contact)
    old_actuators = root.find("actuator")
    if old_actuators is not None:
        root.remove(old_actuators)

    defaults = acp.find("default")
    assets = root.find("asset")
    acp_assets = acp.find("asset")
    acp_world = acp.find("worldbody")
    acp_actuators = acp.find("actuator")
    assert defaults is not None and assets is not None and acp_assets is not None
    assert acp_world is not None and acp_actuators is not None
    root.insert(2, copy.deepcopy(defaults))
    for mesh in acp_assets:
        assets.append(copy.deepcopy(mesh))

    pelvis = next(body for body in acp_world.findall("body") if body.get("name") == "pelvis")
    pelvis = copy.deepcopy(pelvis)
    pelvis.set("pos", " ".join(str(value) for value in config["start"]))
    pelvis.set("quat", "1 0 0 0")
    world.append(pelvis)
    root.append(copy.deepcopy(acp_actuators))

    et.indent(scene, space="  ")
    scene.write(scene_path, encoding="unicode", xml_declaration=False)

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    qpos = model.qpos0.copy()
    for actuator in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
        joint = model.actuator_trnid[actuator, 0]
        qpos[model.jnt_qposadr[joint]] = DEFAULT_Q[name]
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    config["scene"] = "scene.xml"
    config["files"] = [
        "scene.xml",
        *sorted(f"acp_g1/meshes/{p.name}" for p in (ASSETS / "acp_g1" / "meshes").iterdir()),
    ]
    config["robot_model"] = "ACP g1_29dof.xml (23 actuators)"
    config["action_joints"] = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    config["initial_qpos"] = qpos.tolist()
    config["start"] = data.xpos[torso].tolist()
    config["goal_marker_z"] = 0.03
    config["random_policy"] = {"seed": 42, "step_dt": 0.02, "effort_fraction": 0.05}
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote ACP G1 scene: nq={model.nq}, nv={model.nv}, nu={model.nu}")


if __name__ == "__main__":
    main()
