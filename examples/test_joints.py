"""Run headless motion and scene checks with python examples/test_joints.py."""
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from view_model import FORWARD, WHEELS, demo

ROOT = Path(__file__).resolve().parents[1] / "vnr_wh1"
SIDES = (("l", "left"), ("r", "right"))


def advance(model, data, steps):
    start = data.time
    mujoco.mj_step(model, data, nstep=steps)
    assert np.isclose(data.time, start + steps * model.opt.timestep), "Unexpected simulation reset"
    assert not data.warning.number.any(), f"MuJoCo warnings: {data.warning.number}"
    for state in (data.qpos, data.qvel, data.qacc):
        assert np.isfinite(state).all(), "Non-finite simulation state"
    assert data.joint("root").qpos[2] > 0.05, "Base fell through the floor"


def check_arms(model, data):
    mujoco.mj_resetData(model, data)
    for short, side in SIDES:
        for number in range(1, 8):
            actuator = model.actuator(f"{short}_j{number}")
            assert actuator.trnid[0] == model.joint(f"openarm_{side}_joint{number}").id
        data.actuator(f"{short}_j4").ctrl[0] = 1.0
    advance(model, data, 500)
    angles = [data.joint(f"openarm_{side}_joint4").qpos[0] for _, side in SIDES]
    np.testing.assert_allclose(angles, 1.0, atol=0.1)
    print(f"[PASS] Elbows (rad): {np.round(angles, 3)}")


def check_wheels(model, data):
    # Project the desired direction onto each wheel's rolling direction.
    # Equal positive speeds drive this model diagonally, not along +Y.
    for sign in (1, -1):
        mujoco.mj_resetData(model, data)
        start = data.joint("root").qpos[:2].copy()
        speeds = sign * np.array(FORWARD)
        for name, speed in zip(WHEELS, speeds):
            data.actuator(name).ctrl[0] = speed
        advance(model, data, 1000)
        dx, dy = data.joint("root").qpos[:2] - start
        angles = np.array([data.joint(name).qpos[0] for name in WHEELS])
        assert np.all(angles * np.sign(speeds) > 0.01), f"Wheel angles: {angles}"
        assert sign * dy > 0.001 and abs(dx) < abs(dy), (dx, dy)
        print(f"[PASS] Base displacement (mm): x={1000*dx:.2f}, y={1000*dy:.2f}")


def check_grippers(model, data):
    mujoco.mj_resetData(model, data)
    for target in (0.04, 0.0):
        for short, _ in SIDES:
            data.actuator(f"{short}_grip").ctrl[0] = target
        advance(model, data, 500)
        for _, side in SIDES:
            fingers = [data.joint(f"openarm_{side}_finger_joint{i}").qpos[0] for i in (1, 2)]
            np.testing.assert_allclose(fingers, target, atol=0.001, err_msg=side)
            print(f"[PASS] {side} fingers (mm): {np.round(np.array(fingers) * 1000, 2)}")


def check_robot():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "vnr_wh1.xml"))
    data = mujoco.MjData(model)
    assert model.nu == 19
    print(f"MuJoCo {mujoco.__version__}: {model.nu} actuators, {mujoco.mj_getTotalmass(model):.2f} kg")
    check_arms(model, data)
    check_wheels(model, data)
    check_grippers(model, data)


def check_scene():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "scenes/default.xml"))
    data = mujoco.MjData(model)
    demo(model, data)
    assert np.isclose(data.time, 6.0), "Demo ended early"
    assert np.linalg.norm(data.joint("root").qpos[:2]) < 0.001, "Unexpected drift during demo"
    height = data.body("target_box").xpos[2]
    assert np.isclose(height, 0.04, atol=0.001), height
    print(f"[PASS] Scene loaded, box settled at z={height:.4f} m")


if __name__ == "__main__":
    # Release the first scene's mesh compiler memory before loading the other.
    if sys.argv[1:] == ["--scene-only"]:
        check_scene()
    else:
        subprocess.run([sys.executable, __file__, "--scene-only"], check=True)
        check_robot()
