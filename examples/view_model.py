"""Explore VNR-WH1 interactively or replay the same short demo without a display."""
import argparse
from pathlib import Path
import threading
import time

import mujoco

ROOT = Path(__file__).resolve().parents[1] / "vnr_wh1"
WHEELS = ("wheel_f", "wheel_bl", "wheel_br")
FORWARD = (-5.0, 2.5, -2.5)


def demo(model, data, viewer=None):
    """Run a six-second experiment, showing measured positions after each phase."""
    phases = (
        ("Drive +Y", 2, 1, 0.0),
        ("Drive -Y", 2, -1, 0.0),
        ("Bend elbows and open", 1, 0, 1.0),
        ("Lower arms and close", 1, 0, 0.0),
    )
    mujoco.mj_resetData(model, data)
    dt = model.opt.timestep
    per_frame = max(1, round(1 / (60 * dt)))
    previous = 0.0
    for label, seconds, direction, target in phases:
        for name, speed in zip(WHEELS, FORWARD):
            data.actuator(name).ctrl[0] = speed * direction
        # Ramp both arms over 0.7 s. A step change in the elbow target
        # transfers enough momentum to move the base even with idle wheels.
        start = time.monotonic()
        steps = round(seconds / dt)
        for i in range(steps):
            fraction = min(1.0, i * dt / 0.7)
            position = previous + fraction * (target - previous)
            for arm in ("l", "r"):
                data.actuator(arm + "_j4").ctrl[0] = position
                data.actuator(arm + "_grip").ctrl[0] = 0.04 * position
            mujoco.mj_step(model, data)
            if data.warning.number.any():
                raise RuntimeError(f"MuJoCo warning during {label}: {data.warning.number}")
            if viewer is not None and ((i + 1) % per_frame == 0 or i + 1 == steps):
                if not viewer.is_running():
                    return
                viewer.sync()
                time.sleep(max(0.0, start + (i + 1) * dt - time.monotonic()))
        previous = target
        y = data.joint("root").qpos[1]
        elbow = data.joint("openarm_left_joint4").qpos[0]
        finger = data.joint("openarm_left_finger_joint1").qpos[0]
        print(f"{data.time:.1f}s  {label:<22} Y={y*1000:+.2f} mm  "
              f"left elbow={elbow:.2f} rad  left finger={finger*1000:.2f} mm", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", action="store_true", help="Include the shelf and target box")
    parser.add_argument("--demo", action="store_true", help="Play a short demo once, then exit")
    parser.add_argument("--headless", action="store_true", help="Run the demo without a window")
    args = parser.parse_args()
    xml = ROOT / ("scenes/default.xml" if args.scene else "vnr_wh1.xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    print(f"VNR-WH1: nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}")
    if args.headless:
        demo(model, data)
        return

    from mujoco import viewer as mj_viewer

    # launch_passive starts a daemon on Linux. close() only requests exit.
    # Let its render loop destroy the GL context before Python shuts down.
    existing = set(threading.enumerate())
    with mj_viewer.launch_passive(model, data) as viewer:
        started = set(threading.enumerate()) - existing
        if args.demo:
            demo(model, data, viewer)
        else:
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
    for thread in started:
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
