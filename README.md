# VNR-WH1 · MuJoCo simulation

[Tiếng Việt](#tiếng-việt) · [Model](vnr_wh1/vnr_wh1.xml) · [Shelf scene](vnr_wh1/scenes/default.xml)

Try a six-second simulation of a wheeled humanoid with two OpenArm arms. Drive forward and back, bend both elbows, open the fingers and return to rest. The demo reports measured values. The box and shelf are scene objects for exploration. This demo does not pick up the box.

## First run on Linux

Use Python 3.11 with venv. The headless path works without a screen, account or GPU.

```bash
git clone https://github.com/VnRobo/vnrobo-robot-models
cd vnrobo-robot-models
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "mujoco==4.1.0"
python examples/view_model.py --scene --headless
```

Watch the **Y** column. In a reference run the base moved about 8 mm along +Y, then returned near zero. The left finger travelled about 39 mm as the elbow bent. Finger travel measures a single sliding joint. It is not the total jaw opening.

## Explore with a display

```bash
python examples/view_model.py --scene --demo
python examples/view_model.py --scene
python examples/view_model.py
```

The first command plays once and exits. The second leaves the viewer open with the shelf and box. The third opens just the robot. Keep the directory structure intact so the scene can resolve its meshes.

## What the model includes

| Part | MJCF names | Controls |
| --- | --- | ---: |
| Base | `wheel_f`, `wheel_bl`, `wheel_br` | 3 wheel velocities |
| Arms | `l_j1` through `l_j7`, `r_j1` through `r_j7` | 14 joint positions |
| Grippers | `l_grip`, `r_grip` | 2 positions, each coupling two fingers |

The v1.1 MJCF has **19 actuators** and a simulated mass of about 55.26 kg without the scene objects. The `imu` and `head_cam` sites mark mounting locations. There is no camera stream, IMU measurement or pan/tilt actuator. This repository contains the WH1 simulation and OpenArm meshes. The motion example is for simulation only.

## Tiếng Việt

Chạy khối lệnh ở [phần cài đặt](#first-run-on-linux) với Python 3.11. Dùng `--scene --headless` nếu máy không có màn hình. Để xem chuyển động trong cửa sổ MuJoCo, thay `--headless` bằng `--demo`.

- Giây 2 và 4, so sánh vị trí Y khi đế tiến rồi lùi. Đơn vị là milimét.
- Giây 5, quan sát góc khuỷu tay trái và hành trình của một ngón kẹp. Giây 6, kiểm tra hai giá trị khi tay hạ xuống và kẹp đóng lại.
- Hộp và kệ dùng để quan sát cảnh. Bài này chưa thực hiện thao tác gắp. Giữ nguyên cấu trúc thư mục để MuJoCo tìm được các tệp hình học.

## Check the simulation

```bash
python examples/test_joints.py
python examples/visual_test.py
```

The first command checks scene loading, motion in both directions, elbow tracking and both fingers on each hand. The second checks geometry, placement and contacts at rest. Both run without a graphical display.

## Continue learning · Học tiếp

- [Try a G1 run in your browser](https://app.vnrobo.com/en/lab-preview) · [Xem bài G1 trên trình duyệt](https://app.vnrobo.com/lab-preview). G1 is a separate bipedal model.
- [Train a simulated Go2, G1 or H1](https://github.com/VnRobo/rl-robotics-starter).
- [Try Fleet locally with Python or ROS 2](https://github.com/VnRobo/vnrobo-agent/blob/main/TRIAL.md) · [Thử Fleet trên máy](https://github.com/VnRobo/vnrobo-agent/blob/main/TRIAL.md#python). This repository sends no telemetry.

[License](LICENSE)
