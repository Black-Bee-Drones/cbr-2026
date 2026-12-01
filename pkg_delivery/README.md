# pkg_delivery — Phase 2 (Package Transport)

🇧🇷 [Versão em português](README.pt-BR.md)

Autonomous mission for **Phase 2 of the Flying Robots League (CBR 2026)**: pick up the
3 first-aid kits on the Phase 4 roof, deliver each one to an empty base and return to
the takeoff base.

ROS 2 package (`ament_python`) built on **nectar** (drone control, camera, YOLO) and
**YASMIN** (state machine).

> The rules are in `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf` and the
> scoring analysis is in [`../strategy_reasoning.md`](../strategy_reasoning.md).

---

## How to run

### Build

```bash
cd ~/ros2_ws
colcon build --packages-select pkg_delivery --symlink-install
source install/setup.bash
```

### Real drone (Jetson)

Before running, VSLAM must be publishing the pose on
`/visual_slam/tracking/vo_pose_covariance` and the Pixhawk must be reachable at
`udp:127.0.0.1:14551`.

```bash
ros2 run pkg_delivery mangalarga                      # "default" profile
ros2 run pkg_delivery mangalarga --packages-to-deliver 2 --log-detections
ros2 run pkg_delivery mangalarga --help               # all flags and defaults
```

`TAKEOFF` waits for an **Enter** before taking off (`confirm_takeoff`).

### Simulation (ArduPilot SITL + Gazebo)

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Phase 2 arena + vision feeder
nectar-activate && ros2 launch pkg_delivery sitl_gazebo.launch.py

# T3 — mission
nectar-activate && ros2 run pkg_delivery mangalarga --config sitl
```

To regenerate the arena after changing its dimensions:
`python3 simulation/gen_phase2_arena.py`.

### Main flags

Each flag overrides a field of the chosen profile's `Config` (`--config default|sitl`).

| Flag | Field | Purpose |
|---|---|---|
| `--base-1 X Y Z` … `--base-3` | `base_1..3` | Delivery base positions in the takeoff frame (the rules give them in advance). |
| `--packages-to-deliver {1,2,3}` | `packages_to_deliver` | How many kits to deliver before RTL. |
| `--map-alt`, `--lane-length` | `map_altitude`, `map_lane_length` | Altitude and length of the search lane. |
| `--package-surface-height` | `map_package_surface_height_m` | Roof height in the takeoff frame. |
| `--land-altitude` | `landing_altitude` | Height above the target at which the drone calls `land()`. |
| `--conf`, `--search-conf`, `--cross-conf` | `yolo_conf`, `search_conf`, `cross_conf` | Minimum YOLO confidences. |
| `--camera-offset-x/-y` | `camera_offset_x/y` | Camera position relative to the drone's center. |
| `--blind-drop / --no-blind-drop` | `blind_drop` | Deliver using the LiDAR, without the camera (on for the real drone). |
| `--blind-drop-land` | `blind_drop_land` | In the blind drop, land on the base instead of releasing while hovering. |
| `--pwm-aux/-open/-close/-neutral` | `pwm_*` | Gripper channel and PWM values on the Pixhawk. |
| `--log-detections` | `log_detections` | Save frames, detections and the controller CSV per state. |

Abbreviated flags are rejected (`allow_abbrev=False`), and invalid values stop the
program **before** ROS starts.

---

## The mission

```mermaid
stateDiagram-v2
  [*] --> INIT
  INIT --> TAKEOFF
  TAKEOFF --> FIND_PACKAGE
  FIND_PACKAGE --> PICKUP_PACKAGE : package_found
  FIND_PACKAGE --> RTL : lane_end (lane finished)
  PICKUP_PACKAGE --> DELIVER_PACKAGE
  DELIVER_PACKAGE --> FIND_PACKAGE : next_package (resume the lane)
  DELIVER_PACKAGE --> RTL : all delivered
  RTL --> END
  END --> [*]
```

Any `ABORT` in the air goes to `RTL`. A `CANCEL` (Ctrl+C or a failed takeoff) goes
straight to `END`, which lands if the drone is armed, sets the gripper to neutral and
closes the camera.

| State | What it does |
|---|---|
| `INIT` | Creates the drone (MAVLink, vision pose), the camera (C920 or ROS topic) and the gripper (opens it and returns to neutral). Loads the YOLO OBB model and initializes the blackboard. |
| `TAKEOFF` | Saves the current pose as the **takeoff frame** and takes off. Then moves `takeoff_offset_x/y` in BODY and turns to `map_yaw_deg`. |
| `FIND_PACKAGE` | Climbs to `map_altitude` and flies a continuous lane over the Phase 4 roof at a fixed speed. A kit is accepted after `detect_confirm_frames` consecutive frames in the same place. The point where the search stopped is saved so it can resume later. |
| `PICKUP_PACKAGE` | Visual servo over the kit (`approach_and_land`): centers, aligns the yaw with the OBB's long axis, descends and lands. Then closes the gripper and takes off again. |
| `DELIVER_PACKAGE` | Flies to the first free base. With `blind_drop`, descends using the LiDAR and releases while hovering (or lands, with `--blind-drop-land`). Without `blind_drop`, does a visual servo over the base's cross. Then opens the gripper and climbs or takes off again. |
| `RTL` | Climbs to `rtl_height`, runs `drone.rtl(land=False)` and lands with a visual servo over the takeoff base's cross. |
| `END` | Tolerant cleanup: works even if `INIT` stopped halfway. |

### Strategies

- **Delivery bases from the config, not from vision.** The rules give the positions
  in advance, so they live in `Config` (`base_1..3`) and the drone uses a simple
  `move_to` to reach them.
- **Continuous lane search (from `mapping_v2`).** Instead of mapping the roof and
  coming back, the drone flies the lane and stops at the first confirmed kit. After
  each delivery, it returns to the saved point (`resume_point`) and continues. Kits
  already handled are ignored (`duplicate_radius`).
- **A single frame.** Everything (targets, bases, RTL) is in the frame of the
  **first** takeoff. Every re-takeoff restores that frame
  (`navigation/common.py::retakeoff`).
- **One visual servo for three targets.** `approach_and_land` serves the kit
  (pickup), the base's cross (delivery) and the home cross (RTL). The target locks on
  the first detection near the estimate (`lock_radius`) and after that can only move
  `track_radius`. This keeps the drone from chasing false detections, like its own
  legs.
- **Blind drop.** The carried kit blocks the down camera. With `blind_drop`, the
  delivery uses only the VSLAM pose and the LiDAR.
- **Tuning with data.** `--log-detections` saves, per state, the raw frames, the
  frames annotated with the controller overlay, a `telemetry.csv` and a
  `pid_plot.png`. The `Config` comments say which column to look at to tune each
  value.

---

## Layout

```
pkg_delivery/
├── launch/sitl_gazebo.launch.py     # Gazebo + Phase 2 arena (includes the nectar launch)
├── simulation/                      # arena generated by gen_phase2_arena.py
└── pkg_delivery/
    ├── mangalarga.py                # entry point: CLI -> ROS -> state machine
    ├── cli.py                       # flags -> dataclasses.replace(Config)
    ├── config.py                    # Config (real drone) and SITLConfig
    ├── mission_state_machine.py     # transitions (the flow is in the docstring)
    ├── states/
    │   ├── core/                    # initialize, takeoff, rtl, end
    │   ├── find_package.py
    │   ├── pickup_package.py
    │   └── deliver_package.py
    ├── navigation/                  # stateless functions used by the states
    │   ├── frames.py                # all ENU <-> takeoff <-> body rotations
    │   ├── lane_tracker.py          # nectar navigation PID with a fixed vx
    │   ├── approach.py              # approach_and_land (visual servo + landing)
    │   ├── blind_drop.py            # LiDAR descent
    │   └── common.py                # bb_get, hold, retakeoff
    ├── utils/mapping_utils.py       # pixel + pose -> (x, y, z) in the takeoff frame
    ├── detection_log/               # --log-detections (CSV, frames, overlay, plot)
    ├── battery_telemetry/           # voltage publisher/monitor (entry point `bat`)
    ├── approach_test.py             # bench test: PICKUP with motors off (entry point)
    └── ai_model/                    # YOLO OBB weights (classes base, package, cross)
```

### Frames

- **Takeoff**: origin and heading of the first takeoff (on the 0.5 m pad). x forward
  (wall), y left (Phase 4 maze), z up. The floor is at z = -0.5 and the Phase 4 roof
  at z = +1.0.
- **Body**: FLU, which is what `move_velocity` expects.
- **Image**: u right, v down, top of the image = the drone's nose.

### Config profiles

`Config` holds the real drone's values. `SITLConfig` inherits from it and overrides
only what changes in Gazebo, with the reason for each change in a comment. To create a
new profile (for another arena, for example), inherit from `Config` and register the
class in `CONFIG_PROFILES`.

---

## Tests

```bash
cd ~/ros2_ws
colcon test --packages-select pkg_delivery && colcon test-result --verbose
```

The tests are only the standard ament linters (flake8, pep257, copyright). To validate
behavior, use SITL and `approach_test` (a bench test with the motors off: the drone is
moved by hand and the gripper is real).
