# mapping — Phase 1 (Localization and Mapping)

🇧🇷 [Versão em português](README.pt-BR.md)

Autonomous mission for **Phase 1 of the Flying Robots League (CBR 2026)**: explore the
8×8 m arena, find the bases, land once on each one and return to the takeoff base.

ROS 2 package (`ament_python`) built on **nectar** (drone control, camera, YOLO) and
**YASMIN** (state machine).

The package holds two implementations of the mission:

| Module | Search strategy | Status |
|---|---|---|
| `mapping/` | **Continuous search**: flies the lanes without stopping and detects while moving. | **Used at the competition.** |
| `mapping_v2/` | **Waypoint grid**: stops at each grid point, takes a photo and runs the detection. | Earlier version, kept for reference. |

> The rules are in `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`.

---

## How to run

### Build

```bash
cd ~/ros2_ws
colcon build --packages-select mapping --symlink-install
source install/setup.bash
```

### Real drone (Jetson)

Before running, VSLAM must be publishing the pose on
`/visual_slam/tracking/vo_pose_covariance`, the Pixhawk must be reachable at
`udp:127.0.0.1:14551` and the down camera (C920) and the LiDAR must be connected.

```bash
nectar-activate
ros2 run mapping mangalarga          # competition version (continuous search)
python3 -m mapping_v2.mangalarga     # grid version
```

`TAKEOFF` does **not** wait for a confirmation: the drone takes off as soon as
`INITIALIZE` finishes.

The entry point always loads the `default` profile of `config.py`. To change a value,
edit `Config`; to run another profile, change the key in `mangalarga.py`
(`CONFIG_PROFILES["default"]`).

### Simulation (ArduPilot SITL + Gazebo)

ArduPilot opens SERIAL1 (`5762`) only after something connects to SERIAL0 (`5760`).
The Gazebo launch starts the vision feeder on `5760` and the mission uses `5762`.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Gazebo arena + vision feeder (needs nectar-activate)
nectar-activate && ros2 launch mapping sitl_gazebo.launch.py

# T3 — mission (with the "sitl" profile selected in mangalarga.py)
nectar-activate && ros2 run mapping mangalarga
```

To regenerate the arena: `python3 simulation/gen_cbr_arena.py` (details in
`simulation/README.md`).

### Main config fields

| Field | Purpose |
|---|---|
| `bases` | Bases to visit, counting the takeoff base (it starts as visited). |
| `search_area_width/height`, `grid_spacing`, `grid_start_offset` | Size, spacing and origin of the search area in the takeoff frame. |
| `search_alt`, `search_speed` | Search altitude and lane speed (continuous search). |
| `center_alt`, `center_threshold_px`, `centering_vel_min/max` | Centering over a base before landing. |
| `duplicate_radius` | A detection closer than this to a visited base is ignored. |
| `yolo_conf`, `detect_confirm_frames` | Minimum confidence and frames needed to accept a base. |
| `expect_lidar`, `lidar_filter`, `lidar_hold_max` | LiDAR altitude and the filter for elevated bases. |
| `land_wait_time` | Time on the ground at each base before taking off again. |
| `save_debug_frames` | Save raw and annotated frames of each detection. |

---

## The mission (`mapping/`, continuous search)

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> SEARCH_CONTINUOUS
  SEARCH_CONTINUOUS --> CENTER_ON_DETECTION : DETECTION_FOUND
  SEARCH_CONTINUOUS --> RETURN_TO_LAUNCH : ALL_COMPLETE
  CENTER_ON_DETECTION --> LAND_AND_WAIT
  CENTER_ON_DETECTION --> RETURN_TO_RESUME : ABORT (lost the base)
  LAND_AND_WAIT --> TAKEOFF_AFTER_LANDING
  TAKEOFF_AFTER_LANDING --> RETURN_TO_RESUME
  RETURN_TO_RESUME --> SEARCH_CONTINUOUS
  RETURN_TO_RESUME --> RETURN_TO_LAUNCH : ALL_COMPLETE
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

Any `ABORT` in the air goes to `RETURN_TO_LAUNCH`, except in `CENTER_ON_DETECTION`:
losing the base there sends the drone back to the search. An `ABORT` in `INITIALIZE`
or `TAKEOFF` goes straight to `END`.

| State | What it does |
|---|---|
| `INITIALIZE` | Creates the drone (MAVLink, vision pose), the camera, the YOLO detector and the PID controllers. Seeds the takeoff base as visited. |
| `TAKEOFF` | Takes off (up to `takeoff_max_retries` attempts). On the first takeoff, saves the **takeoff frame** and builds the search grid. |
| `SEARCH_CONTINUOUS` | Flies the lanes at `search_alt` and `search_speed`, running YOLO on every frame. A base is accepted after `detect_confirm_frames` frames and if it is not a duplicate. |
| `CENTER_ON_DETECTION` | Visual servo over the base in two phases: centers at `center_alt`, then descends while correcting XY. |
| `LAND_AND_WAIT` | Lands, waits `land_wait_time` and records the base as visited. |
| `TAKEOFF_AFTER_LANDING` | Takes off again from the base and restores the takeoff frame saved on the first takeoff. |
| `RETURN_TO_RESUME` | Flies back to the point where the search stopped and resumes the lane. |
| `RETURN_TO_LAUNCH` | `drone.rtl(land=False)` at `search_alt`, then a precision landing over the takeoff base (slightly away from the wall so VSLAM does not get confused). |
| `END` | Cleanup: lands if needed and closes the camera. |

### Strategies

- **Detection while flying.** The drone does not stop to look: the lane tracker keeps
  a fixed forward speed and uses the nectar PID only to correct the other axes.
  This covers the arena much faster than stopping at each point.
- **Resume point.** After landing on a base, the drone returns to where the search
  stopped instead of restarting the lane.
- **A single frame.** Everything (waypoints, bases, resume point) is in the frame of
  the **first** takeoff. nectar's `takeoff()` resets the takeoff position to the
  current spot, so every re-takeoff restores the saved one.
- **Duplicate filter.** Each detection is projected to the takeoff frame
  (`pixel_to_takeoff`) and ignored if it is within `duplicate_radius` of a visited base.
- **LiDAR filter for elevated bases.** When the drone flies over a raised base or the
  Phase 4 roof, the LiDAR reading jumps. `GroundReference` detects the step and holds
  the altitude reference instead of climbing.
- **Two-phase centering.** First center at a safe altitude, then descend while still
  correcting XY, so the landing stays on the base.

### `mapping_v2/` (waypoint grid)

Same states for takeoff, centering, landing and RTL, but the search is split into
`NAVIGATE_TO_WAYPOINT` → `CAPTURE_AND_DETECT`: the drone flies a boustrophedon grid
(~5×5 m, 1.25 m spacing, `search_alt` 2.4 m), stops at each waypoint, confirms the
detection over several frames and only then goes to `CENTER_ON_DETECTION`. It is
simpler and more predictable, but slower than the continuous search.

---

## Layout

```
mapping/
├── launch/                    # mangalarga, simulation and sitl_gazebo launches
├── simulation/                # Gazebo arena (gen_cbr_arena.py)
├── share/models/best.pt       # YOLO weights (class "base")
├── scripts/                   # mangalarga and frames_to_video wrappers
├── mapping/                   # competition version (continuous search)
│   ├── mangalarga.py          # entry point: ROS -> state machine
│   ├── config.py              # Config (real drone) and SITLConfig
│   ├── custom_types.py
│   ├── states/
│   │   ├── basic_states.py    # Initialize, Takeoff, ReturnToLaunch, End
│   │   ├── navigation_states.py  # SearchContinuous, ReturnToResume
│   │   └── detection_states.py   # CenterOnDetection, LandAndWait
│   ├── utils/
│   │   ├── lane_tracker.py    # LaneTracker and GroundReference (LiDAR filter)
│   │   ├── search_path.py     # lanes of the search area
│   │   ├── grid.py            # search grid
│   │   ├── vision.py          # pixel <-> takeoff frame <-> world
│   │   ├── detection_functions.py  # confirmation and duplicate filter
│   │   └── debug_frames.py, overlay.py, frame_sink.py, video_export.py
│   ├── scripts/               # frame_saver, frames_to_video
│   └── battery_telemetry/     # voltage publisher and monitor
└── mapping_v2/                # grid version (same structure)
```

### Frames

- **Takeoff**: origin and heading of the first takeoff. The search lanes are parallel
  to its x axis. `takeoff_to_world` converts a point to nectar's `LocalTarget`.
- **Body**: FLU, which is what `move_velocity` expects.
- **Image**: u right, v down. `image_to_body_x/y_sign` maps the image axes to the body
  axes (`SITLConfig` flips x).
- **Altitude** comes from vision. The LiDAR goes through `GroundReference`, which
  holds the reference when the reading jumps by more than `lidar_filter`.

### Config profiles

`Config` holds the real drone's values (Jetson, C920, LiDAR, MAVLink at
`udp:127.0.0.1:14551`). `SITLConfig` inherits from it and overrides only what changes
in Gazebo: the connection (`tcp:127.0.0.1:5762`), the camera topic and FOV, no LiDAR,
the centering gains and thresholds, a flipped `image_to_body_x_sign` and lighter frame
saving. Each override has its reason in a comment.

Both are registered in `CONFIG_PROFILES`. There is no `--config` flag:
`mangalarga.py` always loads the `"default"` key, so to fly SITL, point that line to
`"sitl"`.
