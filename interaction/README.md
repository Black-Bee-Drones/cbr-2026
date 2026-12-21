# interaction — Phase 3: Human Interaction

🇧🇷 [Versão em português](README.pt-BR.md)

Black Bee Drones' mission for **Phase 3 of the Flying Robots League (RoboCup Brazil / CBR 2026)**.
The drone flies to the operator standing at the centre of the arena, recognizes them, and from
then on **moves only by the operator's hand gestures**: it lands on the bases the operator
guides it to, and flies home autonomously when the operator asks.

It is a ROS 2 package (`ament_python`) built on:

- **nectar** — Black Bee's SDK for drone control (MAVLink), cameras and simulation;
- **YASMIN** — the state machine that runs the mission;
- **RF-DETR Nano** (hand detector) + **ViT-Small** (hand-pose classifier), running on
  **TensorRT** with onnxruntime as the fallback.

> Rules: [`../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`](../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf), section *FASE 3 – Interação Humano-Enxame*.

**Contents:** [The task](#the-task) · [How it works](#how-it-works) · [Hardware](#hardware) ·
[Quick start](#quick-start) · [The mission](#the-mission) · [Gestures](#gestures) ·
[Configuration](#configuration) · [Outputs and logs](#outputs-and-logs) · [Tests](#tests) ·
[Troubleshooting](#troubleshooting) · [Code layout](#code-layout)

---

## The task

What the rules ask for, and how this package answers each point:

| Rule (Phase 3) | How we handle it |
|---|---|
| Operator stands at the centre X; drone takes off **on a command from the team computer**. | `TAKEOFF` waits for **Enter** in the terminal. |
| On a second command, the drone **approaches the operator autonomously**. | `APPROACH_OPERATOR` waits for another **Enter**, then flies to a fixed point from the config. |
| **Human tracking (detect and follow) is forbidden.** | The approach point is fixed; detections never steer the drone. |
| The drone must **detect and recognize the operator** and show it in the terminal, or the attempt scores zero. | `RECOGNIZE_OPERATOR` prints `OPERADOR RECONHECIDO` with both hands' poses and positions. |
| Every movement must come from the operator's gestures; **command names are printed for the judge**. | `GESTURE_CONTROL` prints `>>> COMANDO: <NAME>` for every confirmed gesture. |
| Land on all 6 bases (or 3 per drone with two drones). Base markers are hidden. | `POUSAR` gesture lands where the operator put the drone, then it takes off again by itself. |
| Return home **autonomously** after ≥ 1 base → score ×2. | `RETORNAR` gesture triggers an autonomous return and landing on the pad. |

Scoring reminders: 20 pts per new base, −5 per repeated base (−10 if the other drone already
landed there), ×2 for the autonomous return, maximum 480. Landing outside a base ends the attempt.
Drones ≤ 330 mm with propeller guards. 3 attempts in 30 min, up to 15 min each.

---

## How it works

Each camera frame goes through this pipeline:

```mermaid
flowchart LR
  A[Camera frame<br/>640×480] --> B[RF-DETR Nano<br/>find the 2 hands]
  B --> C[Square crop<br/>of each hand]
  C --> D[ViT-Small<br/>pose of each hand<br/>both in one batch]
  D --> E[Pose pair<br/>left, right → gesture]
  E --> F[Debouncer<br/>gesture held long enough?]
  F --> G[Velocity in the<br/>camera frame]
  G --> H[Rotate to the<br/>drone body frame]
  H --> I[Height limits]
  I --> J[drone.move_velocity]
```

1. **Detect.** RF-DETR finds the operator's hands (gloved) in the image. The two best ones are
   kept and sorted left-to-right *in the image*.
2. **Classify.** Each hand is cropped and labelled with one of four poses:
   `aberta` (open), `fechada` (fist), `indicador` (index finger up), `l` (L shape).
3. **Combine.** The ordered pair *(image-left pose, image-right pose)* is looked up in the
   gesture table from [`models/classes.json`](models/classes.json). Unknown pairs, only one hand,
   or low confidence → no gesture → the drone hovers.
4. **Confirm.** A gesture must be held for 0.3 s (1 s for land / return) before it becomes a
   command. Stopping is always immediate.
5. **Move.** The command becomes a velocity in the **camera's** frame (e.g. FRENTE = towards the
   operator). It's rotated into the drone's body frame according to where the camera is mounted,
   clipped by the height limits, and sent to the flight controller.

With TensorRT the two models take about 32 ms per frame on an RTX 3050 laptop.

---

## Hardware

| Part | Role |
|---|---|
| **Jetson** (JetPack 6) | Runs the mission, VSLAM and the gesture models. |
| **Pixhawk** (ArduPilot) | Flight controller, reached over MAVLink at `udp:127.0.0.1:14551`. |
| **Intel RealSense D435i** | Looks **forward**, used only by cuVSLAM for the drone's pose (`/visual_slam/tracking/vo_pose_covariance`). |
| **Logitech C920** | Mounted **facing left**; sees the operator. |
| **LiDAR** (downward) | Height above whatever is underneath, used to stop `DESCER` before touching anything. |

Why the camera looks sideways: if the operator walked in front of the D435i, they would disturb
VSLAM. With the C920 on the left side, the drone turns 90° right during the approach so the
operator ends up on its left, in the C920's view, while the D435i keeps looking at the static
arena. `--realsense` is a fallback that uses the D435i for the gestures too.

---

## Quick start

### 1. Build

Inside the nectar-sdk environment, where `torch`, `opencv` and `tensorrt`/`onnxruntime` live in
the venv:

```bash
cd ~/ros2_ws
nectar-activate && python3 -m colcon build --packages-select interaction --symlink-install
source install/setup.bash
```

> ⚠️ The venv's setuptools **copies** the Python files into `install/` even with
> `--symlink-install`. **Rebuild after every code change**, or you'll run the old code.

### 2. Get the models

The ONNX models are **not in git** (the detector is bigger than GitHub's 100 MB limit). Copy them
from the team's `jetson-test/modelos_onnx` folder into `models/`:

```bash
cp ~/blackbee/jetson-test/modelos_onnx/* ~/blackbee/src/cbr-2026/interaction/models/                # laptop
rsync -a ~/blackbee/jetson-test/modelos_onnx/ jetson@<ip>:~/ros2_ws/src/cbr-2026/interaction/models/  # Jetson
```

| File | What it is |
|---|---|
| `rfdetr_nano_512.onnx` | Hand detector, 512×512 input. |
| `vit_gestos_224.onnx` | Pose classifier, ViT-Small 224 px (**default**). |
| `mobilenetv4_gestos_128.onnx` | Lighter pose classifier, MobileNetV4 128 px (`--classifier mobilenet`). |
| `classes.json` | Class order, crop settings and the gesture table (**in git**). |

The models are always read from `src/…/interaction/models`, never from `install/`. On the first
run on a machine, TensorRT engines are built (seconds on the laptop, **several minutes on the
Jetson**) and cached next to the ONNX files. Engines only work on the GPU + TensorRT version that
built them: never copy them between machines. Delete one to force a rebuild.

### 3. Try the gestures without a drone

This is the best way to learn the gestures. It uses the same recognizer, debouncer and velocity
mapping as the mission, and prints the command and body velocity that would be sent:

```bash
ros2 run interaction gesture_test --camera webcam:0 --show   # laptop webcam, OpenCV window (q quits)
ros2 run interaction gesture_test --show                     # C920
ros2 run interaction gesture_test --save                     # save raw/ + annotated/ photos to logs/
```

### 4. Simulation (ArduPilot SITL + Gazebo + your webcam)

Gazebo has no operator, so **you** are the operator: stand in front of your laptop webcam as if
it were the drone's left C920. `FRENTE` then moves the simulated drone towards the arena centre,
just like on the real drone.

```bash
# T1 — start SITL (inside nectar-sdk)
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Gazebo with the CBR arena + vision feeder
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py

# T3 — the mission (sitl profile: webcam:0, no Enter confirmations)
nectar-activate && ros2 launch interaction simulation.launch.py

# T4 — optional image viewer
ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
```

- Different webcam: `ros2 launch interaction simulation.launch.py webcam:=true webcam_index:=2`
  (uses `/dev/video2`).
- Running everything in Docker: [`scripts/sim_docker.sh`](scripts/sim_docker.sh) `up` / `shell` /
  `down` starts the `blackbee/nectar-sim:jazzy` container with the webcam, GPU and display passed
  through, and builds the package.
- To change the arena, edit and run `python3 simulation/gen_cbr_arena.py`
  (see [`simulation/README.md`](simulation/README.md)).

### 5. Real drone (Jetson)

Checklist before running:

- [ ] VSLAM is publishing on `/visual_slam/tracking/vo_pose_covariance`.
- [ ] The Pixhawk is reachable at `udp:127.0.0.1:14551`.
- [ ] The C920 is mounted **facing left**.
- [ ] The drone is on the takeoff pad **facing north**.
- [ ] `approach_left` matches this arena (it depends on where the pad is relative to the centre X
      and the Phase 4 maze).

```bash
ros2 launch interaction interaction.launch.py                          # default profile
ros2 launch interaction interaction.launch.py bases:=3                 # two-drone mode
ros2 launch interaction interaction.launch.py approach_left:=2.8 approach_height:=2.0
ros2 launch interaction interaction.launch.py realsense:=true          # gestures from the D435i
ros2 run interaction sm_interaction --help                             # all flags
```

The terminal will ask for **Enter** twice: once to take off (`ENTER para decolar`) and once to
start the approach (`ENTER para iniciar a tarefa`). These are the two "team computer" commands
from the rules. `confirm:=false` skips both. **Ctrl+C lands the drone.**

---

## The mission

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> APPROACH_OPERATOR
  APPROACH_OPERATOR --> RECOGNIZE_OPERATOR
  RECOGNIZE_OPERATOR --> GESTURE_CONTROL
  GESTURE_CONTROL --> GESTURE_CONTROL : POUSAR (land, wait 3 s, take off)
  GESTURE_CONTROL --> RETURN_TO_LAUNCH : RETORNAR gesture
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

If something fails on the ground (`INITIALIZE`, `TAKEOFF`) the mission goes straight to `END`.
If something fails in the air, it goes to `RETURN_TO_LAUNCH`. `END` always lands the drone if it
is still armed.

| State | What it does |
|---|---|
| `INITIALIZE` | Connects to the drone, opens the camera, loads the models (building TensorRT engines on the first run) and sets up image saving/publishing. |
| `TAKEOFF` | Waits for Enter, then takes off to `takeoff_altitude` (1.0 m). The position and heading of this **first** takeoff become the reference frame for the whole mission. |
| `APPROACH_OPERATOR` | Waits for Enter, then: (1) climbs to `approach_height` (1.7 m), using the vision pose because the LiDAR would see the maze roof; (2) turns `approach_yaw` (−90°, i.e. right); (3) slides `approach_left` (3.0 m) to the right, over the Phase 4 maze. The operator is now on the drone's left, in the C920's view. |
| `RECOGNIZE_OPERATOR` | Hovers until two valid hands are seen for 10 frames in a row, then prints `OPERADOR RECONHECIDO` with poses, confidences and pixel positions. Gives up after 60 s. |
| `GESTURE_CONTROL` | Follows the operator's gestures (see below). `POUSAR` lands, counts a base, waits `ground_time` (3 s) so the judge sees the touch, and takes off again by itself. Only `RETORNAR` leaves this state. |
| `RETURN_TO_LAUNCH` | Flies back to the takeoff pad at the current altitude and lands. |
| `END` | Lands if still armed, closes camera/models/logs, prints the position of every landing. |

Reaching `bases` landings does **not** end the mission by itself: the drone takes off again and
waits for the operator's `RETORNAR`.

---

## Gestures

A gesture is a pair of poses: **(hand on the image's left, hand on the image's right)**. The image
is not mirrored, so when the operator faces the camera, the image-left hand is the operator's
**right** hand.

Poses: `aberta` = open hand · `fechada` = fist · `indicador` = index finger · `l` = L shape.

| Image-left | Image-right | Command | Drone moves (camera frame) |
|---|---|---|---|
| aberta | aberta | **PARAR** | hover (immediate) |
| indicador | indicador | **SUBIR** | up |
| fechada | fechada | **DESCER** | down |
| aberta | fechada | **ESQUERDA** | to the camera's left (operator's right) |
| fechada | aberta | **DIREITA** | to the camera's right (operator's left) |
| `l` + fechada, either order | | **FRENTE** | towards the operator |
| `l` + aberta, either order | | **TRAS** | away from the operator |
| fechada | indicador | **GIRAR HORARIO** | yaw clockwise |
| indicador | fechada | **GIRAR ANTI-HORARIO** | yaw counter-clockwise |
| l | l | **POUSAR** | land, count a base, take off again — hold **1 s** |
| `l` + indicador, either order | | **RETORNAR** | autonomous return home — hold **1 s** |

Rules of thumb:

- Movement gestures must be held **0.3 s** (`continuous_hold`). `POUSAR` and `RETORNAR` need
  **1 s** (`single_hold`), because a wrong one costs the attempt, and fire only once per hold.
- **Anything unclear hovers:** only one hand visible, a pose with confidence below 0.5, or a pair
  that isn't in the table.
- Speeds: 0.2 m/s for translations, 0.3 rad/s for yaw.
- Safety limits: `SUBIR` stops at `max_height` (2.8 m above the takeoff surface); `DESCER` stops
  at `min_agl` (0.5 m above whatever is underneath, measured by the LiDAR).
- While in `GESTURE_CONTROL`, the terminal prints this table as a cheat sheet.

To change the gestures, edit the `gestos` block in `models/classes.json` (same file for both
classifiers) and run the tests.

---

## Configuration

All parameters live in [`interaction/config.py`](interaction/config.py) as two profiles:

- **`default`** (`Config`) — the real drone.
- **`sitl`** (`SITLConfig`) — inherits `default` and changes only what is different in Gazebo:
  MAVLink on `tcp:127.0.0.1:5762`, no LiDAR, laptop webcam, no Enter confirmations, 120 s to
  recognize the operator.

To add a profile, subclass `Config` and register it in `CONFIG_PROFILES`.

### Command-line flags

Flags override fields of the chosen profile (`--config default|sitl`). In the launch files, the
argument has the same name with `_` instead of `-` (e.g. `--approach-left` → `approach_left:=`).

| Flag | Config field | Default | Purpose |
|---|---|---|---|
| `--config` | — | `default` | Profile. |
| `--bases N` | `bases` | 6 | Landing goal shown in the terminal (use 3 with two drones). Never triggers the return. |
| `--approach-left` | `approach_left` | 3.0 m | Sideways distance of the approach point. ⚠️ Positive = to the **right** of the takeoff heading. |
| `--approach-forward` | `approach_forward` | 0.0 m | ⚠️ Positive = **backwards**. |
| `--approach-height` | `approach_height` | 1.7 m | Approach height above the takeoff surface. |
| `--camera` | `image_source` | `c920` | `c920`, `webcam:N` or a ROS image topic (starts with `/`). |
| `--camera-facing` | `camera_facing` | `left` | `front`, `back`, `left`, `right`. Gesture directions are relative to this. |
| `--realsense` | — | off | Use the forward D435i for gestures (`camera_facing=front`, no approach yaw). Explicit `--camera`/`--camera-facing` still win. |
| `--classifier` | `classifier` | `vit` | `vit` or `mobilenet`. |
| `--backend` | `inference_backend` | `auto` | `auto`, `tensorrt` or `onnxruntime`. |
| `--model-dir` | `model_dir` | *(src)/models* | Where the ONNX files are. |
| `--takeoff-alt` | `takeoff_altitude` | 1.0 m | Takeoff altitude. |
| `--confirm` / `--no-confirm` | `confirm_first_takeoff`, `confirm_approach` | on | Wait for Enter before takeoff and approach. |
| `--save` | `save_images` | off | Save every photo of the flight + detections CSV. **CLI only** (no launch argument): use `ros2 run interaction sm_interaction --save`. |

Other useful fields (edit `config.py` to change them): `continuous_hold`, `single_hold`,
`min_det_conf` (0.45), `min_cls_conf` (0.5), `velocity_*`, `min_agl`, `max_height`,
`ground_time`, `recognize_confirm_frames`, `recognize_timeout`, `publish_image`.

### Reference frames

- **Takeoff frame** — origin and heading of the *first* takeoff; x forward, y left, yaw
  counter-clockwise. The drone starts facing north, so takeoff −y (right) is east.
- **Body frame** — FLU (forward, left, up), what `move_velocity` expects.
- **Camera frame** — +x where the camera looks, +y the camera's left. Gestures are defined here
  and rotated to body using `camera_facing`.

Heights named `*_height` are above the takeoff surface (vision pose). Heights named `*_agl` are
above whatever is directly underneath (LiDAR).

---

## Outputs and logs

| What | Where | When |
|---|---|---|
| Commands, recognition, landings, 1 Hz status | Terminal (green `>>>` lines) | Always — **this is what the judge reads**. |
| Annotated debug frames (every 3rd frame) | `~/ros2_ws/interaction_frames` (`saved_frames_dir`) | Always (`save_debug_frames`). |
| Every raw + annotated photo, detections CSV | `logs_dir` → `raw/`, `annotated/` | Only with `--save`. |
| Annotated images over ROS | `/interaction/image/compressed` | Only if `publish_image = True`. Off by default to save the arena Wi-Fi. |

---

## Tests

```bash
cd ~/ros2_ws/src/cbr-2026/interaction
python3 -m pytest test/test_gestures.py       # gesture table, debouncer, velocities — no ROS or GPU needed
colcon test --packages-select interaction     # + ament linters (flake8, pep257, copyright)
```

---

## Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| My code change has no effect | Rebuild: the venv copies Python files into `install/`. |
| `classes.json` / ONNX not found | Copy the models into `src/…/interaction/models` (step 2). |
| First run hangs at "Building TensorRT engine" | Normal on the Jetson: wait a few minutes, it's cached afterwards. |
| `could not load … .engine` | Engine from another GPU/TensorRT version. Delete it to rebuild. |
| `Takeoff: no vision pose to use as home` | VSLAM isn't publishing on `vision_pose_topic`. |
| Drone hovers and ignores gestures | Both hands must be visible and confidently classified. Check with `gesture_test --show`. |
| Drone moves the wrong way | `camera_facing` doesn't match how the camera is mounted. |
| `Operator not recognized within 60 s` | Operator not in view after the approach: check `approach_left`/`approach_height` for this arena. |
| Gazebo GUI stuck on "starting world" (Docker) | Keep `GZ_IP=127.0.0.1` (set by `sim_docker.sh`). |

### Gotchas in the code

- `approach_left` actually moves to the **right**, and a positive `approach_forward` moves
  **backwards** (both are mirrored in `operator_states.py`, `TAKEOFF_FLIP`). The names are kept
  for compatibility with the launch files.
- In `classes.json`, `yaw_ccw` maps to **GIRAR HORARIO** (clockwise) and `yaw_cc` to
  **GIRAR ANTI-HORARIO** (see `JSON_NAMES` in `utils/gestures.py`). The behaviour in the table
  above is what the drone does.
- `logs_dir` is a hard-coded path (`/home/jetson/...` on the real drone, `/home/ros2_ws/...` in
  SITL). Change it in `config.py` if you run `--save` on another machine.

---

## Code layout

```
interaction/
├── launch/
│   ├── interaction.launch.py     # real drone (launch args → CLI flags)
│   ├── simulation.launch.py      # SITL mission (sitl profile, webcam)
│   └── sitl_gazebo.launch.py     # Gazebo + CBR arena (includes nectar's launch)
├── models/                       # ONNX models (not in git), classes.json, cached .engine files
├── simulation/                   # Gazebo arena, generated by gen_cbr_arena.py
├── scripts/sim_docker.sh         # simulation container with webcam passthrough
├── test/test_gestures.py         # pytest, no ROS needed
└── interaction/
    ├── sm_interaction.py         # entry point: CLI → config → state machine
    ├── gesture_test.py           # entry point: gestures without a drone
    ├── config.py                 # Config (real drone) and SITLConfig
    ├── states/
    │   ├── basic_states.py       # Initialize, Takeoff, ReturnToLaunch, End
    │   ├── operator_states.py    # ApproachOperator, RecognizeOperator
    │   ├── gesture_states.py     # GestureControl (+ land and auto re-takeoff)
    │   └── common.py             # shared helpers: hold, takeoff_keeping_home, terminal output
    └── utils/
        ├── gestures.py           # pose-pair table, debouncer, velocities (pure Python)
        ├── hand_models.py        # RF-DETR + classifier on TensorRT / onnxruntime
        ├── recognizer.py         # frame → GestureReading
        ├── camera.py             # c920 / webcam / ROS topic
        ├── overlay.py            # boxes + HUD on the image
        ├── image_publisher.py    # CompressedImage for the viewer
        ├── frame_saver.py        # debug frames on disk
        ├── flight_log.py         # --save (raw/annotated photos + CSV)
        └── geometry.py           # frame conversions
```

Maintainer: see [`package.xml`](package.xml). License: Apache-2.0.
