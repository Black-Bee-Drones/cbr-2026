# interaction — Phase 3 (Human Interaction)

🇧🇷 [Versão em português](README.pt-BR.md)

Autonomous mission for **Phase 3 of the Flying Robots League (CBR 2026)**: approach the
operator at the centre of the arena, recognize them and then fly only by the operator's
hand gestures, landing on the bases they point to and returning home on command.

ROS 2 package (`ament_python`) built on **nectar** (drone control, camera) and
**YASMIN** (state machine). The two gloved hands are found by **RF-DETR Nano** and each
crop is labelled by a **ViT-Small** pose classifier (both hands in one batch). The
ordered pair of poses is the command. Both models run as **TensorRT** engines built on
the machine itself, with onnxruntime as the fallback.

> The rules are in `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`.

---

## How to run

### Build

In the nectar-sdk container all the dependencies (`torch`, `opencv`, `tensorrt` or
`onnxruntime`) live in the venv, so build with the venv's colcon:

```bash
cd ~/ros2_ws
nectar-activate && python3 -m colcon build --packages-select interaction --symlink-install
source install/setup.bash
```

The venv's setuptools **copies** the Python files into `install/` even with
`--symlink-install`, so rebuild after editing them.

### Models

The ONNX files are not in git (the detector is over GitHub's 100 MB limit). Copy
`jetson-test/modelos_onnx/*` into `models/` before the first run (see
[`models/README.md`](models/README.md)). The models are always read from `src/`, never
from `install/`. The first run on a machine builds the TensorRT engines (seconds on the
laptop, minutes on the Jetson) and caches them in `models/`.

### Real drone (Jetson)

Before running, VSLAM must be publishing the pose on
`/visual_slam/tracking/vo_pose_covariance`, the Pixhawk must be reachable at
`udp:127.0.0.1:14551` and the C920 must be mounted **facing left** (the D435i looks
forward for cuVSLAM, which keeps the operator out of VSLAM).

```bash
ros2 launch interaction interaction.launch.py                         # "default" profile
ros2 launch interaction interaction.launch.py bases:=3                # two-drone mode
ros2 launch interaction interaction.launch.py approach_left:=2.8 approach_height:=2.0
ros2 launch interaction interaction.launch.py realsense:=true         # detect with the D435i
ros2 run interaction sm_interaction --help                            # all flags
```

`TAKEOFF` waits for an **Enter** before taking off, and `APPROACH_OPERATOR` waits for
another one ("inicializar a tarefa"). `confirm:=false` skips both.

**Before flying in the real arena**, check `approach_left`: it depends on where the pad
is relative to the centre X and the Phase 4 maze.

### Gestures only (no drone)

Prints the command and the body velocity that the mission would send, using the same
recognizer, debouncer and velocity mapping:

```bash
ros2 run interaction gesture_test --show                     # C920
ros2 run interaction gesture_test --camera webcam:0 --show   # laptop webcam
ros2 run interaction gesture_test --save                     # raw/ + annotated/ in logs/
```

### Simulation (ArduPilot SITL + Gazebo + laptop webcam)

The `sitl` profile reads `webcam:0` with `camera_facing=left`. Stand in front of the
webcam as if it were the drone's left C920, so `FRENTE` moves the simulated drone
towards the arena centre, as on the real drone.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Gazebo arena + vision feeder
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py

# T3 — mission
nectar-activate && ros2 launch interaction simulation.launch.py

# T4 — viewer (optional)
ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
```

`webcam_index:=N` selects `/dev/videoN`. `scripts/sim_docker.sh` starts a container
with the webcam passed through. To regenerate the arena after changing its dimensions:
`python3 simulation/gen_cbr_arena.py`.

### Main flags

Each flag overrides a field of the chosen profile's `Config` (`--config default|sitl`).
The launch argument has the same name with `_` instead of `-`.

| Flag | Field | Purpose |
|---|---|---|
| `--bases N` | `bases` | Landing goal shown in the terminal (3 with two drones). Never triggers RTL. |
| `--approach-left`, `--approach-forward` | `approach_left`, `approach_forward` | Approach point. Mirrored: positive means **right** and **backwards** of the takeoff heading. |
| `--approach-height` | `approach_height` | Approach height above the takeoff surface. |
| `--camera` | `image_source` | `c920`, `webcam:N` or a ROS image topic. |
| `--camera-facing` | `camera_facing` | `front`, `back`, `left` or `right`. Gesture directions are in this frame. |
| `--realsense` | — | Detect with the forward D435i (`camera_facing=front`, `approach_yaw=0`). Explicit `--camera`/`--camera-facing` still win. |
| `--classifier {vit,mobilenet}` | `classifier` | Pose classifier. |
| `--backend {auto,tensorrt,onnxruntime}` | `inference_backend` | Inference runtime. |
| `--model-dir` | `model_dir` | Where the ONNX files are (empty = `models/` in the source). |
| `--takeoff-alt` | `takeoff_altitude` | Takeoff altitude. |
| `--confirm / --no-confirm` | `confirm_first_takeoff`, `confirm_approach` | Wait for Enter before the takeoff and the approach. |
| `--save` | `save_images` | Save every photo of the flight (raw and annotated) and the detections CSV. |

---

## The mission

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> APPROACH_OPERATOR
  APPROACH_OPERATOR --> RECOGNIZE_OPERATOR
  RECOGNIZE_OPERATOR --> GESTURE_CONTROL
  GESTURE_CONTROL --> RETURN_TO_LAUNCH : GO_HOME (RETORNAR gesture)
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

An `ABORT` in `INITIALIZE` or `TAKEOFF` goes straight to `END`. Any `ABORT` in the air
goes to `RETURN_TO_LAUNCH`. `END` lands the drone if it is still armed, and Ctrl+C
lands too.

| State | What it does |
|---|---|
| `INITIALIZE` | Creates the drone (MAVLink, vision pose), the camera and the gesture models (builds the TensorRT engines on the first run), plus the judge visualization. |
| `TAKEOFF` | Waits for Enter and takes off. The drone starts on the pad **looking north**, and the first takeoff is the reference frame for the whole mission. |
| `APPROACH_OPERATOR` | Waits for Enter, climbs to `approach_height` (from the vision pose, because the LiDAR would read the maze roof), turns `approach_yaw` (90° right) and moves `approach_left` (3.0 m) to the right, over the Phase 4 maze. The operator at the centre X is then on the drone's left, in the C920's view. |
| `RECOGNIZE_OPERATOR` | Hovers until two valid hands are seen for `recognize_confirm_frames` frames, then prints `OPERADOR RECONHECIDO` with the poses, confidences and image positions. |
| `GESTURE_CONTROL` | Every movement and landing comes from the operator. Each confirmed command is printed as `>>> COMANDO: <NOME>`. `POUSAR` lands and counts a base, and after `ground_time` (3 s) the drone takes off again by itself. `RETORNAR` leaves the state. |
| `RETURN_TO_LAUNCH` | Flies home at the current altitude (no climb or descent before the transit) and lands on the pad. |
| `END` | Tolerant cleanup: lands if armed, closes the camera and the models. |

### Gestures

The poses are `aberta`, `fechada`, `indicador` and `l`. A pair is
**(image-left hand, image-right hand)**. The image is not mirrored, so with the camera
facing the operator the image-left hand is the operator's **right** hand. The table
comes from `models/classes.json`.

| Image-left | Image-right | Command | Drone (camera frame) |
|---|---|---|---|
| aberta | aberta | PARAR | hover (immediate) |
| indicador | indicador | SUBIR | up |
| fechada | fechada | DESCER | down |
| aberta | fechada | ESQUERDA | camera's left (operator's right) |
| fechada | aberta | DIREITA | camera's right (operator's left) |
| l + fechada (either order) | | FRENTE | towards the operator |
| l + aberta (either order) | | TRAS | away from the operator |
| fechada | indicador | GIRAR HORARIO | yaw clockwise |
| indicador | fechada | GIRAR ANTI-HORARIO | yaw counter-clockwise |
| l | l | POUSAR | land, count a base, take off again (hold 1 s) |
| l + indicador (either order) | | RETORNAR | autonomous RTL (hold 1 s) |

Moves must be held for `continuous_hold` (0.3 s). Anything else hovers: one hand, a
classifier probability below `min_cls_conf`, or an unknown pair. `SUBIR` stops at
`max_height` (above the takeoff surface) and `DESCER` stops at `min_agl` (above
whatever is underneath).

### Strategies

- **Fixed approach point.** Human tracking is forbidden, so the approach flies to a
  point from the config and never steers on detections.
- **Side camera.** The C920 looks left at the operator while the D435i looks forward
  for cuVSLAM, so the operator never enters the VSLAM image. `--realsense` is the
  fallback that detects with the D435i itself.
- **Two models in one pass.** RF-DETR finds the hands and the classifier labels both
  crops in a single batch. With TensorRT this is about 32 ms per frame on the RTX 3050
  (FP32, since TensorRT 11 only builds strongly typed networks). TensorRT 10 (JetPack 6)
  honours `fp16`.
- **Debounced commands.** A gesture only becomes a command after being held.
  `POUSAR` and `RETORNAR` need a longer hold (`single_hold`), because a wrong one costs
  the attempt.
- **Only the operator ends the mission.** Reaching `bases` landings does not trigger
  the return: the drone takes off again and keeps following gestures until `RETORNAR`.
- **Judge visualization.** The terminal shows the commands, the recognition, the
  landings and a status line every second. Annotated frames can also be published on
  `/interaction/image/compressed` (`publish_image`, off in the arena to save Wi-Fi) and
  are saved to `saved_frames_dir`.

---

## Layout

```
interaction/
├── launch/
│   ├── interaction.launch.py        # real drone (launch args -> CLI flags)
│   ├── simulation.launch.py         # SITL mission with the webcam
│   └── sitl_gazebo.launch.py        # Gazebo + arena (includes the nectar launch)
├── simulation/                      # arena generated by gen_cbr_arena.py
├── scripts/sim_docker.sh            # SDK container with the webcam passed through
├── models/                          # ONNX + classes.json (+ cached .engine files)
├── test/test_gestures.py            # pytest, no ROS needed
└── interaction/
    ├── sm_interaction.py            # entry point: CLI -> ROS -> state machine
    ├── gesture_test.py              # recognizer without a drone (entry point)
    ├── config.py                    # Config (real drone) and SITLConfig
    ├── states/
    │   ├── basic_states.py          # Initialize, Takeoff, ReturnToLaunch, End
    │   ├── operator_states.py       # ApproachOperator, RecognizeOperator
    │   ├── gesture_states.py        # GestureControl (land + auto re-takeoff)
    │   └── common.py                # bb_get, hold, takeoff_keeping_home, logs
    └── utils/
        ├── gestures.py              # pose-pair table, debouncer, velocities (no ROS)
        ├── hand_models.py           # RF-DETR + classifier on TensorRT / onnxruntime
        ├── recognizer.py            # frame -> GestureReading
        ├── geometry.py              # frame helpers
        ├── overlay.py               # boxes + HUD
        ├── image_publisher.py       # CompressedImage for the judge
        ├── frame_saver.py           # debug frames on disk
        ├── flight_log.py            # --save (raw/annotated frames + CSV)
        └── camera.py                # c920 / webcam / ROS topic
```

### Frames

- **Takeoff**: origin and heading of the first takeoff. x forward, y left, yaw CCW.
  The drone starts looking north, so takeoff-frame -y (right) is east.
- **Body**: FLU, which is what `move_velocity` expects.
- **Camera**: +x where the camera looks, +y the camera's left. The gesture directions
  are defined here and rotated to body by `camera_facing`.

Heights named `*_height` are above the takeoff surface (vision pose). Heights named
`*_agl` are above whatever is underneath (LiDAR on the real drone).

### Config profiles

`Config` holds the real drone's values. `SITLConfig` inherits from it and overrides only
what changes in Gazebo (MAVLink on `tcp:127.0.0.1:5762`, no LiDAR, webcam, no Enter
confirmations). To create a new profile, inherit from `Config` and register the class
in `CONFIG_PROFILES`.

Besides the standard ament linters, `test/test_gestures.py` checks the gesture table,
the debouncer and the velocity mapping without ROS (`pytest test/test_gestures.py`).
