# CBR 2026 - Phase 3: Human Interaction (hand gestures)

YASMIN mission on **nectar-sdk**, structured like `mapping_v2`. The operator's
two gloved hands are found by **RF-DETR Nano** and each crop is labelled by a
**ViT-Small** pose classifier (both hands in one batch). The ordered pair of
poses is the command. Both models run as **TensorRT** engines built on the
machine itself (onnxruntime fallback).

Hardware: the D435i looks forward (cuVSLAM odometry), the C920 looks to the
**left** at the operator, which keeps the operator out of VSLAM.

## Mission (FASE 3 rules)

```mermaid
stateDiagram-v2
    [*] --> INITIALIZE
    INITIALIZE --> TAKEOFF: SUCCEED
    INITIALIZE --> END: ABORT
    TAKEOFF --> APPROACH_OPERATOR: SUCCEED
    TAKEOFF --> END: ABORT
    APPROACH_OPERATOR --> RECOGNIZE_OPERATOR: SUCCEED
    APPROACH_OPERATOR --> RETURN_TO_LAUNCH: ABORT
    RECOGNIZE_OPERATOR --> GESTURE_CONTROL: SUCCEED
    RECOGNIZE_OPERATOR --> RETURN_TO_LAUNCH: ABORT
    GESTURE_CONTROL --> RETURN_TO_LAUNCH: GO_HOME / ABORT
    RETURN_TO_LAUNCH --> END
    END --> [*]
```

1. **INITIALIZE**: drone, camera and models. The first run on a machine builds
   the TensorRT engines (seconds on the laptop, minutes on the Jetson).
2. **TAKEOFF**: autonomous (ENTER on the team computer first). The drone
   starts on the pad **looking north**. The first takeoff is the reference
   frame for the whole mission.
3. **APPROACH_OPERATOR**: ENTER again ("inicializar a tarefa"). The drone
   climbs to `approach_height` (2.2 m above the takeoff surface, from the vision
   pose, because lidar would read the maze roof), turns `approach_yaw` (90 deg
   to the right) and moves `approach_left` (3.0 m) **to the right** of the
   takeoff heading, over the Phase 4 maze. The operator at the centre X is then
   on the drone's left, in the C920's view. It flies to a fixed point and never
   steers on detections, because human tracking is forbidden. `approach_left`
   and `approach_forward` are mirrored: positive means right and backwards.
4. **RECOGNIZE_OPERATOR**: hovers until two valid hands are seen for
   `recognize_confirm_frames` frames and prints `OPERADOR RECONHECIDO` with the
   poses, confidences and image positions.
5. **GESTURE_CONTROL**: every movement and landing comes from the operator.
   Each confirmed command is printed as `>>> COMANDO: <NOME>`. `POUSAR` lands
   and counts a base. After `ground_time` (3 s) the drone **takes off again by
   itself**. `RETORNAR` flies home at any time.
6. **RETURN_TO_LAUNCH** flies home at the current altitude (no climb or
   descent before the transit) and lands on the pad. It happens only
   on the `RETORNAR` gesture. Completing `bases` landings does not trigger it:
   the drone takes off again and keeps following gestures. Failures (aborts)
   while flying still go home; END lands the drone if it is still armed. Ctrl+C
   lands too.

## Gestures

The poses are `aberta fechada indicador l` (and `fundo` = not a hand). A pair is
**(image-left hand, image-right hand)**. The image is not mirrored, so with the
camera facing the operator the image-left hand is the operator's **right**
hand. The table comes from `models/classes.json`.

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
| l | l | POUSAR | land, count base, auto re-takeoff (hold 1 s) |
| l + indicador (either order) | | RETORNAR A BASE | autonomous RTL (hold 1 s) |

Moves must be held `continuous_hold` (0.3 s). Anything else hovers: one hand,
`fundo`, a classifier probability below `min_cls_conf`, or an unknown pair.
`SUBIR` stops at `max_height` (above the takeoff surface) and `DESCER` stops at
`min_agl` (above whatever is underneath).

## Models

Copy `jetson-test/modelos_onnx/*` into `models/` (see `models/README.md`; the
ONNX files are not in git). Config keys: `classifier` (`vit` | `mobilenet`),
`inference_backend` (`auto` | `tensorrt` | `onnxruntime`), `fp16`,
`min_det_conf` (0.45), `min_cls_conf` (0.5), `model_dir`, `engine_dir`.

TensorRT 11 (laptop container) builds only strongly typed networks, so the
engines there are FP32. That runs at about 32 ms per frame on the RTX 3050,
detector and classifier together. TensorRT 10 (JetPack 6) honours `fp16`.
The TensorRT and onnxruntime outputs agree on all 40 `jetson-test/imagens`.

## Judge visualization

* Terminal: commands, recognition, landings and a status line every second.
* `/interaction/image/compressed`: annotated frames (hand boxes with pose,
  gesture, command, confirmation bar, inference times):
  `ros2 run rqt_image_view rqt_image_view /interaction/image/compressed`
* `saved_frames_dir`: the same frames saved to disk.

## Running

```bash
# Real drone (C920 facing left, MAVLink on udp:127.0.0.1:14551)
ros2 launch interaction interaction.launch.py
ros2 launch interaction interaction.launch.py bases:=3                       # two-drone mode
ros2 launch interaction interaction.launch.py approach_left:=2.8 approach_height:=2.4
ros2 launch interaction interaction.launch.py realsense:=true                # detect with the D435i

# Gestures only, no drone (prints the command and body velocity that would be sent)
ros2 run interaction gesture_test --show
ros2 run interaction gesture_test --camera webcam:0 --show
```

Launch arguments: `config`, `confirm`, `bases`, `camera`, `camera_facing`,
`approach_left`, `approach_forward`, `approach_height`, `classifier`, `backend`,
`model_dir`, `takeoff_alt`, `realsense`. Everything else is in `interaction/config.py`.

`realsense:=true` (`--realsense` on `sm_interaction` / `gesture_test`) detects
with the forward D435i RGB (`/camera/color/image_raw`, published by the cuVSLAM
realsense node) instead of the left C920: `camera_facing=front` and
`approach_yaw=0`, so the drone does not turn after the climb and the D435i
already looks at +x, towards the operator. Explicit `camera`/`camera_facing`
still override it.

**Before flying in the real arena:** check `approach_left`, which depends on
where the pad is relative to the centre X and the maze.

### SITL with the laptop webcam (mapping_v2 arena)

The `sitl` profile reads `webcam:0` with `camera_facing=left`. Stand in front
of the webcam as if it were the drone's left C920, so `FRENTE` moves the
simulated drone towards the arena centre, as on the real drone.

```bash
# Terminal 1 (nectar-sdk)
make sim-start FIRMWARE=ardupilot ENV=indoor
# Terminal 2
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py
# Terminal 3
nectar-activate && ros2 launch interaction simulation.launch.py
# Terminal 4 (optional)
ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
```

`sitl_gazebo.launch.py` reuses mapping_v2's arena, so mapping_v2 must be built.
`webcam_index:=N` selects `/dev/videoN`.

## Dependencies

`nectar`, `yasmin`, `yasmin_ros`, `sensor_msgs`, plus `torch`, `torchvision`,
`opencv` and `tensorrt` (JetPack) or `onnxruntime`. In the SDK container all of
them are in `/home/ros2_ws/.venv`, so build with the venv's colcon:
`nectar-activate && python3 -m colcon build --symlink-install --packages-select interaction`.
The venv's setuptools **copies** the Python files into `install/` even with
`--symlink-install`, so rebuild after editing them. The models are always read
from `src/` (`models/`), never copied.

## Layout

```
interaction/
├── sm_interaction.py      # state machine + CLI
├── gesture_test.py        # recognizer without a drone
├── config.py              # Config / SITLConfig
├── states/
│   ├── basic_states.py    # Initialize, Takeoff, ReturnToLaunch, End
│   ├── operator_states.py # ApproachOperator, RecognizeOperator
│   ├── gesture_states.py  # GestureControl (land + auto re-takeoff, RTL gesture only)
│   └── common.py
└── utils/
    ├── gestures.py        # pose-pair table, debouncer, velocities (no ROS)
    ├── hand_models.py     # RF-DETR + classifier on TensorRT / onnxruntime
    ├── recognizer.py      # frame -> GestureReading
    ├── geometry.py
    ├── overlay.py         # boxes + HUD
    ├── image_publisher.py
    ├── frame_saver.py
    └── camera.py
models/                    # ONNX + classes.json (+ cached .engine files)
test/test_gestures.py      # pytest, no ROS needed
```
