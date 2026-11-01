# CBR 2026 - Phase 3: Human Interaction (hand gestures)

New version of `cbr-2025/interaction/interaction/old` (two-hand finger gestures)
on **nectar-sdk**, structured like `mapping_v2` (YASMIN state machine, frozen
`Config` dataclass with profiles, CLI/launch overrides).

What changed from 2025:

| 2025 (`old/`) | 2026 (`interaction`) |
|---|---|
| mirela-sdk `MavDrone` | nectar `VehicleDrone` (MAVLink, vision pose) |
| cvzone `HandDetector` | nectar `HandTracker` (MediaPipe) + cvzone's finger rule |
| `ImageHandler` callback commanding the drone | camera loop inside the state (`take_photo`) |
| takeoff by gesture, no approach, no RTL | 2026 rules flow (below) |
| IMX219 facing the operator | C920 facing **backwards** (keeps the operator out of cuVSLAM) |
| gesture fired after 0.05 s | held 0.3 s (moves) / 1.0 s (land, takeoff) |
| lost hands kept the last velocity | lost hands / unknown gesture = hover |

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
    GESTURE_CONTROL --> TAKEOFF_RTL: ALL_COMPLETE
    GESTURE_CONTROL --> RETURN_TO_LAUNCH: ABORT
    TAKEOFF_RTL --> RETURN_TO_LAUNCH: SUCCEED
    TAKEOFF_RTL --> END: ABORT
    RETURN_TO_LAUNCH --> END
    END --> [*]
```

1. **TAKEOFF**: autonomous (ENTER on the team computer first). The first
   takeoff is the reference frame for the whole mission.
2. **APPROACH_OPERATOR**: ENTER again ("inicializar a tarefa"), then flies to a
   fixed point `operator_standoff` m from the arena centre, on the line from the
   takeoff pad, and yaws so the camera faces the operator (tail first for the
   back camera). It never steers on detections: human tracking is forbidden.
3. **RECOGNIZE_OPERATOR**: hovers until both hands are seen for
   `recognize_confirm_frames` frames and prints `OPERADOR RECONHECIDO` with the
   hands, fingers and image position.
4. **GESTURE_CONTROL**: every movement, landing and re-takeoff comes from the
   operator. Each confirmed command is printed as `>>> COMANDO: <NOME>`. Every
   `POUSAR` counts a base. On a base only `DECOLAR` is accepted (after
   `min_ground_time`).
5. After `bases` landings: autonomous **TAKEOFF_RTL** + **RETURN_TO_LAUNCH**
   (doubles the score). Aborts while flying also go home; END lands the drone
   if it is still armed. Ctrl+C lands too.

## Gestures

Same table as 2025. `1` = finger raised, order thumb, index, middle, ring,
pinky; palms facing the camera. Directions are relative to the **camera**
(`FRENTE` = towards the operator), so the operator sees the same behaviour as
in 2025 even with the camera mounted backwards.

| Right hand | Left hand | Command | Drone |
|---|---|---|---|
| `00000` | `00000` | PARAR | hover |
| `10000` | `10000` | POUSAR | land, count base (hold 1 s) |
| `01001` | `01001` | DECOLAR | take off from a base (hold 1 s) |
| `01000` | `01000` | SUBIR | up |
| `11000` | `11000` | DESCER | down |
| `01000` | `00000` | ESQUERDA | camera's left |
| `00000` | `01000` | DIREITA | camera's right |
| `01111` | `01111` | FRENTE | towards the operator |
| `01110` | `01110` | TRAS | away from the operator |
| `00001` | `00000` | GIRAR HORARIO | yaw clockwise |
| `00000` | `00001` | GIRAR ANTI-HORARIO | yaw counter-clockwise |

Anything else (or not exactly two hands) = hover. `SUBIR`/`DESCER` stop at
`max_altitude`/`min_altitude`.

Handedness: MediaPipe labels hands as if the image were mirrored, so labels are
swapped (`swap_handedness`, like cvzone's `flipType=True`). If both hands get
the same label they are split by image position.

## Judge visualization

* Terminal: commands, recognition, landings and a status line every second.
* `/interaction/image/compressed`: annotated frames (hand skeleton, fingers,
  gesture, command, confirmation bar):
  `ros2 run rqt_image_view rqt_image_view /interaction/image/compressed`
* `~/ros2_ws/interaction_frames/`: the same frames saved to disk.

## Running

```bash
# Real drone (C920 backwards, MAVLink on udp:127.0.0.1:14551)
ros2 launch interaction interaction.launch.py
ros2 launch interaction interaction.launch.py bases:=3          # two-drone mode
ros2 launch interaction interaction.launch.py operator_x:=-3.0 operator_y:=3.5 standoff:=1.8

# Gestures only, no drone (prints the command and body velocity that would be sent)
ros2 run interaction gesture_test --show
ros2 run interaction gesture_test --camera webcam --camera-facing front --show
```

Launch arguments: `config`, `confirm`, `bases`, `camera`, `camera_facing`,
`operator_x`, `operator_y`, `standoff`, `altitude`, `takeoff_alt`. Everything
else is in `interaction/config.py`.

**Before flying in the real arena:** measure `operator_x/operator_y` (arena
centre in the takeoff frame: x = takeoff heading, y = left). The default comes
from the SITL layout (pad at the SW corner facing south).

### SITL (mapping_v2 arena)

```bash
# Terminal 1 (nectar-sdk)
make sim-start FIRMWARE=ardupilot ENV=indoor
# Terminal 2
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py
# Terminal 3: Gazebo has no operator, so recognition times out and it flies home
nectar-activate && ros2 launch interaction simulation.launch.py
# ...or drive the simulated drone with your own hands on a webcam
nectar-activate && ros2 launch interaction simulation.launch.py camera:=webcam camera_facing:=front
```

`sitl_gazebo.launch.py` reuses mapping_v2's arena, so build mapping_v2 too.

## Dependencies

`nectar` (with `mediapipe`: `pip install nectar-sdk[vision]`), `yasmin`,
`yasmin_ros`, `sensor_msgs`. The MediaPipe hand model is downloaded to
`~/.cache/nectar/models/` on first use; set `hand_model_path` for offline
machines (the Jetson at the competition).

## Layout

```
interaction/
├── sm_interaction.py      # state machine + CLI
├── gesture_test.py        # recognizer without a drone
├── config.py              # Config / SITLConfig
├── states/
│   ├── basic_states.py    # Initialize, Takeoff, ReturnToLaunch, End
│   ├── operator_states.py # ApproachOperator, RecognizeOperator
│   ├── gesture_states.py  # GestureControl
│   └── common.py
└── utils/
    ├── gestures.py        # table, finger rule, debouncer, velocities (no ROS)
    ├── geometry.py        # standoff point / frames (no ROS)
    ├── recognizer.py      # nectar HandTracker -> GestureReading
    ├── overlay.py         # skeleton + HUD
    ├── image_publisher.py
    ├── frame_saver.py
    └── camera.py
test/test_gestures.py      # pytest, no ROS needed
```
