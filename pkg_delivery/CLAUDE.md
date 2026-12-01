# CLAUDE.md — pkg_delivery (Phase 2, CBR 2026)

A guide for anyone working on this package, whether a person or a Claude Code session.
If you are human, this file works for you too: the commands below can be copied and
run as they are.

What the mission does and how to run it is in the [`README.md`](README.md). The
strategy is in [`../strategy_reasoning.md`](../strategy_reasoning.md). This file covers
**how the code is organized and how to write new code here**.

---

## 1. First of all: simplicity

The current architecture came from Lipedras's rewrite (`35c1362`, "mapping_v2-style
search, visual-servo pickup/delivery and Gazebo arena"). It replaced fourteen small,
coupled states (`GoToRoof`, `MapPackages`, `MapBases`, `Align`, `PrecisionCatch`,
`DetectDeliveryBase`, `PrecisionDrop`, …) with **seven states you can keep in your
head** and a handful of simple functions. That is the pattern to follow. In practice:

1. **The flow fits on one screen.** `mission_state_machine.py` holds only the
   transitions, and the docstring at the top draws the whole flow. If a change needs
   more than six lines to explain the flow, it is overcomplicating things.
2. **One state = one mission step = one file.** `find_package`, `pickup_package`,
   `deliver_package`. Don't split a step into several states
   (detect → align → descend → catch) when a function will do.
3. **Reusable logic becomes a function, not a state or a class.**
   `approach_and_land()` serves the kit, the base's cross and the home cross. Before
   writing something new, check whether it already exists in `navigation/`.
4. **Each convention is written down once.** All rotations live in
   `navigation/frames.py` ("so the sign conventions are written down once"). Don't
   rewrite frame conversions somewhere else: import them.
5. **Use nectar instead of reimplementing it.** `LaneTracker` uses the same PID, the
   same errors and the same dead zone as nectar's `VehicleNavigator`, and only swaps
   one axis for a fixed velocity.
6. **Every number lives in `Config`**, with its unit and reason. No magic numbers
   inside the states.
7. **Comments explain why, preferably with the evidence.** The good comments in this
   package say what was observed, for example:
   - "in Gazebo the drone's own legs were detected as packages at x ~ 1.3"
   - "with 0.65 some runs saw no cross at all and went to RTL"

   Don't write comments that repeat what the code already says.
8. **Measure before tuning.** Use `--log-detections` and look at `telemetry.csv`. The
   `Config` comments say which column or image each value comes from.
9. **Say where it came from.** Ported code starts with "Ported from mapping_v2/…".

When in doubt, pick the version with fewer states, fewer files and fewer parameters.

---

## 2. Architecture

```
mangalarga.py ── parse_config(argv) ──> Config  (before rclpy.init: --help doesn't start ROS)
      │
      └─> PkgDeliveryMission(config)  (yasmin.StateMachine)
             INIT → TAKEOFF → FIND_PACKAGE ⇄ PICKUP_PACKAGE → DELIVER_PACKAGE
                                   │                              │
                                   └──── lane_end ─> RTL <─ SUCCEED┘ → END
```

- **States** (`states/`): orchestrate the steps (`move_to`, gripper, outcomes) and
  call the functions in `navigation/`.
- **Navigation** (`navigation/`): small functions and classes with no mission state.
  They take `drone`/`cfg`/`home` (or the blackboard, in the case of
  `approach_and_land`) and return a `bool`, a target or `None`.
- **Vision**: `INIT` registers `_vision_callback` on the camera. The callback runs
  YOLO **only** for the class in `active_detector` and returns `(Detection, (x, y, z))`
  already in the takeoff frame (`utils/mapping_utils.detect_takeoff_objects`). The
  states read it with
  `camera.take_photo(wait_for_new=True)["pkg_result" | "cross_result"]`.
- **Config** (`config.py`): one dataclass per profile (`Config`, `SITLConfig`).
  `cli.py` applies the flags with `dataclasses.replace`, and `__post_init__`
  validates them.

### Outcomes

| Outcome | Meaning | Where it goes |
|---|---|---|
| `SUCCEED` | Step done | Next state |
| `ABORT` | Failed **in the air** | `RTL` (to try to secure the 2x) |
| `CANCEL` | Ctrl+C, or failed **on the ground** (takeoff/re-takeoff) | `END` |
| `PACKAGE_FOUND`, `LANE_END`, `NEXT_PACKAGE` | Mission-specific | See `mission_state_machine.py` |

### Blackboard

| Key | Written by | Content |
|---|---|---|
| `config`, `drone`, `camera`, `ai_detector`, `detection_logger`, `battery` | INIT | Resources |
| `takeoff_pose` | TAKEOFF | `LocalTarget` of the **first** takeoff (the frame for everything) |
| `active_detector` | states/approach | `"none"`, `"package"` or `"cross"`: which class the callback detects |
| `active_surface_height` | states/approach | Z of the target's surface, used to project the pixel |
| `handled_packages`, `target_package`, `resume_point` | FIND_PACKAGE | Kits already handled, the current kit and the point to resume the lane |
| `mapped_bases`, `used_bases` | INIT / DELIVER | Bases from `Config` and the indices already used |
| `carrying` | PICKUP / DELIVER | Whether a kit is in the gripper |
| `stop_debug_handler` | INIT | Closes the detection logger (called in RTL and END) |

New blackboard key: initialize it in `INIT` and add it to this table.

### Frames (don't mix them up)

- **Takeoff**: x forward, y left, z up, from the 0.5 m pad. Floor at z = -0.5 and the
  Phase 4 roof at z = +1.0. Bases, kits and RTL always use this frame
  (`MoveReference.TAKEOFF`).
- **Body (FLU)**: what `move_velocity(vx, vy, vz, vyaw)` takes.
- **Image**: u right, v down, top = nose.
- nectar's `takeoff()` resets the takeoff position to the current spot. **Every
  re-takeoff uses `navigation.common.retakeoff`**, which restores `takeoff_pose`.
- The pose's Z comes from **vision**, not the LiDAR: over the roof, the LiDAR reads
  1 m less. The LiDAR is only used for the height above the target
  (`surface_alt_source`).

---

## 3. Code style

### State skeleton

Copy the shape of the existing states:

```python
"""STATE_NAME: one line saying what it does.

Short paragraph with the flow and the Config fields that matter.
"""

from __future__ import annotations

from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.navigation.common import hold


class MyState(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        try:
            if not drone.move_to(...):
                YASMIN_LOG_ERROR("[MY_STATE] What failed")
                return ABORT
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            hold(drone)
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"[MY_STATE] failed:\n{format_exc()}")
            return ABORT
```

### Rules

- **A module docstring is required**, saying what the file does and the flow. Public
  functions have a short docstring saying what they return.
- **Logs** carry the state's prefix in brackets (`[FIND_PACKAGE]`,
  `[PACKAGE APPROACH]`, `[SERVO]`). Errors always include `format_exc()`. Logs inside
  loops are limited to 1 Hz (`last_log`).
- **Every call to the drone is checked**: `if not drone.move_to(...): log + return ABORT`.
- **Safe exits**: control loops end with `hold(drone)` in the `finally`. `END` must
  work even if `INIT` stopped halfway (use `bb_get`).
- **Time** with `time.monotonic()`, and every loop has a timeout from `Config`.
- **Types**: `from __future__ import annotations`, annotated parameters and simple
  aliases (`Point3D = tuple[float, float, float]`).
- **Formatting**: black (88 columns, double quotes) and sorted imports (stdlib,
  third party, `pkg_delivery`).
- **Language**: code, logs, comments and docs in **English**. The README also has a
  Portuguese version, `README.pt-BR.md`. When you change one, update the other (each
  links to the other at the top).
- **Config**: a new field goes in the right section of `Config`, with its unit and
  reason in the comment. Validate it in `__post_init__` if a wrong value can bring
  the drone down. If the value is tuned in the arena, expose it in `cli.py`
  (`_OPTIONS`). If SITL needs a different value, override it in `SITLConfig` with the
  reason.

### Commits

Use Conventional Commits in English, in the imperative, with a scope when it makes
sense:

```
feat(deliver): --blind-drop-land lands on the base in the blind drop
fix(yaw): hold deliver_yaw_deg on the blind drop; drop hardcoded -90
chore(sitl): use the tuned OBB nano model
```

When the reason isn't obvious, explain it in the body, in short bullets. Don't use
messages like "test", "wip" or a bare "fix". **Don't add Claude's `Co-Authored-By`.**

---

## 4. Commands

```bash
# build (from the workspace)
cd ~/ros2_ws && colcon build --packages-select pkg_delivery --symlink-install && source install/setup.bash

# see all flags and each profile's defaults
ros2 run pkg_delivery mangalarga --help

# real drone
ros2 run pkg_delivery mangalarga --packages-to-deliver 2 --log-detections

# SITL (3 terminals)
make sim-start FIRMWARE=ardupilot ENV=indoor                               # T1, in nectar-sdk
nectar-activate && ros2 launch pkg_delivery sitl_gazebo.launch.py          # T2
nectar-activate && ros2 run pkg_delivery mangalarga --config sitl          # T3

# PICKUP bench test (motors off, drone moved by hand)
ros2 run pkg_delivery approach_test

# redo a flight's plot
python3 -m pkg_delivery.detection_log.plot <folder>/telemetry.csv

# ament linters
cd ~/ros2_ws && colcon test --packages-select pkg_delivery && colcon test-result --verbose
```

**There are no automated behavior tests.** A change to the flight logic is only
validated after running it in SITL. If you couldn't run it, say so explicitly.

---

## 5. Caveats and known debt

- `ai_model_source` and `detections_dir` are **absolute paths** (the Jetson in
  `default`, the dev machine in `sitl`). Check them before running on another
  machine.
- `SITLConfig` uses low confidences (0.1) and a high `landing_altitude`, because the
  synthetic Gazebo kit is weak. **Don't carry these values over to the real drone.**
- `pickup_yaw_sign` comes from the geometry and hasn't been verified in flight yet.
- Dead code that can be removed when there is time:
  - `gripper.py` and the `stepper_*` fields (the gripper is now PWM through the
    Pixhawk);
  - `pkg_catch_servo_*` and `pkg_drop_servo_pwm`;
  - the `approach_descending` blackboard key;
  - the "Load both models in parallel" comment in `initialize.py` (there is only one
    model now).
- `VoltageMonitor` starts in `INIT` but doesn't drive any decision yet.
- `utils/mapping_utils.py` still has comments in Portuguese. Translate them when you
  touch it.
- Changed the arena? Edit `simulation/gen_phase2_arena.py`, regenerate `model.sdf`
  and update the `SITLConfig` bases (the world → takeoff conversion is in its
  comment).
