#!/usr/bin/env python3
"""CBR 2026 Phase 3: human-robot interaction by hand gestures.

INITIALIZE -> TAKEOFF -> APPROACH_OPERATOR -> RECOGNIZE_OPERATOR -> GESTURE_CONTROL
  --GO_HOME (RETORNAR gesture)--> RETURN_TO_LAUNCH -> END
The number of landings never triggers the return by itself.
Any abort while flying goes to RETURN_TO_LAUNCH (it skips if the drone is on
the ground); END lands the drone if it is still armed.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

import nectar
import rclpy
import yasmin
from rclpy.utilities import remove_ros_args
from yasmin import Blackboard, StateMachine
from yasmin_ros import set_ros_loggers
from yasmin_ros.basic_outcomes import ABORT, SUCCEED
from yasmin_ros.yasmin_node import YasminNode

from interaction.config import CONFIG_PROFILES, Config, realsense_overrides
from interaction.states import (
    GO_HOME,
    ApproachOperator,
    End,
    GestureControl,
    Initialize,
    RecognizeOperator,
    ReturnToLaunch,
    Takeoff,
)
from interaction.states.common import bb_get, hold


class CBRPhase3StateMachine(StateMachine):
    def __init__(self, config: Config) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.add_state(
            "INITIALIZE",
            Initialize(config),
            transitions={SUCCEED: "TAKEOFF", ABORT: "END"},
        )
        self.add_state(
            "TAKEOFF",
            Takeoff(),
            transitions={SUCCEED: "APPROACH_OPERATOR", ABORT: "END"},
        )
        self.add_state(
            "APPROACH_OPERATOR",
            ApproachOperator(),
            transitions={SUCCEED: "RECOGNIZE_OPERATOR", ABORT: "RETURN_TO_LAUNCH"},
        )
        self.add_state(
            "RECOGNIZE_OPERATOR",
            RecognizeOperator(),
            transitions={SUCCEED: "GESTURE_CONTROL", ABORT: "RETURN_TO_LAUNCH"},
        )
        self.add_state(
            "GESTURE_CONTROL",
            GestureControl(),
            transitions={
                GO_HOME: "RETURN_TO_LAUNCH",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "RETURN_TO_LAUNCH",
            ReturnToLaunch(),
            transitions={SUCCEED: "END", ABORT: "END"},
        )
        self.add_state("END", End(), transitions={SUCCEED: SUCCEED})


def parse_config(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(prog="sm_interaction")
    parser.add_argument("--config", default="default", choices=sorted(CONFIG_PROFILES))
    parser.add_argument("--bases", type=int)
    parser.add_argument("--camera", dest="image_source")
    parser.add_argument(
        "--realsense", action="store_true",
        help="detect with the forward D435i (camera_facing=front) and skip the approach yaw",
    )
    parser.add_argument(
        "--save", dest="save_images", action="store_true", default=None,
        help="save every photo of the flight (raw/ and annotated/ under logs/)",
    )
    parser.add_argument(
        "--camera-facing", dest="camera_facing", choices=["front", "back", "left", "right"]
    )
    parser.add_argument("--approach-left", dest="approach_left", type=float)
    parser.add_argument("--approach-forward", dest="approach_forward", type=float)
    parser.add_argument("--approach-height", dest="approach_height", type=float)
    parser.add_argument("--classifier", choices=["vit", "mobilenet"])
    parser.add_argument(
        "--backend", dest="inference_backend", choices=["auto", "tensorrt", "onnxruntime"]
    )
    parser.add_argument("--model-dir", dest="model_dir")
    parser.add_argument("--takeoff-alt", dest="takeoff_altitude", type=float)
    parser.add_argument(
        "--confirm",
        dest="confirm",
        action=argparse.BooleanOptionalAction,
        help="wait for ENTER before the first takeoff and before the approach",
    )
    args = vars(parser.parse_args(argv))

    profile = CONFIG_PROFILES[args.pop("config")]
    confirm = args.pop("confirm")
    realsense = args.pop("realsense")
    overrides = realsense_overrides(profile()) if realsense else {}
    overrides.update({k: v for k, v in args.items() if v is not None})
    if confirm is not None:
        overrides.update(confirm_first_takeoff=confirm, confirm_approach=confirm)
    return dataclasses.replace(profile(), **overrides)


def main() -> None:
    rclpy.init()
    set_ros_loggers()

    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    config = parse_config(remove_ros_args(sys.argv)[1:])
    blackboard = Blackboard()

    sm = None
    try:
        yasmin.YASMIN_LOG_INFO(f"Phase 3 Interaction config={config}")
        sm = CBRPhase3StateMachine(config)
        outcome = sm(blackboard=blackboard)
        yasmin.YASMIN_LOG_INFO(f"Outcome: {outcome}")
    except KeyboardInterrupt:
        if sm is not None and sm.is_running():
            sm.cancel_state()
        drone = bb_get(blackboard, "drone")
        if drone is not None and drone.is_armed:
            yasmin.YASMIN_LOG_WARN("Interrupted: landing the drone")
            try:
                hold(drone)
                drone.land()
            except Exception as e:
                yasmin.YASMIN_LOG_ERROR(f"Emergency land failed: {e}")
    except Exception as e:
        yasmin.YASMIN_LOG_ERROR(f"Mission failed: {e}")
    finally:
        for key, method in (("image_handler", "close"), ("recognizer", "close")):
            obj = bb_get(blackboard, key)
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
