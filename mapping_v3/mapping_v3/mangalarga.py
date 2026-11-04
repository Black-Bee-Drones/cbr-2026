#!/usr/bin/env python3
from __future__ import annotations

import nectar
import rclpy
import yasmin
from yasmin import Blackboard, StateMachine
from yasmin_ros import set_ros_loggers
from yasmin_ros.basic_outcomes import ABORT, SUCCEED
from yasmin_ros.yasmin_node import YasminNode

from mapping_v3.states import (
    CaptureAndDetect,
    CenterOnDetection,
    End,
    Initialize,
    LandAndWait,
    NavigateToWaypoint,
    ReturnToLaunch,
    Takeoff,
)

from .config import CONFIG_PROFILES, Config


class CBRPhase1StateMachine(StateMachine):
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
            transitions={SUCCEED: "NAVIGATE_TO_WAYPOINT", ABORT: "END"},
        )
        self.add_state(
            "NAVIGATE_TO_WAYPOINT",
            NavigateToWaypoint(),
            transitions={
                SUCCEED: "CAPTURE_AND_DETECT",
                "ALL_COMPLETE": "RETURN_TO_LAUNCH",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "CAPTURE_AND_DETECT",
            CaptureAndDetect(),
            transitions={
                SUCCEED: "NAVIGATE_TO_WAYPOINT",
                "DETECTION_FOUND": "CENTER_ON_DETECTION",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "CENTER_ON_DETECTION",
            CenterOnDetection(),
            transitions={
                SUCCEED: "LAND_AND_WAIT",
                ABORT: "NAVIGATE_TO_WAYPOINT",
            },
        )
        self.add_state(
            "LAND_AND_WAIT",
            LandAndWait(),
            transitions={
                SUCCEED: "TAKEOFF_AFTER_LANDING",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "TAKEOFF_AFTER_LANDING",
            Takeoff(),
            transitions={
                SUCCEED: "NAVIGATE_TO_WAYPOINT",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "RETURN_TO_LAUNCH",
            ReturnToLaunch(),
            transitions={SUCCEED: "END", ABORT: "END"},
        )
        self.add_state("END", End(), transitions={SUCCEED: SUCCEED})


def main() -> None:
    rclpy.init()
    set_ros_loggers()

    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    config = CONFIG_PROFILES["default"]
    blackboard = Blackboard()

    sm = None
    try:
        yasmin.YASMIN_LOG_INFO(f"Phase 1 Mapping config={config}")
        sm = CBRPhase1StateMachine(config)
        outcome = sm(blackboard=blackboard)
        yasmin.YASMIN_LOG_INFO(f"Outcome: {outcome}")
    except KeyboardInterrupt:
        if sm is not None and sm.is_running():
            sm.cancel_state()
    except Exception as e:
        yasmin.YASMIN_LOG_ERROR(f"Mission failed: {e}")
    finally:
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
