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
    ReturnToResume,
    CenterOnDetection,
    End,
    Initialize,
    LandAndWait,
    SearchContinuous,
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
            transitions={SUCCEED: "SEARCH_CONTINUOUS", ABORT: "END"},
        )
        self.add_state(
            "SEARCH_CONTINUOUS",
            SearchContinuous(),
            transitions={
                "DETECTION_FOUND": "CENTER_ON_DETECTION",
                "ALL_COMPLETE": "RETURN_TO_LAUNCH",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "RETURN_TO_RESUME",
            ReturnToResume(),
            transitions={
                SUCCEED: "SEARCH_CONTINUOUS",
                "ALL_COMPLETE": "RETURN_TO_LAUNCH",
                ABORT: "RETURN_TO_LAUNCH",
            },
        )
        self.add_state(
            "CENTER_ON_DETECTION",
            CenterOnDetection(),
            transitions={
                SUCCEED: "LAND_AND_WAIT",
                ABORT: "RETURN_TO_RESUME",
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
                SUCCEED: "RETURN_TO_RESUME",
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
