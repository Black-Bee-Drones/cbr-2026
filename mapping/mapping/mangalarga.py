#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import rclpy
import yasmin
from yasmin import StateMachine
from yasmin_ros import set_ros_loggers
from yasmin_ros.basic_outcomes import ABORT, SUCCEED
from yasmin_ros.yasmin_node import YasminNode

import nectar

from mapping.config import CONFIG_PROFILES, Config
from mapping.states import (
    CaptureAndDetect,
    CenterOnDetection,
    End,
    Initialize,
    LandAndWait,
    NavigateToWaypoint,
    ReturnToLaunch,
    Takeoff,
)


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


def _parse_args(argv: list[str] | None):
    parser = argparse.ArgumentParser(description="CBR 2026 Phase 1 Mapping")
    parser.add_argument(
        "--config",
        default="default",
        choices=list(CONFIG_PROFILES.keys()),
    )
    parser.add_argument("--bases", type=int, default=None)
    parser.add_argument("--search-alt", type=float, default=None)
    parser.add_argument("--center-alt", type=float, default=None)
    parser.add_argument("--duplicate-radius", type=float, default=None)
    parser.add_argument("--grid-spacing", type=float, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--camera", type=str, default=None)
    return parser.parse_known_args(argv)


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    updates: dict = {}
    if args.bases is not None:
        updates["bases"] = args.bases
    if args.search_alt is not None:
        updates["search_alt"] = args.search_alt
    if args.center_alt is not None:
        updates["center_alt"] = args.center_alt
    if args.duplicate_radius is not None:
        updates["duplicate_radius"] = args.duplicate_radius
    if args.grid_spacing is not None:
        updates["grid_spacing"] = args.grid_spacing
    if args.model is not None:
        updates["model_source"] = args.model
    if args.conf is not None:
        updates["yolo_conf"] = args.conf
    if args.camera is not None:
        updates["image_source"] = args.camera
    return replace(cfg, **updates) if updates else cfg


def main(args: list[str] | None = None) -> None:
    input_args = args if args is not None else sys.argv[1:]
    parsed, remaining = _parse_args(input_args)

    rclpy.init(args=[sys.argv[0]] + remaining)
    set_ros_loggers()
    nectar.use_executor(YasminNode.get_instance()._executor)

    profile = CONFIG_PROFILES[parsed.config]
    config = profile() if isinstance(profile, type) else profile
    config = _apply_overrides(config, parsed)

    sm = None
    try:
        yasmin.YASMIN_LOG_INFO(
            f"Phase 1 Mapping config={parsed.config} bases={config.bases}"
        )
        sm = CBRPhase1StateMachine(config)
        outcome = sm()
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
