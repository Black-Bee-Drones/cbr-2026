"""Phase 2 entry point: python3 -m pkg_delivery.mangalarga [--config default|sitl]."""

import argparse
import dataclasses
import sys
from traceback import format_exc

import nectar
import rclpy
import yasmin
from rclpy.utilities import remove_ros_args
from yasmin import Blackboard
from yasmin_ros import set_ros_loggers
from yasmin_ros.yasmin_node import YasminNode

from pkg_delivery.config import CONFIG_PROFILES, Config
from pkg_delivery.mission_state_machine import PkgDeliveryMission


def parse_config(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(prog="mangalarga")
    parser.add_argument("--config", default="default", choices=sorted(CONFIG_PROFILES))
    parser.add_argument("--map-alt", dest="map_altitude", type=float)
    parser.add_argument("--map-speed", dest="map_speed", type=float)
    parser.add_argument("--lane-length", dest="map_lane_length", type=float)
    parser.add_argument(
        "--package-surface-height", dest="map_package_surface_height_m", type=float
    )
    parser.add_argument("--packages-to-deliver", type=int, choices=(1, 2, 3))
    parser.add_argument("--model", dest="ai_model_source")
    parser.add_argument("--conf", dest="yolo_conf", type=float)
    parser.add_argument("--cross-conf", dest="cross_conf", type=float)
    parser.add_argument("--camera", dest="image_source")
    parser.add_argument(
        "--blind-drop",
        action="store_true",
        default=None,
        help="Deliver without vision: descend on the lidar over the configured base.",
    )
    for i in (1, 2, 3):
        parser.add_argument(
            f"--base-{i}",
            dest=f"base_{i}",
            type=float,
            nargs=3,
            metavar=("X", "Y", "Z"),
            help=f"Delivery base {i} position in the takeoff frame (meters).",
        )
    parser.add_argument(
        "--log_detections",
        "--log-detections",
        dest="log_detections",
        type=int,
        choices=(0, 1),
        help="1: save frames, detections and controller CSVs",
    )
    parser.add_argument("--detections-dir", dest="detections_dir")
    parser.add_argument("--land-altitude", dest="landing_altitude", type=float)
    args = vars(parser.parse_args(argv))

    profile = CONFIG_PROFILES[args.pop("config")]
    overrides = {
        k: tuple(v) if isinstance(v, list) else v
        for k, v in args.items()
        if v is not None
    }
    return dataclasses.replace(profile(), **overrides)


def mangalarga() -> None:
    rclpy.init()
    set_ros_loggers()

    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    config = parse_config(remove_ros_args(sys.argv)[1:])
    blackboard = Blackboard()
    sm = None

    try:
        yasmin.YASMIN_LOG_INFO(f"Phase 2 config={config}")
        sm = PkgDeliveryMission(config)
        outcome = sm(blackboard=blackboard)
        yasmin.YASMIN_LOG_INFO(f"Outcome: {outcome}")

    except KeyboardInterrupt:
        if sm is not None and sm.is_running():
            sm.cancel_state()

    except Exception:
        yasmin.YASMIN_LOG_ERROR(f"Mission failed:\n{format_exc()}")

    finally:
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    mangalarga()
