"""Command line of the mission: the settings tuned at the arena.

Each flag overrides one Config field of the selected --config profile.
"""

from __future__ import annotations

import argparse
import dataclasses
from math import isfinite
from typing import Callable

from pkg_delivery.config import CONFIG_PROFILES, Config


def _float_type(
    description: str, valid: Callable[[float], bool]
) -> Callable[[str], float]:
    def convert(text: str) -> float:
        value = float(text)
        if not isfinite(value) or not valid(value):
            raise argparse.ArgumentTypeError(f"{text!r} must be {description}")
        return value

    convert.__name__ = "number"
    return convert


FINITE = _float_type("a finite number", lambda _: True)
POSITIVE = _float_type("greater than 0", lambda v: v > 0)
CONFIDENCE = _float_type("in (0, 1]", lambda v: 0 < v <= 1)

# flag, Config field, type, help
_OPTIONS = (
    ("--takeoff-height", "takeoff_height", POSITIVE, "First takeoff height (m)."),
    ("--map-alt", "map_altitude", POSITIVE, "Search altitude, takeoff frame (m)."),
    ("--lane-length", "map_lane_length", POSITIVE, "Search lane length (m)."),
    (
        "--package-surface-height",
        "map_package_surface_height_m",
        FINITE,
        "Package surface height, takeoff frame (m).",
    ),
    (
        "--land-altitude",
        "landing_altitude",
        POSITIVE,
        "Height above target to land (m).",
    ),
    ("--conf", "yolo_conf", CONFIDENCE, "Package confidence while tracking."),
    ("--search-conf", "search_conf", CONFIDENCE, "Package confidence during search."),
    ("--cross-conf", "cross_conf", CONFIDENCE, "Delivery/home cross confidence."),
    ("--camera-offset-x", "camera_offset_x", FINITE, "Camera forward of center (m)."),
    ("--camera-offset-y", "camera_offset_y", FINITE, "Camera left of center (m)."),
    ("--pwm-aux", "pwm_aux_out", FINITE, "Pixhawk pwm port"),
    ("--pwm-open", "pwm_value_open", FINITE, "Open gripper"),
    ("--pwm-close", "pwm_value_close", FINITE, "Close gripper"),
    ("--pwm-neutral", "pwm_value_neutral", FINITE, "Stop gripper"),
)


def _defaults(field: str) -> str:
    values = {
        name: getattr(profile(), field) for name, profile in CONFIG_PROFILES.items()
    }
    if len({repr(v) for v in values.values()}) == 1:
        return f"[default: {next(iter(values.values()))}]"
    return "[" + ", ".join(f"{name}: {value}" for name, value in values.items()) + "]"


def build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: a mistyped flag must fail, not set a similar setting.
    parser = argparse.ArgumentParser(prog="mangalarga", allow_abbrev=False)
    parser.add_argument("--config", default="default", choices=sorted(CONFIG_PROFILES))
    for flag, field, kind, text in _OPTIONS:
        parser.add_argument(
            flag, dest=field, type=kind, help=f"{text} {_defaults(field)}"
        )
    for i in (1, 2, 3):
        parser.add_argument(
            f"--base-{i}",
            dest=f"base_{i}",
            type=FINITE,
            nargs=3,
            metavar=("X", "Y", "Z"),
            help=f"Base {i} position, takeoff frame (m). {_defaults(f'base_{i}')}",
        )
    parser.add_argument(
        "--packages-to-deliver",
        type=int,
        choices=(1, 2, 3),
        help=f"Packages to deliver. {_defaults('packages_to_deliver')}",
    )
    parser.add_argument(
        "--blind-drop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Deliver on the lidar over the configured base, without the cross. "
        f"{_defaults('blind_drop')}",
    )
    parser.add_argument(
        "--blind-drop-land",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="With --blind-drop, land on the configured base instead of releasing "
        f"in a hover. {_defaults('blind_drop_land')}",
    )
    parser.add_argument(
        "--log-detections",
        "--log_detections",
        dest="log_detections",
        action="store_true",
        default=None,
        help="Save frames, detections and controller CSVs.",
    )
    return parser


def parse_config(argv: list[str]) -> Config:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    profile = CONFIG_PROFILES[args.pop("config")]
    overrides = {
        k: tuple(v) if isinstance(v, list) else v
        for k, v in args.items()
        if v is not None
    }
    try:
        return dataclasses.replace(profile(), **overrides)
    except ValueError as exc:
        parser.error(str(exc))
