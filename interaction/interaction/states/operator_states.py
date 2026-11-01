"""Approach the operator and recognize them before gesture control starts.

Rules (FASE 3): after takeoff, on a command from the team computer the drone
approaches the operator at the arena centre autonomously, then must detect and
recognize the operator and show it in the terminal. Human tracking (detect and
follow) is forbidden, so the approach flies to a fixed point and never steers
on the detections.
"""
from __future__ import annotations

import time

import yasmin
from nectar.control import MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from interaction.config import Config
from interaction.states.common import (
    altitude_source,
    announce,
    announce_info,
    hold,
    read_altitude,
    show,
)
from interaction.utils.geometry import standoff_target
from interaction.utils.recognizer import GestureRecognizer


class ApproachOperator(State):
    """Flies to ``operator_standoff`` m from the operator with the camera on them."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")

        try:
            x, y, yaw = standoff_target(
                cfg.operator_x, cfg.operator_y, cfg.operator_standoff, cfg.camera_facing
            )
            if cfg.confirm_approach:
                hold(drone)
                input("ENTER para iniciar a tarefa (aproximar do operador) ")

            announce_info(
                f"Aproximando do operador: ponto ({x:.2f}, {y:.2f}) alt "
                f"{cfg.operator_altitude:.2f} yaw {yaw:+.0f} deg (camera {cfg.camera_facing})"
            )
            ok = drone.move_to(
                x=x,
                y=y,
                z=cfg.operator_altitude,
                yaw=yaw,
                reference=MoveReference.TAKEOFF,
                altitude_source=altitude_source(cfg),
                method=NavigationMethod.PID,
                precision=cfg.approach_precision,
                timeout=cfg.approach_timeout,
            )
            hold(drone)
            if not ok:
                yasmin.YASMIN_LOG_WARN("Approach: point not reached precisely, continuing")
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Approach failed: {e}")
            try:
                hold(drone)
            except Exception:
                pass
            return ABORT


class RecognizeOperator(State):
    """Hovers until the operator's hands are seen for a few consecutive frames."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        handler: ImageHandler = blackboard.get("image_handler")
        recognizer: GestureRecognizer = blackboard.get("recognizer")

        announce_info(
            f"Procurando operador ({cfg.recognize_min_hands} maos por "
            f"{cfg.recognize_confirm_frames} frames)..."
        )
        start = time.time()
        last_log = 0.0
        streak = 0
        try:
            while time.time() - start < cfg.recognize_timeout:
                hold(drone)
                frame = handler.take_photo(timeout_sec=cfg.frame_timeout)
                if frame is None:
                    continue

                reading = recognizer.process(frame)
                streak = streak + 1 if len(reading.hands) >= cfg.recognize_min_hands else 0
                alt = read_altitude(drone, cfg)
                show(
                    blackboard, "recognize", reading,
                    [
                        "RECONHECENDO OPERADOR",
                        f"maos {len(reading.hands)} | frames {streak}/"
                        f"{cfg.recognize_confirm_frames}",
                        f"alt {alt:.2f} m" if alt is not None else "alt --",
                    ],
                    progress=streak / max(1, cfg.recognize_confirm_frames),
                )

                if streak >= cfg.recognize_confirm_frames:
                    announce(f"OPERADOR RECONHECIDO: {reading.describe()}")
                    return SUCCEED

                now = time.time()
                if now - last_log >= cfg.status_log_period:
                    last_log = now
                    yasmin.YASMIN_LOG_INFO(f"Procurando operador: {reading.describe()}")

            yasmin.YASMIN_LOG_ERROR(
                f"Operator not recognized within {cfg.recognize_timeout:.0f} s"
            )
            return ABORT
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Recognize failed: {e}")
            return ABORT
        finally:
            try:
                hold(drone)
            except Exception:
                pass
