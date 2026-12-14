"""Approach the operator and recognize them before gesture control starts.

Rules (FASE 3): after takeoff, on a command from the team computer the drone
approaches the operator at the arena centre autonomously, then must detect and
recognize the operator and show it in the terminal. Human tracking (detect and
follow) is forbidden, so the approach flies to a fixed point and never steers
on the detections.

Plan: the drone takes off from the SW pad looking north, climbs above the
Phase 4 maze, turns 90 deg right and moves RIGHT of the takeoff heading (east)
over it. The operator at the centre X is then on the drone's left, where the
C920 looks.
"""
from __future__ import annotations

import time
from typing import Optional

import yasmin
from nectar.control import AltitudeSource, MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from interaction.config import Config
from interaction.states.common import (
    announce,
    announce_info,
    fmt_alt,
    hold,
    read_height,
    show,
)
from interaction.utils.flight_log import FlightLog
from interaction.utils.recognizer import GestureRecognizer

# approach_left / approach_forward are sent mirrored: a positive approach_left
# moves to the RIGHT of the takeoff heading, a positive approach_forward moves back.
TAKEOFF_FLIP = -1


class ApproachOperator(State):
    """Sobe a ``approach_height``, gira ``approach_yaw`` e desliza ate o ponto."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")

        def move(x: float, y: float, yaw: float, label: str) -> None:
            ok = drone.move_to(
                x=x,
                y=y,
                z=cfg.approach_height,
                yaw=yaw,
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,  # lidar would read the maze roof
                method=NavigationMethod.PID,
                precision=cfg.approach_precision,
                timeout=cfg.approach_timeout,
            )
            hold(drone)
            if not ok:
                yasmin.YASMIN_LOG_WARN(f"Approach ({label}): point not reached precisely")

        try:
            if cfg.confirm_approach:
                hold(drone)
                input("ENTER para iniciar a tarefa (aproximar do operador) ")

            # takeoff frame: x forward, y left
            x = TAKEOFF_FLIP * cfg.approach_forward
            y = TAKEOFF_FLIP * cfg.approach_left
            side = "esquerda" if y > 0 else "direita"
            ahead = "a frente" if x >= 0 else "atras"
            turn = abs(cfg.approach_yaw) > 1e-3  # --realsense: no yaw, D435i already at +x
            announce_info(
                f"Aproximando do operador: subir a {cfg.approach_height:.2f} m, "
                + (f"girar {cfg.approach_yaw:+.0f} deg, " if turn else "sem girar, ")
                + f"depois {abs(y):.2f} m a {side} / "
                f"{abs(x):.2f} m {ahead} da decolagem (camera {cfg.camera_facing})"
            )
            move(0.0, 0.0, 0.0, "climb")                   # sobe mantendo o yaw do takeoff
            if turn:
                move(0.0, 0.0, cfg.approach_yaw, "turn")   # gira no lugar (-90 = direita)
            move(x, y, cfg.approach_yaw, "slide")
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Approach failed: {e}")
            try:
                hold(drone)
            except Exception:
                pass
            return ABORT


class RecognizeOperator(State):
    """Hovers until both of the operator's hands are seen for a few frames."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        handler: ImageHandler = blackboard.get("image_handler")
        recognizer: GestureRecognizer = blackboard.get("recognizer")
        flight: Optional[FlightLog] = blackboard.get("flight_log")

        announce_info(
            f"Procurando operador (duas maos por {cfg.recognize_confirm_frames} frames)..."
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
                if flight is not None:
                    flight.record(frame, reading)
                streak = streak + 1 if reading.valid_hands >= 2 else 0
                height = read_height(drone, blackboard.get("home"))
                show(
                    blackboard, "recognize", reading,
                    [
                        "RECONHECENDO OPERADOR",
                        f"maos {reading.valid_hands} | frames {streak}/"
                        f"{cfg.recognize_confirm_frames}",
                        f"altura {fmt_alt(height)} m",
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
