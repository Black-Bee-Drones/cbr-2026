"""Gesture control: every movement, landing and re-takeoff comes from the operator.

Port of cbr-2025 ``interaction/old/gesture_control_state.py`` on nectar:
the camera loop runs inside the state (take_photo, like mapping_v2) instead of
an ImageHandler callback, so the drone is commanded from a single thread.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import yasmin
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT

from interaction.config import Config
from interaction.states.common import (
    announce,
    announce_info,
    announce_warn,
    hold,
    read_altitude,
    show,
    takeoff_keeping_home,
    takeoff_xy,
)
from interaction.utils.gestures import (
    GESTURE_LABELS,
    GESTURE_TABLE,
    SINGLE_ACTIONS,
    Gesture,
    GestureDebouncer,
    Speeds,
    camera_to_body,
    gesture_velocity,
    limit_vertical,
)
from interaction.utils.recognizer import GestureRecognizer

ALL_COMPLETE = "ALL_COMPLETE"


def _cheat_sheet() -> str:
    rows = []
    for key, gesture in GESTURE_TABLE.items():
        right = "".join(str(f) for f in key[:5])
        left = "".join(str(f) for f in key[5:])
        rows.append(f"  D[{right}] E[{left}] -> {GESTURE_LABELS[gesture]}")
    return "Gestos (dedo polegar..minimo, 1 = levantado):\n" + "\n".join(rows)


class GestureControl(State):
    """Executes the operator's gestures until ``bases`` landings are done.

    Flying: continuous gestures are re-sent every frame once confirmed; while
    a new gesture is still being confirmed, or no valid gesture is seen, the
    drone hovers. POUSAR lands and counts a base.
    On a base: only DECOLAR is accepted (after ``min_ground_time``).
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[ALL_COMPLETE, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        handler: ImageHandler = blackboard.get("image_handler")
        recognizer: GestureRecognizer = blackboard.get("recognizer")
        home: LocalTarget = blackboard.get("home")
        landings: list = blackboard.get("landings")

        speeds = Speeds(
            vertical=cfg.velocity_vertical,
            sideways=cfg.velocity_sideways,
            in_out=cfg.velocity_in_out,
            yaw=cfg.velocity_yaw,
        )
        debouncer = GestureDebouncer(cfg.continuous_hold, cfg.single_hold)
        airborne: bool = blackboard.get("airborne")
        landed_at = time.time()
        last_command: Optional[Gesture] = None  # last announced command
        last_raw: Optional[Gesture] = None
        last_log = 0.0

        yasmin.YASMIN_LOG_INFO(_cheat_sheet())
        announce(f"CONTROLE POR GESTOS ATIVO ({len(landings)}/{cfg.bases} bases)")

        try:
            while True:
                frame = handler.take_photo(timeout_sec=cfg.frame_timeout)
                if frame is None:
                    if airborne:
                        hold(drone)
                    debouncer.reset()
                    last_command = None
                    continue

                reading = recognizer.process(frame)
                now = time.time()
                active = debouncer.update(reading.gesture, now)
                alt = read_altitude(drone, cfg)

                if reading.gesture != last_raw:
                    last_raw = reading.gesture
                    if reading.gesture != Gesture.NADA:
                        yasmin.YASMIN_LOG_INFO(
                            f"Gesto detectado: {GESTURE_LABELS[reading.gesture]} "
                            f"({reading.describe()})"
                        )

                cmd = (0.0, 0.0, 0.0, 0.0)
                if airborne:
                    if active == Gesture.POUSAR:
                        announce("COMANDO: POUSAR")
                        hold(drone)
                        if not drone.land():
                            airborne = bool(drone.is_armed)
                            blackboard.set("airborne", airborne)
                            yasmin.YASMIN_LOG_ERROR("Land command failed")
                            return ABORT
                        airborne = False
                        blackboard.set("airborne", False)
                        xy = takeoff_xy(drone, home) or (math.nan, math.nan)
                        landings.append(xy)
                        announce(
                            f"POUSO {len(landings)}/{cfg.bases} em "
                            f"({xy[0]:.2f}, {xy[1]:.2f})"
                        )
                        landed_at = time.time()
                        debouncer.reset()
                        last_command = None
                        if len(landings) >= cfg.bases:
                            drone.delay(cfg.min_ground_time)
                            announce_info("Todas as bases visitadas")
                            return ALL_COMPLETE
                        continue

                    if active is None or active in SINGLE_ACTIONS:
                        # Confirming a new gesture (or DECOLAR while flying): hover.
                        hold(drone)
                        last_command = None
                    else:
                        vx, vy, vz, vyaw = gesture_velocity(active, speeds)
                        bx, by = camera_to_body(vx, vy, cfg.camera_facing)
                        vz = limit_vertical(vz, alt, cfg.min_altitude, cfg.max_altitude)
                        cmd = (bx, by, vz, vyaw)
                        drone.move_velocity(*cmd)
                        if active != last_command:
                            announce(f"COMANDO: {GESTURE_LABELS[active]}")
                            last_command = active

                elif active == Gesture.DECOLAR:
                    if now - landed_at < cfg.min_ground_time:
                        announce_warn("DECOLAR ignorado: aguardando tempo minimo na base")
                        debouncer.reset()  # keep holding the gesture to retry
                    else:
                        announce("COMANDO: DECOLAR")
                        if not takeoff_keeping_home(drone, cfg, home):
                            yasmin.YASMIN_LOG_ERROR("Takeoff from base failed")
                            return ABORT
                        airborne = True
                        blackboard.set("airborne", True)
                        debouncer.reset()
                        last_command = None
                        continue

                pending = debouncer.current not in (None, Gesture.NADA) and active is None
                show(
                    blackboard, "gesture", reading,
                    [
                        f"GESTOS | {'voando' if airborne else 'na base'} | "
                        f"bases {len(landings)}/{cfg.bases}",
                        f"maos: {reading.describe()}",
                        f"gesto: {GESTURE_LABELS[reading.gesture]}"
                        + (" (confirmando)" if pending else ""),
                        f"comando: {GESTURE_LABELS[last_command] if last_command else '--'}",
                        f"cmd fwd {cmd[0]:+.2f} left {cmd[1]:+.2f} up {cmd[2]:+.2f} "
                        f"yaw {cmd[3]:+.2f}",
                        f"alt {alt:.2f} m" if alt is not None else "alt --",
                    ],
                    progress=debouncer.progress(now) if pending else 0.0,
                )

                if now - last_log >= cfg.status_log_period:
                    last_log = now
                    yasmin.YASMIN_LOG_INFO(
                        f"[{'voando' if airborne else 'na base'}] "
                        f"gesto={GESTURE_LABELS[reading.gesture]} | {reading.describe()}"
                    )

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Gesture control failed: {e}")
            if airborne:
                try:
                    hold(drone)
                except Exception:
                    pass
            return ABORT
