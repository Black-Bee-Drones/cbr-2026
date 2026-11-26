"""Gesture control: every movement and landing comes from the operator.

The camera loop runs inside the state (take_photo, like mapping_v2), so the
drone is commanded from a single thread. After each POUSAR the drone waits
``ground_time`` on the base and takes off again by itself.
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
    fmt_alt,
    hold,
    read_altitude,
    read_height,
    show,
    takeoff_keeping_home,
    takeoff_xy,
)
from interaction.utils.gestures import (
    GESTURE_LABELS,
    SINGLE_ACTIONS,
    Gesture,
    GestureDebouncer,
    Speeds,
    camera_to_body,
    gesture_velocity,
    limit_vertical,
)
from interaction.utils.flight_log import FlightLog
from interaction.utils.recognizer import GestureRecognizer

ALL_COMPLETE = "ALL_COMPLETE"  # every base visited: autonomous takeoff + RTL
GO_HOME = "GO_HOME"  # operator asked to return (airborne): RTL


def cheat_sheet(recognizer: GestureRecognizer) -> str:
    rows: dict[Gesture, list[str]] = {}
    for (left, right), gesture in recognizer.table.items():
        rows.setdefault(gesture, []).append(f"[{left} | {right}]")
    lines = [
        f"  {GESTURE_LABELS[g]:<20} {' ou '.join(pairs)}"
        for g, pairs in sorted(rows.items(), key=lambda item: item[0])
    ]
    return "Gestos (mao esquerda da imagem | mao direita da imagem):\n" + "\n".join(lines)


class GestureControl(State):
    """Executes the operator's gestures until ``bases`` landings are done.

    Continuous gestures are re-sent every frame once confirmed; while a new
    gesture is being confirmed, or no valid gesture is seen, the drone hovers.
    POUSAR lands, counts a base and re-takes off after ``ground_time``.
    RETORNAR goes home.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[ALL_COMPLETE, GO_HOME, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        handler: ImageHandler = blackboard.get("image_handler")
        recognizer: GestureRecognizer = blackboard.get("recognizer")
        home: LocalTarget = blackboard.get("home")
        landings: list = blackboard.get("landings")
        flight: Optional[FlightLog] = blackboard.get("flight_log")

        speeds = Speeds(
            vertical=cfg.velocity_vertical,
            sideways=cfg.velocity_sideways,
            in_out=cfg.velocity_in_out,
            yaw=cfg.velocity_yaw,
        )
        debouncer = GestureDebouncer(cfg.continuous_hold, cfg.single_hold)
        last_command: Optional[Gesture] = None  # last announced command
        last_raw: Optional[Gesture] = None
        last_log = 0.0

        yasmin.YASMIN_LOG_INFO(cheat_sheet(recognizer))
        announce(f"CONTROLE POR GESTOS ATIVO ({len(landings)}/{cfg.bases} bases)")

        try:
            while True:
                frame = handler.take_photo(timeout_sec=cfg.frame_timeout)
                if frame is None:
                    hold(drone)
                    debouncer.reset()
                    last_command = None
                    continue

                reading = recognizer.process(frame)
                if flight is not None:
                    flight.record(frame, reading)
                now = time.time()
                active = debouncer.update(reading.gesture, now)
                height = read_height(drone, home)
                agl = read_altitude(drone, cfg)

                if reading.gesture != last_raw:
                    last_raw = reading.gesture
                    if reading.gesture != Gesture.NADA:
                        yasmin.YASMIN_LOG_INFO(
                            f"Gesto detectado: {GESTURE_LABELS[reading.gesture]} "
                            f"({reading.describe()})"
                        )

                if active == Gesture.RETORNAR:
                    announce("COMANDO: RETORNAR A BASE")
                    hold(drone)
                    return GO_HOME

                if active == Gesture.POUSAR:
                    announce("COMANDO: POUSAR")
                    outcome = self._land_and_retakeoff(blackboard, drone, cfg, home, landings)
                    if outcome is not None:
                        return outcome
                    debouncer.reset()
                    last_command = None
                    continue

                cmd = (0.0, 0.0, 0.0, 0.0)
                if active is None or active in SINGLE_ACTIONS:
                    hold(drone)  # still confirming a gesture
                else:
                    vx, vy, vz, vyaw = gesture_velocity(active, speeds)
                    bx, by = camera_to_body(vx, vy, cfg.camera_facing)
                    vz = limit_vertical(vz, height, agl, cfg.min_agl, cfg.max_height)
                    cmd = (bx, by, vz, vyaw)
                    drone.move_velocity(*cmd)
                    if active != last_command:
                        announce(f"COMANDO: {GESTURE_LABELS[active]}")
                        last_command = active

                pending = debouncer.current not in (None, Gesture.NADA) and active is None
                command = GESTURE_LABELS[last_command] if last_command is not None else "--"
                show(
                    blackboard, "gesture", reading,
                    [
                        f"GESTOS | bases {len(landings)}/{cfg.bases}",
                        f"maos: {reading.describe()}",
                        f"gesto: {GESTURE_LABELS[reading.gesture]}"
                        + (" (confirmando)" if pending else ""),
                        f"comando: {command}",
                        f"cmd fwd {cmd[0]:+.2f} left {cmd[1]:+.2f} up {cmd[2]:+.2f} "
                        f"yaw {cmd[3]:+.2f}",
                        f"altura {fmt_alt(height)} m | agl {fmt_alt(agl)} m | "
                        + " ".join(f"{k} {v:.0f}ms" for k, v in reading.timings.items()),
                    ],
                    progress=debouncer.progress(now) if pending else 0.0,
                )

                if now - last_log >= cfg.status_log_period:
                    last_log = now
                    yasmin.YASMIN_LOG_INFO(
                        f"gesto={GESTURE_LABELS[reading.gesture]} | {reading.describe()}"
                    )

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Gesture control failed: {e}")
            try:
                hold(drone)
            except Exception:
                pass
            return ABORT

    @staticmethod
    def _land_and_retakeoff(
        blackboard: Blackboard,
        drone: VehicleDrone,
        cfg: Config,
        home: LocalTarget,
        landings: list,
    ) -> Optional[str]:
        """Lands, counts the base and takes off again. None = keep going."""
        hold(drone)
        if not drone.land():
            blackboard.set("airborne", bool(drone.is_armed))
            yasmin.YASMIN_LOG_ERROR("Land command failed")
            return ABORT
        blackboard.set("airborne", False)

        xy = takeoff_xy(drone, home) or (math.nan, math.nan)
        landings.append(xy)
        announce(f"POUSO {len(landings)}/{cfg.bases} em ({xy[0]:.2f}, {xy[1]:.2f})")
        drone.delay(cfg.ground_time)

        if len(landings) >= cfg.bases:
            announce_info("Todas as bases visitadas")
            return ALL_COMPLETE  # TAKEOFF_RTL takes off and flies home

        announce_info(f"Decolagem automatica da base {len(landings)}")
        if not takeoff_keeping_home(drone, cfg, home):
            yasmin.YASMIN_LOG_ERROR("Takeoff from base failed")
            return ABORT
        blackboard.set("airborne", True)
        announce(f"CONTROLE POR GESTOS ATIVO ({len(landings)}/{cfg.bases} bases)")
        return None
