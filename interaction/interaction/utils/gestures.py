"""Two-hand pose pairs -> drone commands.

Pure Python (no ROS / GPU imports) so it can be unit tested anywhere.

Each hand gets one pose class from the classifier (``aberta fechada fundo
indicador l``). A gesture is the ordered pair (IMAGE-LEFT hand, IMAGE-RIGHT
hand), exactly as in ``classes.json`` (``esq`` = smaller x). The image is not
mirrored, so with the camera facing the operator the image-left hand is the
operator's RIGHT hand.

Directions are expressed in the CAMERA frame: +x is where the camera looks
(towards the operator), +y is the camera's left. The velocities are rotated to
the drone's body frame according to where the camera is mounted (see
``camera_to_body``).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Mapping, Optional, Sequence

BACKGROUND = "fundo"  # classifier class for "not a hand"


class Gesture(IntEnum):
    NADA = -1  # no valid pair (missing hand, background, unknown combo): hover
    PARAR = 1
    SUBIR = 2
    DESCER = 3
    ESQUERDA = 4
    DIREITA = 5
    FRENTE = 6
    TRAS = 7
    YAW_HORARIO = 8
    YAW_ANTI_HORARIO = 9
    POUSAR = 10
    RETORNAR = 11


# Gesture names in classes.json -> Gesture
JSON_NAMES: dict[str, Gesture] = {
    "stop": Gesture.PARAR,
    "up": Gesture.SUBIR,
    "down": Gesture.DESCER,
    "left": Gesture.ESQUERDA,
    "right": Gesture.DIREITA,
    "forward": Gesture.FRENTE,
    "back": Gesture.TRAS,
    "yaw_ccw": Gesture.YAW_HORARIO,
    "yaw_cc": Gesture.YAW_ANTI_HORARIO,
    "land": Gesture.POUSAR,
    "rtl": Gesture.RETORNAR,
}

# Fired once per uninterrupted hold; everything else is repeated every frame.
SINGLE_ACTIONS = frozenset({Gesture.POUSAR, Gesture.RETORNAR})

# Names shown to the judge in the terminal.
GESTURE_LABELS: dict[Gesture, str] = {
    Gesture.NADA: "NENHUM",
    Gesture.PARAR: "PARAR",
    Gesture.SUBIR: "SUBIR",
    Gesture.DESCER: "DESCER",
    Gesture.ESQUERDA: "ESQUERDA",
    Gesture.DIREITA: "DIREITA",
    Gesture.FRENTE: "FRENTE",
    Gesture.TRAS: "TRAS",
    Gesture.YAW_HORARIO: "GIRAR HORARIO",
    Gesture.YAW_ANTI_HORARIO: "GIRAR ANTI-HORARIO",
    Gesture.POUSAR: "POUSAR",
    Gesture.RETORNAR: "RETORNAR A BASE",
}

PosePair = tuple[str, str]  # (image-left pose, image-right pose)

# (cos, sin) do angulo da camera em relacao ao nariz do drone
_CAMERA_MOUNT = {
    "front": (1.0, 0.0),
    "left": (0.0, 1.0),    # camera olha para a esquerda do drone
    "back": (-1.0, 0.0),
    "right": (0.0, -1.0),
}


def build_table(gestos: Mapping[str, Sequence[Sequence[str]]]) -> dict[PosePair, Gesture]:
    """``classes.json`` "gestos" -> {(image-left pose, image-right pose): Gesture}."""
    table: dict[PosePair, Gesture] = {}
    for name, pairs in gestos.items():
        if name not in JSON_NAMES:
            raise ValueError(f"unknown gesture {name!r} in classes.json")
        for pair in pairs:
            key = (str(pair[0]), str(pair[1]))
            if key in table and table[key] != JSON_NAMES[name]:
                raise ValueError(f"pose pair {key} maps to two gestures")
            table[key] = JSON_NAMES[name]
    return table


def classify(
    table: Mapping[PosePair, Gesture], left: Optional[str], right: Optional[str]
) -> Gesture:
    """Gesture for one frame. Both hands are required; anything unknown hovers."""
    if left is None or right is None or BACKGROUND in (left, right):
        return Gesture.NADA
    return table.get((left, right), Gesture.NADA)


class GestureDebouncer:
    """Confirms a gesture only after it is held for a while.

    ``update`` returns the gesture to execute this frame, or None:

    * continuous gestures are returned on every frame once held for
      ``continuous_hold`` seconds;
    * single actions (land / return) are returned ONCE after
      ``single_hold`` seconds and not again until the gesture changes;
    * NADA and PARAR are returned immediately (stopping never waits).
    """

    def __init__(self, continuous_hold: float, single_hold: float) -> None:
        self.continuous_hold = continuous_hold
        self.single_hold = single_hold
        self.reset()

    def reset(self) -> None:
        self.current: Optional[Gesture] = None
        self.since = 0.0
        self.fired = False

    def held_for(self, now: float) -> float:
        return 0.0 if self.current is None else now - self.since

    def hold_time(self, gesture: Gesture) -> float:
        if gesture in (Gesture.NADA, Gesture.PARAR):
            return 0.0
        return self.single_hold if gesture in SINGLE_ACTIONS else self.continuous_hold

    def progress(self, now: float) -> float:
        """0..1 confirmation progress of the current gesture (for the HUD)."""
        if self.current is None:
            return 0.0
        hold = self.hold_time(self.current)
        return 1.0 if hold <= 0.0 else min(1.0, self.held_for(now) / hold)

    def update(self, gesture: Gesture, now: float) -> Optional[Gesture]:
        if gesture != self.current:
            self.current, self.since, self.fired = gesture, now, False

        if now - self.since < self.hold_time(gesture):
            return None
        if gesture in SINGLE_ACTIONS:
            if self.fired:
                return None
            self.fired = True
        return gesture


@dataclass(frozen=True)
class Speeds:
    vertical: float  # m/s
    sideways: float  # m/s
    in_out: float  # m/s
    yaw: float  # rad/s


def gesture_velocity(gesture: Gesture, speeds: Speeds) -> tuple[float, float, float, float]:
    """(vx, vy, vz, vyaw) in the CAMERA frame; vyaw > 0 is counter-clockwise."""
    s = speeds
    return {
        Gesture.SUBIR: (0.0, 0.0, s.vertical, 0.0),
        Gesture.DESCER: (0.0, 0.0, -s.vertical, 0.0),
        Gesture.ESQUERDA: (0.0, s.sideways, 0.0, 0.0),
        Gesture.DIREITA: (0.0, -s.sideways, 0.0, 0.0),
        Gesture.FRENTE: (s.in_out, 0.0, 0.0, 0.0),
        Gesture.TRAS: (-s.in_out, 0.0, 0.0, 0.0),
        Gesture.YAW_HORARIO: (0.0, 0.0, 0.0, -s.yaw),
        Gesture.YAW_ANTI_HORARIO: (0.0, 0.0, 0.0, s.yaw),
    }.get(gesture, (0.0, 0.0, 0.0, 0.0))


def camera_to_body(vx: float, vy: float, facing: str) -> tuple[float, float]:
    """Velocidade no referencial da camera (frente, esquerda) -> corpo (frente, esquerda)."""
    if facing not in _CAMERA_MOUNT:
        raise ValueError(
            f"camera_facing must be one of {sorted(_CAMERA_MOUNT)}, got {facing!r}"
        )
    c, s = _CAMERA_MOUNT[facing]
    # + 0.0 turns -0.0 into 0.0, so the terminal never prints -0.00
    return vx * c - vy * s + 0.0, vx * s + vy * c + 0.0


def limit_vertical(
    vz: float,
    height: Optional[float],
    agl: Optional[float],
    min_agl: float,
    max_height: float,
) -> float:
    """Blocks climbing above ``max_height`` (above the takeoff surface) and
    descending below ``min_agl`` (above whatever is underneath: floor, maze
    roof, a suspended base). Unknown altitude blocks vertical motion."""
    if vz > 0.0 and (height is None or height >= max_height):
        return 0.0
    if vz < 0.0 and (agl is None or agl <= min_agl):
        return 0.0
    return vz
