"""Two-hand finger gestures -> drone commands.

Pure Python (no ROS / MediaPipe imports) so it can be unit tested anywhere.

Gesture table (same as cbr-2025 ``interaction/old``): the key is the raised
fingers of the operator's RIGHT hand followed by the LEFT hand, each as
(thumb, index, middle, ring, pinky).

Directions are expressed in the CAMERA frame: +x is where the camera looks
(towards the operator), +y is the camera's left. With a front camera this is
exactly the 2025 behaviour; with the camera mounted backwards the velocities
are flipped before being sent to the drone (see ``camera_to_body``), so the
operator sees the same response either way.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Sequence


class Gesture(IntEnum):
    NADA = -1
    POUSAR = 1
    SUBIR = 2
    DESCER = 3
    ESQUERDA = 4
    DIREITA = 5
    FRENTE = 11
    TRAS = 12
    YAW_HORARIO = 13
    YAW_ANTI_HORARIO = 14
    DECOLAR = 15


Fingers = tuple[int, int, int, int, int]

# (right hand) + (left hand) -> gesture
GESTURE_TABLE: dict[tuple[int, ...], Gesture] = {
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0): Gesture.NADA,
    (1, 0, 0, 0, 0, 1, 0, 0, 0, 0): Gesture.POUSAR,
    (0, 1, 0, 0, 0, 0, 1, 0, 0, 0): Gesture.SUBIR,
    (1, 1, 0, 0, 0, 1, 1, 0, 0, 0): Gesture.DESCER,
    (0, 1, 0, 0, 0, 0, 0, 0, 0, 0): Gesture.ESQUERDA,
    (0, 0, 0, 0, 0, 0, 1, 0, 0, 0): Gesture.DIREITA,
    (0, 1, 1, 1, 1, 0, 1, 1, 1, 1): Gesture.FRENTE,
    (0, 1, 1, 1, 0, 0, 1, 1, 1, 0): Gesture.TRAS,
    (0, 0, 0, 0, 1, 0, 0, 0, 0, 0): Gesture.YAW_HORARIO,
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 1): Gesture.YAW_ANTI_HORARIO,
    (0, 1, 0, 0, 1, 0, 1, 0, 0, 1): Gesture.DECOLAR,
}

# Fired once per uninterrupted hold; everything else is repeated every frame.
SINGLE_ACTIONS = frozenset({Gesture.POUSAR, Gesture.DECOLAR})

# Names shown to the judge in the terminal.
GESTURE_LABELS: dict[Gesture, str] = {
    Gesture.NADA: "PARAR",
    Gesture.POUSAR: "POUSAR",
    Gesture.SUBIR: "SUBIR",
    Gesture.DESCER: "DESCER",
    Gesture.ESQUERDA: "ESQUERDA",
    Gesture.DIREITA: "DIREITA",
    Gesture.FRENTE: "FRENTE",
    Gesture.TRAS: "TRAS",
    Gesture.YAW_HORARIO: "GIRAR HORARIO",
    Gesture.YAW_ANTI_HORARIO: "GIRAR ANTI-HORARIO",
    Gesture.DECOLAR: "DECOLAR",
}

# MediaPipe landmark indices used by fingers_up()
_THUMB_IP, _THUMB_TIP = 3, 4
_TIPS = (8, 12, 16, 20)  # index, middle, ring, pinky
_PIPS = (6, 10, 14, 18)

RIGHT, LEFT = "Right", "Left"


def operator_side(mediapipe_label: str, swap: bool) -> str:
    """Operator's real hand from MediaPipe's handedness label.

    MediaPipe assumes a mirrored (selfie) image. For a normal camera looking
    at the operator its labels are swapped, so ``swap`` should be True. This
    is what cvzone's ``flipType=True`` did in 2025.
    """
    if not swap:
        return mediapipe_label
    return LEFT if mediapipe_label == RIGHT else RIGHT


def assign_sides(labels: Sequence[str], center_xs: Sequence[float], swap: bool) -> list[str]:
    """Operator side of each hand; fixes MediaPipe giving two hands the same label.

    When both hands get the same label they are split by image position: for
    a normal (non-mirrored, ``swap=True``) camera facing the operator, their
    right hand is on the image's LEFT; for a mirrored image it is on the right.
    """
    sides = [operator_side(label, swap) for label in labels]
    if len(sides) == 2 and sides[0] == sides[1]:
        right_first = center_xs[0] < center_xs[1]
        if not swap:
            right_first = not right_first
        sides = [RIGHT, LEFT] if right_first else [LEFT, RIGHT]
    return sides


def fingers_up(landmarks: Sequence, side: str) -> Fingers:
    """Raised fingers (thumb..pinky) from 21 normalized image landmarks.

    Same rule as cvzone's ``HandDetector.fingersUp`` (used in 2025), applied
    to the operator's real ``side``: the thumb is open when its tip is
    farther out than the IP joint along x, the other fingers when the tip is
    above the PIP joint (image y grows downwards). Assumes palms facing the
    camera.

    nectar's ``HandTracker.raised_fingers`` is not used: it applies the
    right-hand thumb rule to MediaPipe's raw (mirrored) label, which with a
    non-mirrored camera is the operator's LEFT hand, so the thumb reads
    inverted compared to 2025.
    """
    tip, ip = landmarks[_THUMB_TIP], landmarks[_THUMB_IP]
    if side == RIGHT:
        thumb = 1 if tip.x > ip.x else 0
    else:
        thumb = 1 if tip.x < ip.x else 0
    others = [1 if landmarks[t].y < landmarks[p].y else 0 for t, p in zip(_TIPS, _PIPS)]
    return (thumb, *others)  # type: ignore[return-value]


def classify(right: Optional[Fingers], left: Optional[Fingers]) -> Gesture:
    """Gesture for one frame. Both hands are required; unknown combos stop."""
    if right is None or left is None:
        return Gesture.NADA
    return GESTURE_TABLE.get(tuple(right) + tuple(left), Gesture.NADA)


class GestureDebouncer:
    """Confirms a gesture only after it is held for a while.

    ``update`` returns the gesture to execute this frame, or None:

    * continuous gestures are returned on every frame once held for
      ``continuous_hold`` seconds;
    * single actions (land / takeoff) are returned ONCE after
      ``single_hold`` seconds and not again until the gesture changes;
    * NADA is returned immediately (stopping never waits).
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
        if gesture == Gesture.NADA:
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
    """Camera-frame horizontal velocity -> body FLU (what move_velocity expects)."""
    if facing == "front":
        return vx, vy
    if facing == "back":
        return 0.0 - vx, 0.0 - vy  # 0.0 - x avoids printing -0.00
    raise ValueError(f"camera_facing must be 'front' or 'back', got {facing!r}")


def limit_vertical(vz: float, alt: Optional[float], min_alt: float, max_alt: float) -> float:
    """Blocks climbing above max_alt / descending below min_alt (or blind)."""
    if alt is None:
        return 0.0
    if vz > 0.0 and alt >= max_alt:
        return 0.0
    if vz < 0.0 and alt <= min_alt:
        return 0.0
    return vz
