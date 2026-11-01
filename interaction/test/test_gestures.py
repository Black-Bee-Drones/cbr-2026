"""Unit tests for the ROS-free gesture logic and geometry."""
import math
from types import SimpleNamespace

import pytest

from interaction.utils.geometry import standoff_target, world_to_takeoff
from interaction.utils.gestures import (
    GESTURE_LABELS,
    GESTURE_TABLE,
    LEFT,
    RIGHT,
    SINGLE_ACTIONS,
    Gesture,
    GestureDebouncer,
    Speeds,
    assign_sides,
    camera_to_body,
    classify,
    fingers_up,
    gesture_velocity,
    limit_vertical,
    operator_side,
)

SPEEDS = Speeds(vertical=0.2, sideways=0.3, in_out=0.4, yaw=0.1)


def _hand(side: str, fingers) -> list:
    """21 normalized landmarks that read as ``fingers`` for ``side``."""
    lm = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    thumb, *others = fingers
    lm[3] = SimpleNamespace(x=0.5, y=0.5)
    out = 0.05 if side == RIGHT else -0.05  # thumb open = farther out along x
    lm[4] = SimpleNamespace(x=0.5 + (out if thumb else -out), y=0.5)
    for tip, pip, up in zip((8, 12, 16, 20), (6, 10, 14, 18), others):
        lm[pip] = SimpleNamespace(x=0.5, y=0.5)
        lm[tip] = SimpleNamespace(x=0.5, y=0.4 if up else 0.6)
    return lm


# -- table ------------------------------------------------------------------

def test_table_matches_2025():
    # Same 11 entries as cbr-2025 interaction/old (ids included).
    assert {g.value for g in GESTURE_TABLE.values()} == {-1, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15}
    assert len(GESTURE_TABLE) == 11
    assert all(len(k) == 10 for k in GESTURE_TABLE)
    assert set(GESTURE_LABELS) == set(Gesture)


@pytest.mark.parametrize("key,gesture", list(GESTURE_TABLE.items()))
def test_classify_every_entry(key, gesture):
    assert classify(key[:5], key[5:]) == gesture


def test_classify_needs_both_hands_and_known_combo():
    assert classify(None, (0, 1, 0, 0, 0)) == Gesture.NADA
    assert classify((0, 1, 0, 0, 0), None) == Gesture.NADA
    assert classify((1, 1, 1, 1, 1), (1, 1, 1, 1, 1)) == Gesture.NADA  # not in the table


# -- fingers / handedness ---------------------------------------------------

@pytest.mark.parametrize("side", [RIGHT, LEFT])
@pytest.mark.parametrize(
    "fingers", [(0, 0, 0, 0, 0), (1, 0, 0, 0, 0), (0, 1, 1, 1, 1), (1, 1, 0, 0, 1)]
)
def test_fingers_up_roundtrip(side, fingers):
    assert fingers_up(_hand(side, fingers), side) == fingers


def test_thumb_depends_on_side():
    lm = _hand(RIGHT, (1, 0, 0, 0, 0))
    assert fingers_up(lm, RIGHT)[0] == 1
    assert fingers_up(lm, LEFT)[0] == 0


def test_operator_side_swaps_for_non_mirrored_camera():
    assert operator_side("Right", swap=True) == LEFT
    assert operator_side("Left", swap=True) == RIGHT
    assert operator_side("Right", swap=False) == RIGHT


def test_assign_sides_uses_labels_when_distinct():
    assert assign_sides(["Left", "Right"], [500.0, 100.0], swap=True) == [RIGHT, LEFT]


def test_assign_sides_splits_duplicate_labels_by_position():
    # Non-mirrored camera: operator's right hand is on the image's left.
    assert assign_sides(["Right", "Right"], [100.0, 500.0], swap=True) == [RIGHT, LEFT]
    assert assign_sides(["Left", "Left"], [500.0, 100.0], swap=True) == [LEFT, RIGHT]
    # Mirrored image: the other way round.
    assert assign_sides(["Right", "Right"], [100.0, 500.0], swap=False) == [LEFT, RIGHT]


def test_assign_sides_single_hand():
    assert assign_sides(["Right"], [100.0], swap=True) == [LEFT]


# -- debouncer --------------------------------------------------------------

def test_continuous_fires_after_hold_and_repeats():
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    assert d.update(Gesture.SUBIR, 0.0) is None
    assert d.update(Gesture.SUBIR, 0.2) is None
    assert d.update(Gesture.SUBIR, 0.3) == Gesture.SUBIR
    assert d.update(Gesture.SUBIR, 0.4) == Gesture.SUBIR


def test_single_fires_once_per_hold():
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    assert d.update(Gesture.POUSAR, 0.0) is None
    assert d.update(Gesture.POUSAR, 0.9) is None
    assert d.update(Gesture.POUSAR, 1.0) == Gesture.POUSAR
    assert d.update(Gesture.POUSAR, 1.5) is None
    assert d.update(Gesture.POUSAR, 5.0) is None
    # Breaking the hold re-arms it.
    assert d.update(Gesture.NADA, 5.1) == Gesture.NADA
    assert d.update(Gesture.POUSAR, 5.2) is None
    assert d.update(Gesture.POUSAR, 6.2) == Gesture.POUSAR


def test_change_restarts_confirmation_and_stop_is_immediate():
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    d.update(Gesture.SUBIR, 0.0)
    assert d.update(Gesture.SUBIR, 0.5) == Gesture.SUBIR
    assert d.update(Gesture.DESCER, 0.6) is None
    assert d.update(Gesture.DESCER, 0.8) is None
    assert d.update(Gesture.DESCER, 0.9) == Gesture.DESCER
    assert d.update(Gesture.NADA, 1.0) == Gesture.NADA


def test_progress_and_reset():
    d = GestureDebouncer(continuous_hold=0.4, single_hold=1.0)
    d.update(Gesture.FRENTE, 0.0)
    assert d.progress(0.2) == pytest.approx(0.5)
    assert d.progress(1.0) == 1.0
    d.reset()
    assert d.current is None and d.progress(1.0) == 0.0


# -- velocities -------------------------------------------------------------

def test_velocity_mapping_camera_frame():
    assert gesture_velocity(Gesture.SUBIR, SPEEDS) == (0.0, 0.0, 0.2, 0.0)
    assert gesture_velocity(Gesture.DESCER, SPEEDS) == (0.0, 0.0, -0.2, 0.0)
    assert gesture_velocity(Gesture.ESQUERDA, SPEEDS) == (0.0, 0.3, 0.0, 0.0)
    assert gesture_velocity(Gesture.DIREITA, SPEEDS) == (0.0, -0.3, 0.0, 0.0)
    assert gesture_velocity(Gesture.FRENTE, SPEEDS) == (0.4, 0.0, 0.0, 0.0)
    assert gesture_velocity(Gesture.TRAS, SPEEDS) == (-0.4, 0.0, 0.0, 0.0)
    # nectar: vyaw > 0 is counter-clockwise
    assert gesture_velocity(Gesture.YAW_HORARIO, SPEEDS) == (0.0, 0.0, 0.0, -0.1)
    assert gesture_velocity(Gesture.YAW_ANTI_HORARIO, SPEEDS) == (0.0, 0.0, 0.0, 0.1)
    for g in (Gesture.NADA, *SINGLE_ACTIONS):
        assert gesture_velocity(g, SPEEDS) == (0.0, 0.0, 0.0, 0.0)


def test_camera_to_body():
    assert camera_to_body(0.4, 0.3, "front") == (0.4, 0.3)
    # Back camera: "FRENTE" (towards the operator) is body backwards.
    assert camera_to_body(0.4, 0.3, "back") == (-0.4, -0.3)
    with pytest.raises(ValueError):
        camera_to_body(0.0, 0.0, "down")


def test_limit_vertical():
    assert limit_vertical(0.2, 1.0, 0.6, 2.5) == 0.2
    assert limit_vertical(0.2, 2.5, 0.6, 2.5) == 0.0
    assert limit_vertical(-0.2, 0.6, 0.6, 2.5) == 0.0
    assert limit_vertical(-0.2, 2.5, 0.6, 2.5) == -0.2
    assert limit_vertical(0.2, None, 0.6, 2.5) == 0.0


# -- geometry ---------------------------------------------------------------

def test_sitl_operator_position_in_takeoff_frame():
    # mapping_v2 SITL spawn: (-3.0, -3.25) facing -Y; arena centre (0, 0).
    x, y = world_to_takeoff(0.0, 0.0, -3.0, -3.25, -math.pi / 2)
    assert (x, y) == (pytest.approx(-3.25), pytest.approx(3.0))


@pytest.mark.parametrize("facing", ["front", "back"])
def test_standoff_target_frames_operator(facing):
    op = (-3.25, 3.0)
    x, y, yaw_deg = standoff_target(op[0], op[1], 1.5, facing)
    assert math.hypot(op[0] - x, op[1] - y) == pytest.approx(1.5)
    yaw = math.radians(yaw_deg)
    cam = yaw if facing == "front" else yaw + math.pi
    to_op = math.atan2(op[1] - y, op[0] - x)
    assert math.cos(cam - to_op) == pytest.approx(1.0)


def test_standoff_closer_than_standoff_stays_home():
    x, y, _ = standoff_target(1.0, 0.0, 1.5, "front")
    assert (x, y) == (0.0, 0.0)


def test_standoff_rejects_bad_input():
    with pytest.raises(ValueError):
        standoff_target(0.0, 0.0, 1.5, "front")
    with pytest.raises(ValueError):
        standoff_target(1.0, 1.0, 1.5, "up")
