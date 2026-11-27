"""Unit tests for the ROS-free gesture logic, geometry and box selection."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from interaction.utils.geometry import world_to_takeoff
from interaction.utils.gestures import (
    GESTURE_LABELS,
    JSON_NAMES,
    SINGLE_ACTIONS,
    Gesture,
    GestureDebouncer,
    Speeds,
    build_table,
    camera_to_body,
    classify,
    gesture_velocity,
    limit_vertical,
)

SPEEDS = Speeds(vertical=0.2, sideways=0.3, in_out=0.4, yaw=0.1)
CLASSES_JSON = Path(__file__).resolve().parents[1] / "models" / "classes.json"

# Same table as jetson-test/modelos_onnx/classes.json (image-left, image-right)
GESTOS = {
    "up": [["indicador", "indicador"]],
    "down": [["fechada", "fechada"]],
    "left": [["aberta", "fechada"]],
    "right": [["fechada", "aberta"]],
    "yaw_cc": [["indicador", "fechada"]],
    "yaw_ccw": [["fechada", "indicador"]],
    "forward": [["l", "fechada"], ["fechada", "l"]],
    "back": [["l", "aberta"], ["aberta", "l"]],
    "land": [["l", "l"]],
    "rtl": [["l", "indicador"], ["indicador", "l"]],
    "stop": [["aberta", "aberta"]],
}


@pytest.fixture
def table():
    return build_table(GESTOS)


def test_table_covers_every_json_gesture(table):
    assert set(table.values()) == set(JSON_NAMES.values())
    assert len(table) == 14  # 11 gestures, 3 with both orders


@pytest.mark.skipif(not CLASSES_JSON.exists(), reason="models/classes.json not copied")
def test_shipped_classes_json_matches():
    meta = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    for clf in meta["classificadores"].values():
        assert build_table(clf["gestos"]) == build_table(GESTOS)
        assert "fundo" in clf["classes"]


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("aberta", "fechada", Gesture.ESQUERDA),
        ("fechada", "aberta", Gesture.DIREITA),
        ("l", "l", Gesture.POUSAR),
        ("indicador", "l", Gesture.RETORNAR),
        ("l", "indicador", Gesture.RETORNAR),
        ("aberta", "aberta", Gesture.PARAR),
        ("indicador", "fechada", Gesture.YAW_ANTI_HORARIO),
        ("fechada", "indicador", Gesture.YAW_HORARIO),
    ],
)
def test_classify_pairs_are_ordered_image_left_first(table, left, expected, right):
    assert classify(table, left, right) == expected


def test_classify_missing_background_or_unknown_hovers(table):
    assert classify(table, None, "l") == Gesture.NADA
    assert classify(table, "l", None) == Gesture.NADA
    assert classify(table, "fundo", "l") == Gesture.NADA
    assert classify(table, "aberta", "indicador") == Gesture.NADA  # not in the table


def test_build_table_rejects_unknown_and_conflicts():
    with pytest.raises(ValueError):
        build_table({"takeoff": [["l", "l"]]})
    with pytest.raises(ValueError):
        build_table({"land": [["l", "l"]], "stop": [["l", "l"]]})


def test_every_gesture_has_label_and_enum_is_truthy():
    for gesture in Gesture:
        assert gesture in GESTURE_LABELS
        assert gesture  # no 0 value: "if gesture" never hides a real command


def test_debouncer_continuous_needs_hold_then_repeats():
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    assert d.update(Gesture.SUBIR, 0.0) is None
    assert d.update(Gesture.SUBIR, 0.2) is None
    assert d.update(Gesture.SUBIR, 0.31) == Gesture.SUBIR
    assert d.update(Gesture.SUBIR, 0.5) == Gesture.SUBIR


@pytest.mark.parametrize("single", sorted(SINGLE_ACTIONS))
def test_debouncer_single_fires_once(single):
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    assert d.update(single, 0.0) is None
    assert d.update(single, 0.9) is None
    assert d.update(single, 1.0) == single
    assert d.update(single, 2.0) is None
    d.update(Gesture.NADA, 2.1)
    d.update(single, 2.2)
    assert d.update(single, 3.3) == single


@pytest.mark.parametrize("stop", [Gesture.NADA, Gesture.PARAR])
def test_debouncer_stop_is_immediate(stop):
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    d.update(Gesture.SUBIR, 0.0)
    assert d.update(stop, 0.01) == stop


def test_debouncer_change_restarts_timer():
    d = GestureDebouncer(continuous_hold=0.3, single_hold=1.0)
    d.update(Gesture.SUBIR, 0.0)
    assert d.update(Gesture.DESCER, 0.29) is None
    assert d.update(Gesture.DESCER, 0.5) is None
    assert d.update(Gesture.DESCER, 0.6) == Gesture.DESCER
    assert d.progress(0.6) == 1.0


def test_velocity_camera_frame():
    assert gesture_velocity(Gesture.FRENTE, SPEEDS) == (0.4, 0.0, 0.0, 0.0)
    assert gesture_velocity(Gesture.TRAS, SPEEDS) == (-0.4, 0.0, 0.0, 0.0)
    assert gesture_velocity(Gesture.ESQUERDA, SPEEDS) == (0.0, 0.3, 0.0, 0.0)
    assert gesture_velocity(Gesture.DIREITA, SPEEDS) == (0.0, -0.3, 0.0, 0.0)
    assert gesture_velocity(Gesture.SUBIR, SPEEDS) == (0.0, 0.0, 0.2, 0.0)
    assert gesture_velocity(Gesture.YAW_HORARIO, SPEEDS)[3] < 0  # clockwise
    assert gesture_velocity(Gesture.YAW_ANTI_HORARIO, SPEEDS)[3] > 0
    for g in (Gesture.NADA, Gesture.PARAR, Gesture.POUSAR, Gesture.RETORNAR):
        assert gesture_velocity(g, SPEEDS) == (0.0, 0.0, 0.0, 0.0)


def test_camera_to_body():
    assert camera_to_body(0.4, 0.3, "front") == (0.4, 0.3)
    # back camera: towards the operator = drone moves backwards
    assert camera_to_body(0.4, 0.3, "back") == (-0.4, -0.3)
    assert camera_to_body(0.0, 0.0, "back") == (0.0, 0.0)
    # left camera: towards the operator = drone moves left
    assert camera_to_body(0.4, 0.3, "left") == (-0.3, 0.4)
    assert camera_to_body(0.4, 0.3, "right") == (0.3, -0.4)
    for facing in ("front", "back", "left", "right"):
        assert str(camera_to_body(0.0, 0.0, facing)) == "(0.0, 0.0)"
    with pytest.raises(ValueError):
        camera_to_body(0.0, 0.0, "down")


def test_limit_vertical():
    # climbing: limited by height above the takeoff surface
    assert limit_vertical(0.2, 2.0, 0.5, 0.5, 2.8) == 0.2
    assert limit_vertical(0.2, 2.8, 1.0, 0.5, 2.8) == 0.0
    assert limit_vertical(0.2, None, 1.0, 0.5, 2.8) == 0.0
    # descending: limited by distance to what is underneath (maze roof)
    assert limit_vertical(-0.2, 2.2, 0.66, 0.5, 2.8) == -0.2
    assert limit_vertical(-0.2, 2.0, 0.45, 0.5, 2.8) == 0.0
    assert limit_vertical(-0.2, 2.0, None, 0.5, 2.8) == 0.0
    assert limit_vertical(0.0, None, None, 0.5, 2.8) == 0.0


def test_world_to_takeoff_north_facing_pad():
    # SITL pad (-3, -3.25) facing north (+90 deg): east is the drone's right
    x, y = world_to_takeoff(0.0, -3.25, -3.0, -3.25, math.pi / 2)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert y == pytest.approx(-3.0)
    # arena centre is 3.25 m ahead and 3 m right of the pad
    x, y = world_to_takeoff(0.0, 0.0, -3.0, -3.25, math.pi / 2)
    assert (x, y) == pytest.approx((3.25, -3.0))


def test_pick_two_hands_drops_duplicates_and_sorts_left_first():
    hand_models = pytest.importorskip("interaction.utils.hand_models")  # torch + cv2
    boxes = np.array(
        [
            [400, 100, 500, 200],  # right hand, best score
            [405, 102, 503, 198],  # duplicate of it
            [100, 100, 200, 200],  # left hand
            [300, 300, 320, 320],  # below threshold
        ],
        dtype=float,
    )
    scores = np.array([0.9, 0.85, 0.7, 0.3])
    hands = hand_models.pick_two_hands(boxes, scores, conf=0.45)
    assert [h[1] for h in hands] == [0.7, 0.9]
    assert hands[0][0][0] == 100


def test_recorte_quadrado_is_square_and_padded():
    hand_models = pytest.importorskip("interaction.utils.hand_models")
    img = np.zeros((480, 640, 3), np.uint8)
    crop = hand_models.recorte_quadrado(img, (600, 400, 660, 500), 224, 0.15)
    assert crop.shape == (224, 224, 3)
