"""
Detector de gestos de braço com YOLO-pose (keypoints COCO-17).

Usa APENAS keypoints do tronco superior (ombros, cotovelos, punhos), porque o
drone quase nunca enxerga o corpo inteiro. Quadril/joelhos/tornozelos são ignorados.

Gestos (mesma ordem do dataset):
    Left      -> braço ESQUERDO estendido para o lado + mão direita no peito
    Right     -> braço DIREITO estendido para o lado + mão esquerda no peito
    Foreward  -> braço DIREITO levantado + braço esquerdo para baixo
    Backward  -> braço ESQUERDO levantado + braço direito para baixo
    Camera_switch -> os dois punhos na frente do tronco (troca câmera principal/lateral)
    Up        -> os dois braços levantados
    Down      -> os dois braços estendidos para baixo
    Land      -> uma mão no peito + outro braço para baixo
    Nothing   -> qualquer outra coisa / keypoints insuficientes

"esquerdo/direito" são anatômicos (esquerda DA PESSOA), como o YOLO-pose rotula.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GESTURES = ("Left", "Right", "Foreward", "Backward", "Up", "Down", "Land", "Camera_switch")
NOTHING = "Nothing"

# índices COCO-17 usados
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10


@dataclass
class PoseConfig:
    min_det_conf: float = 0.5       # confiança mínima da pessoa
    min_kpt_conf: float = 0.5       # confiança mínima de cada keypoint usado
    min_shoulder_px: float = 40.0   # largura de ombros mínima (pessoa muito longe -> ignora)

    # Todas as distâncias abaixo são em "larguras de ombro" (invariante a distância/zoom)
    # Ângulo do vetor ombro->punho: 0° = horizontal para fora, +90° = para cima, -90° = para baixo
    side_ang: tuple = (-55.0, 35.0)
    up_ang: tuple = (40.0, 140.0)
    down_ang: tuple = (-130.0, -50.0)
    min_side_lat: float = 0.45      # quanto o punho precisa estar "para fora" do ombro
    min_reach: float = 0.60         # alcance mínimo ombro->punho para up/down
    min_elbow_reach: float = 0.35   # idem, quando só o cotovelo está visível

    # "front" = punho na frente do tronco (cobre mão no peito, braços à frente e X)
    front_mid: tuple = (-1.0, 0.85)    # posição lateral do punho em relação ao centro do peito
    front_vert: tuple = (-1.1, 0.30)   # altura do punho em relação ao ombro

    cross_mid: float = 0.12         # média da posição lateral dos punhos < isso => braços cruzados

    swap_left_right: bool = False   # True se o 'Left'/'Right' sair espelhado no seu drone


# ----------------------------------------------------------------------------
# Geometria pura (sem torch/cv2) -> fácil de testar
# ----------------------------------------------------------------------------
def _arm_features(sh, el, wr, side, u, c, sw):
    """side=+1 braço esquerdo, -1 braço direito. u = eixo ombro direito -> ombro esquerdo."""
    out = side * u                        # eixo lateral apontando "para fora" deste braço
    from_elbow = wr is None
    tip = el if from_elbow else wr
    rel = (tip - sh) / sw
    lat = float(rel @ out)
    vert = float(-rel[1])                 # y da imagem cresce para baixo
    return {
        "from_elbow": from_elbow,
        "lat": lat,
        "vert": vert,
        "reach": math.hypot(lat, vert),
        "ang": math.degrees(math.atan2(vert, lat)),
        "mid": float(((tip - c) / sw) @ out),   # <0 => passou da linha central do peito
    }


def _arm_state(f, cfg: PoseConfig):
    ang, reach = f["ang"], f["reach"]

    if f["from_elbow"]:
        # só o cotovelo apareceu: só dá para afirmar braço levantado / caído
        if reach < cfg.min_elbow_reach:
            return None
        if cfg.up_ang[0] <= ang <= cfg.up_ang[1]:
            return "up"
        if cfg.down_ang[0] <= ang <= cfg.down_ang[1]:
            return "down"
        return None

    if (cfg.front_mid[0] <= f["mid"] <= cfg.front_mid[1]
            and cfg.front_vert[0] <= f["vert"] <= cfg.front_vert[1]):
        return "front"
    if reach >= cfg.min_reach:
        if cfg.up_ang[0] <= ang <= cfg.up_ang[1]:
            return "up"
        if cfg.down_ang[0] <= ang <= cfg.down_ang[1]:
            return "down"
    if cfg.side_ang[0] <= ang <= cfg.side_ang[1] and f["lat"] >= cfg.min_side_lat:
        return "side"
    return None


def classify_arm_gesture(kxy, kconf, cfg: PoseConfig):
    """
    kxy: (17, 2) pixels | kconf: (17,)
    Retorna (gesto | 'nothing', (estado_esq, estado_dir), features) .
    """
    ok = kconf >= cfg.min_kpt_conf
    if not (ok[L_SH] and ok[R_SH]):
        return NOTHING, (None, None), None

    sh_l, sh_r = kxy[L_SH].astype(float), kxy[R_SH].astype(float)
    sw = float(np.linalg.norm(sh_l - sh_r))
    if sw < cfg.min_shoulder_px:
        return NOTHING, (None, None), None

    u = (sh_l - sh_r) / sw
    c = (sh_l + sh_r) / 2

    feats, states = [], []
    for sh, el_i, wr_i, side in ((sh_l, L_EL, L_WR, +1), (sh_r, R_EL, R_WR, -1)):
        wr = kxy[wr_i].astype(float) if ok[wr_i] else None
        el = kxy[el_i].astype(float) if ok[el_i] else None
        if wr is None and el is None:
            feats.append(None)
            states.append(None)
            continue
        f = _arm_features(sh, el, wr, side, u, c, sw)
        feats.append(f)
        states.append(_arm_state(f, cfg))

    L, R = states
    gesture = NOTHING

    if L == "up" and R == "up":
        gesture = "Up"
    elif L == "side" and R == "side":
        gesture = "Down"
    elif L == "side" and R == "front":
        gesture = "Left"
    elif R == "side" and L == "front":
        gesture = "Right"
    elif L == "front" and R == "down":
        gesture = "Return"
    elif L == "down" and R == "front":
        gesture = "Land"
    elif L == "down" and R == "up":
        gesture = "Foreward"
    elif L == "up" and R == "down":
        gesture = "Backward"
    elif L == "front" and R == "front":
        gesture = "Camera_switch"
    elif L == "up" and R == "side":
        gesture = "Yawl_right"
    elif L == "side" and R == "up":
        gesture = "Yawl_left"

    if cfg.swap_left_right and gesture in ("Left", "Right"):
        gesture = "Right" if gesture == "Left" else "Left"

    return gesture, (L, R), feats


# ----------------------------------------------------------------------------
# Detector (mesmo estilo do pipeline de mãos)
# ----------------------------------------------------------------------------
class ArmGestureDetector:
    def __init__(self, pose_weights: str = "yolo11n-pose.pt", device: str | None = None,
                 pose_cfg: PoseConfig | None = None):
        from ultralytics import YOLO  # import tardio: a geometria acima não depende disso

        self.pose_cfg = pose_cfg or PoseConfig()
        self._pose_model = YOLO(pose_weights)
        if device:
            self._pose_model.to(device)
        self._last_boxes = []
        self._last_kpts = None
        self._last_kconf = None
        self._last_states = None
        self._last_raw_gesture = None

    def detect(self, frame, min_det_conf: float | None = None):
        """
        Recebe uma imagem em BGR e retorna uma string:
        'Left' | 'Right' | 'Foreward' | 'Backward' | 'Up' | 'Down' | 'Land' |
        'Camera_switch' | 'Nothing'
        """
        cfg = self.pose_cfg
        det = self._pose_model(
            frame, conf=min_det_conf if min_det_conf is not None else cfg.min_det_conf, verbose=False
        )[0]

        # registro para o overlay salvo (não altera o fluxo)
        self._last_boxes = [] if det.boxes is None else det.boxes.xyxy.cpu().numpy().astype(int).tolist()
        self._last_kpts = None
        self._last_kconf = None
        self._last_states = None
        self._last_raw_gesture = None

        if det.boxes is None or len(det.boxes) < 1 or det.keypoints is None:
            return NOTHING

        # operador = pessoa mais próxima do drone = maior bounding box
        boxes = det.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        idx = int(np.argmax(areas))
        self._last_boxes = [boxes[idx].astype(int).tolist()]

        kxy = det.keypoints.xy[idx].cpu().numpy()
        kconf = (
            det.keypoints.conf[idx].cpu().numpy()
            if det.keypoints.conf is not None
            else np.ones(len(kxy), dtype=np.float32)
        )
        self._last_kpts = kxy
        self._last_kconf = kconf

        gesture, states, _ = classify_arm_gesture(kxy, kconf, cfg)
        self._last_states = states
        self._last_raw_gesture = gesture

        return gesture