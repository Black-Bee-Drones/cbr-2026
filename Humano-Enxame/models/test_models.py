
#!/usr/bin/env python3
"""Teste dos modelos de IA do HumanGuided.
 
O modo é lido direto do humano_enxame/config.py (campo `pose_mode`), igual ao
que o estado HumanGuided usa em voo:
 
    pose_mode = False -> detector de mãos (YOLO) + classificador de gestos (timm)
                         desenha a bounding box de cada mão com o label em cima
    pose_mode = True  -> YOLO-pose + ArmGestureDetector
                         desenha os keypoints/esqueleto da pessoa e escreve em
                         cima da tela o gesto de braço detectado
 
Exemplos:
    python3 test_models.py                          # webcam 0, modo vindo do config.py
    python3 test_models.py --source video.mp4
    python3 test_models.py --source foto.jpg
    python3 test_models.py --mode pose              # força um modo sem editar o config.py
    python3 test_models.py --det-conf 0.5 --cls-conf 0.6
 
Teclas: q / ESC = sair
"""
 
import argparse
import importlib.util
import sys
from pathlib import Path
 
import cv2
import numpy as np
import timm
import torch
from ultralytics import YOLO
 
MODELS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODELS_DIR.parent
PACKAGE_DIR = PROJECT_DIR / "humano_enxame"
 
DEFAULT_CONFIG = PACKAGE_DIR / "config.py"
ARM_DETECTOR_NAME = "arm_gesture_detector.py"
DEFAULT_DETECTOR = MODELS_DIR / "hand_detector" / "best.pt"
DEFAULT_CLASSIFIER = MODELS_DIR / "gesture_classifier" / "best.pt"
DEFAULT_POSE = MODELS_DIR / "pose" / "yolo11n-pose.pt"
 
# Esqueleto COCO-17 (pares de keypoints ligados por linha)
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),                 # cabeça
    (5, 6), (5, 11), (6, 12), (11, 12),             # tronco
    (5, 7), (7, 9),                                 # braço esquerdo da pessoa
    (6, 8), (8, 10),                                # braço direito da pessoa
    (11, 13), (13, 15), (12, 14), (14, 16),         # pernas
]
LEFT_ARM = {5, 7, 9}
RIGHT_ARM = {6, 8, 10}
COLOR_LEFT = (0, 140, 255)      # laranja (BGR): braço esquerdo da pessoa
COLOR_RIGHT = (255, 200, 0)     # azul-ciano: braço direito da pessoa
COLOR_BODY = (170, 170, 170)    # cinza: demais keypoints
COLOR_OK = (40, 220, 40)
COLOR_NONE = (0, 165, 255)
 
 
def load_module(name, path):
    """Carrega um .py por caminho, sem mexer no sys.path nem depender do ROS."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não consegui carregar: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # dataclasses precisam disso no Python 3.12
    spec.loader.exec_module(module)
    return module
 
 
def find_arm_detector(explicit=None):
    """Acha o arm_gesture_detector.py: caminho explícito, pastas prováveis, ou busca no projeto."""
    candidates = [Path(explicit)] if explicit else []
    candidates += [
        PACKAGE_DIR / "states" / ARM_DETECTOR_NAME,
        PACKAGE_DIR / ARM_DETECTOR_NAME,
        MODELS_DIR / ARM_DETECTOR_NAME,
        PROJECT_DIR / ARM_DETECTOR_NAME,
    ]
    for path in candidates:
        if path.is_file():
            return path
    skip = {"build", "install", "log", ".git", "__pycache__"}
    for path in PROJECT_DIR.rglob(ARM_DETECTOR_NAME):
        if not skip.intersection(path.parts):
            return path
    tried = "\n  ".join(str(p) for p in candidates)
    raise SystemExit(
        f"Não encontrei {ARM_DETECTOR_NAME}. Procurei em:\n  {tried}\n"
        f"e em todo {PROJECT_DIR}. Use --arm-detector /caminho/{ARM_DETECTOR_NAME}"
    )
 
 
def read_config(path):
    """Instancia Config() como o mangalarga.py faz e devolve (config, pose_mode)."""
    module = load_module("humano_enxame_config", path)
    cfg = module.Config()
    return cfg, bool(cfg.pose_mode)
 
 
def load_classifier(path, device):
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    model = timm.create_model(
        checkpoint["modelo"],
        pretrained=False,
        num_classes=len(checkpoint["classes"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    meta = {
        "classes": checkpoint["classes"],
        "size": checkpoint["tamanho"],
        "padding": checkpoint["padding"],
        "mean": np.array(checkpoint["media"], dtype=np.float32),
        "std": np.array(checkpoint["desvio"], dtype=np.float32),
    }
    return model, meta
 
 
def preprocess(frame, box, meta):
    """Recorta a mão com padding e normaliza igual ao treino."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * meta["padding"])
    pad_y = int((y2 - y1) * meta["padding"])
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (meta["size"], meta["size"]), interpolation=cv2.INTER_LINEAR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    crop = (crop - meta["mean"]) / meta["std"]
    return torch.from_numpy(crop.transpose(2, 0, 1))
 
 
def process_frame(frame, detector, classifier, meta, device, det_conf, cls_conf):
    result = detector(frame, conf=det_conf, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return frame
 
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    det_confs = result.boxes.conf.cpu().numpy()
 
    tensors, valid = [], []
    for i, box in enumerate(boxes):
        t = preprocess(frame, box, meta)
        if t is not None:
            tensors.append(t)
            valid.append(i)
 
    labels = {}
    if tensors:
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            probs = torch.softmax(classifier(batch), dim=1)
        confs, idxs = probs.max(dim=1)
        for i, idx, c in zip(valid, idxs.tolist(), confs.tolist()):
            labels[i] = (meta["classes"][idx], c)
 
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        label, c = labels.get(i, (None, 0.0))
        if label is not None and c >= cls_conf:
            color = (40, 220, 40)       # verde: gesto aceito
            text = f"{label} {c:.2f}"
        else:
            color = (0, 165, 255)       # laranja: abaixo do mínimo do classificador
            text = f"? {label} {c:.2f}" if label else "?"
        text += f" | det {det_confs[i]:.2f}"
 
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + base + 2, y1)
        cv2.rectangle(frame, (x1, ty - th - base - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(frame, text, (x1 + 2, ty - base - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame
 
 
def draw_label(image, text, org, color, scale=0.6, thickness=2):
    """Texto com fundo colorido para ficar legível sobre qualquer imagem."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(image, (x, y - th - base - 4), (x + tw + 6, y + 2), color, -1)
    cv2.putText(image, text, (x + 3, y - base), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness, cv2.LINE_AA)
 
 
def draw_pose(frame, arm_detector, gesture):
    """Desenha caixa, esqueleto, keypoints e o gesto detectado no topo da tela."""
    image = frame
    kpts, kconf = arm_detector._last_kpts, arm_detector._last_kconf
    min_kpt = arm_detector.pose_cfg.min_kpt_conf
    show_min = 0.3      # abaixo disso o keypoint nem é desenhado
 
    for box in arm_detector._last_boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (90, 90, 90), 1)
 
    if kpts is not None and kconf is not None:
        # linhas do esqueleto (só entre keypoints visíveis)
        for a, b in SKELETON:
            if kconf[a] >= show_min and kconf[b] >= show_min:
                if a in LEFT_ARM and b in LEFT_ARM:
                    color, width = COLOR_LEFT, 3
                elif a in RIGHT_ARM and b in RIGHT_ARM:
                    color, width = COLOR_RIGHT, 3
                else:
                    color, width = COLOR_BODY, 1
                cv2.line(image, tuple(int(v) for v in kpts[a]),
                         tuple(int(v) for v in kpts[b]), color, width, cv2.LINE_AA)
 
        # keypoints: cheio = usado pelo classificador (conf >= min_kpt_conf), vazado = ignorado
        for i, (pt, c) in enumerate(zip(kpts, kconf)):
            if c < show_min:
                continue
            color = COLOR_LEFT if i in LEFT_ARM else COLOR_RIGHT if i in RIGHT_ARM else COLOR_BODY
            radius = 7 if i in LEFT_ARM | RIGHT_ARM else 4
            center = (int(pt[0]), int(pt[1]))
            if c >= min_kpt:
                cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(image, center, radius, color, 1, cv2.LINE_AA)
 
    # banner no topo: gesto detectado + estado de cada braço
    detected = gesture != "Nothing"
    color = COLOR_OK if detected else COLOR_NONE
    banner = f"Gesto: {gesture}"
    scale, thick = 1.2, 3
    (tw, th), base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = max(10, (image.shape[1] - tw) // 2)
    cv2.rectangle(image, (x - 10, 10), (x + tw + 10, 10 + th + base + 14), color, -1)
    cv2.putText(image, banner, (x, 10 + th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick, cv2.LINE_AA)
 
    left_state, right_state = arm_detector._last_states or (None, None)
    info = f"Braco E: {left_state or '-'}  |  Braco D: {right_state or '-'}"
    draw_label(image, info, (10, 10 + th + base + 44), (30, 30, 30), 0.55, 1)
    cv2.putText(image, info, (13, 10 + th + base + 41), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image
 
 
def process_frame_pose(frame, arm_detector, det_conf):
    """Mesmo caminho do HumanGuided: arm_detector.detect(frame, min_det_conf)."""
    gesture = arm_detector.detect(frame, det_conf)
    return draw_pose(frame, arm_detector, gesture), gesture
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0",
                        help="índice da webcam, caminho de vídeo ou imagem (padrão: 0)")
    parser.add_argument("--mode", choices=("config", "hands", "pose"), default="config",
                        help="config = usa pose_mode do config.py (padrão); hands/pose forçam o modo")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="caminho do config.py")
    parser.add_argument("--det-conf", type=float, default=None,
                        help="confiança mínima de detecção (mãos: 0.25; pose: min_det_conf do config.py)")
    parser.add_argument("--cls-conf", type=float, default=0.25,
                        help="[mãos] confiança mínima do classificador para aceitar o gesto")
    parser.add_argument("--detector", default=str(DEFAULT_DETECTOR))
    parser.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    parser.add_argument("--pose-model", default=str(DEFAULT_POSE))
    parser.add_argument("--arm-detector", default=None,
                        help="caminho do arm_gesture_detector.py (padrão: procura no projeto)")
    args = parser.parse_args()
 
    cfg, config_pose_mode = read_config(args.config)
    pose_mode = config_pose_mode if args.mode == "config" else args.mode == "pose"
    origem = "config.py" if args.mode == "config" else f"--mode {args.mode}"
    print(f"pose_mode = {pose_mode}  (vindo de {origem}; no config.py está {config_pose_mode})")
    print("Modo:", "POSE (YOLO-pose + gestos de braço)" if pose_mode
          else "MÃOS (detector + classificador)")
 
    if pose_mode:
        det_conf = args.det_conf if args.det_conf is not None else cfg.min_det_conf
        arm_path = find_arm_detector(args.arm_detector)
        print(f"arm_gesture_detector: {arm_path}")
        arm_module = load_module("arm_gesture_detector", arm_path)
        arm_detector = arm_module.ArmGestureDetector(args.pose_model)
        print(f"det_conf={det_conf}  min_kpt_conf={arm_detector.pose_cfg.min_kpt_conf}")
 
        def run(frame):
            out, gesture = process_frame_pose(frame, arm_detector, det_conf)
            return out
    else:
        det_conf = args.det_conf if args.det_conf is not None else 0.25
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dispositivo: {device}")
        detector = YOLO(args.detector)
        classifier, meta = load_classifier(args.classifier, device)
        print(f"Classes: {meta['classes']}")
        print(f"det_conf={det_conf}  cls_conf={args.cls_conf}")
 
        def run(frame):
            return process_frame(frame, detector, classifier, meta, device,
                                 det_conf, args.cls_conf)
 
    window = "Teste modelos - " + ("POSE" if pose_mode else "MAOS") + " (q para sair)"
 
    # Imagem estática
    if Path(args.source).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Não consegui abrir a imagem: {args.source}")
        cv2.imshow(window, run(frame))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
 
    # Webcam ou vídeo
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Não consegui abrir a fonte: {args.source}")
 
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(window, run(frame))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
 
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()
 