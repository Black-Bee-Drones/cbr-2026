#!/usr/bin/env python3
"""Teste dos modelos de IA: detector de mãos (YOLO) + classificador de gestos (timm).

Desenha a bounding box de cada mão detectada com o label do classificador em cima.

Exemplos:
    python3 test_models.py                          # webcam 0, confs padrão
    python3 test_models.py --det-conf 0.5 --cls-conf 0.6
    python3 test_models.py --source video.mp4
    python3 test_models.py --source foto.jpg

Teclas: q / ESC = sair
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent
DEFAULT_DETECTOR = MODELS_DIR / "hand_detector" / "best.pt"
DEFAULT_CLASSIFIER = MODELS_DIR / "gesture_classifier" / "best.pt"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0",
                        help="índice da webcam, caminho de vídeo ou imagem (padrão: 0)")
    parser.add_argument("--det-conf", type=float, default=0.25,
                        help="confiança mínima do detector para considerar uma mão")
    parser.add_argument("--cls-conf", type=float, default=0.25,
                        help="confiança mínima do classificador para aceitar o gesto")
    parser.add_argument("--detector", default=str(DEFAULT_DETECTOR))
    parser.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    detector = YOLO(args.detector)
    classifier, meta = load_classifier(args.classifier, device)
    print(f"Classes: {meta['classes']}")
    print(f"det_conf={args.det_conf}  cls_conf={args.cls_conf}")

    window = "Teste modelos (q para sair)"

    # Imagem estática
    if Path(args.source).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Não consegui abrir a imagem: {args.source}")
        out = process_frame(frame, detector, classifier, meta, device,
                            args.det_conf, args.cls_conf)
        cv2.imshow(window, out)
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
        out = process_frame(frame, detector, classifier, meta, device,
                            args.det_conf, args.cls_conf)
        cv2.imshow(window, out)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
