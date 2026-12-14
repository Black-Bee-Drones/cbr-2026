"""Hand detector (RF-DETR Nano) + pose classifier (ViT-Small / MobileNetV4).

Models come from ``jetson-test/modelos_onnx`` (see ``models/README.md``):

* ``rfdetr_nano_512.onnx``: input [1,3,512,512] RGB 0-1 ImageNet-normalized,
  square resize without keeping the aspect ratio (torchvision bilinear with
  antialias); outputs ``dets`` [1,300,4] cx,cy,w,h in 0-1 and ``labels``
  [1,300,C] logits.
* ``vit_gestos_224.onnx`` / ``mobilenetv4_gestos_128.onnx``: input ``rgb``
  [N,3,S,S] RGB 0-1 (normalization inside), output ``probs`` [N,5] (softmax
  inside). Both hands go in ONE batch (N=2).
* ``classes.json``: class order, crop size/padding and the gesture table.

Backends:

* ``tensorrt``: builds ``<model>_<tag>.engine`` from the ONNX on first use
  (minutes on the Jetson, cached next to the ONNX) and runs it on torch CUDA
  buffers, no pycuda needed. FP16 when the TensorRT version still supports
  the FP16 builder flag (TensorRT 10, JetPack 6); TensorRT 11 builds only
  strongly typed networks, so the FP32 ONNX gives an FP32 engine there.
* ``onnxruntime``: CUDA (or CPU) execution provider, no build step.
* ``auto``: tensorrt when it imports and CUDA is available, else onnxruntime.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF

Log = Callable[[str], None]

DETECTOR_FILE = "rfdetr_nano_512.onnx"
CLASSES_FILE = "classes.json"


def default_model_dir() -> Path:
    """``<interaction package source>/models``.

    Run from the source tree, this file sits next to it. Once installed, the
    Python files may be copies in ``install/`` (the venv's setuptools does not
    symlink them), so the workspace ``src/`` is searched from the package's
    install prefix (``<ws>/install/interaction`` -> ``<ws>/src/**/interaction``).
    """
    candidates = [Path(__file__).resolve().parents[2] / "models"]
    try:
        from ament_index_python.packages import get_package_prefix

        ws = Path(get_package_prefix("interaction")).resolve().parents[1]
        candidates += sorted((ws / "src").glob("interaction/models"))
        candidates += sorted((ws / "src").glob("*/interaction/models"))
    except Exception:
        pass
    for path in candidates:
        if (path / CLASSES_FILE).exists():
            return path
    return candidates[0]


def recorte_quadrado(imagem: np.ndarray, caixa: Sequence[float], tamanho: int, padding: float):
    """Square crop around a box, padded, edge-replicated, resized to ``tamanho``.

    Copy of ``criar_dataset_maos.recorte_quadrado``: must stay identical to
    the one used to build the training set.
    """
    x1, y1, x2, y2 = caixa
    lado = max(1, round(max(x2 - x1, y2 - y1) * (1 + 2 * padding)))
    esq = round((x1 + x2 - lado) / 2)
    topo = round((y1 + y2 - lado) / 2)
    alt, larg = imagem.shape[:2]
    com_borda = cv2.copyMakeBorder(
        imagem,
        max(0, -topo), max(0, topo + lado - alt),
        max(0, -esq), max(0, esq + lado - larg),
        cv2.BORDER_REPLICATE,
    )
    x0, y0 = max(0, esq), max(0, topo)
    recorte = com_borda[y0:y0 + lado, x0:x0 + lado]
    interp = cv2.INTER_AREA if lado > tamanho else cv2.INTER_LINEAR
    return cv2.resize(recorte, (tamanho, tamanho), interpolation=interp)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_two_hands(
    boxes: np.ndarray, scores: np.ndarray, conf: float, iou: float = 0.5
) -> list[tuple[list[float], float]]:
    """Up to two hands: best scores above ``conf``, duplicates (IoU > ``iou``)
    dropped, returned image-left first (smaller box centre x)."""
    kept: list[tuple[list[float], float]] = []
    for i in np.argsort(-scores):
        if scores[i] < conf or len(kept) == 2:
            break
        box = [float(v) for v in boxes[i]]
        if all(box_iou(box, k[0]) <= iou for k in kept):
            kept.append((box, float(scores[i])))
    return sorted(kept, key=lambda k: k[0][0] + k[0][2])


# ---------------------------------------------------------------- runners
def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


class TensorRTRunner:
    """TensorRT engine with torch CUDA tensors as I/O buffers."""

    def __init__(
        self,
        onnx_path: Path,
        engine_dir: Path,
        fp16: bool,
        shapes: Optional[dict[str, tuple[tuple[int, ...], ...]]],
        log: Log,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.log = log
        self.device = torch.device("cuda")
        self._logger = trt.Logger(trt.Logger.WARNING)
        fp16 = fp16 and hasattr(trt.BuilderFlag, "FP16")
        tag = "_".join(
            (_safe(torch.cuda.get_device_name(0)), f"trt{trt.__version__}",
             "fp16" if fp16 else "fp32")
        )
        engine_path = engine_dir / f"{onnx_path.stem}_{tag}.engine"
        if not engine_path.exists():
            self._build(onnx_path, engine_path, fp16, shapes)

        runtime = trt.Runtime(self._logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {engine_path} (delete it to rebuild)")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = trt.TensorIOMode.INPUT
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == mode]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) != mode]
        self.dtypes = {
            n: torch.from_numpy(np.empty(0, trt.nptype(self.engine.get_tensor_dtype(n)))).dtype
            for n in names
        }
        self.name = f"TensorRT {engine_path.name}"

    def _build(self, onnx_path, engine_path, fp16, shapes) -> None:
        trt = self.trt
        self.log(f"Building TensorRT engine {engine_path.name} (one time, may take minutes)...")
        t0 = time.time()
        builder = trt.Builder(self._logger)
        flags = 0
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):  # TensorRT 8
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, self._logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errors}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if shapes:
            profile = builder.create_optimization_profile()
            for name, (lo, opt, hi) in shapes.items():
                profile.set_shape(name, lo, opt, hi)
            config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build failed for {onnx_path}")
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = engine_path.with_suffix(".tmp")
        tmp.write_bytes(bytes(serialized))
        tmp.replace(engine_path)
        self.log(f"Engine saved: {engine_path} ({time.time() - t0:.0f} s)")

    def __call__(self, feeds: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        # Same stream as the torch preprocessing, so the engine never reads an
        # input before the kernels that produce it have finished.
        stream = torch.cuda.current_stream(self.device)
        keep = []
        for name in self.inputs:
            t = feeds[name].to(self.device, self.dtypes[name]).contiguous()
            keep.append(t)
            self.context.set_input_shape(name, tuple(t.shape))
            self.context.set_tensor_address(name, t.data_ptr())
        outs = {}
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            outs[name] = torch.empty(shape, dtype=self.dtypes[name], device=self.device)
            self.context.set_tensor_address(name, outs[name].data_ptr())
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return {k: v.float().cpu().numpy() for k, v in outs.items()}


class OnnxRuntimeRunner:
    def __init__(self, onnx_path: Path, log: Log) -> None:
        import onnxruntime as ort

        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.name = f"onnxruntime {self.session.get_providers()[0]} {onnx_path.name}"

    def __call__(self, feeds: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in feeds.items()}
        names = [o.name for o in self.session.get_outputs()]
        return dict(zip(names, self.session.run(names, arrays)))


def _use_tensorrt(backend: str) -> bool:
    if backend == "onnxruntime":
        return False
    try:
        import tensorrt  # noqa: F401

        available = torch.cuda.is_available()
    except Exception:
        available = False
    if backend == "tensorrt" and not available:
        raise RuntimeError("backend 'tensorrt' needs the tensorrt module and CUDA")
    return available


# ---------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class HandDetection:
    box: tuple[float, float, float, float]  # xyxy, pixels
    score: float
    pose: str = ""
    pose_conf: float = 0.0


class HandPipeline:
    """RF-DETR finds the hands, the classifier labels both crops in one batch."""

    def __init__(
        self,
        model_dir: str = "",
        classifier: str = "vit",
        backend: str = "auto",
        fp16: bool = True,
        det_conf: float = 0.45,
        engine_dir: str = "",
        log: Log = print,
    ) -> None:
        if backend not in ("auto", "tensorrt", "onnxruntime"):
            raise ValueError(f"backend must be auto/tensorrt/onnxruntime, got {backend!r}")
        self.model_dir = Path(model_dir).expanduser() if model_dir else default_model_dir()
        meta_path = self.model_dir / CLASSES_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} not found: copy jetson-test/modelos_onnx/* into {self.model_dir}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if classifier not in meta["classificadores"]:
            raise ValueError(
                f"classifier {classifier!r} not in {sorted(meta['classificadores'])}"
            )
        cls_meta = meta["classificadores"][classifier]
        det_meta = meta["detector"]

        self.classes: list[str] = list(cls_meta["classes"])
        self.gestos: dict = cls_meta["gestos"]
        self.crop_size = int(cls_meta["tamanho"])
        self.padding = float(cls_meta["padding"])
        self.det_res = int(det_meta["resolucao"])
        self.det_input = det_meta["entradas"][0][0]
        self.det_mean = list(det_meta["media"])
        self.det_std = list(det_meta["desvio"])
        self.det_conf = det_conf
        self.classifier_name = f"{classifier} ({cls_meta['arquitetura']})"

        self._backend, self._fp16, self._log = backend, fp16, log
        self._engine_dir = Path(engine_dir).expanduser() if engine_dir else self.model_dir
        self._det_path = self.model_dir / det_meta.get("arquivo", DETECTOR_FILE)
        self._cls_path = self.model_dir / cls_meta["arquivo"]
        self.detector = None
        self.classifier = None
        self.device = torch.device("cpu")
        self.timings: dict[str, float] = {}

    # -------------------------------------------------------------- setup
    def load(self) -> None:
        for path in (self._det_path, self._cls_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} not found (see models/README.md)")
        if _use_tensorrt(self._backend):
            self.device = torch.device("cuda")
            engine_dir = self._writable(self._engine_dir)
            s = self.crop_size
            self.detector = TensorRTRunner(self._det_path, engine_dir, self._fp16, None, self._log)
            self.classifier = TensorRTRunner(
                self._cls_path, engine_dir, self._fp16,
                {"rgb": ((1, 3, s, s), (2, 3, s, s), (2, 3, s, s))}, self._log,
            )
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.detector = OnnxRuntimeRunner(self._det_path, self._log)
            self.classifier = OnnxRuntimeRunner(self._cls_path, self._log)
        self._log(f"Hand detector: {self.detector.name}")
        self._log(f"Pose classifier {self.classifier_name}: {self.classifier.name}")

        # Warm-up (first CUDA/TensorRT calls are slow).
        dummy = np.zeros((480, 640, 3), np.uint8)
        boxes = [(100.0, 100.0, 200.0, 220.0), (400.0, 100.0, 500.0, 220.0)]
        for _ in range(3):
            self.detect(dummy)
            self.classify(dummy, boxes)

    def _writable(self, path: Path) -> Path:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_test"
            probe.touch()
            probe.unlink()
            return path
        except OSError:
            fallback = Path("~/.cache/interaction/engines").expanduser()
            fallback.mkdir(parents=True, exist_ok=True)
            self._log(f"{path} is read-only, caching engines in {fallback}")
            return fallback

    # -------------------------------------------------------------- inference
    def detect(self, frame_bgr: np.ndarray) -> list[tuple[list[float], float]]:
        """Up to two hand boxes (xyxy px) with scores, image-left first."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().div_(255.0)
        x = TF.resize(x, [self.det_res, self.det_res], antialias=True)
        x = TF.normalize(x, self.det_mean, self.det_std).unsqueeze(0)
        out = self.detector({self.det_input: x})
        dets, logits = out["dets"][0], out["labels"][0]
        scores = (1.0 / (1.0 + np.exp(-logits))).max(axis=1)
        cx, cy, bw, bh = dets.T
        boxes = np.stack(
            [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1
        )
        hands = pick_two_hands(boxes, scores, self.det_conf)
        self.timings["detector"] = (time.perf_counter() - t0) * 1000.0
        return hands

    def classify(
        self, frame_bgr: np.ndarray, boxes: Sequence[Sequence[float]]
    ) -> list[tuple[str, float]]:
        """(pose, confidence) per box; all boxes in a single batch."""
        if not boxes:
            return []
        t0 = time.perf_counter()
        crops = np.stack(
            [recorte_quadrado(frame_bgr, b, self.crop_size, self.padding) for b in boxes]
        )
        x = torch.from_numpy(np.ascontiguousarray(crops[..., ::-1])).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        probs = self.classifier({"rgb": x})["probs"]
        idx = probs.argmax(axis=1)
        self.timings["classifier"] = (time.perf_counter() - t0) * 1000.0
        return [(self.classes[i], float(probs[k, i])) for k, i in enumerate(idx)]

    def __call__(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        hands = self.detect(frame_bgr)
        poses = self.classify(frame_bgr, [b for b, _ in hands])
        return [
            HandDetection(tuple(b), s, pose, conf)  # type: ignore[arg-type]
            for (b, s), (pose, conf) in zip(hands, poses)
        ]
