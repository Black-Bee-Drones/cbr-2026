"""Post-run: stitch annotated JPEGs into an MP4."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2

STAGE_ORDER: Tuple[str, ...] = ("capture", "center_p1", "center_p2")


def collect_stage_frames(
    try_dir: Path,
    stages: Sequence[str] = STAGE_ORDER,
) -> List[Path]:
    """JPEG paths for one try, ordered by stage then filename."""
    root = Path(try_dir)
    paths: List[Path] = []
    for stage in stages:
        stage_dir = root / stage
        if stage_dir.is_dir():
            paths.extend(sorted(stage_dir.glob("*.jpg")))
    return paths


def write_frames_video(
    frames: Iterable[Path],
    output: Path,
    *,
    fps: float = 12.0,
    size: Optional[Tuple[int, int]] = None,
) -> Path:
    """Write ``output`` MP4 from JPEG paths. Infers size from the first frame."""
    paths = [Path(p) for p in frames]
    if not paths:
        raise ValueError("No frames to encode")

    first = cv2.imread(str(paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read {paths[0]}")
    h, w = first.shape[:2]
    out_size = size or (w, h)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        out_size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at {output}")

    try:
        for path in paths:
            img = cv2.imread(str(path))
            if img is None:
                continue
            ih, iw = img.shape[:2]
            if (iw, ih) != out_size:
                img = cv2.resize(img, out_size, interpolation=cv2.INTER_AREA)
            writer.write(img)
    finally:
        writer.release()
    return output


def export_try_video(
    try_dir: Path,
    output: Optional[Path] = None,
    *,
    fps: float = 12.0,
) -> Path:
    try_dir = Path(try_dir)
    frames = collect_stage_frames(try_dir)
    if not frames:
        raise FileNotFoundError(f"No JPEGs under {try_dir}/{{capture,center_p1,center_p2}}")
    out = Path(output) if output else try_dir / "annotated.mp4"
    return write_frames_video(frames, out, fps=fps)
