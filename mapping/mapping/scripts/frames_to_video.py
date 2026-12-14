#!/usr/bin/env python3
"""Stitch CBR annotated JPEGs into an MP4 (post-run; not during the mission).

Examples:
  python -m mapping.scripts.frames_to_video ~/cbr2026/20260807_183156/wp01/try01
  ros2 run mapping frames_to_video -- ~/cbr2026/.../try01 --fps 12 -o out.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mapping_v3.utils.video_export import export_try_video


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build MP4 from annotated capture/center_p1/center_p2 JPEGs"
    )
    p.add_argument(
        "try_dir",
        type=Path,
        help="Try folder, e.g. ~/cbr2026/<ts>/wp01/try01",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output MP4 (default: <try_dir>/annotated.mp4)",
    )
    p.add_argument("--fps", type=float, default=12.0)
    args = p.parse_args(argv)

    try_dir = args.try_dir.expanduser().resolve()
    if not try_dir.is_dir():
        print(f"Not a directory: {try_dir}", file=sys.stderr)
        return 1

    out = export_try_video(try_dir, args.output, fps=args.fps)
    n = sum(1 for _ in try_dir.glob("*/*.jpg"))
    print(f"Wrote {out} ({n} stage JPEGs @ {args.fps:g} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
