"""Controller plot for one logged state entry (adapted from mapping_v2 pid_plot.py).

Regenerate by hand:
    python3 -m pkg_delivery.detection_log.plot <flight>/02_pickup_package/telemetry.csv
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Optional


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def plot_segment(
    csv_path: Path, out_path: Optional[Path] = None, tolerance: float = 0.0
) -> Optional[Path]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure  # OO API: safe outside the main thread

    csv_path = Path(csv_path)
    out_path = Path(out_path) if out_path else csv_path.with_name("pid_plot.png")

    keys = ("t", "err_fwd_m", "err_left_m", "vx", "vy", "vz", "vyaw", "pose_z", "height",
            "conf", "yaw_err_deg")
    cols: dict[str, list[float]] = {k: [] for k in keys}
    state = ""
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            state = row.get("state", state)
            for k in keys:
                cols[k].append(_float(row.get(k, "")))
    if not cols["t"]:
        return None

    t = cols["t"]
    fig = Figure(figsize=(11, 10), dpi=100)
    ax_err, ax_cmd, ax_z, ax_conf = fig.subplots(
        4, 1, sharex=True, gridspec_kw={"height_ratios": [3, 3, 2, 1.5]}
    )

    ax_err.plot(t, cols["err_fwd_m"], ".-", label="error forward", color="tab:blue")
    ax_err.plot(t, cols["err_left_m"], ".-", label="error left", color="tab:orange")
    if tolerance > 0:
        for s in (tolerance, -tolerance):
            ax_err.axhline(s, color="gray", ls="--", lw=0.8)
    ax_err.axhline(0, color="black", lw=0.6)
    ax_err.set_ylabel("target error [m]")
    ax_err.legend(loc="upper right")
    ax_err.grid(alpha=0.3)

    ax_cmd.plot(t, cols["vx"], ".-", label="vx", color="tab:blue")
    ax_cmd.plot(t, cols["vy"], ".-", label="vy", color="tab:orange")
    ax_cmd.plot(t, cols["vz"], ".-", label="vz", color="tab:green")
    ax_cmd.plot(t, cols["vyaw"], ".-", label="vyaw [rad/s]", color="tab:purple")
    ax_cmd.axhline(0, color="black", lw=0.6)
    ax_cmd.set_ylabel("command [m/s]")
    ax_cmd.legend(loc="upper right")
    ax_cmd.grid(alpha=0.3)

    ax_z.plot(t, cols["pose_z"], ".-", label="pose z", color="tab:green")
    if any(not math.isnan(v) for v in cols["height"]):
        ax_z.plot(t, cols["height"], ".-", label="height above target", color="tab:olive")
    ax_z.set_ylabel("[m]")
    ax_z.legend(loc="upper right")
    ax_z.grid(alpha=0.3)

    ax_conf.plot(t, cols["conf"], ".", color="tab:red", label="conf")
    if any(not math.isnan(v) for v in cols["yaw_err_deg"]):
        ax_yaw = ax_conf.twinx()
        ax_yaw.plot(t, cols["yaw_err_deg"], ".", color="tab:purple", label="yaw err [deg]")
        ax_yaw.set_ylabel("yaw err [deg]")
    ax_conf.set_ylabel("conf")
    ax_conf.set_ylim(0, 1)
    ax_conf.set_xlabel("time since state start [s]")
    ax_conf.grid(alpha=0.3)

    fig.suptitle(f"{csv_path.parent.name} ({state})")
    fig.tight_layout()
    fig.savefig(out_path)
    return out_path


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(plot_segment(Path(arg)))
