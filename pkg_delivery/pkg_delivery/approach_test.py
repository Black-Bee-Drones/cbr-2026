"""Bench test of PICKUP_PACKAGE: ESCs off, the drone is moved by hand.

Runs the real Initialize + PickupPackage states (approach_and_land included)
on a drone wrapper that never sends motion to the FCU: move_velocity, move_to,
takeoff, land, rtl, arm... are only recorded. The gripper (do_servo) is real.

At 5 Hz it prints where to move the drone by hand (FRENTE/TRÁS,
ESQUERDA/DIREITA, GIRAR, DESCER). At the end it saves a CSV and a plot of the
camera offset (x, y) relative to the package center.

    ros2 run pkg_delivery approach_test [--config default] [mangalarga flags]
        [--surface-z Z] [--acquire-timeout S] [--out DIR]

Flow:
1. Hold the drone at the start pose (the takeoff frame is taken there) and
   press ENTER.
2. Point the camera at the package: the first detection is the target.
3. Follow the 5 Hz instructions. When centered, lower the drone by hand
   ("DESCER") down to landing_altitude on the lidar: the state then "lands",
   closes the gripper and "takes off" (recorded only).
"""

from __future__ import annotations

import csv
import dataclasses
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from traceback import format_exc
from typing import Any, Optional

import nectar
import rclpy
import yasmin
from nectar.control import AltitudeSource
from rclpy.utilities import remove_ros_args
from yasmin import Blackboard
from yasmin_ros import set_ros_loggers
from yasmin_ros.basic_outcomes import SUCCEED
from yasmin_ros.yasmin_node import YasminNode

import pkg_delivery.navigation.approach as approach_mod
from pkg_delivery.cli import build_parser
from pkg_delivery.config import CONFIG_PROFILES, Config
from pkg_delivery.navigation.common import bb_get
from pkg_delivery.navigation.frames import current_pose, home_from_drone
from pkg_delivery.states.core.initialize import Initialize
from pkg_delivery.states.pickup_package import PickupPackage

PRINT_PERIOD = 0.2  # s, 5 Hz


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Drone wrapper: reads pass through, motion is only recorded
# --------------------------------------------------------------------------- #
class BenchDrone:
    """Wraps the real drone. Sensors/pose/servo are real, motion is not sent."""

    _BLOCKED = (
        "move_to",
        "move_to_gps",
        "takeoff",
        "rtl",
        "arm",
        "disarm",
        "set_mode",
        "publish_setpoint",
        "emergency_stop",
        "set_speed",
    )

    def __init__(self, drone: Any) -> None:
        self._drone = drone
        self.cmd = (0.0, 0.0, 0.0, 0.0)
        self.landed = False

    def __getattr__(self, name: str) -> Any:
        if name in BenchDrone._BLOCKED:
            def blocked(*args, **kwargs):
                log(f"[BANCADA] {name}{args or ''} ignorado (seria executado aqui)")
                return True
            return blocked
        return getattr(self._drone, name)

    def move_velocity(self, vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, *args, **kwargs) -> None:
        self.cmd = (vx, vy, vz, vyaw)

    def land(self, *args, **kwargs) -> bool:
        self.landed = True
        log("[BANCADA] >>> POUSO: land() chamado, o drone pousaria aqui <<<")
        return True


# --------------------------------------------------------------------------- #
# Recorder: plays the DetectionLogger role (approach_and_land calls .log per frame)
# --------------------------------------------------------------------------- #
class BenchRecorder:
    def __init__(self, cfg: Config, forward_to: Any = None) -> None:
        self.cfg = cfg
        self.rows: list[dict] = []
        self.forward_to = forward_to
        self.t0 = time.monotonic()
        self.last_print = 0.0

    def start(self, state: str) -> None:
        if self.forward_to is not None:
            self.forward_to.start(state)

    def end(self) -> None:
        if self.forward_to is not None:
            self.forward_to.end()

    def close(self) -> None:
        if self.forward_to is not None:
            self.forward_to.close()

    def log(self, row: dict, raw=None, annotated=None, target_px=None, lines=None, **_):
        t = time.monotonic() - self.t0
        cfg = self.cfg
        rec = {"t": t, **row}
        if row.get("detected"):
            # forward/left: package relative to the drone center (body FLU).
            # The camera sits at (camera_offset_x, camera_offset_y) from it.
            rec["cam_off_x"] = cfg.camera_offset_x - row["err_fwd_m"]
            rec["cam_off_y"] = cfg.camera_offset_y - row["err_left_m"]
            if target_px is not None:
                rec["px_u"], rec["px_v"] = float(target_px[0]), float(target_px[1])
        self.rows.append(rec)
        if self.forward_to is not None:
            self.forward_to.log(
                row, raw=raw, annotated=annotated, target_px=target_px, lines=lines
            )

        now = time.monotonic()
        if now - self.last_print >= PRINT_PERIOD:
            self.last_print = now
            log(self._instruction(t, row))

    def _instruction(self, t: float, row: dict) -> str:
        cfg = self.cfg
        if not row.get("detected"):
            return f"[{t:6.1f}s] SEM DETECÇÃO  (n_det={row.get('n_det', 0)})"

        fwd, left = row["err_fwd_m"], row["err_left_m"]
        tol = cfg.descend_tolerance if row.get("descending") else cfg.center_tolerance
        parts = []
        if abs(fwd) > tol:
            parts.append(f"{'FRENTE' if fwd > 0 else 'TRÁS'} {abs(fwd):.2f}m")
        if abs(left) > tol:
            parts.append(f"{'ESQUERDA' if left > 0 else 'DIREITA'} {abs(left):.2f}m")
        yaw = row.get("yaw_err_deg")
        if cfg.pickup_align_yaw and yaw is not None and abs(yaw) > cfg.pickup_yaw_tolerance_deg:
            ccw = row.get("vyaw", 0.0) > 0
            parts.append(f"GIRAR {'ANTI-HORÁRIO' if ccw else 'HORÁRIO'} {abs(yaw):.0f}°")
        xy = "  ".join(parts) if parts else "CENTRALIZADO"

        h = row.get("height")
        h_txt = f"{h:.2f}m" if h is not None else "  ?  "
        if row.get("vz", 0.0) < 0:
            z = f"DESCER (até {cfg.landing_altitude:.2f}m)"
        else:
            z = f"MANTER ALTURA ({row.get('centered', 0)}/{cfg.center_confirm_frames})"
        return f"[{t:6.1f}s] h {h_txt} | {xy:<45} | {z}"

    # ----------------------------------------------------------------------- #
    def save(self, out_dir: Path) -> None:
        if not self.rows:
            log("[BANCADA] Nenhum frame registrado, nada para salvar")
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        keys: list[str] = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        csv_path = out_dir / "approach_test.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        log(f"[BANCADA] CSV: {csv_path}")
        png = self._plot(out_dir / "camera_offset.png")
        if png:
            log(f"[BANCADA] Plot: {png}")

    def _plot(self, out_path: Path) -> Optional[Path]:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.patches import Circle

        nan = math.nan
        t = [r["t"] for r in self.rows]
        ox = [r.get("cam_off_x", nan) for r in self.rows]
        oy = [r.get("cam_off_y", nan) for r in self.rows]
        if all(math.isnan(v) for v in ox):
            log("[BANCADA] Nenhuma detecção, sem plot")
            return None

        blue, orange, ink, grid = "#257de0", "#f47230", "#555555", "#dddddd"
        tol = self.cfg.center_tolerance

        fig = Figure(figsize=(13, 6), dpi=110)
        ax_t, ax_xy = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})

        ax_t.plot(t, ox, "-", lw=2, color=blue, label="offset x (frente +)")
        ax_t.plot(t, oy, "-", lw=2, color=orange, label="offset y (esquerda +)")
        # Drone centered = camera at (camera_offset_x, camera_offset_y).
        cx, cy = self.cfg.camera_offset_x, self.cfg.camera_offset_y
        for target, color in ((cx, blue), (cy, orange)):
            ax_t.axhspan(target - tol, target + tol, color=color, alpha=0.08, lw=0)
            ax_t.axhline(target, color=color, ls=":", lw=1)
        ax_t.axhline(0, color=ink, lw=0.6)
        # Shade the descent phase.
        desc = [bool(r.get("descending")) for r in self.rows]
        for i in range(1, len(t)):
            if desc[i]:
                ax_t.axvspan(t[i - 1], t[i], color=grid, alpha=0.5, lw=0)
        ax_t.set_xlabel("tempo [s]  (faixa cinza = descendo)")
        ax_t.set_ylabel("câmera − centro do pacote [m]")
        ax_t.set_title(
            f"Offset da câmera  (faixa = alvo ±center_tolerance {tol:.2f} m)"
        )
        ax_t.legend(loc="upper right", frameon=False)
        ax_t.grid(color=grid, lw=0.6)
        for side in ("top", "right"):
            ax_t.spines[side].set_visible(False)

        # Top view: y left on the plot's left (x axis inverted), x forward up.
        pts = [(x, y) for x, y in zip(ox, oy) if not math.isnan(x)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ax_xy.plot(ys, xs, "-", lw=1, color=blue, alpha=0.6)
        ax_xy.plot(ys[0], xs[0], "o", ms=8, color=blue, label="início")
        ax_xy.plot(ys[-1], xs[-1], "s", ms=8, color=orange, label="fim")
        ax_xy.plot(0, 0, "+", ms=14, mew=2, color=ink, label="pacote")
        ax_xy.plot(cy, cx, "x", ms=8, color=ink, label="alvo (drone centrado)")
        ax_xy.add_patch(Circle((cy, cx), tol, fill=False, ls="--", color=ink))
        lim = max(abs(v) for v in xs + ys + [cx, cy]) + tol * 1.2
        ax_xy.set_xlim(lim, -lim)
        ax_xy.set_ylim(-lim, lim)
        ax_xy.set_aspect("equal")
        ax_xy.set_xlabel("y [m]  (← esquerda)")
        ax_xy.set_ylabel("x [m]  (frente ↑)")
        ax_xy.set_title("Vista de cima (corpo do drone)")
        ax_xy.legend(loc="upper right", frameon=False, fontsize=8)
        ax_xy.grid(color=grid, lw=0.6)

        fig.tight_layout()
        fig.savefig(out_path)
        return out_path


# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> tuple[Config, dict]:
    parser = build_parser()
    parser.prog = "approach_test"
    parser.add_argument(
        "--surface-z",
        type=float,
        default=None,
        help="Package surface Z in the takeoff frame (m). Default: measured "
        "when the package is found (pose z - lidar).",
    )
    parser.add_argument(
        "--acquire-timeout",
        type=float,
        default=60.0,
        help="Time to find the package before the approach (s).",
    )
    parser.add_argument("--out", default=None, help="Output folder.")
    args = vars(parser.parse_args(argv))
    extra = {k: args.pop(k) for k in ("surface_z", "acquire_timeout", "out")}
    profile = CONFIG_PROFILES[args.pop("config")]
    overrides = {
        k: tuple(v) if isinstance(v, list) else v
        for k, v in args.items()
        if v is not None
    }
    # No fixed roof height: until the surface is known, project with the lidar.
    overrides["map_package_surface_height_m"] = None
    return dataclasses.replace(profile(), **overrides), extra


def acquire_target(
    blackboard: Blackboard, surface_z: Optional[float], timeout: float
) -> Optional[tuple[float, float, float]]:
    """First package detection -> target (x, y, surface z) in the takeoff frame."""
    camera = blackboard.get("camera")
    drone = blackboard.get("drone")
    home = blackboard.get("takeoff_pose")
    blackboard.set("active_surface_height", surface_z)
    blackboard.set("active_detector", "package")
    start = last = time.monotonic()
    try:
        while time.monotonic() - start < timeout:
            data = camera.take_photo(wait_for_new=True)
            objects = data.get("pkg_result") if isinstance(data, dict) else None
            if objects:
                det, est = objects[0]
                z = surface_z
                if z is None:
                    pose = current_pose(drone, home)
                    lidar = drone.get_altitude(AltitudeSource.LIDAR)
                    if pose is None or lidar is None:
                        continue
                    z = pose.z - lidar
                log(
                    f"[BANCADA] Pacote encontrado (conf "
                    f"{getattr(det, 'confidence', math.nan):.2f}) em x {est[0]:+.2f} "
                    f"y {est[1]:+.2f}, superfície z {z:+.2f} (referencial do takeoff)"
                )
                return (est[0], est[1], z)
            if time.monotonic() - last >= PRINT_PERIOD:
                last = time.monotonic()
                err = data.get("error") if isinstance(data, dict) else None
                log(f"[BANCADA] Procurando pacote...{f' ({err})' if err else ''}")
        return None
    finally:
        blackboard.set("active_detector", "none")


def _quiet_approach_logs() -> None:
    """approach_and_land prints vel/err lines at 5/1 Hz: the bench line replaces them."""
    original = approach_mod.YASMIN_LOG_INFO

    def filtered(msg: str) -> None:
        if " vel vx " in msg or " err fwd " in msg:
            return
        original(msg)

    approach_mod.YASMIN_LOG_INFO = filtered


def main() -> None:
    cfg, extra = parse_args(remove_ros_args(sys.argv)[1:])

    rclpy.init()
    set_ros_loggers()
    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(extra["out"] or Path(cfg.detections_dir) / f"approach_test_{stamp}")
    recorder: Optional[BenchRecorder] = None
    blackboard = Blackboard()

    try:
        _quiet_approach_logs()
        if Initialize(cfg).execute(blackboard) != SUCCEED:
            log("[BANCADA] Initialize falhou")
            return

        real = blackboard.get("drone")
        drone = BenchDrone(real)
        blackboard.set("drone", drone)
        # With --log-detections the real logger still gets every frame.
        recorder = BenchRecorder(cfg, forward_to=bb_get(blackboard, "detection_logger"))
        blackboard.set("detection_logger", recorder)

        log("\n=== TESTE DE BANCADA: APPROACH DO PACOTE (ESCs DESLIGADOS) ===")
        log("Segure o drone na pose inicial (vira o referencial do takeoff).")
        input("ENTER para começar...")
        home = home_from_drone(real)
        if home is None:
            log("[BANCADA] Sem pose de visão (VSLAM), abortando")
            return
        blackboard.set("takeoff_pose", home)
        real.set_takeoff_position(home)

        target = acquire_target(blackboard, extra["surface_z"], extra["acquire_timeout"])
        if target is None:
            log("[BANCADA] Pacote não encontrado")
            return
        blackboard.set("target_package", target)

        log("\n[BANCADA] PICKUP_PACKAGE: mova o drone conforme as instruções.\n")
        recorder.t0 = time.monotonic()
        outcome = PickupPackage().execute(blackboard)
        log(f"\n[BANCADA] PICKUP_PACKAGE: {outcome} (land chamado: {drone.landed})")

    except KeyboardInterrupt:
        log("\n[BANCADA] Interrompido pelo usuário")
    except Exception:
        yasmin.YASMIN_LOG_ERROR(f"[BANCADA] falhou:\n{format_exc()}")
    finally:
        if recorder is not None:
            recorder.save(out_dir)
            recorder.close()
        else:
            stop = bb_get(blackboard, "stop_debug_handler")
            if stop is not None:
                stop()
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
