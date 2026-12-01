#!/usr/bin/env python3
"""Generate cbr_phase2_arena/model.sdf (Phase 2: package delivery).

Copied from mapping_v2/simulation/gen_cbr_arena.py (branch the-professor-is-back);
only build() differs: the Phase 1 bases are replaced by 3 pickup bases with kits
on the Phase 4 roof (y = -2.25, 1 m left of the FIND_PACKAGE lane) and 3 empty
delivery bases (Config: SITLConfig.base_1..3).

Arena frame: floor centered at origin, extent ±4 m.
  Takeoff (SW): 2.0 × 1.5 m, center (-3.0, -3.25), top at z=0.5
  Phase 4 maze: 6.0 × 2.0 × 1.5 m, occupies x∈[-2,4], y∈[-4,-2]
    Local (u,v): u=x+2 ∈[0,6], v=y+4 ∈[0,2]  (Figuras 5–6 / Fig. 10)

Phase 2 bases:
  pickup (roof @1.54 m, with kit): x = -0.5, 1.0, 2.5 at y = -2.25
  delivery: floor (0.0, 0.5), floor (-2.5, 2.0), pedestal 1.0 m (3.0, -1.0)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

OUT = Path(__file__).resolve().parent / "models" / "cbr_phase2_arena" / "model.sdf"

# Colors (RGBA)
BLUE = "0.05 0.25 0.75 1"
YELLOW = "0.95 0.85 0.08 1"
GREY = "0.55 0.55 0.55 1"
WOOD = "0.55 0.40 0.25 1"
WHITE = "0.92 0.92 0.92 1"
FLOOR = "0.50 0.50 0.50 1"
BANNER = "0.08 0.28 0.62 1"
WOOD_FLOOR = "0.62 0.48 0.32 1"
KIT_SILVER = "0.70 0.71 0.73 1"
TRIM_BLACK = "0.06 0.06 0.06 1"

PEDESTAL_H = 1.0
P4_ROOF_Z = 1.54

# Phase 4 (rules)
P4_U0, P4_V0 = -2.0, -4.0  # world origin of local (0,0)
P4_LEN, P4_WID, P4_H = 6.0, 2.0, 1.5
WALL_T = 0.10  # → ≈0.9 m clear cells (labels 0.9 m² / 1.8 m²)
WIN_W, WIN_H = 0.80, 0.80
DOOR_W, DOOR_H = 0.80, 1.50
FRAME_T = 0.04
FRAME_DEPTH = 0.02

# Window sill heights (Fig. 5 / 2025 passage heights)
SILL_LOW = 0.10
SILL_MID = 0.35
SILL_HIGH = 0.60


def mat(rgba: str) -> str:
    return f"""
        <material>
          <ambient>{rgba}</ambient>
          <diffuse>{rgba}</diffuse>
        </material>"""


def box_vis(name: str, size: str, pose: str = "0 0 0 0 0 0", rgba: str = GREY) -> str:
    return f"""
      <visual name="{name}">
        <pose>{pose}</pose>
        <geometry><box><size>{size}</size></box></geometry>{mat(rgba)}
      </visual>"""


def cyl_vis(
    name: str, radius: float, length: float, pose: str = "0 0 0 0 0 0", rgba: str = BLUE
) -> str:
    return f"""
      <visual name="{name}">
        <pose>{pose}</pose>
        <geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry>{mat(rgba)}
      </visual>"""


def box_col(name: str, size: str, pose: str = "0 0 0 0 0 0") -> str:
    return f"""
      <collision name="{name}">
        <pose>{pose}</pose>
        <geometry><box><size>{size}</size></box></geometry>
      </collision>"""


def link(name: str, pose: str, body: str) -> str:
    return f"""
    <link name="{name}">
      <pose>{pose}</pose>{body}
    </link>"""


def takeoff_base(link_name: str, pose: str, height: float = 0.5) -> str:
    pedestal_z = -height / 2.0
    body = (
        box_col("pedestal_col", f"2.0 1.5 {height}", f"0 0 {pedestal_z} 0 0 0")
        + box_vis("pedestal", f"2.0 1.5 {height}", f"0 0 {pedestal_z} 0 0 0", BLUE)
        + box_vis("yellow", "1.5 1.0 0.014", "0 0 0.008 0 0 0", YELLOW)
        + cyl_vis("circle", 0.4, 0.008, "0 0 0.016 0 0 0", BLUE)
        + box_vis("cross_h", "0.5 0.05 0.006", "0 0 0.02 0 0 0", YELLOW)
        + box_vis("cross_v", "0.05 0.5 0.006", "0 0 0.02 0 0 0", YELLOW)
    )
    return link(link_name, pose, body)


def mobile_base(link_name: str, pose: str) -> str:
    body = (
        box_col("col", "1.0 1.0 0.02")
        + box_vis("blue", "1.0 1.0 0.012", rgba=BLUE)
        + box_vis("yb_n", "1.0 0.05 0.014", "0 0.475 0.002 0 0 0", YELLOW)
        + box_vis("yb_s", "1.0 0.05 0.014", "0 -0.475 0.002 0 0 0", YELLOW)
        + box_vis("yb_e", "0.05 0.9 0.014", "0.475 0 0.002 0 0 0", YELLOW)
        + box_vis("yb_w", "0.05 0.9 0.014", "-0.475 0 0.002 0 0 0", YELLOW)
        + cyl_vis("circle_out", 0.40, 0.008, "0 0 0.01 0 0 0", YELLOW)
        + cyl_vis("circle_in", 0.35, 0.009, "0 0 0.01 0 0 0", BLUE)
        + box_vis("cross_h", "0.5 0.05 0.006", "0 0 0.014 0 0 0", YELLOW)
        + box_vis("cross_v", "0.05 0.5 0.006", "0 0 0.014 0 0 0", YELLOW)
    )
    return link(link_name, pose, body)


def pedestal(name: str, x: float, y: float, height: float = PEDESTAL_H) -> str:
    return link(
        name,
        f"{x} {y} {height / 2.0} 0 0 0",
        box_col("col", f"0.7 0.7 {height}")
        + box_vis("vis", f"0.7 0.7 {height}", rgba=WHITE),
    )


# Phase 2 kits: LiPo-safe bag look — silver-grey box, black piping on the top
# edges and a yellow tape band wrapped across the middle.
# Visual only, so the drone can land on the base in SITL (no gripper model).
KIT_L, KIT_W, KIT_H = 0.195, 0.13, 0.08
PICKUP_X = (-0.5, 1.0, 2.5)
PICKUP_Y = -2.25
KIT_YAW = (0.0, 0.5, -0.3)  # rad, kits may be in any orientation (rules)


def kit(name: str, x: float, y: float, z: float, yaw: float) -> str:
    tape_w, tape_t, trim = 0.05, 0.002, 0.008
    body = (
        box_vis("box", f"{KIT_L} {KIT_W} {KIT_H}", f"0 0 {KIT_H / 2.0} 0 0 0", KIT_SILVER)
        # Black piping along the four top edges.
        + box_vis("trim_n", f"{KIT_L + 0.002} {trim} {trim}",
                  f"0 {KIT_W / 2.0} {KIT_H} 0 0 0", TRIM_BLACK)
        + box_vis("trim_s", f"{KIT_L + 0.002} {trim} {trim}",
                  f"0 {-KIT_W / 2.0} {KIT_H} 0 0 0", TRIM_BLACK)
        + box_vis("trim_e", f"{trim} {KIT_W + 0.002} {trim}",
                  f"{KIT_L / 2.0} 0 {KIT_H} 0 0 0", TRIM_BLACK)
        + box_vis("trim_w", f"{trim} {KIT_W + 0.002} {trim}",
                  f"{-KIT_L / 2.0} 0 {KIT_H} 0 0 0", TRIM_BLACK)
        # Yellow tape band across the short axis: top plus both long sides.
        + box_vis("tape_top", f"{tape_w} {KIT_W - 2 * trim} {tape_t}",
                  f"0 0 {KIT_H + tape_t / 2.0} 0 0 0", YELLOW)
        + box_vis("tape_n", f"{tape_w} {tape_t} {KIT_H - trim}",
                  f"0 {KIT_W / 2.0 + tape_t / 2.0} {(KIT_H - trim) / 2.0} 0 0 0", YELLOW)
        + box_vis("tape_s", f"{tape_w} {tape_t} {KIT_H - trim}",
                  f"0 {-KIT_W / 2.0 - tape_t / 2.0} {(KIT_H - trim) / 2.0} 0 0 0", YELLOW)
    )
    return link(name, f"{x} {y} {z} 0 0 {yaw}", body)


def wall_box(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> str:
    """Axis-aligned wood wall panel (center pose)."""
    if sx < 0.01 or sy < 0.01 or sz < 0.01:
        return ""
    size = f"{sx:.4f} {sy:.4f} {sz:.4f}"
    pose = f"{x:.4f} {y:.4f} {z:.4f} 0 0 0"
    return link(name, pose, box_col("col", size) + box_vis("vis", size, rgba=WOOD))


def frame_box(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> str:
    if sx < 0.005 or sy < 0.005 or sz < 0.005:
        return ""
    size = f"{sx:.4f} {sy:.4f} {sz:.4f}"
    pose = f"{x:.4f} {y:.4f} {z:.4f} 0 0 0"
    return link(name, pose, box_vis("vis", size, rgba=WHITE))


# ---------------------------------------------------------------------------
# Phase 4 maze — Figura 6 topology + Fig. 5 frames + Fig. 10 entry/exit
# ---------------------------------------------------------------------------

Hole = Tuple[float, float, float, float]  # along0, along1, z0, z1


def _merge_cuts(a0: float, a1: float, holes: Sequence[Hole]) -> List[float]:
    cuts = {round(a0, 5), round(a1, 5)}
    for h0, h1, _, _ in holes:
        if h1 <= a0 or h0 >= a1:
            continue
        cuts.add(round(max(a0, h0), 5))
        cuts.add(round(min(a1, h1), 5))
    return sorted(cuts)


def _z_cuts(z0: float, z1: float, holes: Sequence[Hole], a0: float, a1: float) -> List[float]:
    cuts = {round(z0, 5), round(z1, 5)}
    mid_a = 0.5 * (a0 + a1)
    for h0, h1, hz0, hz1 in holes:
        if mid_a < h0 or mid_a > h1:
            continue
        cuts.add(round(max(z0, hz0), 5))
        cuts.add(round(min(z1, hz1), 5))
    return sorted(cuts)


def _in_hole(a_mid: float, z_mid: float, holes: Sequence[Hole]) -> bool:
    for h0, h1, hz0, hz1 in holes:
        if h0 < a_mid < h1 and hz0 < z_mid < hz1:
            return True
    return False


def panels_with_holes(
    a0: float, a1: float, z0: float, z1: float, holes: Sequence[Hole]
) -> List[Tuple[float, float, float, float]]:
    """Solid (along0, along1, z0, z1) panels for a wall span with rectangular holes."""
    if a1 - a0 < 0.01 or z1 - z0 < 0.01:
        return []
    relevant = [
        (max(a0, h0), min(a1, h1), hz0, hz1)
        for h0, h1, hz0, hz1 in holes
        if h1 > a0 and h0 < a1
    ]
    panels: List[Tuple[float, float, float, float]] = []
    acuts = _merge_cuts(a0, a1, relevant)
    for i in range(len(acuts) - 1):
        s0, s1 = acuts[i], acuts[i + 1]
        if s1 - s0 < 0.01:
            continue
        zcuts = _z_cuts(z0, z1, relevant, s0, s1)
        for j in range(len(zcuts) - 1):
            p0, p1 = zcuts[j], zcuts[j + 1]
            if p1 - p0 < 0.01:
                continue
            if not _in_hole(0.5 * (s0 + s1), 0.5 * (p0 + p1), relevant):
                panels.append((s0, s1, p0, p1))
    return panels


def uvw(u: float, v: float, z: float) -> Tuple[float, float, float]:
    return (P4_U0 + u, P4_V0 + v, z)


def add_h_wall(
    parts: List[str],
    prefix: str,
    v: float,
    u0: float,
    u1: float,
    holes: Sequence[Hole] = (),
    z0: float = 0.0,
    z1: float = P4_H,
) -> None:
    """Wall at constant local v (world y), spanning u, with optional holes."""
    y = P4_V0 + v
    for i, (s0, s1, p0, p1) in enumerate(panels_with_holes(u0, u1, z0, z1, holes)):
        x = P4_U0 + 0.5 * (s0 + s1)
        z = 0.5 * (p0 + p1)
        parts.append(
            wall_box(f"{prefix}_{i}", x, y, z, s1 - s0, WALL_T, p1 - p0)
        )


def add_v_wall(
    parts: List[str],
    prefix: str,
    u: float,
    v0: float,
    v1: float,
    holes: Sequence[Hole] = (),
    z0: float = 0.0,
    z1: float = P4_H,
) -> None:
    """Wall at constant local u (world x), spanning v, with optional holes."""
    x = P4_U0 + u
    for i, (s0, s1, p0, p1) in enumerate(panels_with_holes(v0, v1, z0, z1, holes)):
        y = P4_V0 + 0.5 * (s0 + s1)
        z = 0.5 * (p0 + p1)
        parts.append(
            wall_box(f"{prefix}_{i}", x, y, z, WALL_T, s1 - s0, p1 - p0)
        )


def add_window_frame_h(
    parts: List[str], prefix: str, v: float, uc: float, sill: float, outward: float
) -> None:
    """White frame on a horizontal wall opening (constant v)."""
    y = P4_V0 + v + outward
    x = P4_U0 + uc
    zc = sill + 0.5 * WIN_H
    # left / right posts
    parts.append(
        frame_box(
            f"{prefix}_L",
            x - 0.5 * WIN_W - 0.5 * FRAME_T,
            y,
            zc,
            FRAME_T,
            FRAME_DEPTH,
            WIN_H + 2 * FRAME_T,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_R",
            x + 0.5 * WIN_W + 0.5 * FRAME_T,
            y,
            zc,
            FRAME_T,
            FRAME_DEPTH,
            WIN_H + 2 * FRAME_T,
        )
    )
    # sill / lintel
    parts.append(
        frame_box(
            f"{prefix}_bot",
            x,
            y,
            sill - 0.5 * FRAME_T,
            WIN_W + 2 * FRAME_T,
            FRAME_DEPTH,
            FRAME_T,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_top",
            x,
            y,
            sill + WIN_H + 0.5 * FRAME_T,
            WIN_W + 2 * FRAME_T,
            FRAME_DEPTH,
            FRAME_T,
        )
    )


def add_window_frame_v(
    parts: List[str], prefix: str, u: float, vc: float, sill: float, outward: float
) -> None:
    """White frame on a vertical wall opening (constant u)."""
    x = P4_U0 + u + outward
    y = P4_V0 + vc
    zc = sill + 0.5 * WIN_H
    parts.append(
        frame_box(
            f"{prefix}_S",
            x,
            y - 0.5 * WIN_W - 0.5 * FRAME_T,
            zc,
            FRAME_DEPTH,
            FRAME_T,
            WIN_H + 2 * FRAME_T,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_N",
            x,
            y + 0.5 * WIN_W + 0.5 * FRAME_T,
            zc,
            FRAME_DEPTH,
            FRAME_T,
            WIN_H + 2 * FRAME_T,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_bot",
            x,
            y,
            sill - 0.5 * FRAME_T,
            FRAME_DEPTH,
            WIN_W + 2 * FRAME_T,
            FRAME_T,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_top",
            x,
            y,
            sill + WIN_H + 0.5 * FRAME_T,
            FRAME_DEPTH,
            WIN_W + 2 * FRAME_T,
            FRAME_T,
        )
    )


def add_door_frame_h(
    parts: List[str], prefix: str, v: float, uc: float, outward: float
) -> None:
    """White operator-door frame (0.8 × 1.5) on south wall."""
    y = P4_V0 + v + outward
    x = P4_U0 + uc
    zc = 0.5 * DOOR_H
    parts.append(
        frame_box(
            f"{prefix}_L",
            x - 0.5 * DOOR_W - 0.5 * FRAME_T,
            y,
            zc,
            FRAME_T,
            FRAME_DEPTH,
            DOOR_H,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_R",
            x + 0.5 * DOOR_W + 0.5 * FRAME_T,
            y,
            zc,
            FRAME_T,
            FRAME_DEPTH,
            DOOR_H,
        )
    )
    parts.append(
        frame_box(
            f"{prefix}_top",
            x,
            y,
            DOOR_H + 0.5 * FRAME_T,
            DOOR_W + 2 * FRAME_T,
            FRAME_DEPTH,
            FRAME_T,
        )
    )
    # Closed white door leaf (operator access — not a flight path)
    leaf = f"{DOOR_W - 0.04:.4f} {FRAME_DEPTH:.4f} {DOOR_H - 0.02:.4f}"
    parts.append(
        link(
            f"{prefix}_leaf",
            f"{x:.4f} {y:.4f} {zc:.4f} 0 0 0",
            box_col("col", leaf) + box_vis("vis", leaf, rgba=WHITE),
        )
    )


def win_hole(along_c: float, sill: float, width: float = WIN_W) -> Hole:
    return (along_c - 0.5 * width, along_c + 0.5 * width, sill, sill + WIN_H)


def door_hole(along_c: float) -> Hole:
    return (along_c - 0.5 * DOOR_W, along_c + 0.5 * DOOR_W, 0.0, DOOR_H)


def build_phase4_maze(parts: List[str]) -> None:
    """Figuras 5–6 / Fig. 10 confined environment.

    Topology (local u→E, v→N), 1 m modules, wall thickness 0.10 m:
      • NW cell (0–1)×(1–2): 0.9 m² entry room
      • L-corridor ≈ 3.7 m² open cells
      • (2–3)×(0–1): 0.9 m²
      • (3–4)×(0–1)/(1–2): stacked 0.9 m²
      • (4–5) and (5–6): full-height 1.8 m² rooms
    Entry (Fig. 10 red): west wall → NW room. Exit (blue): north wall of east room.
    """
    # --- Interior floor (visual) ---
    parts.append(
        link(
            "p4_floor",
            f"{P4_U0 + 3.0} {P4_V0 + 1.0} 0.005 0 0 0",
            box_vis("vis", f"{P4_LEN} {P4_WID} 0.01", rgba=WOOD_FLOOR),
        )
    )

    # --- Exterior walls ---
    # West u=0: entry window into NW room (Fig. 10 red arrow)
    entry = win_hole(1.50, SILL_MID)
    add_v_wall(parts, "p4_w", 0.0, 0.0, 2.0, holes=[entry])
    add_window_frame_v(parts, "p4_frm_entry", 0.0, 1.50, SILL_MID, outward=-0.03)

    # East u=6: end window (Fig. 5)
    east_win = win_hole(0.50, SILL_MID)
    add_v_wall(parts, "p4_e", 6.0, 0.0, 2.0, holes=[east_win])
    add_window_frame_v(parts, "p4_frm_east", 6.0, 0.50, SILL_MID, outward=+0.03)

    # South v=0: operator door 0.8×1.5 (rules: “porta no meio”)
    door_u = 2.50
    add_h_wall(parts, "p4_s", 0.0, 0.0, 6.0, holes=[door_hole(door_u)])
    add_door_frame_h(parts, "p4_frm_door", 0.0, door_u, outward=-0.03)

    # North v=2: mid window (Fig. 6) + EXIT at east room (Fig. 10 blue)
    n_mid = win_hole(1.50, SILL_MID)
    n_exit = win_hole(5.50, SILL_MID)
    add_h_wall(parts, "p4_n", 2.0, 0.0, 6.0, holes=[n_mid, n_exit])
    add_window_frame_h(parts, "p4_frm_n_mid", 2.0, 1.50, SILL_MID, outward=+0.03)
    add_window_frame_h(parts, "p4_frm_exit", 2.0, 5.50, SILL_MID, outward=+0.03)

    # --- Interior vertical partitions ---
    # u=1: wall only in north half (closes NW 0.9 m² on east)
    add_v_wall(parts, "p4_v1", 1.0, 1.0, 2.0)

    # u=2: wall only in south half (west side of bottom 0.9 m²)
    add_v_wall(parts, "p4_v2", 2.0, 0.0, 1.0)

    # u=3: full wall between corridor / bottom room and stacked rooms
    v3_holes = [win_hole(0.50, SILL_HIGH), win_hole(1.50, SILL_MID)]
    add_v_wall(parts, "p4_v3", 3.0, 0.0, 2.0, holes=v3_holes)
    add_window_frame_v(parts, "p4_frm_v3s", 3.0, 0.50, SILL_HIGH, outward=-0.03)
    add_window_frame_v(parts, "p4_frm_v3n", 3.0, 1.50, SILL_MID, outward=-0.03)

    # u=4: wall; Fig. 6 double-line opening on north half (HIGH)
    v4_holes = [win_hole(1.50, SILL_HIGH)]
    add_v_wall(parts, "p4_v4", 4.0, 0.0, 2.0, holes=v4_holes)
    add_window_frame_v(parts, "p4_frm_v4", 4.0, 1.50, SILL_HIGH, outward=-0.03)

    # u=5: wall between the two 1.8 m² rooms; south opening (LOW)
    v5_holes = [win_hole(0.50, SILL_LOW)]
    add_v_wall(parts, "p4_v5", 5.0, 0.0, 2.0, holes=v5_holes)
    add_window_frame_v(parts, "p4_frm_v5", 5.0, 0.50, SILL_LOW, outward=-0.03)

    # --- Interior horizontal mid wall v=1 ---
    # Present on u∈[0,1] (south of NW room) and u∈[2,4] (stacked / bottom rooms).
    # Absent on u∈[1,2] and u∈[4,6] (open L-corridor / full-height 1.8 rooms).
    h_nw = [win_hole(0.50, SILL_LOW)]
    add_h_wall(parts, "p4_h_nw", 1.0, 0.0, 1.0, holes=h_nw)
    add_window_frame_h(parts, "p4_frm_hnw", 1.0, 0.50, SILL_LOW, outward=-0.03)

    h_mid = [win_hole(2.50, SILL_LOW), win_hole(3.50, SILL_LOW)]
    add_h_wall(parts, "p4_h_mid", 1.0, 2.0, 4.0, holes=h_mid)
    add_window_frame_h(parts, "p4_frm_h25", 1.0, 2.50, SILL_LOW, outward=-0.03)
    add_window_frame_h(parts, "p4_frm_h35", 1.0, 3.50, SILL_LOW, outward=-0.03)

    # --- Roof (Phase 1 landing surface) ---
    parts.append(
        link(
            "p4_roof",
            f"{P4_U0 + 3.0} {P4_V0 + 1.0} 1.51 0 0 0",
            box_col("col", f"{P4_LEN} {P4_WID} 0.04")
            + box_vis("vis", f"{P4_LEN} {P4_WID} 0.04", rgba=GREY),
        )
    )


def build() -> str:
    parts: List[str] = []

    parts.append(
        link(
            "floor",
            "0 0 -0.05 0 0 0",
            box_col("col", "8 8 0.1") + box_vis("vis", "8 8 0.1", rgba=FLOOR),
        )
    )

    TAKEOFF_H = 0.5
    parts.append(
        takeoff_base("takeoff", f"-3.0 -3.25 {TAKEOFF_H} 0 0 0", height=TAKEOFF_H)
    )

    parts.append(
        link(
            "banner_south",
            "0.0 -4.08 1.25 0 0 0",
            box_col("col", "8.0 0.06 2.5")
            + box_vis("vis", "8.0 0.06 2.5", rgba=BANNER),
        )
    )

    build_phase4_maze(parts)

    # Pickup bases on the Phase 4 roof, one kit each, on the FIND_PACKAGE lane.
    for i, x in enumerate(PICKUP_X, start=1):
        parts.append(mobile_base(f"pickup_base_{i}", f"{x} {PICKUP_Y} {P4_ROOF_Z} 0 0 0"))
        parts.append(kit(f"kit_{i}", x, PICKUP_Y, P4_ROOF_Z + 0.01, KIT_YAW[i - 1]))

    # Delivery bases (positions known in advance; SITLConfig.base_1..3).
    parts.append(mobile_base("delivery_base_1", " 0.0  0.5 0.01 0 0 0"))
    parts.append(mobile_base("delivery_base_2", "-2.5  2.0 0.01 0 0 0"))
    parts.append(pedestal("pedestal_3", 3.0, -1.0, PEDESTAL_H))
    parts.append(mobile_base("delivery_base_3", f" 3.0 -1.0 {PEDESTAL_H + 0.01} 0 0 0"))

    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="cbr_phase2_arena">
    <static>true</static>
    <!-- Generated by gen_phase2_arena.py — FRL 2026 Fase 2 -->
{"".join(p for p in parts if p)}
  </model>
</sdf>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
