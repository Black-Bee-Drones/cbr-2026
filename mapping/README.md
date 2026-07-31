# CBR 2026 — Phase 1 Mapping

Explore the 8×8 m arena, detect and land once on each of 6 bases, return home.

Stack: YASMIN + Nectar **direct MAVLink** (`PoseSource.VISION`) + YOLO + Isaac ROS VSLAM / Gazebo vision.

## Run (real)

Prerequisites: Isaac VSLAM producer; vision feeder; down camera; rangefinder.
Prefer FCU `POSZ=Vision` for cruise over raised bases / Phase 4 roof. Keep the
feeder running while the mission flies.

Black Bee MAVProxy: feeder `14552`, mission `14551`.

```bash
# T1 — feeder
make driver DRONE=mavlink ENV=indoor

nectar-activate
ros2 run mapping mangalarga -- --config default --bases 6
# or: python -m mapping.mangalarga --config default --bases 6
```

Default profile: `drone_type=mavlink`, `udp:127.0.0.1:14551`.

## Run (SITL)

ArduPilot opens SERIAL1 (`5762`) only after something is connected on SERIAL0
(`5760`). The Gazebo launch starts `vision_pose_node` on `5760`; the mission
uses `5762`. **T2 needs `nectar-activate`** (pymavlink) or the feeder exits and
you get `Connection refused` on `5762` / `VisOdom: not healthy`.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Gazebo + vision feeder (SERIAL0 / tcp 5760)
cd ~/ros2_ws/src/nectar-sdk && nectar-activate
ros2 launch mapping sitl_gazebo.launch.py
# expect /vision_pose_node in: ros2 node list

# T3 — mission (SERIAL1 / tcp 5762)
nectar-activate
ros2 run mapping mangalarga -- --config sitl --bases 6
```

## Arena (Gazebo)

Arena: 8×8 m floor; takeoff 2.0×1.5 m pedestal at **0.5 m** (`-3.0, -3.25`). Phase 4 maze: 6×2×1.5 m at x∈[-2,4], y∈[-4,-2]; wall thickness 0.10 m; windows 0.8×0.8 (LOW/MID/HIGH sills); operator door 0.8×1.5 on south; entry on west wall into NW 0.9 m² room; exit on north wall of east 1.8 m² room; white frames; roof kept for Phase 1 pad.

Six 1×1 m bases (Figura 3 XY, demo-photo heights):
| base | world (x,y,z) | notes |
|------|---------------|-------|
| 1 | (0.0, 0.5, 0) | floor, center |
| 2 | (-2.5, 2.0, 0) | floor, NW |
| 3 | (0.5, 2.5, 0) | floor, N |
| 4 | (-3.0, -1.0, 1.0) | suspended W pedestal |
| 5 | (3.0, -1.0, 1.0) | suspended E pedestal |
| 6 | (0.75, -2.75, 1.54) | on Phase 4 roof |

Regenerate: `python3 mapping/simulation/gen_cbr_arena.py`

## Annotated mission frames

With `save_debug_frames=True` (default), each try writes JPEGs under:

`~/cbr2026/<YYYYMMDD_HHMMSS>/wpNN/tryMM/{capture,center_p1,center_p2}/`

Live ROS publish and in-mission MP4 are **off by default** (saves CPU on SITL/Jetson).
Enable publish only if needed: `publish_mission_frames=True` → `/mapping/mission/image/compressed`.

Stitch a try into MP4 after the run:

```bash
python -m mapping.scripts.frames_to_video ~/cbr2026/<ts>/wp01/try01
# or: ros2 run mapping frames_to_video -- ~/cbr2026/<ts>/wp01/try01 --fps 12
# → writes <try_dir>/annotated.mp4
```

HUD: compact translucent panel; nectar `draw_detections(..., annotator_type="color")`;
label `base`. Centering draws only the locked target. SITL uses `overlay_every_n=2`
and JPEG quality 70.

For promo: capture Gazebo separately (window-only screencast), then edit alongside
`annotated.mp4` from the frames. Sync is a post step — do not screen-record the
whole desktop while YOLO + Gazebo are running.

## Strategy


Boustrophedon grid (~5×5 m, 1.25 m spacing) at 2.4 m vision-Z. At each waypoint: YOLO (multi-frame confirm) → filter visited bases within 0.75 m → center → descend on lidar AGL to 1.2 m → land → wait → takeoff. Home seeded as visited. RTL after 6 landings.
