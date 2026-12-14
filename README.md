# cbr-2026

🇧🇷 [Versão em português](README.pt-BR.md)

Black Bee Drones code for the **Flying Robots League** of **RoboCup Brazil (CBR) 2026**.

Each phase of the competition is its own ROS 2 package (`ament_python`), built on
**nectar** (drone control, camera, YOLO) and **YASMIN** (state machine). Each package
has its own README with how to build, run and simulate it.

> The rules are in [`Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`](Regras-Flying-Robots-League-CBR-2026-Portugues.pdf).

---

## Phases

| Phase | Package | Mission | README |
|---|---|---|---|
| 1 — Localization and Mapping | [`mapping/`](mapping/) | Explore the 8×8 m arena, land once on each base and return to the takeoff base. | [English](mapping/README.md) · [Português](mapping/README.pt-BR.md) |
| 2 — Package Transport | [`pkg_delivery/`](pkg_delivery/) | Pick up the 3 first-aid kits on the Phase 4 roof, deliver each one to an empty base and return. | [English](pkg_delivery/README.md) · [Português](pkg_delivery/README.pt-BR.md) |
| 3 — Human Interaction | [`interaction/`](interaction/) | Approach the operator and fly only by their hand gestures. | [English](interaction/README.md) · [Português](interaction/README.pt-BR.md) |

Phase 3 is still on the `feat/phase-3-interaction` branch, so its links work once it
is merged into `main`. Phase 4 (maze) only has an empty package skeleton on
`feat/phase-4-maze` and is not part of `main`.

---

## Getting started

Clone the repository into the `src/` of a ROS 2 workspace and build the package of the
phase you want:

```bash
cd ~/ros2_ws/src
git clone git@github.com:Black-Bee-Drones/cbr-2026.git
cd ~/ros2_ws
colcon build --packages-select mapping --symlink-install   # or pkg_delivery, interaction
source install/setup.bash
```

All phases share the same setup:

- **Real drone**: Jetson with VSLAM publishing the pose on
  `/visual_slam/tracking/vo_pose_covariance` and the Pixhawk reachable at
  `udp:127.0.0.1:14551`.
- **Simulation**: ArduPilot SITL + Gazebo from the nectar-sdk
  (`make sim-start FIRMWARE=ardupilot ENV=indoor`), with an arena launch in each
  package.

## Branches

| Branch | Content |
|---|---|
| `main` | Merged phases. |
| `feat/phase-1-mapping` | Phase 1 development (merged). |
| `feat/phase-2-delivery` | Phase 2 development (merged). |
| `feat/phase-3-interaction` | Phase 3 development. |
| `feat/phase-3-interaction-dual-camera` | Phase 3 experiment with two cameras (will not be merged). |
| `feat/phase-4-maze` | Phase 4 package skeleton (will not be merged). |
