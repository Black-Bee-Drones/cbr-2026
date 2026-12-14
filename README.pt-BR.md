# cbr-2026

🇺🇸 [English version](README.md)

Código da Black Bee Drones para a **Flying Robots League** da
**RoboCup Brasil (CBR) 2026**.

Cada fase da competição é um pacote ROS 2 (`ament_python`) próprio, construído sobre o
**nectar** (controle do drone, câmera, YOLO) e o **YASMIN** (máquina de estados). Cada
pacote tem seu próprio README explicando como fazer o build, rodar e simular.

> As regras estão em [`Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`](Regras-Flying-Robots-League-CBR-2026-Portugues.pdf).

---

## Fases

| Fase | Pacote | Missão | README |
|---|---|---|---|
| 1 — Localização e Mapeamento | [`mapping/`](mapping/) | Explorar a arena de 8×8 m, pousar uma vez em cada base e voltar para a base de decolagem. | [Português](mapping/README.pt-BR.md) · [English](mapping/README.md) |
| 2 — Transporte de Pacotes | [`pkg_delivery/`](pkg_delivery/) | Pegar os 3 kits de primeiros socorros no telhado da Fase 4, entregar cada um em uma base vazia e voltar. | [Português](pkg_delivery/README.pt-BR.md) · [English](pkg_delivery/README.md) |
| 3 — Interação Humana | [`interaction/`](interaction/) | Aproximar do operador e voar só pelos gestos de mão dele. | [Português](interaction/README.pt-BR.md) · [English](interaction/README.md) |

A Fase 3 ainda está na branch `feat/phase-3-interaction`, então os links dela passam a
funcionar quando ela for mergeada na `main`. A Fase 4 (labirinto) tem só o esqueleto
vazio do pacote em `feat/phase-4-maze` e não faz parte da `main`.

---

## Primeiros passos

Clone o repositório no `src/` de um workspace ROS 2 e faça o build do pacote da fase
que você quer:

```bash
cd ~/ros2_ws/src
git clone git@github.com:Black-Bee-Drones/cbr-2026.git
cd ~/ros2_ws
colcon build --packages-select mapping --symlink-install   # ou pkg_delivery, interaction
source install/setup.bash
```

Todas as fases usam a mesma base:

- **Drone real**: Jetson com o VSLAM publicando a pose em
  `/visual_slam/tracking/vo_pose_covariance` e a Pixhawk acessível em
  `udp:127.0.0.1:14551`.
- **Simulação**: ArduPilot SITL + Gazebo do nectar-sdk
  (`make sim-start FIRMWARE=ardupilot ENV=indoor`), com um launch de arena em cada
  pacote.

## Branches

| Branch | Conteúdo |
|---|---|
| `main` | Fases já mergeadas. |
| `feat/phase-1-mapping` | Desenvolvimento da Fase 1 (mergeada). |
| `feat/phase-2-delivery` | Desenvolvimento da Fase 2 (mergeada). |
| `feat/phase-3-interaction` | Desenvolvimento da Fase 3. |
| `feat/phase-3-interaction-dual-camera` | Experimento da Fase 3 com duas câmeras (não vai ser mergeada). |
| `feat/phase-4-maze` | Esqueleto do pacote da Fase 4 (não vai ser mergeada). |
