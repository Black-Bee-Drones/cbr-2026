# pkg_delivery — Fase 2 (Transporte de Pacotes)

🇺🇸 [English version](README.md)

Missão autônoma da **Fase 2 da Flying Robots League (CBR 2026)**: pegar os 3 kits
de primeiros socorros no telhado da Fase 4, entregar cada um em uma base vazia e
voltar para a base de decolagem.

Pacote ROS 2 (`ament_python`) construído sobre o **nectar** (controle do drone,
câmera, YOLO) e o **YASMIN** (máquina de estados).

> As regras estão em `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf` e a
> análise de pontuação está em [`../strategy_reasoning.md`](../strategy_reasoning.md).

---

## Como rodar

### Build

```bash
cd ~/ros2_ws
colcon build --packages-select pkg_delivery --symlink-install
source install/setup.bash
```

### Drone real (Jetson)

Antes de rodar, o VSLAM precisa estar publicando a pose em
`/visual_slam/tracking/vo_pose_covariance` e a Pixhawk precisa estar acessível em
`udp:127.0.0.1:14551`.

```bash
ros2 run pkg_delivery mangalarga                      # perfil "default"
ros2 run pkg_delivery mangalarga --packages-to-deliver 2 --log-detections
ros2 run pkg_delivery mangalarga --help               # todas as flags e defaults
```

O `TAKEOFF` espera um **Enter** antes de decolar (`confirm_takeoff`).

### Simulação (ArduPilot SITL + Gazebo)

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — arena da Fase 2 + feeder de visão
nectar-activate && ros2 launch pkg_delivery sitl_gazebo.launch.py

# T3 — missão
nectar-activate && ros2 run pkg_delivery mangalarga --config sitl
```

Para regenerar a arena depois de mexer nas dimensões:
`python3 simulation/gen_phase2_arena.py`.

### Flags principais

Cada flag sobrescreve um campo do `Config` do perfil escolhido (`--config default|sitl`).

| Flag | Campo | Para quê |
|---|---|---|
| `--base-1 X Y Z` … `--base-3` | `base_1..3` | Posição das bases de entrega no referencial do takeoff (as regras dão com antecedência). |
| `--packages-to-deliver {1,2,3}` | `packages_to_deliver` | Quantos kits entregar antes do RTL. |
| `--map-alt`, `--lane-length` | `map_altitude`, `map_lane_length` | Altitude e comprimento da faixa de busca. |
| `--package-surface-height` | `map_package_surface_height_m` | Altura do telhado no referencial do takeoff. |
| `--land-altitude` | `landing_altitude` | Altura acima do alvo em que o drone chama `land()`. |
| `--conf`, `--search-conf`, `--cross-conf` | `yolo_conf`, `search_conf`, `cross_conf` | Confianças mínimas do YOLO. |
| `--camera-offset-x/-y` | `camera_offset_x/y` | Posição da câmera em relação ao centro do drone. |
| `--blind-drop / --no-blind-drop` | `blind_drop` | Entrega pelo LiDAR, sem usar a câmera (ligado no drone real). |
| `--blind-drop-land` | `blind_drop_land` | Na entrega cega, pousa na base em vez de soltar pairando. |
| `--pwm-aux/-open/-close/-neutral` | `pwm_*` | Canal e valores PWM da garra na Pixhawk. |
| `--log-detections` | `log_detections` | Salva frames, detecções e CSV do controlador por estado. |

Flags abreviadas são recusadas (`allow_abbrev=False`) e valores inválidos param o
programa **antes** de iniciar o ROS.

---

## A missão

```mermaid
stateDiagram-v2
  [*] --> INIT
  INIT --> TAKEOFF
  TAKEOFF --> FIND_PACKAGE
  FIND_PACKAGE --> PICKUP_PACKAGE : package_found
  FIND_PACKAGE --> RTL : lane_end (faixa acabou)
  PICKUP_PACKAGE --> DELIVER_PACKAGE
  DELIVER_PACKAGE --> FIND_PACKAGE : next_package (retoma a faixa)
  DELIVER_PACKAGE --> RTL : todos entregues
  RTL --> END
  END --> [*]
```

Qualquer `ABORT` em voo leva ao `RTL`. Um `CANCEL` (Ctrl+C ou decolagem falha) vai
direto para o `END`, que pousa se o drone estiver armado, coloca a garra em neutro e
fecha a câmera.

| Estado | O que faz |
|---|---|
| `INIT` | Cria o drone (MAVLink, pose por visão), a câmera (C920 ou tópico ROS) e a garra (abre e volta ao neutro). Carrega o YOLO OBB e inicializa o blackboard. |
| `TAKEOFF` | Grava a pose atual como **referencial do takeoff** e decola. Depois faz o deslocamento `takeoff_offset_x/y` no BODY e gira para `map_yaw_deg`. |
| `FIND_PACKAGE` | Sobe até `map_altitude` e percorre uma faixa contínua sobre o telhado da Fase 4 com velocidade fixa. Um kit é aceito depois de `detect_confirm_frames` frames seguidos no mesmo lugar. O ponto onde a busca parou fica salvo para ela ser retomada depois. |
| `PICKUP_PACKAGE` | Faz servo visual sobre o kit (`approach_and_land`): centraliza, alinha o yaw com o eixo longo da OBB, desce e pousa. Então fecha a garra e redecola. |
| `DELIVER_PACKAGE` | Voa até a primeira base livre. Com `blind_drop`, desce pelo LiDAR e solta pairando (ou pousa, com `--blind-drop-land`). Sem `blind_drop`, faz servo visual sobre a cruz da base. Depois abre a garra e sobe ou redecola. |
| `RTL` | Sobe até `rtl_height`, faz `drone.rtl(land=False)` e pousa com servo visual sobre a cruz da base de decolagem. |
| `END` | Limpeza tolerante: funciona mesmo se o `INIT` tiver parado no meio. |

### Estratégias

- **Bases de entrega pela configuração, não pela visão.** As regras dão as posições
  com antecedência, então elas ficam no `Config` (`base_1..3`) e o drone usa um
  `move_to` simples até elas.
- **Busca em faixa contínua (vinda do `mapping_v2`).** Em vez de mapear o telhado e
  depois voltar, o drone percorre a faixa e para no primeiro kit confirmado. Depois
  de cada entrega, volta ao ponto salvo (`resume_point`) e continua. Kits já tratados
  são ignorados (`duplicate_radius`).
- **Um único referencial.** Tudo (alvos, bases, RTL) fica no referencial do
  **primeiro** takeoff. Toda redecolagem restaura esse referencial
  (`navigation/common.py::retakeoff`).
- **Um servo visual para três alvos.** `approach_and_land` serve o kit (pickup), a
  cruz da base (entrega) e a cruz de casa (RTL). O alvo trava na primeira detecção
  perto da estimativa (`lock_radius`) e depois só pode se mover `track_radius`. Isso
  evita que o drone persiga detecções falsas, como as próprias pernas.
- **Entrega cega.** O kit carregado tapa a câmera de baixo. Com `blind_drop`, a
  entrega usa só a pose do VSLAM e o LiDAR.
- **Ajuste com dados.** `--log-detections` grava, por estado, os frames brutos, os
  frames anotados com o overlay do controlador, um `telemetry.csv` e um
  `pid_plot.png`. Os comentários do `Config` dizem qual coluna olhar para ajustar
  cada valor.

---

## Organização

```
pkg_delivery/
├── launch/sitl_gazebo.launch.py     # Gazebo + arena da Fase 2 (inclui o launch do nectar)
├── simulation/                      # arena gerada por gen_phase2_arena.py
└── pkg_delivery/
    ├── mangalarga.py                # entry point: CLI -> ROS -> máquina de estados
    ├── cli.py                       # flags -> dataclasses.replace(Config)
    ├── config.py                    # Config (drone real) e SITLConfig
    ├── mission_state_machine.py     # transições (o fluxo está no docstring)
    ├── states/
    │   ├── core/                    # initialize, takeoff, rtl, end
    │   ├── find_package.py
    │   ├── pickup_package.py
    │   └── deliver_package.py
    ├── navigation/                  # funções sem estado usadas pelos states
    │   ├── frames.py                # todas as rotações ENU <-> takeoff <-> body
    │   ├── lane_tracker.py          # PID de navegação do nectar com vx fixo
    │   ├── approach.py              # approach_and_land (servo visual + pouso)
    │   ├── blind_drop.py            # descida pelo LiDAR
    │   └── common.py                # bb_get, hold, retakeoff
    ├── utils/mapping_utils.py       # pixel + pose -> (x, y, z) no takeoff
    ├── detection_log/               # --log-detections (CSV, frames, overlay, plot)
    ├── battery_telemetry/           # publisher/monitor de tensão (entry point `bat`)
    ├── approach_test.py             # bancada: PICKUP com motores desligados (entry point)
    └── ai_model/                    # pesos YOLO OBB (classes base, package, cross)
```

### Referenciais

- **Takeoff**: origem e heading do primeiro takeoff (sobre o pad de 0,5 m). x para
  frente (parede), y para a esquerda (labirinto da Fase 4), z para cima. O chão fica
  em z = -0,5 e o telhado da Fase 4 em z = +1,0.
- **Body**: FLU, que é o que `move_velocity` espera.
- **Imagem**: u para a direita, v para baixo, topo da imagem = nariz do drone.

### Perfis de configuração

`Config` tem os valores do drone real. `SITLConfig` herda dele e sobrescreve só o que
muda no Gazebo, com o motivo de cada mudança em comentário. Para criar um perfil
novo (por exemplo, para outra arena), herde do `Config` e registre a classe em
`CONFIG_PROFILES`.

---

## Testes

```bash
cd ~/ros2_ws
colcon test --packages-select pkg_delivery && colcon test-result --verbose
```

Os testes são só os linters padrão do ament (flake8, pep257, copyright). Para validar
comportamento, use o SITL e o `approach_test` (bancada com os motores desligados: o
drone é movido com a mão e a garra é real).
