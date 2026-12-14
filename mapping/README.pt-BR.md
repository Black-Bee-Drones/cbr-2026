# mapping — Fase 1 (Localização e Mapeamento)

🇺🇸 [English version](README.md)

Missão autônoma da **Fase 1 da Flying Robots League (CBR 2026)**: explorar a arena de
8×8 m, encontrar as bases, pousar uma vez em cada uma e voltar para a base de
decolagem.

Pacote ROS 2 (`ament_python`) construído sobre o **nectar** (controle do drone,
câmera, YOLO) e o **YASMIN** (máquina de estados).

O pacote tem duas implementações da missão:

| Módulo | Estratégia de busca | Situação |
|---|---|---|
| `mapping/` | **Busca contínua**: voa as faixas sem parar e detecta em movimento. | **Usado na competição.** |
| `mapping_v2/` | **Grid de waypoints**: para em cada ponto do grid, tira uma foto e roda a detecção. | Versão anterior, mantida como referência. |

> As regras estão em `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`.

---

## Como rodar

### Build

```bash
cd ~/ros2_ws
colcon build --packages-select mapping --symlink-install
source install/setup.bash
```

### Drone real (Jetson)

Antes de rodar, o VSLAM precisa estar publicando a pose em
`/visual_slam/tracking/vo_pose_covariance`, a Pixhawk precisa estar acessível em
`udp:127.0.0.1:14551` e a câmera de baixo (C920) e o LiDAR precisam estar conectados.

```bash
nectar-activate
ros2 run mapping mangalarga          # versão da competição (busca contínua)
python3 -m mapping_v2.mangalarga     # versão com grid
```

O `TAKEOFF` **não** espera confirmação: o drone decola assim que o `INITIALIZE`
termina.

O entry point sempre carrega o perfil `default` do `config.py`. Para mudar um valor,
edite o `Config`; para rodar outro perfil, troque a chave no `mangalarga.py`
(`CONFIG_PROFILES["default"]`).

### Simulação (ArduPilot SITL + Gazebo)

O ArduPilot só abre a SERIAL1 (`5762`) depois que algo se conecta na SERIAL0 (`5760`).
O launch do Gazebo sobe o feeder de visão na `5760` e a missão usa a `5762`.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — arena no Gazebo + feeder de visão (precisa do nectar-activate)
nectar-activate && ros2 launch mapping sitl_gazebo.launch.py

# T3 — missão (com o perfil "sitl" selecionado no mangalarga.py)
nectar-activate && ros2 run mapping mangalarga
```

Para regerar a arena: `python3 simulation/gen_cbr_arena.py` (detalhes em
`simulation/README.md`).

### Principais campos do Config

| Campo | Para que serve |
|---|---|
| `bases` | Bases a visitar, contando a base de decolagem (ela já começa como visitada). |
| `search_area_width/height`, `grid_spacing`, `grid_start_offset` | Tamanho, espaçamento e origem da área de busca no frame de decolagem. |
| `search_alt`, `search_speed` | Altitude de busca e velocidade na faixa (busca contínua). |
| `center_alt`, `center_threshold_px`, `centering_vel_min/max` | Centralização sobre a base antes de pousar. |
| `duplicate_radius` | Uma detecção mais perto que isso de uma base visitada é ignorada. |
| `yolo_conf`, `detect_confirm_frames` | Confiança mínima e frames necessários para aceitar uma base. |
| `expect_lidar`, `lidar_filter`, `lidar_hold_max` | Altitude pelo LiDAR e o filtro para bases elevadas. |
| `land_wait_time` | Tempo no chão em cada base antes de decolar de novo. |
| `save_debug_frames` | Salva os frames crus e anotados de cada detecção. |

---

## A missão (`mapping/`, busca contínua)

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> SEARCH_CONTINUOUS
  SEARCH_CONTINUOUS --> CENTER_ON_DETECTION : DETECTION_FOUND
  SEARCH_CONTINUOUS --> RETURN_TO_LAUNCH : ALL_COMPLETE
  CENTER_ON_DETECTION --> LAND_AND_WAIT
  CENTER_ON_DETECTION --> RETURN_TO_RESUME : ABORT (perdeu a base)
  LAND_AND_WAIT --> TAKEOFF_AFTER_LANDING
  TAKEOFF_AFTER_LANDING --> RETURN_TO_RESUME
  RETURN_TO_RESUME --> SEARCH_CONTINUOUS
  RETURN_TO_RESUME --> RETURN_TO_LAUNCH : ALL_COMPLETE
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

Qualquer `ABORT` no ar vai para o `RETURN_TO_LAUNCH`, exceto no
`CENTER_ON_DETECTION`: perder a base ali faz o drone voltar para a busca. Um `ABORT`
no `INITIALIZE` ou no `TAKEOFF` vai direto para o `END`.

| Estado | O que faz |
|---|---|
| `INITIALIZE` | Cria o drone (MAVLink, pose de visão), a câmera, o detector YOLO e os controladores PID. Marca a base de decolagem como visitada. |
| `TAKEOFF` | Decola (até `takeoff_max_retries` tentativas). Na primeira decolagem, salva o **frame de decolagem** e monta o grid de busca. |
| `SEARCH_CONTINUOUS` | Voa as faixas em `search_alt` e `search_speed`, rodando o YOLO em todo frame. Uma base é aceita depois de `detect_confirm_frames` frames e se não for duplicada. |
| `CENTER_ON_DETECTION` | Servo visual sobre a base em duas fases: centraliza em `center_alt` e depois desce corrigindo XY. |
| `LAND_AND_WAIT` | Pousa, espera `land_wait_time` e registra a base como visitada. |
| `TAKEOFF_AFTER_LANDING` | Decola de novo da base e restaura o frame de decolagem salvo na primeira decolagem. |
| `RETURN_TO_RESUME` | Volta para o ponto onde a busca parou e retoma a faixa. |
| `RETURN_TO_LAUNCH` | `drone.rtl(land=False)` em `search_alt` e depois um pouso de precisão sobre a base de decolagem (um pouco afastado da parede, para não confundir o VSLAM). |
| `END` | Limpeza: pousa se precisar e fecha a câmera. |

### Estratégias

- **Detecção em voo.** O drone não para para olhar: o lane tracker mantém uma
  velocidade fixa para frente e usa o PID do nectar só para corrigir os outros eixos.
  Isso cobre a arena muito mais rápido do que parar em cada ponto.
- **Ponto de retomada.** Depois de pousar em uma base, o drone volta para onde a busca
  parou, em vez de recomeçar a faixa.
- **Um único frame.** Tudo (waypoints, bases, ponto de retomada) está no frame da
  **primeira** decolagem. O `takeoff()` do nectar redefine a posição de decolagem para
  o ponto atual, então toda nova decolagem restaura a posição salva.
- **Filtro de duplicadas.** Cada detecção é projetada no frame de decolagem
  (`pixel_to_takeoff`) e ignorada se estiver a menos de `duplicate_radius` de uma base
  visitada.
- **Filtro do LiDAR para bases elevadas.** Quando o drone passa sobre uma base elevada
  ou sobre o telhado da Fase 4, a leitura do LiDAR dá um salto. O `GroundReference`
  detecta esse degrau e segura a referência de altitude em vez de subir.
- **Centralização em duas fases.** Primeiro centraliza numa altitude segura e depois
  desce ainda corrigindo XY, para o pouso ficar em cima da base.

### `mapping_v2/` (grid de waypoints)

Mesmos estados para decolagem, centralização, pouso e RTL, mas a busca é dividida em
`NAVIGATE_TO_WAYPOINT` → `CAPTURE_AND_DETECT`: o drone voa um grid em zigue-zague
(~5×5 m, espaçamento de 1,25 m, `search_alt` de 2,4 m), para em cada waypoint,
confirma a detecção em vários frames e só então vai para o `CENTER_ON_DETECTION`. É
mais simples e previsível, mas mais lento que a busca contínua.

---

## Estrutura

```
mapping/
├── launch/                    # launches mangalarga, simulation e sitl_gazebo
├── simulation/                # arena do Gazebo (gen_cbr_arena.py)
├── share/models/best.pt       # pesos do YOLO (classe "base")
├── scripts/                   # wrappers de mangalarga e frames_to_video
├── mapping/                   # versão da competição (busca contínua)
│   ├── mangalarga.py          # entry point: ROS -> máquina de estados
│   ├── config.py              # Config (drone real) e SITLConfig
│   ├── custom_types.py
│   ├── states/
│   │   ├── basic_states.py    # Initialize, Takeoff, ReturnToLaunch, End
│   │   ├── navigation_states.py  # SearchContinuous, ReturnToResume
│   │   └── detection_states.py   # CenterOnDetection, LandAndWait
│   ├── utils/
│   │   ├── lane_tracker.py    # LaneTracker e GroundReference (filtro do LiDAR)
│   │   ├── search_path.py     # faixas da área de busca
│   │   ├── grid.py            # grid de busca
│   │   ├── vision.py          # pixel <-> frame de decolagem <-> mundo
│   │   ├── detection_functions.py  # confirmação e filtro de duplicadas
│   │   └── debug_frames.py, overlay.py, frame_sink.py, video_export.py
│   ├── scripts/               # frame_saver, frames_to_video
│   └── battery_telemetry/     # publisher e monitor de tensão
└── mapping_v2/                # versão com grid (mesma estrutura)
```

### Frames

- **Decolagem**: origem e direção da primeira decolagem. As faixas de busca são
  paralelas ao eixo x dele. O `takeoff_to_world` converte um ponto para o
  `LocalTarget` do nectar.
- **Corpo**: FLU, que é o que o `move_velocity` espera.
- **Imagem**: u para a direita, v para baixo. O `image_to_body_x/y_sign` mapeia os
  eixos da imagem para os do corpo (o `SITLConfig` inverte o x).
- **Altitude** vem da visão. O LiDAR passa pelo `GroundReference`, que segura a
  referência quando a leitura salta mais que `lidar_filter`.

### Perfis de config

O `Config` guarda os valores do drone real (Jetson, C920, LiDAR, MAVLink em
`udp:127.0.0.1:14551`). O `SITLConfig` herda dele e sobrescreve só o que muda no
Gazebo: a conexão (`tcp:127.0.0.1:5762`), o tópico e o FOV da câmera, sem LiDAR, os
ganhos e limiares da centralização, o `image_to_body_x_sign` invertido e um salvamento
de frames mais leve. Cada sobrescrita tem o motivo num comentário.

Os dois estão registrados em `CONFIG_PROFILES`. Não existe flag `--config`: o
`mangalarga.py` sempre carrega a chave `"default"`, então para voar no SITL, aponte
essa linha para `"sitl"`.
