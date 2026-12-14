# interaction — Fase 3 (Interação Humana)

🇺🇸 [English version](README.md)

Missão autônoma da **Fase 3 da Flying Robots League (CBR 2026)**: aproximar do
operador no centro da arena, reconhecê-lo e depois voar só pelos gestos de mão dele,
pousando nas bases que ele indicar e voltando para casa quando ele mandar.

Pacote ROS 2 (`ament_python`) construído sobre o **nectar** (controle do drone,
câmera) e o **YASMIN** (máquina de estados). As duas mãos com luva são encontradas
pelo **RF-DETR Nano** e cada recorte é classificado por um classificador de pose
**ViT-Small** (as duas mãos em um único batch). O par ordenado de poses é o comando.
Os dois modelos rodam como engines **TensorRT** geradas na própria máquina, com o
onnxruntime como alternativa.

> As regras estão em `../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`.

---

## Como rodar

### Build

No container do nectar-sdk todas as dependências (`torch`, `opencv`, `tensorrt` ou
`onnxruntime`) ficam no venv, então faça o build com o colcon do venv:

```bash
cd ~/ros2_ws
nectar-activate && python3 -m colcon build --packages-select interaction --symlink-install
source install/setup.bash
```

O setuptools do venv **copia** os arquivos Python para `install/` mesmo com
`--symlink-install`, então refaça o build depois de editá-los.

### Modelos

Os arquivos ONNX não estão no git (o detector passa do limite de 100 MB do GitHub).
Copie `jetson-test/modelos_onnx/*` para `models/` antes da primeira execução (veja
[`models/README.md`](models/README.md)). Os modelos são sempre lidos de `src/`, nunca
de `install/`. A primeira execução em cada máquina gera as engines TensorRT (segundos
no notebook, minutos na Jetson) e guarda elas em `models/`.

### Drone real (Jetson)

Antes de rodar, o VSLAM precisa estar publicando a pose em
`/visual_slam/tracking/vo_pose_covariance`, a Pixhawk precisa estar acessível em
`udp:127.0.0.1:14551` e a C920 precisa estar montada **olhando para a esquerda** (a
D435i olha para a frente para o cuVSLAM, o que mantém o operador fora do VSLAM).

```bash
ros2 launch interaction interaction.launch.py                         # perfil "default"
ros2 launch interaction interaction.launch.py bases:=3                # modo com dois drones
ros2 launch interaction interaction.launch.py approach_left:=2.8 approach_height:=2.0
ros2 launch interaction interaction.launch.py realsense:=true         # detecta com a D435i
ros2 run interaction sm_interaction --help                            # todas as flags
```

O `TAKEOFF` espera um **Enter** antes de decolar, e o `APPROACH_OPERATOR` espera outro
("inicializar a tarefa"). `confirm:=false` pula os dois.

**Antes de voar na arena real**, confira o `approach_left`: ele depende de onde a base
de decolagem fica em relação ao X do centro e ao labirinto da Fase 4.

### Só os gestos (sem drone)

Mostra o comando e a velocidade no corpo do drone que a missão enviaria, usando o
mesmo reconhecedor, debouncer e mapeamento de velocidades:

```bash
ros2 run interaction gesture_test --show                     # C920
ros2 run interaction gesture_test --camera webcam:0 --show   # webcam do notebook
ros2 run interaction gesture_test --save                     # raw/ + annotated/ em logs/
```

### Simulação (ArduPilot SITL + Gazebo + webcam do notebook)

O perfil `sitl` lê a `webcam:0` com `camera_facing=left`. Fique na frente da webcam
como se ela fosse a C920 esquerda do drone, assim o `FRENTE` move o drone simulado em
direção ao centro da arena, como no drone real.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — arena no Gazebo + vision feeder
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py

# T3 — missão
nectar-activate && ros2 launch interaction simulation.launch.py

# T4 — visualizador (opcional)
ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
```

`webcam_index:=N` escolhe o `/dev/videoN`. O `scripts/sim_docker.sh` sobe um container
com a webcam repassada. Para gerar a arena de novo depois de mudar as dimensões:
`python3 simulation/gen_cbr_arena.py`.

### Principais flags

Cada flag sobrescreve um campo do `Config` do perfil escolhido
(`--config default|sitl`). O argumento do launch tem o mesmo nome, com `_` no lugar
de `-`.

| Flag | Campo | Para quê |
|---|---|---|
| `--bases N` | `bases` | Meta de pousos mostrada no terminal (3 com dois drones). Nunca dispara o RTL. |
| `--approach-left`, `--approach-forward` | `approach_left`, `approach_forward` | Ponto de aproximação. Espelhados: positivo significa **direita** e **para trás** em relação à direção da decolagem. |
| `--approach-height` | `approach_height` | Altura da aproximação acima da superfície de decolagem. |
| `--camera` | `image_source` | `c920`, `webcam:N` ou um tópico de imagem ROS. |
| `--camera-facing` | `camera_facing` | `front`, `back`, `left` ou `right`. As direções dos gestos são nesse referencial. |
| `--realsense` | — | Detecta com a D435i da frente (`camera_facing=front`, `approach_yaw=0`). `--camera`/`--camera-facing` explícitos continuam valendo. |
| `--classifier {vit,mobilenet}` | `classifier` | Classificador de pose. |
| `--backend {auto,tensorrt,onnxruntime}` | `inference_backend` | Runtime de inferência. |
| `--model-dir` | `model_dir` | Onde estão os ONNX (vazio = `models/` no código-fonte). |
| `--takeoff-alt` | `takeoff_altitude` | Altitude de decolagem. |
| `--confirm / --no-confirm` | `confirm_first_takeoff`, `confirm_approach` | Espera um Enter antes da decolagem e da aproximação. |
| `--save` | `save_images` | Salva todas as fotos do voo (cruas e anotadas) e o CSV das detecções. |

---

## A missão

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> APPROACH_OPERATOR
  APPROACH_OPERATOR --> RECOGNIZE_OPERATOR
  RECOGNIZE_OPERATOR --> GESTURE_CONTROL
  GESTURE_CONTROL --> RETURN_TO_LAUNCH : GO_HOME (gesto RETORNAR)
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

Um `ABORT` no `INITIALIZE` ou no `TAKEOFF` vai direto para o `END`. Qualquer `ABORT` no
ar vai para o `RETURN_TO_LAUNCH`. O `END` pousa o drone se ele ainda estiver armado, e
o Ctrl+C também pousa.

| Estado | O que faz |
|---|---|
| `INITIALIZE` | Cria o drone (MAVLink, pose de visão), a câmera e os modelos de gesto (gera as engines TensorRT na primeira execução), além da visualização para o juiz. |
| `TAKEOFF` | Espera um Enter e decola. O drone começa na base **olhando para o norte**, e a primeira decolagem é o referencial da missão inteira. |
| `APPROACH_OPERATOR` | Espera um Enter, sobe até `approach_height` (pela pose de visão, porque o LiDAR leria o teto do labirinto), gira `approach_yaw` (90° para a direita) e anda `approach_left` (3,0 m) para a direita, por cima do labirinto da Fase 4. O operador no X do centro fica então à esquerda do drone, na visão da C920. |
| `RECOGNIZE_OPERATOR` | Fica parado até ver duas mãos válidas por `recognize_confirm_frames` frames e então mostra `OPERADOR RECONHECIDO` com as poses, as confianças e as posições na imagem. |
| `GESTURE_CONTROL` | Todo movimento e pouso vem do operador. Cada comando confirmado aparece como `>>> COMANDO: <NOME>`. O `POUSAR` pousa e conta uma base, e depois de `ground_time` (3 s) o drone decola de novo sozinho. O `RETORNAR` sai do estado. |
| `RETURN_TO_LAUNCH` | Volta para casa na altitude atual (sem subir nem descer antes do trajeto) e pousa na base de decolagem. |
| `END` | Limpeza tolerante: pousa se estiver armado e fecha a câmera e os modelos. |

### Gestos

As poses são `aberta`, `fechada`, `indicador` e `l`. Um par é
**(mão da esquerda da imagem, mão da direita da imagem)**. A imagem não é espelhada,
então com a câmera olhando para o operador a mão da esquerda da imagem é a mão
**direita** do operador. A tabela vem de `models/classes.json`.

| Esquerda da imagem | Direita da imagem | Comando | Drone (referencial da câmera) |
|---|---|---|---|
| aberta | aberta | PARAR | parado (imediato) |
| indicador | indicador | SUBIR | sobe |
| fechada | fechada | DESCER | desce |
| aberta | fechada | ESQUERDA | esquerda da câmera (direita do operador) |
| fechada | aberta | DIREITA | direita da câmera (esquerda do operador) |
| l + fechada (qualquer ordem) | | FRENTE | em direção ao operador |
| l + aberta (qualquer ordem) | | TRAS | se afastando do operador |
| fechada | indicador | GIRAR HORARIO | yaw horário |
| indicador | fechada | GIRAR ANTI-HORARIO | yaw anti-horário |
| l | l | POUSAR | pousa, conta uma base, decola de novo (segurar 1 s) |
| l + indicador (qualquer ordem) | | RETORNAR | RTL autônomo (segurar 1 s) |

Os movimentos precisam ser segurados por `continuous_hold` (0,3 s). Qualquer outra
coisa deixa o drone parado: uma mão só, probabilidade do classificador abaixo de
`min_cls_conf` ou um par desconhecido. O `SUBIR` para em `max_height` (acima da
superfície de decolagem) e o `DESCER` para em `min_agl` (acima do que estiver embaixo).

### Estratégias

- **Ponto de aproximação fixo.** Rastrear pessoas é proibido, então a aproximação voa
  até um ponto do config e nunca se guia pelas detecções.
- **Câmera lateral.** A C920 olha para a esquerda, para o operador, enquanto a D435i
  olha para a frente para o cuVSLAM, então o operador nunca entra na imagem do VSLAM.
  O `--realsense` é a alternativa que detecta com a própria D435i.
- **Dois modelos em uma passada.** O RF-DETR encontra as mãos e o classificador rotula
  os dois recortes em um único batch. Com TensorRT isso leva cerca de 32 ms por frame
  na RTX 3050 (FP32, porque o TensorRT 11 só gera redes fortemente tipadas). O TensorRT
  10 (JetPack 6) respeita o `fp16`.
- **Comandos com debounce.** Um gesto só vira comando depois de ser segurado. O
  `POUSAR` e o `RETORNAR` precisam ser segurados por mais tempo (`single_hold`), porque
  um errado custa a tentativa.
- **Só o operador encerra a missão.** Chegar ao número de `bases` não dispara a volta:
  o drone decola de novo e continua seguindo os gestos até o `RETORNAR`.
- **Visualização para o juiz.** O terminal mostra os comandos, o reconhecimento, os
  pousos e uma linha de status a cada segundo. Os frames anotados também podem ser
  publicados em `/interaction/image/compressed` (`publish_image`, desligado na arena
  para poupar o Wi-Fi) e são salvos em `saved_frames_dir`.

---

## Estrutura

```
interaction/
├── launch/
│   ├── interaction.launch.py        # drone real (argumentos do launch -> flags)
│   ├── simulation.launch.py         # missão no SITL com a webcam
│   └── sitl_gazebo.launch.py        # Gazebo + arena (inclui o launch do nectar)
├── simulation/                      # arena gerada por gen_cbr_arena.py
├── scripts/sim_docker.sh            # container do SDK com a webcam repassada
├── models/                          # ONNX + classes.json (+ engines .engine em cache)
├── test/test_gestures.py            # pytest, sem precisar do ROS
└── interaction/
    ├── sm_interaction.py            # entry point: CLI -> ROS -> máquina de estados
    ├── gesture_test.py              # reconhecedor sem drone (entry point)
    ├── config.py                    # Config (drone real) e SITLConfig
    ├── states/
    │   ├── basic_states.py          # Initialize, Takeoff, ReturnToLaunch, End
    │   ├── operator_states.py       # ApproachOperator, RecognizeOperator
    │   ├── gesture_states.py        # GestureControl (pouso + decolagem automática)
    │   └── common.py                # bb_get, hold, takeoff_keeping_home, logs
    └── utils/
        ├── gestures.py              # tabela de pares, debouncer, velocidades (sem ROS)
        ├── hand_models.py           # RF-DETR + classificador em TensorRT / onnxruntime
        ├── recognizer.py            # frame -> GestureReading
        ├── geometry.py              # funções de referencial
        ├── overlay.py               # caixas + HUD
        ├── image_publisher.py       # CompressedImage para o juiz
        ├── frame_saver.py           # frames de debug no disco
        ├── flight_log.py            # --save (frames crus/anotados + CSV)
        └── camera.py                # c920 / webcam / tópico ROS
```

### Referenciais

- **Decolagem**: origem e direção da primeira decolagem. x para a frente, y para a
  esquerda, yaw anti-horário. O drone começa olhando para o norte, então o -y do
  referencial de decolagem (direita) é o leste.
- **Corpo**: FLU, que é o que o `move_velocity` espera.
- **Câmera**: +x para onde a câmera olha, +y a esquerda da câmera. As direções dos
  gestos são definidas aqui e giradas para o corpo de acordo com o `camera_facing`.

Alturas com nome `*_height` são acima da superfície de decolagem (pose de visão).
Alturas com nome `*_agl` são acima do que estiver embaixo (LiDAR no drone real).

### Perfis de config

O `Config` tem os valores do drone real. O `SITLConfig` herda dele e sobrescreve só o
que muda no Gazebo (MAVLink em `tcp:127.0.0.1:5762`, sem LiDAR, webcam, sem
confirmações por Enter). Para criar um perfil novo, herde de `Config` e registre a
classe em `CONFIG_PROFILES`.

Além dos linters padrão do ament, o `test/test_gestures.py` testa a tabela de gestos,
o debouncer e o mapeamento de velocidades sem ROS (`pytest test/test_gestures.py`).
