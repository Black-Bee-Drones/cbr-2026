# interaction — Fase 3: Interação Humana

🇺🇸 [English version](README.md)

Missão da Black Bee Drones para a **Fase 3 da Flying Robots League (RoboCup Brasil / CBR 2026)**.
O drone voa até o operador que está no centro da arena, reconhece o operador e, a partir daí,
**se move apenas pelos gestos de mão do operador**: pousa nas bases para onde o operador o
guiar e volta para casa de forma autônoma quando o operador mandar.

É um pacote ROS 2 (`ament_python`) construído sobre:

- **nectar** — o SDK da Black Bee para controle do drone (MAVLink), câmeras e simulação;
- **YASMIN** — a máquina de estados que executa a missão;
- **RF-DETR Nano** (detector de mãos) + **ViT-Small** (classificador de pose da mão), rodando em
  **TensorRT**, com o onnxruntime como alternativa.

> Regras: [`../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf`](../Regras-Flying-Robots-League-CBR-2026-Portugues.pdf), seção *FASE 3 – Interação Humano-Enxame*.

**Conteúdo:** [A tarefa](#a-tarefa) · [Como funciona](#como-funciona) · [Hardware](#hardware) ·
[Início rápido](#início-rápido) · [A missão](#a-missão) · [Gestos](#gestos) ·
[Configuração](#configuração) · [Saídas e logs](#saídas-e-logs) · [Testes](#testes) ·
[Solução de problemas](#solução-de-problemas) · [Estrutura do código](#estrutura-do-código)

---

## A tarefa

O que as regras pedem e como este pacote atende cada ponto:

| Regra (Fase 3) | Como atendemos |
|---|---|
| O operador fica no X do centro; o drone decola **por comando do computador da equipe**. | `TAKEOFF` espera um **Enter** no terminal. |
| Com um segundo comando, o drone **se aproxima do operador de forma autônoma**. | `APPROACH_OPERATOR` espera outro **Enter** e voa até um ponto fixo definido na config. |
| **Rastreamento humano (detectar e seguir) é proibido.** | O ponto de aproximação é fixo; as detecções nunca guiam o drone. |
| O drone deve **detectar e reconhecer o operador** e mostrar isso no terminal, senão a tentativa vale zero. | `RECOGNIZE_OPERATOR` imprime `OPERADOR RECONHECIDO` com as poses e posições das duas mãos. |
| Todo movimento deve vir dos gestos do operador; **os nomes dos comandos são mostrados para o juiz**. | `GESTURE_CONTROL` imprime `>>> COMANDO: <NOME>` para cada gesto confirmado. |
| Pousar nas 6 bases (ou 3 por drone, com dois drones). Os marcadores das bases ficam ocultos. | O gesto `POUSAR` pousa onde o operador colocou o drone, que depois decola de novo sozinho. |
| Voltar para casa **de forma autônoma** após ≥ 1 base → pontuação ×2. | O gesto `RETORNAR` dispara o retorno autônomo e o pouso na base de decolagem. |

Lembretes de pontuação: 20 pts por base nova, −5 por base repetida (−10 se o outro drone já pousou
nela), ×2 pelo retorno autônomo, máximo de 480. Pousar fora de uma base encerra a tentativa.
Drones de até 330 mm com protetores de hélice. 3 tentativas em 30 min, até 15 min cada.

---

## Como funciona

Cada frame da câmera passa por este pipeline:

```mermaid
flowchart LR
  A[Frame da câmera<br/>640×480] --> B[RF-DETR Nano<br/>encontra as 2 mãos]
  B --> C[Recorte quadrado<br/>de cada mão]
  C --> D[ViT-Small<br/>pose de cada mão<br/>as duas em um batch]
  D --> E[Par de poses<br/>esquerda, direita → gesto]
  E --> F[Debouncer<br/>gesto mantido tempo suficiente?]
  F --> G[Velocidade no<br/>referencial da câmera]
  G --> H[Rotação para o<br/>referencial do drone]
  H --> I[Limites de altura]
  I --> J[drone.move_velocity]
```

1. **Detectar.** O RF-DETR encontra as mãos do operador (com luva) na imagem. As duas melhores
   são mantidas e ordenadas da esquerda para a direita *na imagem*.
2. **Classificar.** Cada mão é recortada e recebe uma de quatro poses:
   `aberta`, `fechada` (punho), `indicador` (dedo indicador levantado), `l` (formato de L).
3. **Combinar.** O par ordenado *(pose da mão à esquerda na imagem, pose da mão à direita na
   imagem)* é buscado na tabela de gestos de [`models/classes.json`](models/classes.json). Par
   desconhecido, só uma mão ou confiança baixa → nenhum gesto → o drone fica parado no ar.
4. **Confirmar.** O gesto precisa ser mantido por 0,3 s (1 s para pousar / retornar) antes de
   virar comando. Parar é sempre imediato.
5. **Mover.** O comando vira uma velocidade no referencial da **câmera** (ex.: FRENTE = em
   direção ao operador). Essa velocidade é rotacionada para o referencial do drone de acordo com
   a posição da câmera, limitada pelos limites de altura e enviada para a controladora de voo.

Com TensorRT, os dois modelos levam cerca de 32 ms por frame em um notebook com RTX 3050.

---

## Hardware

| Peça | Função |
|---|---|
| **Jetson** (JetPack 6) | Roda a missão, o VSLAM e os modelos de gestos. |
| **Pixhawk** (ArduPilot) | Controladora de voo, acessada via MAVLink em `udp:127.0.0.1:14551`. |
| **Intel RealSense D435i** | Olha **para a frente** e é usada só pelo cuVSLAM para a pose do drone (`/visual_slam/tracking/vo_pose_covariance`). |
| **Logitech C920** | Montada **olhando para a esquerda**; enxerga o operador. |
| **LiDAR** (para baixo) | Altura em relação ao que está embaixo, usada para parar o `DESCER` antes de encostar em algo. |

Por que a câmera olha para o lado: se o operador passasse na frente da D435i, atrapalharia o
VSLAM. Com a C920 do lado esquerdo, o drone gira 90° para a direita durante a aproximação, então
o operador fica à esquerda do drone, no campo de visão da C920, enquanto a D435i continua olhando
para a arena parada. `--realsense` é uma alternativa que usa a D435i também para os gestos.

---

## Início rápido

### 1. Build

Dentro do ambiente do nectar-sdk, onde `torch`, `opencv` e `tensorrt`/`onnxruntime` ficam no venv:

```bash
cd ~/ros2_ws
nectar-activate && python3 -m colcon build --packages-select interaction --symlink-install
source install/setup.bash
```

> ⚠️ O setuptools do venv **copia** os arquivos Python para `install/` mesmo com
> `--symlink-install`. **Refaça o build depois de qualquer mudança no código**, senão você vai
> rodar o código antigo.

### 2. Pegue os modelos

Os modelos ONNX **não estão no git** (o detector passa do limite de 100 MB do GitHub). Copie da
pasta `jetson-test/modelos_onnx` da equipe para `models/`:

```bash
cp ~/blackbee/jetson-test/modelos_onnx/* ~/blackbee/src/cbr-2026/interaction/models/                # notebook
rsync -a ~/blackbee/jetson-test/modelos_onnx/ jetson@<ip>:~/ros2_ws/src/cbr-2026/interaction/models/  # Jetson
```

| Arquivo | O que é |
|---|---|
| `rfdetr_nano_512.onnx` | Detector de mãos, entrada 512×512. |
| `vit_gestos_224.onnx` | Classificador de pose, ViT-Small 224 px (**padrão**). |
| `mobilenetv4_gestos_128.onnx` | Classificador de pose mais leve, MobileNetV4 128 px (`--classifier mobilenet`). |
| `classes.json` | Ordem das classes, configurações de recorte e a tabela de gestos (**está no git**). |

Os modelos são sempre lidos de `src/…/interaction/models`, nunca de `install/`. Na primeira
execução em uma máquina, as engines TensorRT são geradas (segundos no notebook, **vários minutos
na Jetson**) e salvas ao lado dos arquivos ONNX. Uma engine só funciona na GPU + versão do
TensorRT que a gerou: nunca copie engines entre máquinas. Apague uma engine para forçar que ela
seja gerada de novo.

### 3. Teste os gestos sem drone

Esse é o melhor jeito de aprender os gestos. Usa o mesmo reconhecedor, debouncer e mapeamento de
velocidades da missão, e imprime o comando e a velocidade que seriam enviados:

```bash
ros2 run interaction gesture_test --camera webcam:0 --show   # webcam do notebook, janela do OpenCV (q sai)
ros2 run interaction gesture_test --show                     # C920
ros2 run interaction gesture_test --save                     # salva fotos raw/ + annotated/ em logs/
```

### 4. Simulação (ArduPilot SITL + Gazebo + sua webcam)

O Gazebo não tem operador, então **você** é o operador: fique na frente da webcam do notebook
como se ela fosse a C920 esquerda do drone. Assim, `FRENTE` move o drone simulado em direção ao
centro da arena, igual ao drone real.

```bash
# T1 — inicia o SITL (dentro do nectar-sdk)
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2 — Gazebo com a arena da CBR + alimentador de visão
nectar-activate && ros2 launch interaction sitl_gazebo.launch.py

# T3 — a missão (perfil sitl: webcam:0, sem confirmações com Enter)
nectar-activate && ros2 launch interaction simulation.launch.py

# T4 — visualizador de imagem (opcional)
ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
```

- Outra webcam: `ros2 launch interaction simulation.launch.py webcam:=true webcam_index:=2`
  (usa `/dev/video2`).
- Para rodar tudo no Docker: [`scripts/sim_docker.sh`](scripts/sim_docker.sh) `up` / `shell` /
  `down` inicia o container `blackbee/nectar-sim:jazzy` com webcam, GPU e tela repassadas, e faz o
  build do pacote.
- Para mudar a arena, edite e rode `python3 simulation/gen_cbr_arena.py`
  (veja [`simulation/README.md`](simulation/README.md)).

### 5. Drone real (Jetson)

Checklist antes de rodar:

- [ ] O VSLAM está publicando em `/visual_slam/tracking/vo_pose_covariance`.
- [ ] A Pixhawk está acessível em `udp:127.0.0.1:14551`.
- [ ] A C920 está montada **olhando para a esquerda**.
- [ ] O drone está na base de decolagem **olhando para o norte**.
- [ ] O `approach_left` está certo para esta arena (depende de onde fica a base de decolagem em
      relação ao X do centro e ao labirinto da Fase 4).

```bash
ros2 launch interaction interaction.launch.py                          # perfil default
ros2 launch interaction interaction.launch.py bases:=3                 # modo com dois drones
ros2 launch interaction interaction.launch.py approach_left:=2.8 approach_height:=2.0
ros2 launch interaction interaction.launch.py realsense:=true          # gestos pela D435i
ros2 run interaction sm_interaction --help                             # todas as flags
```

O terminal vai pedir **Enter** duas vezes: uma para decolar (`ENTER para decolar`) e outra para
iniciar a aproximação (`ENTER para iniciar a tarefa`). Esses são os dois "comandos do computador
da equipe" das regras. `confirm:=false` pula os dois. **Ctrl+C pousa o drone.**

---

## A missão

```mermaid
stateDiagram-v2
  [*] --> INITIALIZE
  INITIALIZE --> TAKEOFF
  TAKEOFF --> APPROACH_OPERATOR
  APPROACH_OPERATOR --> RECOGNIZE_OPERATOR
  RECOGNIZE_OPERATOR --> GESTURE_CONTROL
  GESTURE_CONTROL --> GESTURE_CONTROL : POUSAR (pousa, espera 3 s, decola)
  GESTURE_CONTROL --> RETURN_TO_LAUNCH : gesto RETORNAR
  RETURN_TO_LAUNCH --> END
  END --> [*]
```

Se algo falhar no chão (`INITIALIZE`, `TAKEOFF`), a missão vai direto para `END`. Se algo falhar
no ar, vai para `RETURN_TO_LAUNCH`. O `END` sempre pousa o drone se ele ainda estiver armado.

| Estado | O que faz |
|---|---|
| `INITIALIZE` | Conecta ao drone, abre a câmera, carrega os modelos (gerando as engines TensorRT na primeira execução) e prepara o salvamento/publicação de imagens. |
| `TAKEOFF` | Espera o Enter e decola até `takeoff_altitude` (1,0 m). A posição e a direção dessa **primeira** decolagem viram o referencial da missão inteira. |
| `APPROACH_OPERATOR` | Espera o Enter e então: (1) sobe até `approach_height` (1,7 m), usando a pose visual porque o LiDAR leria o teto do labirinto; (2) gira `approach_yaw` (−90°, ou seja, para a direita); (3) desliza `approach_left` (3,0 m) para a direita, por cima do labirinto da Fase 4. Agora o operador está à esquerda do drone, no campo de visão da C920. |
| `RECOGNIZE_OPERATOR` | Fica parado no ar até ver duas mãos válidas por 10 frames seguidos, e então imprime `OPERADOR RECONHECIDO` com as poses, confianças e posições em pixels. Desiste depois de 60 s. |
| `GESTURE_CONTROL` | Segue os gestos do operador (veja abaixo). `POUSAR` pousa, conta uma base, espera `ground_time` (3 s) para o juiz ver o toque e decola de novo sozinho. Só o `RETORNAR` sai deste estado. |
| `RETURN_TO_LAUNCH` | Volta para a base de decolagem na altitude atual e pousa. |
| `END` | Pousa se ainda estiver armado, fecha câmera/modelos/logs e imprime a posição de cada pouso. |

Atingir o número de `bases` **não** encerra a missão sozinho: o drone decola de novo e espera o
`RETORNAR` do operador.

---

## Gestos

Um gesto é um par de poses: **(mão à esquerda na imagem, mão à direita na imagem)**. A imagem não
é espelhada, então quando o operador está de frente para a câmera, a mão à esquerda na imagem é a
mão **direita** do operador.

Poses: `aberta` = mão aberta · `fechada` = punho fechado · `indicador` = dedo indicador · `l` = formato de L.

| Esquerda na imagem | Direita na imagem | Comando | Movimento do drone (referencial da câmera) |
|---|---|---|---|
| aberta | aberta | **PARAR** | fica parado no ar (imediato) |
| indicador | indicador | **SUBIR** | sobe |
| fechada | fechada | **DESCER** | desce |
| aberta | fechada | **ESQUERDA** | para a esquerda da câmera (direita do operador) |
| fechada | aberta | **DIREITA** | para a direita da câmera (esquerda do operador) |
| `l` + fechada, em qualquer ordem | | **FRENTE** | em direção ao operador |
| `l` + aberta, em qualquer ordem | | **TRAS** | se afasta do operador |
| fechada | indicador | **GIRAR HORARIO** | gira no sentido horário |
| indicador | fechada | **GIRAR ANTI-HORARIO** | gira no sentido anti-horário |
| l | l | **POUSAR** | pousa, conta uma base, decola de novo — manter **1 s** |
| `l` + indicador, em qualquer ordem | | **RETORNAR** | retorno autônomo para casa — manter **1 s** |

Regras práticas:

- Gestos de movimento precisam ser mantidos por **0,3 s** (`continuous_hold`). `POUSAR` e
  `RETORNAR` precisam de **1 s** (`single_hold`), porque um comando errado custa a tentativa, e só
  disparam uma vez por gesto mantido.
- **Qualquer coisa duvidosa deixa o drone parado no ar:** só uma mão visível, uma pose com
  confiança abaixo de 0,5 ou um par que não está na tabela.
- Velocidades: 0,2 m/s para translações, 0,3 rad/s para giro.
- Limites de segurança: `SUBIR` para em `max_height` (2,8 m acima da superfície de decolagem);
  `DESCER` para em `min_agl` (0,5 m acima do que estiver embaixo, medido pelo LiDAR).
- Durante o `GESTURE_CONTROL`, o terminal mostra esta tabela como cola.

Para mudar os gestos, edite o bloco `gestos` em `models/classes.json` (o mesmo arquivo para os
dois classificadores) e rode os testes.

---

## Configuração

Todos os parâmetros ficam em [`interaction/config.py`](interaction/config.py), em dois perfis:

- **`default`** (`Config`) — o drone real.
- **`sitl`** (`SITLConfig`) — herda do `default` e muda só o que é diferente no Gazebo: MAVLink em
  `tcp:127.0.0.1:5762`, sem LiDAR, webcam do notebook, sem confirmações com Enter, 120 s para
  reconhecer o operador.

Para criar um perfil, herde de `Config` e registre a classe em `CONFIG_PROFILES`.

### Flags de linha de comando

As flags sobrescrevem campos do perfil escolhido (`--config default|sitl`). Nos arquivos de
launch, o argumento tem o mesmo nome com `_` no lugar de `-` (ex.: `--approach-left` →
`approach_left:=`).

| Flag | Campo da config | Padrão | Para que serve |
|---|---|---|---|
| `--config` | — | `default` | Perfil. |
| `--bases N` | `bases` | 6 | Meta de pousos mostrada no terminal (use 3 com dois drones). Nunca dispara o retorno. |
| `--approach-left` | `approach_left` | 3,0 m | Distância lateral do ponto de aproximação. ⚠️ Positivo = para a **direita** da direção de decolagem. |
| `--approach-forward` | `approach_forward` | 0,0 m | ⚠️ Positivo = **para trás**. |
| `--approach-height` | `approach_height` | 1,7 m | Altura da aproximação acima da superfície de decolagem. |
| `--camera` | `image_source` | `c920` | `c920`, `webcam:N` ou um tópico de imagem do ROS (começa com `/`). |
| `--camera-facing` | `camera_facing` | `left` | `front`, `back`, `left`, `right`. As direções dos gestos são relativas a isso. |
| `--realsense` | — | desligado | Usa a D435i da frente para os gestos (`camera_facing=front`, sem giro na aproximação). `--camera`/`--camera-facing` explícitos ainda têm prioridade. |
| `--classifier` | `classifier` | `vit` | `vit` ou `mobilenet`. |
| `--backend` | `inference_backend` | `auto` | `auto`, `tensorrt` ou `onnxruntime`. |
| `--model-dir` | `model_dir` | *(src)/models* | Onde estão os arquivos ONNX. |
| `--takeoff-alt` | `takeoff_altitude` | 1,0 m | Altitude de decolagem. |
| `--confirm` / `--no-confirm` | `confirm_first_takeoff`, `confirm_approach` | ligado | Espera Enter antes da decolagem e da aproximação. |
| `--save` | `save_images` | desligado | Salva todas as fotos do voo + CSV das detecções. **Só pela linha de comando** (não existe argumento de launch): use `ros2 run interaction sm_interaction --save`. |

Outros campos úteis (edite o `config.py` para mudar): `continuous_hold`, `single_hold`,
`min_det_conf` (0,45), `min_cls_conf` (0,5), `velocity_*`, `min_agl`, `max_height`,
`ground_time`, `recognize_confirm_frames`, `recognize_timeout`, `publish_image`.

### Referenciais

- **Referencial de decolagem** — origem e direção da *primeira* decolagem; x para a frente,
  y para a esquerda, yaw anti-horário. O drone começa olhando para o norte, então −y (direita) no
  referencial de decolagem é o leste.
- **Referencial do corpo** — FLU (frente, esquerda, cima), o que o `move_velocity` espera.
- **Referencial da câmera** — +x para onde a câmera olha, +y à esquerda da câmera. Os gestos são
  definidos aqui e rotacionados para o corpo usando `camera_facing`.

Alturas chamadas `*_height` são em relação à superfície de decolagem (pose visual). Alturas
chamadas `*_agl` são em relação ao que estiver logo embaixo (LiDAR).

---

## Saídas e logs

| O quê | Onde | Quando |
|---|---|---|
| Comandos, reconhecimento, pousos, status a 1 Hz | Terminal (linhas verdes `>>>`) | Sempre — **é isso que o juiz lê**. |
| Frames de debug anotados (1 a cada 3) | `~/ros2_ws/interaction_frames` (`saved_frames_dir`) | Sempre (`save_debug_frames`). |
| Todas as fotos raw + anotadas, CSV das detecções | `logs_dir` → `raw/`, `annotated/` | Só com `--save`. |
| Imagens anotadas pelo ROS | `/interaction/image/compressed` | Só se `publish_image = True`. Desligado por padrão para economizar o Wi-Fi da arena. |

---

## Testes

```bash
cd ~/ros2_ws/src/cbr-2026/interaction
python3 -m pytest test/test_gestures.py       # tabela de gestos, debouncer, velocidades — sem ROS nem GPU
colcon test --packages-select interaction     # + linters do ament (flake8, pep257, copyright)
```

---

## Solução de problemas

| Problema | Causa provável / solução |
|---|---|
| Minha mudança no código não teve efeito | Refaça o build: o venv copia os arquivos Python para `install/`. |
| `classes.json` / ONNX não encontrado | Copie os modelos para `src/…/interaction/models` (passo 2). |
| A primeira execução trava em "Building TensorRT engine" | Normal na Jetson: espere alguns minutos, depois fica em cache. |
| `could not load … .engine` | Engine de outra GPU/versão do TensorRT. Apague para gerar de novo. |
| `Takeoff: no vision pose to use as home` | O VSLAM não está publicando no `vision_pose_topic`. |
| O drone fica parado e ignora os gestos | As duas mãos precisam estar visíveis e classificadas com confiança. Confira com `gesture_test --show`. |
| O drone vai para o lado errado | O `camera_facing` não bate com o jeito que a câmera está montada. |
| `Operator not recognized within 60 s` | O operador não ficou visível depois da aproximação: confira `approach_left`/`approach_height` para esta arena. |
| GUI do Gazebo travada em "starting world" (Docker) | Mantenha `GZ_IP=127.0.0.1` (o `sim_docker.sh` já define). |

### Pegadinhas no código

- `approach_left` na verdade move para a **direita**, e um `approach_forward` positivo move
  **para trás** (os dois são espelhados em `operator_states.py`, `TAKEOFF_FLIP`). Os nomes foram
  mantidos por compatibilidade com os arquivos de launch.
- No `classes.json`, `yaw_ccw` corresponde a **GIRAR HORARIO** (sentido horário) e `yaw_cc` a
  **GIRAR ANTI-HORARIO** (veja `JSON_NAMES` em `utils/gestures.py`). O comportamento da tabela
  acima é o que o drone realmente faz.
- O `logs_dir` é um caminho fixo no código (`/home/jetson/...` no drone real, `/home/ros2_ws/...`
  no SITL). Mude no `config.py` se for usar `--save` em outra máquina.

---

## Estrutura do código

```
interaction/
├── launch/
│   ├── interaction.launch.py     # drone real (argumentos de launch → flags da CLI)
│   ├── simulation.launch.py      # missão no SITL (perfil sitl, webcam)
│   └── sitl_gazebo.launch.py     # Gazebo + arena da CBR (inclui o launch do nectar)
├── models/                       # modelos ONNX (fora do git), classes.json, engines .engine em cache
├── simulation/                   # arena do Gazebo, gerada pelo gen_cbr_arena.py
├── scripts/sim_docker.sh         # container de simulação com a webcam repassada
├── test/test_gestures.py         # pytest, sem ROS
└── interaction/
    ├── sm_interaction.py         # ponto de entrada: CLI → config → máquina de estados
    ├── gesture_test.py           # ponto de entrada: gestos sem drone
    ├── config.py                 # Config (drone real) e SITLConfig
    ├── states/
    │   ├── basic_states.py       # Initialize, Takeoff, ReturnToLaunch, End
    │   ├── operator_states.py    # ApproachOperator, RecognizeOperator
    │   ├── gesture_states.py     # GestureControl (+ pouso e nova decolagem automática)
    │   └── common.py             # funções compartilhadas: hold, takeoff_keeping_home, saída no terminal
    └── utils/
        ├── gestures.py           # tabela de pares de poses, debouncer, velocidades (Python puro)
        ├── hand_models.py        # RF-DETR + classificador em TensorRT / onnxruntime
        ├── recognizer.py         # frame → GestureReading
        ├── camera.py             # c920 / webcam / tópico do ROS
        ├── overlay.py            # caixas + HUD na imagem
        ├── image_publisher.py    # CompressedImage para o visualizador
        ├── frame_saver.py        # frames de debug no disco
        ├── flight_log.py         # --save (fotos raw/anotadas + CSV)
        └── geometry.py           # conversões entre referenciais
```

Mantenedor: veja o [`package.xml`](package.xml). Licença: Apache-2.0.
