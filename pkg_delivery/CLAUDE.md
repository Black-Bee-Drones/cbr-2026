# CLAUDE.md — pkg_delivery (Fase 2, CBR 2026)

Guia para quem mexe neste pacote, seja uma pessoa ou uma sessão do Claude Code. Se
você é humano, este arquivo também serve: os comandos abaixo podem ser copiados e
executados como estão.

O que a missão faz e como rodar está no [`README.md`](README.md). A estratégia está
em [`../strategy_reasoning.md`](../strategy_reasoning.md). Este arquivo trata de
**como o código é organizado e de como escrever código novo aqui**.

---

## 1. Antes de tudo: simplicidade

A arquitetura atual veio da reescrita do Lipedras (`35c1362`, "mapping_v2-style
search, visual-servo pickup/delivery and Gazebo arena"). Ela trocou catorze estados
pequenos e acoplados (`GoToRoof`, `MapPackages`, `MapBases`, `Align`,
`PrecisionCatch`, `DetectDeliveryBase`, `PrecisionDrop`, …) por **sete estados que
cabem na cabeça** e um punhado de funções simples. Esse é o padrão a seguir. Na prática:

1. **O fluxo cabe numa tela.** `mission_state_machine.py` tem só as transições, e o
   docstring do topo desenha o fluxo inteiro. Se uma mudança exige explicar o fluxo
   em mais de seis linhas, ela está complicando demais.
2. **Um estado = um passo da missão = um arquivo.** `find_package`,
   `pickup_package`, `deliver_package`. Não divida um passo em vários estados
   (detect → align → descend → catch) se uma função resolve.
3. **Lógica reutilizável vira função, não estado nem classe.**
   `approach_and_land()` serve o kit, a cruz da base e a cruz de casa. Antes de
   criar algo novo, veja se já existe em `navigation/`.
4. **Cada convenção é escrita uma vez só.** Todas as rotações ficam em
   `navigation/frames.py` ("so the sign conventions are written down once"). Não
   reescreva conversões de referencial em outro lugar: importe.
5. **Use o nectar em vez de reimplementar.** `LaneTracker` usa o mesmo PID, os
   mesmos erros e a mesma zona morta do `VehicleNavigator` do nectar, e só troca um
   eixo por velocidade fixa.
6. **Todo número vive no `Config`**, com unidade e motivo. Nada de número mágico
   dentro dos estados.
7. **Comentário explica o porquê, de preferência com a evidência.** Os comentários
   bons deste pacote contam o que foi observado, por exemplo:
   - "in Gazebo the drone's own legs were detected as packages at x ~ 1.3"
   - "with 0.65 some runs saw no cross at all and went to RTL"

   Não escreva comentário que repete o que o código já diz.
8. **Meça antes de ajustar.** Use `--log-detections` e olhe o `telemetry.csv`. Os
   comentários do `Config` dizem de qual coluna ou imagem tirar cada valor.
9. **Diga de onde veio.** Código portado começa com "Ported from mapping_v2/…".

Na dúvida, escolha a versão com menos estados, menos arquivos e menos parâmetros.

---

## 2. Arquitetura

```
mangalarga.py ── parse_config(argv) ──> Config  (antes do rclpy.init: --help não sobe o ROS)
      │
      └─> PkgDeliveryMission(config)  (yasmin.StateMachine)
             INIT → TAKEOFF → FIND_PACKAGE ⇄ PICKUP_PACKAGE → DELIVER_PACKAGE
                                   │                              │
                                   └──── lane_end ─> RTL <─ SUCCEED┘ → END
```

- **Estados** (`states/`): orquestram os passos (`move_to`, garra, outcomes) e
  chamam as funções de `navigation/`.
- **Navegação** (`navigation/`): funções e classes pequenas, sem estado da missão.
  Recebem `drone`/`cfg`/`home` (ou o blackboard, no caso do `approach_and_land`) e
  devolvem `bool`, um alvo ou `None`.
- **Visão**: o `INIT` registra `_vision_callback` na câmera. O callback roda o YOLO
  **só** para a classe em `active_detector` e já devolve `(Detection, (x, y, z))`
  no referencial do takeoff (`utils/mapping_utils.detect_takeoff_objects`). Os
  estados leem com `camera.take_photo(wait_for_new=True)["pkg_result" | "cross_result"]`.
- **Config** (`config.py`): uma dataclass por perfil (`Config`, `SITLConfig`). O
  `cli.py` aplica as flags com `dataclasses.replace`, e o `__post_init__` valida.

### Outcomes

| Outcome | Significado | Para onde vai |
|---|---|---|
| `SUCCEED` | Passo concluído | Próximo estado |
| `ABORT` | Falhou **em voo** | `RTL` (para tentar garantir o 2x) |
| `CANCEL` | Ctrl+C, ou falhou **no chão** (decolagem/redecolagem) | `END` |
| `PACKAGE_FOUND`, `LANE_END`, `NEXT_PACKAGE` | Específicos da missão | Ver `mission_state_machine.py` |

### Blackboard

| Chave | Quem escreve | Conteúdo |
|---|---|---|
| `config`, `drone`, `camera`, `ai_detector`, `detection_logger`, `battery` | INIT | Recursos |
| `takeoff_pose` | TAKEOFF | `LocalTarget` do **primeiro** takeoff (o referencial de tudo) |
| `active_detector` | estados/approach | `"none"`, `"package"` ou `"cross"`: qual classe o callback detecta |
| `active_surface_height` | estados/approach | Z da superfície do alvo, usado na projeção do pixel |
| `handled_packages`, `target_package`, `resume_point` | FIND_PACKAGE | Kits já tratados, kit atual e ponto para retomar a faixa |
| `mapped_bases`, `used_bases` | INIT / DELIVER | Bases do `Config` e índices já usados |
| `carrying` | PICKUP / DELIVER | Se está com um kit na garra |
| `stop_debug_handler` | INIT | Fecha o detection logger (chamado no RTL e no END) |

Chave nova no blackboard: inicialize no `INIT` e adicione nesta tabela.

### Referenciais (não confunda)

- **Takeoff**: x para frente, y para a esquerda, z para cima, a partir do pad de
  0,5 m. Chão em z = -0,5 e telhado da Fase 4 em z = +1,0. Bases, kits e RTL usam
  sempre esse referencial (`MoveReference.TAKEOFF`).
- **Body (FLU)**: é o que `move_velocity(vx, vy, vz, vyaw)` recebe.
- **Imagem**: u para a direita, v para baixo, topo = nariz.
- O `takeoff()` do nectar marca de novo a posição de takeoff no lugar atual. **Toda
  redecolagem usa `navigation.common.retakeoff`**, que restaura o `takeoff_pose`.
- O Z da pose vem da **visão**, não do LiDAR: sobre o telhado, o LiDAR lê 1 m a
  menos. O LiDAR só é usado para a altura acima do alvo (`surface_alt_source`).

---

## 3. Padrão de código

### Esqueleto de um estado

Copie a forma dos estados existentes:

```python
"""NOME_DO_ESTADO: uma linha dizendo o que faz.

Parágrafo curto com o fluxo e os campos do Config que importam.
"""

from __future__ import annotations

from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.navigation.common import hold


class MeuEstado(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        try:
            if not drone.move_to(...):
                YASMIN_LOG_ERROR("[MEU_ESTADO] O que falhou")
                return ABORT
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            hold(drone)
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"[MEU_ESTADO] failed:\n{format_exc()}")
            return ABORT
```

### Regras

- **Docstring de módulo obrigatório**, dizendo o que o arquivo faz e o fluxo.
  Funções públicas têm docstring curto dizendo o que retornam.
- **Logs** com o prefixo do estado entre colchetes (`[FIND_PACKAGE]`,
  `[PACKAGE APPROACH]`, `[SERVO]`). Erros sempre com `format_exc()`. Logs de laço
  ficam limitados a 1 Hz (`last_log`).
- **Toda chamada ao drone é checada**: `if not drone.move_to(...): log + return ABORT`.
- **Saídas seguras**: laços de controle terminam com `hold(drone)` no `finally`. O
  `END` precisa funcionar mesmo se o `INIT` tiver parado no meio (use `bb_get`).
- **Tempo** com `time.monotonic()`, e todo laço tem timeout vindo do `Config`.
- **Tipos**: `from __future__ import annotations`, anotações nos parâmetros e
  aliases simples (`Point3D = tuple[float, float, float]`).
- **Formatação**: black (88 colunas, aspas duplas) e imports ordenados (stdlib,
  terceiros, `pkg_delivery`).
- **Idioma**: código, logs e comentários em **inglês**. O `README.md` fica em
  inglês, com a versão em português em `README.pt-BR.md`. Mudou um, atualize o
  outro (os dois têm link um para o outro no topo).
- **Config**: campo novo vai na seção certa do `Config`, com unidade e motivo no
  comentário. Valide no `__post_init__` se um valor errado pode derrubar o drone. Se
  o valor é ajustado na arena, exponha em `cli.py` (`_OPTIONS`). Se o SITL precisa
  de outro valor, sobrescreva no `SITLConfig` com o motivo.

### Commits

Use Conventional Commits em inglês, no imperativo, com escopo quando fizer sentido:

```
feat(deliver): --blind-drop-land lands on the base in the blind drop
fix(yaw): hold deliver_yaw_deg on the blind drop; drop hardcoded -90
chore(sitl): use the tuned OBB nano model
```

Quando o motivo não é óbvio, explique no corpo, em bullets curtos. Não use
mensagens como "teste", "wip" ou "fix" sozinho. **Não adicione `Co-Authored-By` do
Claude.**

---

## 4. Comandos

```bash
# build (a partir do workspace)
cd ~/ros2_ws && colcon build --packages-select pkg_delivery --symlink-install && source install/setup.bash

# ver todas as flags e os defaults de cada perfil
ros2 run pkg_delivery mangalarga --help

# drone real
ros2 run pkg_delivery mangalarga --packages-to-deliver 2 --log-detections

# SITL (3 terminais)
make sim-start FIRMWARE=ardupilot ENV=indoor                               # T1, no nectar-sdk
nectar-activate && ros2 launch pkg_delivery sitl_gazebo.launch.py          # T2
nectar-activate && ros2 run pkg_delivery mangalarga --config sitl          # T3

# bancada do PICKUP (motores desligados, drone movido com a mão)
ros2 run pkg_delivery approach_test

# refazer o gráfico de um voo
python3 -m pkg_delivery.detection_log.plot <pasta>/telemetry.csv

# linters do ament
cd ~/ros2_ws && colcon test --packages-select pkg_delivery && colcon test-result --verbose
```

**Não existe teste automatizado de comportamento.** Uma mudança na lógica de voo só
está validada depois de rodar no SITL. Se não deu para rodar, diga isso
explicitamente.

---

## 5. Cuidados e débitos conhecidos

- `ai_model_source` e `detections_dir` são **caminhos absolutos** (Jetson em
  `default`, máquina de dev em `sitl`). Confira antes de rodar em outra máquina.
- `SITLConfig` usa confianças baixas (0,1) e `landing_altitude` alto, porque o kit
  sintético do Gazebo é fraco. **Não leve esses valores para o drone real.**
- `pickup_yaw_sign` vem da geometria e ainda não foi verificado em voo.
- Código morto, que pode ser removido quando houver tempo:
  - `gripper.py` e os campos `stepper_*` (a garra agora é PWM pela Pixhawk);
  - `pkg_catch_servo_*` e `pkg_drop_servo_pwm`;
  - a chave `approach_descending` do blackboard;
  - o comentário "Load both models in parallel" no `initialize.py` (agora há um
    modelo só).
- `VoltageMonitor` sobe no `INIT`, mas ainda não influencia nenhuma decisão.
- `utils/mapping_utils.py` ainda tem comentários em português. Traduza quando mexer
  nele.
- Mudou a arena? Edite `simulation/gen_phase2_arena.py`, regenere o
  `model.sdf` e atualize as bases do `SITLConfig` (a conversão mundo → takeoff está
  no comentário dele).
