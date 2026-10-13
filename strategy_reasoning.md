# Package Delivery
## Descrição
A task consiste em levar três pacotes para três diferentes bases, e então fazer RTL.
Os pacotes estarão em cima da salinha da fase 4, mas não é dito explicitamente a posição das bases. A pontuação é dividia por coleta, entrega e por pacote (ver [Pontuação](#pontuação)). Não serão considerados pontuações de entrega de pacotes em bases já pacoteadas -- mas que belo uso da língua portuguesa.

---
## Pontuação
| Ação / Evento | Pontuação / Consequência | Observações |
| --- | --- | --- |
| **Pontuação Máxima da Fase** | **720 pontos** | Total alcançável combinando todas as tarefas e multiplicadores. |
| **Identificar, agarrar e levantar** | **+40 pontos** por kit |  |
| **Entregar na base correta** | **+20 pontos** por kit | Após entregue, o pacote não sofre mais penalidades (ex: se for derrubado depois). |
| **Derrubar o pacote no trajeto** | **-5 pontos** | Ocorre se derrubar em qualquer lugar que não seja a base correta. O pacote é invalidado para o resto da tentativa. |
| **Pousar fora da base (coleta/entrega)** | **Fim da tentativa** | A tentativa é encerrada imediatamente caso qualquer parte do trem de pouso fique fora da base. |
| **RTL Autônomo com pouso bem-sucedido** | **Multiplicador 2x** | **Obrigatório ter entregue pelo menos 1 kit corretamente.** A pontuação base deve ser positiva (se for negativa e fizer RTL, a equipe zera a tentativa). |
| **Drone Open-Hardware** | **Multiplicador 2x** | Aplica-se à pontuação da fase. |
| **Interrupção da tentativa (Manual/Tempo)** | **Pontos mantidos** | A pontuação é válida até o exato momento da interrupção (limite de 10 minutos). |

- Uma análise sobre relação `RTL vs Arriscar novo pacote` está no [Reasoning](#reasoning)

---
## Reasoning
### Captura de pacote
Considerando as considerações, digo que temos duas opções:
1. Hardcode `drone.move_to()` em cima da base, aí detectamos a base e fazemos o precision landing pra base mais próxima do centro da câmera
2. `drone.move_to()` genérico que pegue todas as bases, indexamos a coordenada takeoff de cada uma e definimos uma sequência (ex: esquerda pra direita).

A primeira é melhor pro caso de um único pacote, por ser mais rápido. Entretanto ela é menos garantida, visto que não temos a posição exata de cada base.

A segunda é melhor para vários pacotes, mas muito lento para um só, visto que tem que mapear, isso pode demorar um pouco... tem que ver com os cara lá. Depois que é mapeado, o `move_to(reference=MoveReference.TAKEOFF)` é mais garantido, se o Vslam não descaralhar, presumo que o mapeamento por coordenada takeoff possa ser muito prestativo e eficiente.

### RTL vs Arriscar Novo Pacote
A pontuação por pacote é dada por `40pts` mais `20pts` pela entrega. Entregando o pacote bonitinho nos dá `60pts`. Com o Open-Hardware conseguimos `120pts` por pacote. Tentar um novo pacote implica em uma potuação potencialmente `120pts` maior, entretanto ir direto para o RTL também oferece `120pts`, mas RTL é mais garantido que todo o pipeline do pacote.

Mesmo que a nova entrega falhe, ainda é possível fazer o RTL e garantir o `x2`, porém pode dar alguma cagada no meio do Pipeline e cancelar a nossa tentativa, perdendo os `120pts` do pacote e os `2x`...

A matriz de decisão estratégica fica assim (que nome elegante):
| Status Atual | Ação Segura: Abortar e RTL | Ação Arriscada: Próximo Pacote + RTL | O Custo Real da Falha no Pouso |
| --- | --- | --- | --- |
|0 Entregues | 0 pts (Não pontua RTL) | 240 pts (1 kit + RTL) | O tempo de bateria gasto.
|1 Entregue | 240 pts garantidos | 480 pts (2 kits + RTL) | Cair de 240 pts (RTL agora) para apenas 120 pts (se a 2ª tentativa der erro crítico de pouso).
|2 Entregues | 480 pts garantidos | 720 pts (3 kits + RTL) | Cair de 480 pts (RTL agora) para apenas 240 pts (se a 3ª tentativa der erro crítico de pouso).
|3 Entregues | 720 pts (Fim da task) | N/A | N/A. RTL é o único passo lógico. Augusto Cury ficaria orgulhoso.
---
O mais crítico nesse cenário é a falha de odometria e baixa precisão de movimentação, fazendo o drone pousar errado. Esses casos são amplificados em baixa tensão da bateria, segundo experiências dos veteranos. Talvez seria legal considerar uma abstração para esses Pipelines definido no momento de rodar a task no terminal, usando o `argsparse`

Segundo o Gemini, o melhor `Risco x Benefício` seria entregar dois pacotes e acionar RTL.
> "O melhor risco vs. benefício matemático e estratégico para o cenário de competição é garantir o 2º pacote e acionar o RTL preventivo (buscando 480 pontos), deixando o 3º pacote apenas para o caso de o sistema estar em condições ideais." 3.1 Pro, Gemini - 2026

Vou seguir com o seguinte: avaliar a saúde da bateria (tem que vê cos cara se dá) e da covariância durante o vôo e deixar a máquina decidir em que ponto parar. Vou deixar o argsparse bonitinho pra `auto` e `<número de paoctes>`, definindo como auto a máquina decide, indicando o número de pacotes a máquina vai na fé até conseguir ou descaralhar

Pra uma análise completa também seria necessário considerar casos de queda do pacote, em que `5pts` seriam debitados da tentativa, mas o que tá aqui tá bom já pra ter uma ideia.

---
### Malha De Estados Bonitinha

```mermaid
stateDiagram-v2
  [*] --> Init
  Init --> Takeoff

  %% Fase de Aproximação e Mapeamento (FOV Expandido)
  Takeoff --> Go_to_Phase4_Zone : move_to() para zona segura
  Go_to_Phase4_Zone --> Map_Packages : Indexa posições (Ref: TAKEOFF)

  %% Ciclo de Coleta
  Map_Packages --> Go_to_package
  Go_to_package --> Detect_package : Ajuste fino local (Visão)
  Detect_package --> Precision_catch

  %% Failsafe da Garra (Decisão de RTL baseada no histórico)
  state has_package <<choice>>
  Precision_catch --> has_package
  has_package --> Go_to_delivery : Sucesso na captura
  has_package --> Normal_RTL : Falha na captura (0 pacotes entregues)
  has_package --> Precision_RTL : Falha na captura (>0 pacotes entregues)

  %% Ciclo de Entrega
  Go_to_delivery --> Detect_delivery_base
  Detect_delivery_base --> Precision_drop

  %% Matriz de Decisão: Risco vs Benefício
  state check_risk_and_kits <<choice>>
  Precision_drop --> check_risk_and_kits

  check_risk_and_kits --> Go_to_package : < 3 kits E Odometria/Sistema OK
  check_risk_and_kits --> Precision_RTL : 3 kits entregues OU Aborto Preventivo

  %% Retorno e Fim
  Normal_RTL --> [*] : Aterragem de emergência / navegação padrão
  Precision_RTL --> [*] : Aterragem com visão (Busca multiplicador 2x)
```
Coisa linda.