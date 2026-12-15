# sii_rl · RL de pick-up para a célula SII

Tarefa `SIIPickCube`: a tarefa oficial `SO101PickCube` do [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), adaptada à vossa célula. Treina com PPO (RSL-RL) na GPU, dentro do WSL.

## O que a tarefa faz

1. O cubo de 25 mm aparece num sítio aleatório da **zona de pick**: dos 10 cm da cartolina mais afastados do robô, em toda a largura de 30 cm.
2. A política apanha o cubo e leva-o até ao **ponto de inspeção** fixo (17 cm à frente da base, 12 cm de altura), onde o segura.
3. A rotação para a câmara é programada. A largada no contentor OK ou Rework pode ser programada ou feita pela política v8.

A política não usa imagem. Recebe as juntas, as velocidades, o vetor da garra até ao cubo e o vetor do cubo até ao alvo. No robô real, a posição do cubo vem da deteção de cor e da cartolina.

Os parâmetros estão todos no topo de [sii_cell.py](sii_cell.py): zona, tamanho do cubo, ponto de inspeção e penalizações de velocidade. Depois de alterar algum, é preciso treinar de novo.

> A cartolina (A4, 29,7 × 21 cm) fica presa sob a base do robô e entra cerca de 2 cm por baixo dela (`BOARD_UNDER_BASE`, com tolerância de ±1 cm). A zona de pick tem ±2 cm de margem em x (1 cm por causa da cartolina e 1 cm por causa da deteção de cor) e +1,5 cm em y. Se no laboratório a cartolina entrar mais de 3 cm sob a base, atualizem `BOARD_UNDER_BASE` em `sii_cell.py` e afinem a partir da v7.1.

## Políticas e resultados (simulação)

Em `policies/` estão só as três políticas finais. Cada uma tem três ficheiros:

- `.pt`: o checkpoint do treino (para continuar a treinar ou ver a simulação);
- `.deploy.npz`: o que o robô carrega, gerado por `export_policy.py`;
- `.golden.npz`: um episódio simulado gravado, com que o `real/politica.py` confirma que a exportação dá as mesmas ações que o treino.

| Ficheiro em `policies/` | Ambiente (`sii_cell.py`) | O que é |
|---|---|---|
| **`sii_pick_cube_v71_model2500`** | `SIIPickCubeRobust10dps` | **Pick-up por defeito.** A v7 continuada com metade dos cubos nas faixas dos cantos da zona e ±2° de erro no zero das juntas. |
| `sii_pick_cube_v7_model1600` | `SIIPickCubeDeploy10dps` | Pick-up anterior. Treinada a 10°/s, a velocidade do robô real, e com os erros que vai ter no robô (posição do cubo dada pela câmara, velocidade das juntas por diferenças). |
| `sii_pick_cube_v8_model2400` | `SIIPickCubeBins10dps` | Transporte para o contentor. A v7 continuada com um alvo que, a meio do episódio, salta do ponto de inspeção para um ponto por cima de um contentor. |

Evolução das versões:

| Execução | Ponto de partida | Resultado |
|---|---|---|
| v1 | Do zero | 0% de sucesso. Erro no `table_z`: o cubo pousado já contava como levantado, e a política aprendeu a empurrá-lo. |
| v2 | Do zero, com o erro corrigido | Chegava ao cubo a 0,9 cm, mas aos 8 min não tinha levantado nenhum (ficou presa num ótimo local). |
| v3 | Afinada a partir da política original `SO101PickCube` | 98% aos 4,5 min, ~100% aos 10 min (métrica de treino). |
| v4 | Afinada a partir da v3 (geometria medida da célula) | 99,7% aos 35 s, 100% aos 7 min (métrica de treino). |
| v5 | `SIIPickCubeDeploy`: a política passa a ver os erros do robô real | — |
| v6 | Idem, com a velocidade limitada a 57°/s | — |
| **v7** | Idem, a **10°/s** | Primeiro pick-up no robô real (24/11/2026). |
| **v7.1** | v7 + cantos da zona + erro de ±2° nas juntas | Pick-up por defeito desde 11/12/2026. |
| **v8** | v7 + alvo que salta para um contentor | Largada no robô real: 5 de 5 (11/12/2026). |

A métrica de treino do Playground é **permissiva**: conta como sucesso quando o cubo está a mais de 4 cm de altura e a menos de 10 cm do alvo, com a política ainda estocástica. As políticas v1–v6 não vêm nesta pasta.

### Avaliação com o código do robô real

`testar_controlo_sim.py` corre o código do robô real (`real/controlo.py`, `real/politica.py`) com a física da simulação: posição do cubo com erro de câmara de ±8 mm, garra mole, 10°/s. 192 episódios por linha:

| Política | Levantou | Segurou 2 s a < 2 cm do ponto de inspeção |
|---|---|---|
| v7 | 93,2% | 68,8% |
| v7.1 | 97,4% | 81,8% |
| v7, erro de ±2° nas juntas | 92,2% | 68,2% |
| v7.1, erro de ±2° nas juntas | 93,2% | 77,1% |

A v8 largou o cubo em 116 de 119 episódios. Todos os números, os do robô real e a comparação com o método clássico estão em `resultados/metricas.txt` e `resultados/comparacao_classico_rl.txt`.

## Reprodutibilidade

- `requirements-lock.txt` tem as versões exatas do ambiente de treino, no WSL, com Python 3.13: `playground==1.0.1`, `mujoco==4.0.1`, `torch==2.13.0`, `warp-lang==1.18.0`, entre outras.
- `check_model_match.py` prova que o modelo em `models/so101_menagerie` é igual ao do treino. Testa 2000 poses aleatórias e a diferença máxima na ponta da garra é de 0,0000 mm.
- `train_sii.sh` devolve um estado de saída: 0 se o treino terminou, 124 se parou pelo limite de tempo (os checkpoints guardados continuam válidos) e outro valor se falhou.

## Robô real

- [real/README.md](real/README.md) explica a calibração e o ciclo completo no robô.
- `cell_geometry.py` tem a geometria da célula, partilhada entre o treino e os scripts do robô real.
- `models/so101_menagerie/` tem o modelo MuJoCo do SO-101 usado no treino (MuJoCo Menagerie, Apache-2.0).

## Ambiente

O treino corre no WSL Ubuntu, em `~/sii_playground/.venv`, com Python 3.13 e `playground[rl]>=1.0`. Para o instalar:

```bash
mkdir -p ~/sii_playground && cd ~/sii_playground
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install --default-index https://pypi.org/simple "playground[rl]>=1.0"
```

## Treinar (no WSL, nesta pasta)

```bash
ENV_NAME=SIIPickCubeRobust10dps bash train_sii.sh sii_pick_cube_v71 3600 policies/sii_pick_cube_v7_model1600.pt
```

O primeiro argumento é o nome da pasta de logs, em `~/sii_playground/logs/`. O segundo é o tempo máximo em segundos. O terceiro, opcional, é o checkpoint de partida (este exemplo refaz a v7.1 a partir da v7). Cada execução deve usar um nome novo. Para usar o resultado no robô: `python export_policy.py --resume_path=<checkpoint>.pt --train_env=<ambiente>`.

## Ver a simulação (no WSL, nesta pasta)

```bash
source ~/sii_playground/.venv/bin/activate
python play_sii.py --env=SIIPickCubeRobust10dps --resume_path=policies/sii_pick_cube_v71_model2500.pt --port=8081
```

Depois abram http://localhost:8081. Para parar, carreguem em Ctrl+C.
