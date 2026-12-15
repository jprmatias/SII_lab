# Calibração do robô real · zero das juntas

Três scripts confirmam que os ângulos do SO-101 real correspondem aos do modelo com que a política foi treinada. **Só leem os motores.** A única escrita possível é desligar o torque, e só acontece com `--torque-off`. Não mexem na EEPROM nem nos ficheiros de calibração do LeRobot.

## Preparação (PC do laboratório)

Usem o ambiente que já tem o LeRobot (o `SII`) e acrescentem o MuJoCo:

```powershell
conda activate SII
pip install mujoco
cd $env:USERPROFILE\Desktop\SII\sii_rl
```

Confirmem a porta do Follower (em `rebuild_hilserl/configs/rig.local.json` estava `COM6`):

```powershell
python -m lerobot.find_port
```

Antes de irem para o robô, podem experimentar qualquer script com `--simulado` em vez de `--port`.

**No WSL** (ambiente `~/venvs/lerobot`, que já tem o MuJoCo instalado): as portas são `/dev/ttyACM0` e `/dev/ttyACM1`.

```bash
source ~/venvs/lerobot/bin/activate
cd /mnt/c/Users/<utilizador>/Desktop/SII_lab_75853_73842_75712/sii_rl
```

## Passo 0 · Qual porta é o Follower (1 min)

```bash
python real/identificar_porta.py /dev/ttyACM0 /dev/ttyACM1
```

O Follower é o que está a ~12 V; o Leader está a ~5 V. Em 24/11/2026: `ttyACM0` = Follower (12,1 V) e `ttyACM1` = Leader (4,9 V). Se desligarem e voltarem a ligar os USB, os números podem trocar.

## Passo 1 · Medir o zero (5 min)

```powershell
python real\medir_zero.py --port COM6 --torque-off
```

1. **Segurem o braço**: com o torque desligado, cai.
2. Ponham-no na **pose do meio** de [docs/middle_pose.png](../docs/middle_pose.png): base centrada, braço superior na vertical, cotovelo a 90° (antebraço na horizontal, com esquadro), pulso direito e **garra na vertical: pinças uma por cima da outra, com a pinça móvel em cima** (não lado a lado). [docs/middle_pose_modelo.png](../docs/middle_pose_modelo.png) mostra o modelo nessa pose, de lado e de frente. Carreguem ENTER.
3. Fechem a garra toda e carreguem ENTER. Depois abram-na toda e carreguem ENTER.

O resultado fica em `calibration/follower_zero.json`. Se repetirem, a calibração anterior é guardada com a data no nome.

## Passo 1b · Garra a segurar o cubo (não é preciso com as pinças de TPU)

Com as pinças de TPU, o motor fecha sempre até ao fim, com ou sem cubo. A 24/11/2026 deu 1913 ticks nos dois casos, com a mesma carga. Por isso, o `executar_pick.py` usa o modo "garra mole" (`controlo.CubeEstimator`, `soft_gripper`): quando a garra fecha com a ponta no cubo, a política passa a ver a leitura da garra rígida do treino (+0,10 rad), e a câmara confirma. Este passo só serve para pinças rígidas (`--garra-rigida`).

### (pinças rígidas) Garra a segurar o cubo (2 min)

```powershell
python real/calibrar_garra.py --port /dev/ttyACM0 --torque-off
```

No simulador, a garra que segura o cubo de 25 mm fica a +0,10 rad. As pinças de TPU são mais grossas e moles, por isso a garra real para ~0,1 rad mais fechada. A política lia isso como "fechei no vazio" e voltava a abrir; foi o que aconteceu no 1º teste B, a 24/11/2026.

Com o torque desligado:
1. Ponham o cubo entre as pinças e apertem-nas à mão com força firme. Façam isto 3 vezes.
2. O ângulo médio fica gravado como "a segurar o cubo" (`gripper_cube_ticks`) e passa a valer +0,10 rad para a política, como no treino. As posições "fechada" e "aberta" não mudam.

## Passo 2 · Espelho ao vivo (10 min)

```powershell
python real\espelho.py --port COM6
```

Abre uma janela 3D com o modelo, a cartolina e o ponto de inspeção. O modelo copia a pose do robô real. No terminal aparecem os ângulos e a posição da ponta da garra. Mexam **uma junta de cada vez, à mão**:

| Junta a aumentar | O que o modelo faz |
|---|---|
| `pan` | a ponta roda para a **direita** do robô (y diminui) |
| `lift` | o braço inclina **para a frente e para baixo** |
| `elbow` | o antebraço **desce** |
| `wflex` | a garra **dobra para baixo** |
| `wroll` | a garra roda sobre o próprio eixo |

- Se o modelo se mexe **igual ao robô**, está certo ✅.
- Se se mexe **ao contrário**, ponham `-1` nessa junta em `"signs"` dentro de `calibration/follower_zero.json` e voltem a correr o espelho.
- Se tem um **desvio constante** (o modelo está sempre uns graus ao lado), o zero dessa junta ficou mal: repitam o passo 1 com mais cuidado.

Se a janela 3D não abrir, usem `--sem-janela`: mostra só os números.

## Passo 3 · Toques na cartolina (10 min)

```powershell
python real\verificar_toques.py --port COM6
```

1. Marquem na cartolina a **linha central** do robô (o meio dos 29,7 cm, se a cartolina estiver centrada).
2. Para cada ponto (6, **espalhados** pela zona de pick: esquerda, direita, perto e longe, por exemplo `10 10`, `18 10`, `18 -10`, `10 -10`, `14 0`, `18 0`):
   - fechem a garra e encostem **só a ponta** das pinças à cartolina, com a garra a apontar para baixo e **sem fazer força** (a folga das engrenagens mexe vários mm);
   - marquem o ponto de contacto e carreguem ENTER;
   - escrevam a posição desse ponto medida com régua, `x y` em cm:
     - `x` = distância da **frente da base** ao ponto, ao longo da linha central;
     - `y` = distância à linha central (+ esquerda do robô, − direita).
3. Escrevam `fim`.

| Teste | Critério |
|---|---|
| 1a · O ponto mais baixo da garra está à altura da mesa (z ≈ 0) em todos os toques | \|z\| ≤ 5 mm |
| 1b · Essa altura é igual em todos os toques | variação ≤ 10 mm |
| 2 · Distâncias entre pontos: cinemática vs régua | ≤ 5 mm |
| 3 · Posição absoluta: cinemática vs régua | < 10 mm |

O relatório fica em `calibration/verificacao_<data>.json`.

Os testes comparam a régua com o **ponto de contacto** (o ponto mais baixo da garra), e não com a "ponta" que a política usa (`gripperframe`). Com a garra deitada, os dois podem estar a 2 cm um do outro.

## Passo 3b · Corrigir o zero com os toques (1 min)

Se algum teste falhar por poucos mm ou graus, não é preciso repetir o passo 1 à mão:

```bash
python real/ajustar_zero.py calibration/verificacao_<data>.json            # mostra a correção
python real/ajustar_zero.py calibration/verificacao_<data>.json --gravar   # aplica-a
```

Com 3 ou mais toques medidos à régua, corrige o `pan`, o `lift`, o `elbow` e o `wflex`, e também onde fica a origem da régua (frente da base e linha central) em relação ao modelo. Esta última correção fica em `board_offset_m`, e o código do robô real tem de a usar para as posições do cubo vindas da câmara (`so101_real.ruler_to_robot`). Só com as alturas, corrige apenas o `lift`. Um toque mal feito estraga o ajuste: o script mostra o erro de cada toque, e podem tirar um toque com `--excluir N`. Em testes simulados, com 2 mm de erro na régua, o erro da ponta desce de ~11 mm para ~1–2 mm. Os valores de cada junta podem parecer grandes, porque o `lift`, o `elbow` e o `wflex` compensam-se uns aos outros; o que conta é o erro final. Depois de gravar, **façam toques novos** com o `verificar_toques.py` para confirmar.

## Passo 4 · Câmara fixa (5 min)

```bash
python real/camara.py --camera /dev/video0 --fixar-cartolina     # cartolina sem nada por cima
python real/camara.py --medir-cartolina 19.0 0.0                 # medidas com régua, em cm
python real/camara.py --camera /dev/video0                       # com um cubo na cartolina
```

- `--fixar-cartolina` grava os 4 cantos da cartolina. Como a câmara está fixa, não é preciso voltar a detetá-los, e uma mão por cima já não estraga a deteção. Repitam-no se mexerem na câmara ou na cartolina.
- `--medir-cartolina BORDA CENTRO`:
  - `BORDA` é a distância, em cm, da **frente da base** à **borda da cartolina mais afastada do robô** (nominal 19 cm);
  - `CENTRO` é o desvio do centro da cartolina em relação à linha central do robô (+ para a esquerda).
- O último comando mostra a cor e a posição do cubo, também em coordenadas de régua, e grava `calibration/camara_anotada.png`. **Ponham o cubo numa cruz medida à régua e confirmem que o erro é < 1 cm** em 3 ou 4 sítios da zona de pick.

O cubo tem de ser vermelho, verde, azul, amarelo ou branco, e ficar dentro da cartolina: o programa ignora o que está à volta, sobre a mesa.

## Passo 5 · Pick-up no robô real

Tenham **sempre alguém com a mão na alimentação do braço**. Ctrl+C pára o braço onde está.

```bash
python real/executar_pick.py --port /dev/ttyACM0 --so-hover --vmax 0.1745   # A: só movimentos
python real/executar_pick.py --port /dev/ttyACM0 --cubo 10.5 10.2            # B: cubo medido à régua
python real/executar_pick.py --port /dev/ttyACM0                             # C: cubo só pela câmara
```

- **A.** Liga o torque sem saltos (o alvo é a posição atual), vai à pose inicial, mostra o erro de cada junta e volta à pose de partida. Testa as conversões e as escritas, sem política. **Passou a 24/11/2026**: erro máximo de 2,9°, no cotovelo.
- **B.** **1º sucesso a 24/11/2026**, com o cubo em (16, 5) cm: agarrou-o aos 1,5 s, levantou-o e segurou-o 2 s no ponto de inspeção, num total de 9 s (`logs_real/pick_20261124_143104.npz`). A política v7 com a posição do cubo medida à régua, em cm (frente da base / linha central). A câmara também vê o cubo: mostra a diferença para a régua e segue o cubo se a garra o empurrar.
- **C.** O pick-up completo, com o cubo encontrado só pela câmara.

A política por defeito é a **v7**, treinada a **10°/s** (0,1745 rad/s nas juntas, 1 rad/s na garra). O programa usa automaticamente a velocidade do treino. O pick-up demora ~15–30 s, e o limite é 35 s (`--segundos`).

Antes de começar:
- o braço está numa pose dobrada, com a garra fora do caminho;
- o cubo está na zona de pick (os 10 cm da cartolina mais longe do robô) e não está debaixo da garra;
- nada mais em cima da cartolina.

O programa pára sozinho em quatro casos:
- **sucesso:** o cubo fica 2 s no ponto de inspeção;
- **tempo esgotado;**
- **cubo perdido:** a garra fechou sem nada;
- **ciclo demasiado lento.**

Depois de parar, segura o braço onde está. ENTER abre a garra e volta à pose de partida; outro ENTER desliga o torque.

Cada execução fica gravada em `logs_real/` (juntas, alvos, cubo estimado), junto com a imagem da câmara `logs_real/ultimo_cubo.png`.

**Controlo de qualidade (cor)**: usa o pacote `color_detection`. Explicado em inglês em [QUALITY_GATE.md](QUALITY_GATE.md). Primeiro há uma verificação no chão, antes do pick-up. Se a face de cor não estiver visível, faz-se a inspeção depois do pick-up, com 5 vistas que mostram as faces do cubo à câmara. Regras: vermelho = OK; verde ou azul = REWORK; sem cor confirmada = REWORK.

**O que a política vê no robô real:**
- as juntas e as velocidades (por diferenças finitas, como o deploy oficial do Playground);
- o ponto de inspeção;
- a posição do cubo, de duas formas:
  - na mesa, vem da câmara, atualizada sempre que ela o vê. A garra às vezes empurra o cubo uns cm, e com uma posição fixa a política ficava a agarrar no sítio antigo;
  - depois de agarrado, é presa à garra (`controlo.CubeEstimator`).

`python real/politica.py` prova que a observação, a rede e a conversão ação→alvo são iguais às do ambiente de treino (teste "golden").

## Passo 6 · Largar o cubo no contentor (OK / REWORK)

O ciclo é modular: o pick-up é sempre a política RL (v7), e a largada tem um interruptor.

| `--largada` | O que faz depois da decisão |
|---|---|
| `nenhuma` (por omissão) | pára a segurar o cubo, como antes |
| `programada` | sem RL: volta à pose do fim do pick-up, vai por cima do contentor com a garra para baixo, desce e abre (cinemática inversa, 0,35 rad/s como a inspeção) |
| `rl` | política v8: volta à pose do fim do pick-up e a v8 leva o cubo até ao ponto de largada; o programa abre a garra quando o cubo fica 0,5 s a menos de 1 cm |

**Montagem.**
- Dois contentores brancos (9,5–12,5 cm, parede até 4,4 cm), **sempre dentro das cartolinas rosa laterais**. As cartolinas laterais ficam ao alto, encostadas à cartolina do pick-up, centradas a ~12 cm da frente da base.
- Cada contentor leva **fita preta mate** (~2 cm de altura) na **parede da frente**, a mais afastada do robô (do lado da câmara), a meia altura e centrada, com ~1 cm de branco à volta:
  - **REWORK**: **uma** tira de ~8 cm;
  - **OK**: **duas** tiras de ~3 cm, com ~2 cm de espaço entre elas.

**Uma vez:** gravem o tamanho dos contentores (lado exterior e altura da parede, em cm). **Não é preciso medir posições**: a câmara encontra os contentores pelas marcas, onde quer que estejam nas cartolinas laterais.

```bash
python real/contentores.py --tamanho 12.5 4.4
python real/contentores.py          # foto: onde estão o OK e o REWORK, e se o braço alcança
```

O segundo comando grava `logs_real/ultimos_contentores.png`: a rosa as tiras de fita aceites, a laranja as manchas escuras rejeitadas, e o contorno de cada contentor com o nome. Têm de aparecer os dois, e "largada programada: OK" para cada um.

**Correr:**
```bash
python real/executar_pick.py --port /dev/ttyACM0 --largada programada
python real/executar_pick.py --port /dev/ttyACM0 --largada rl
```

Podem trocar os contentores de lado, ou mudá-los de sítio dentro das cartolinas laterais, entre ciclos sem fazer nada.

**Segurança (o braço não larga, fica a segurar o cubo):**
- a câmara não encontra exatamente uma marca REWORK e uma OK, nas mesmas posições em pelo menos 3 de 5 imagens;
- um contentor sai das cartolinas laterais (com ~4 cm de folga);
- os contentores mexeram entre o início do ciclo e a largada (a câmara volta a procurá-los antes de largar);
- o caminho passaria a menos de 0,8 cm da parede de um contentor;
- o cubo ficaria longe demais do centro do contentor para cair lá dentro (9,5 cm: até 1,9 cm; 12,5 cm: até 3,2 cm);
- RL: tempo esgotado (`--segundos-largada`, 30 s) ou a política leva o cubo para baixo da parede.

**Política v8** (`sii_cell.py`, ambiente `SIIPickCubeBins10dps`): a v7 continuada com um alvo que, a meio do episódio, salta do ponto de inspeção para um ponto por cima de um dos contentores (qualquer lado, 8–12 cm de altura), mais uma recompensa de precisão. A política nunca vê o contentor, só o ponto, por isso o tamanho do contentor não entra no treino. Validação em simulação com o código real: `testar_controlo_sim.py --drop` (ver o cabeçalho desse ficheiro).

## Porque é que isto importa

A política v4 foi treinada com pouco ruído nas juntas (±0,15°). Um erro de 3° no ombro desloca a ponta ~1,5 cm, quase a largura do cubo. Por isso, só avancem para o robô real com os três testes OK.
