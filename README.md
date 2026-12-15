# SII Lab – Scenario B: quality gate + rework lane on a real SO-101

**Authors:** João Matias, Mattia Pensa and João Santos (students 75853, 73842, 75712), with equal contributions.

This repository is the project: code, trained policies, calibration, logs and results. The report is delivered separately.

## What the system does

White 25 mm cubes with one coloured face: **red = OK**, **green or blue = REWORK**. One cycle on the real SO-101 arm:

1. A fixed camera finds the cube on the pink card (`real/camara.py`).
2. A PPO policy trained in MuJoCo Playground (v7.1) picks the cube and carries it to the inspection point (`real/politica.py`, `real/controlo.py`).
3. The arm shows the cube faces to the camera with programmed moves (`real/inspecao.py`); the colour decision is made by the `color_detection` package (`real/qualidade.py`).
4. The cube is dropped into the OK or REWORK bin, found by the camera from black tape marks (`real/contentores.py`), either by a programmed move or by the RL policy v8.

Main entry point: [`sii_rl/real/executar_pick.py`](sii_rl/real/executar_pick.py)

## Repository contents

| Path | What it is |
|---|---|
| `LEIA-ME_SETUP.txt` | Step-by-step setup and robot test guide (Portuguese) |
| `color_detection/` | Colour decision package (quality gate), with its own README and tests |
| `sii_rl/sii_cell.py` | Simulation tasks (MuJoCo Playground): `SIIPickCubeDeploy10dps` (v7), `SIIPickCubeRobust10dps` (v7.1), `SIIPickCubeBins10dps` (v8) |
| `sii_rl/cell_geometry.py` | Measured geometry of the cell (card, bins, inspection point) |
| `sii_rl/train_sii.py`, `train_sii.sh` | Training (RSL-RL PPO, GPU) |
| `sii_rl/export_policy.py` | Exports a trained policy for the robot (`.deploy.npz` + `.golden.npz`) |
| `sii_rl/testar_controlo_sim.py` | Runs the real-robot control code against the simulator |
| `sii_rl/comparar_metodos.py` | Classical automation vs RL comparison (simulation) |
| `sii_rl/resumo_comparacao.py` | Tables and figure of that comparison |
| `sii_rl/metricas.py` | Metrics of the real-robot runs, computed from `logs_real/` |
| `sii_rl/check_model_match.py` | Checks that the robot model used on the arm is the one used in training |
| `sii_rl/real/` | Everything that runs on the robot; `README.md` and `QUALITY_GATE.md` explain it in detail |
| `sii_rl/policies/` | Final policies (see below) |
| `sii_rl/models/` | MuJoCo model of the SO-101 (MuJoCo Menagerie) |
| `sii_rl/calibration/` | Joint zeros, motor limits, camera/card and bin size of our cell |
| `sii_rl/logs_real/` | Raw logs of every real-robot run (see below) |
| `sii_rl/resultados/` | Results: metrics, comparison tables and figures, report text |
| `sii_rl/docs/` | Reference pictures of the poses |

[`sii_rl/README.md`](sii_rl/README.md) (Portuguese) describes the training: task, versions v1–v8 and how to train, export and view a policy.

### Policies

| File in `sii_rl/policies/` | Use |
|---|---|
| `sii_pick_cube_v71_model2500` | Pick-up (default) |
| `sii_pick_cube_v7_model1600` | Previous pick-up |
| `sii_pick_cube_v8_model2400` | Transport to the bins |

`.pt` = training checkpoint, `.deploy.npz` = what the robot loads, `.golden.npz` = recorded simulated episode used to check the export.

## Running it

Two Python environments (WSL Ubuntu):

- **Robot:** Python 3.12, `sii_rl/real/requirements-robot-lock.txt` (CPU only).
- **Simulation:** Python 3.13 + MuJoCo Playground on a GPU, `sii_rl/requirements-lock.txt`.

Full setup in `LEIA-ME_SETUP.txt` (section 2). Keep `sii_rl/` and `color_detection/` side by side.

**Without the robot** (robot environment, from `sii_rl/`):

```bash
python real/politica.py                          # exported policy = training env ("golden" test)
python real/executar_pick.py --simulado --cubo 14 0   # whole cycle with a simulated arm
python metricas.py                               # real-robot metrics -> resultados/metricas.txt
python real/analisar_pick.py logs_real/pick_20261211_135118.npz   # why a pick worked/failed
```

**Simulation** (simulation environment, from `sii_rl/`):

```bash
# v7.1 through the real control code
python testar_controlo_sim.py --env=SIIPickCubeRobust10dps --seconds=29 --joint_err_deg=2 \
    --policy=policies/sii_pick_cube_v71_model2500.deploy.npz
# classical vs RL
python comparar_metodos.py --mode=run --seed=1 --trials=34 --out=resultados/comparacao/s1_e0.json
python comparar_metodos.py --mode=run --seed=1 --trials=34 --joint_err_deg=2 --out=resultados/comparacao/s1_e2.json
python resumo_comparacao.py
```

**On the robot** (always with someone at the power supply; Ctrl+C stops the arm):

```bash
python real/preparar_celula.py                                   # camera only: checks the cell, live view at http://localhost:8090
python real/executar_pick.py --port /dev/ttyACM0 --largada rl          # full cycle, v8 drop
python real/executar_pick.py --port /dev/ttyACM0 --largada programada  # programmed drop
```

## Results

Details in `sii_rl/resultados/`:

| File | Content |
|---|---|
| `metricas.txt` | All real-robot and simulation metrics |
| `ensaios_reais.csv` | One line per real run |
| `comparacao_classico_rl.txt` | Classical vs RL tables (simulation) |
| `comparacao_classico_rl_en.png` | The same as a figure |
| `texto_relatorio_comparacao.txt` | Text of the comparison for the report |

Short version:

- **Real robot, 11 Dec 2026:** 6 of 8 complete cycles; 6 of 6 cubes in the correct bin; v8 drop 5 of 5; about 62 s per cycle.
- **Colour decision on the real robot:** 19 of 21 correct, no defective cube accepted.
- **Simulation, classical vs RL** (102 trials per condition): the fixed trajectory drops to 32% with the cube 20 mm off; with camera guidance the classical controller recovers most of it; RL (v7.1) stays at 95–100% in every condition, including a rotated cube and a 2° joint calibration error.

![Classical vs RL in simulation](sii_rl/resultados/comparacao_classico_rl_en.png)

## Notes on the logs (`sii_rl/logs_real/`)

| Files | Content |
|---|---|
| `pick_*.npz` | Joints, targets and estimated cube position at every step of each pick |
| `gate_*.json` | Colour decisions and drop of each cycle |
| `*.jpg` | Camera pictures of each run (cube, inspection views, bins) |

To keep the repository small the pictures were converted from PNG to JPEG. The JSON files still name them with `.png`; the file with the same name and `.jpg` is the same picture.

## Not included (size)

- The Python virtual environments and MuJoCo Playground itself (install from the lock files).
- Intermediate and older policies (v1–v6 and other v7.1/v8 checkpoints).
- Calibration backups and older calibration checks.
- Offline tests of the colour decision on still pictures.
- Training logs (TensorBoard).

## Licence

MIT licence ([LICENSE](LICENSE)), for all the code in this repository, including `color_detection/`. The only exception is `sii_rl/models/so101_menagerie/`, which is MuJoCo Menagerie (Apache 2.0).
