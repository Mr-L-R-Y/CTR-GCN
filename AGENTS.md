# AGENTS.md

## Project overview

Official CTR-GCN (ICCV 2021) for skeleton-based action recognition + custom lightweight transformer experiments. Single PyTorch research project under `ctr-gcn/`. No CI, linter, formatter, typechecker, or tests.

## Setup

```bash
pip install -r ctr-gcn/requirements.txt
pip install -e ctr-gcn/torchlight        # editable; required by import system
```

## Entrypoint & data

- `ctr-gcn/main.py` — training/testing script; always invoked from `ctr-gcn/`.
- `--config` is required; parameter priority: CLI > config > defaults.
- Configs live in `ctr-gcn/config/` (dataset splits) and `ctr-gcn/configs/ablation/` (smoke tests).
- Data shape: `(N, C, T, V, M)` = (batch, channels, frames, joints, persons). Default: C=3, V=25, M=2.
- Pretrained .npz files expected at `data/ntu/NTU60_CS.npz`, `data/ntu120/NTU120_CSub.npz`, etc.

## Training & testing

```bash
cd ctr-gcn
# train
python main.py --config config/nturgbd120-cross-subject/default.yaml --work-dir work_dir/ntu120/csub/ctrgcn --device 0
# test
python main.py --config <work_dir>/config.yaml --phase test --save-score True --weights <work_dir>/xxx.pt --device 0
# ensemble four modalities
python ensemble.py --dataset ntu120/xsub --joint-dir ... --bone-dir ... --joint-motion-dir ... --bone-motion-dir ...
```

## Smoke tests (no GPU needed)

```bash
cd ctr-gcn
python tools/make_toy_ntu.py                        # creates data/toy/NTU60_SMOKE.npz
python tools/model_smoke_test.py --config configs/ablation/light_st_transformer_smoke.yaml
python tools/data_smoke_test.py --config configs/ablation/light_st_transformer_smoke.yaml --split train
```

## Framework quirks

- **CUDA required** for full training; `main.py` will crash on CPU.
- **Matplotlib cache**: set `MPLCONFIGDIR=/tmp/matplotlib` if plotting in sandbox/CI.
- **Model entry points** are dotted strings resolved by `import_class()`:
  - `model.ctrgcn.Model` (CTR-GCN baseline)
  - `model.baseline.Model` (simple baseline)
  - `src.models.lightweight_transformer.model.Model` (custom experiment)
- **torchlight** is a local package installed in editable mode, not on PyPI.
- Config uses `DictAction` parser: CLI flags like `--train_feeder_args bone=True` are valid.
- `data/ntu/` contains raw processing scripts (`get_raw_skes_data.py`, `seq_transformation.py`).

## Custom model notes (phase 0)

- Located at `ctr-gcn/src/models/lightweight_transformer/`.
- Accepts input `(B, 3, 64, 25, 2)`, outputs `(B, 60)`, ~408K params (vs. CTR-GCN ~1.45M).
- Smoke config: `configs/ablation/light_st_transformer_smoke.yaml` (1 epoch, 4 batch, CPU-safe with toy data).
