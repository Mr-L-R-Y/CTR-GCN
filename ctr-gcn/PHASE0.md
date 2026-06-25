# Phase 0 Execution Notes

## Current Baseline

- Engineering base: CTR-GCN official repository.
- NTU60 configs already exist under `config/nturgbd-cross-subject` and `config/nturgbd-cross-view`.
- Custom model entry point: `src.models.lightweight_transformer.model.Model`.

## Smoke Test

Create toy NTU-shaped data:

```bash
python3 tools/make_toy_ntu.py
```

Check the lightweight model interface on CPU:

```bash
python3 tools/model_smoke_test.py --config configs/ablation/light_st_transformer_smoke.yaml
```

Check the feeder output shape:

```bash
python3 tools/data_smoke_test.py --config configs/ablation/light_st_transformer_smoke.yaml --split train
python3 tools/data_smoke_test.py --config configs/ablation/light_st_transformer_smoke.yaml --split test
```

## Full Data Preparation Target

After NTU RGB+D 60 skeleton data is available, extract it to:

```text
data/nturgbd_raw/nturgb+d_skeletons/
```

Then run:

```bash
cd data/ntu
python3 get_raw_skes_data.py
python3 get_raw_denoised_data.py
python3 seq_transformation.py
```

Expected generated dataset:

```text
data/ntu/NTU60_CS.npz
data/ntu/NTU60_CV.npz
```

## Known Environment Status

- PyTorch imports successfully on CPU.
- CUDA is not currently available according to `torch.cuda.is_available()` and `nvidia-smi`.
- Original `main.py` assumes CUDA, so full training needs GPU/driver availability or a CPU-compatible trainer patch.
- Matplotlib cannot write to the default user cache path in this sandbox; use `MPLCONFIGDIR=/tmp/matplotlib` for visualization scripts.

## Smoke Test Results

- Lightweight decoupled model: input `(2, 3, 64, 25, 2)`, output `(2, 60)`, parameters `407,992`.
- CTR-GCN baseline: input `(2, 3, 64, 25, 2)`, output `(2, 60)`, parameters `1,446,672`.
- Toy feeder batch: `(4, 3, 64, 25, 2)` with class labels loaded correctly.
