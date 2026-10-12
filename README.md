# TEMS-HAR

Research code for **TEMS: Temporal Enhancement with Motion Structure for Sensor-Based Human Activity Recognition**.

Can Bu, Zhiyuan Yang, Liangze Tao, Lei Zhang, Pan Wang, Yongming Huang.
Manuscript in preparation. Corresponding author: Yongming Huang (huang-ym@seu.edu.cn).

## Method

TEMS organizes channel selection, temporal selection, and local motion structure in a residual module. The structural branch combines feature content, signed temporal differences, and absolute differences. Input-dependent routing and a grouped projection update a shared per-axis CNN representation. At 128 channels the module adds 8,149 parameters, independently of the sensor-axis count. The archived implementation uses the internal name `MSTE`; `axis_full` corresponds to TEMS and `axis_base` to CNN.

## Paper results

Mean test scores over seeds 42, 43, 44 (%):

| Dataset | CNN ACC | TEMS ACC | CNN macro-F1 | TEMS macro-F1 |
|---|---:|---:|---:|---:|
| WISDM | 97.93 | 99.14 | 96.99 | 98.53 |
| UCI-HAR | 96.00 | 99.02 | 96.32 | 99.08 |
| USC-HAD | 89.40 | 93.50 | 86.82 | 91.48 |
| PAMAP2 | 95.53 | 97.44 | 95.46 | 97.03 |

The dataset called UCI-HAR in the manuscript uses the six basic activities from the official **HAPT continuous-signal release (UCI ID 341)**, length 128, stride 32, nine signal axes, and offline full-record filtering. This differs from the original pre-windowed UCI-HAR ID 240 protocol. These scores describe stratified random-window classification within the recorded participant pool; neighboring windows can share raw samples across partitions. See [data and protocol](docs/DATASETS.md).

## Installation

Python 3.11 or later. The recorded experiment environment is pinned in `requirements.txt`; install the PyTorch build matching your CUDA runtime using the official PyTorch instructions.

```bash
python -m pip install -r requirements.txt
```

## Prepare each dataset

Obtain the original datasets from their providers, then run:

```bash
python scripts/prepare.py --dataset WISDM --raw /path/WISDM_ar_v1.1_raw.txt --out data/WISDM
python scripts/prepare.py --dataset UCI_HAR --raw /path/HAPT/RawData --out data/UCI_HAR
python scripts/prepare.py --dataset USC_HAD --raw /path/USC-HAD --out data/USC_HAD
python scripts/prepare.py --dataset PAMAP2 --raw /path/PAMAP2_Dataset/Protocol --out data/PAMAP2
```

Preparation retains the first exact float32 signal duplicate, freezes stratified 70/15/15 indices with seed 20261003, and writes the pool, provenance, audit, and fold. Training standardization uses training windows only. `splits/` preserves the original experiment index manifests; applying them requires identical pool row order and hashes. All four portable raw loaders were executed on the original recordings: both signal and label file SHA256 hashes match the archived paper pools. The verification is recorded in `docs/POOL_VERIFICATION.json`. Compare your generated hashes with `docs/EXPECTED_POOLS.json`.

## Train and evaluate

Run both models with seeds 42, 43, 44 on each dataset. The fixed final recipes are in `configs/final.json`.

```bash
python scripts/train.py --dataset WISDM --data data/WISDM --model tems --seed 42 --out runs/WISDM/tems/42 --device cuda
python scripts/train.py --mode evaluate --dataset WISDM --data data/WISDM --model tems --seed 42 --out runs/WISDM/tems/42 --device cuda
```

Replace WISDM with UCI_HAR, USC_HAD, or PAMAP2; replace `tems` with `cnn` for the baseline. Each training run selects its checkpoint by validation macro-F1; explicit evaluation loads that frozen checkpoint and reads the test split. The scripts write history, normalization, selection, checkpoint, metrics, and complete confusion counts. Training uses AdamW, five-epoch warmup and cosine decay, batch 128, and the same backbone/head initialization for each same-seed pair. Existing run directories are preserved.

## Scope and provenance

`models/` preserves the frozen numerical model implementation. `scripts/` provides portable data preparation and final-recipe training entry points adapted from the experiment archives. This release covers the four-dataset main CNN/TEMS comparison. Archived four-dataset summary CSV and source SHA256 records are in `results/` and `docs/`. Fresh training performance depends on the runtime and hardware; the published numbers are the archived measurements.

## Citation

```bibtex
@misc{bu2026tems,
  title={TEMS: Temporal Enhancement with Motion Structure for Sensor-Based Human Activity Recognition},
  author={Bu, Can and Yang, Zhiyuan and Tao, Liangze and Zhang, Lei and Wang, Pan and Huang, Yongming},
  year={2026},
  note={Manuscript in preparation}
}
```

## License

Code: MIT. Dataset licenses remain with their original providers.

## Verification

`python scripts/smoke_test.py` checks all four input shapes, 8,149 added parameters, shared initialization, finite gradients, sensor-axis permutation invariance, and a synthetic CPU fit/evaluate run for both methods. It uses small synthetic windows with the fixed training recipe. The recorded verification is in `docs/SMOKE_TEST.json`.
