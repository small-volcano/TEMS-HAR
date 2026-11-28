# TEMS-HAR

Temporal Enhancement with Motion Structure for Sensor-Based Human Activity Recognition.

This release provides the shared per-axis CNN, the fixed-fusion TEMS module, and the training pipeline. The channel, temporal, and local motion structure branches use fixed weights proportional to exp(0), exp(0), and exp(2). At 128 channels, TEMS adds 8,137 trainable parameters.

## Prepare the data

Install the dependencies with `pip install -r requirements.txt`. See [dataset sources and preprocessing](docs/DATASETS.md), then run the command for your dataset.

```sh
python scripts/prepare.py --dataset WISDM --raw /path/WISDM_ar_v1.1_raw.txt --out data/WISDM
python scripts/prepare.py --dataset UCI_HAR --raw /path/HAPT/RawData --out data/UCI_HAR
python scripts/prepare.py --dataset USC_HAD --raw /path/USC-HAD --out data/USC_HAD
python scripts/prepare.py --dataset PAMAP2 --raw /path/PAMAP2_Dataset/Protocol --out data/PAMAP2
```

## Train

```sh
python scripts/train.py --dataset WISDM --data data/WISDM --model tems --seed 42 --out runs/WISDM/tems/42 --device cuda
```

Select `cnn` for the baseline. Each dataset uses 500 epochs, batch size 128, and training seeds 42, 43, and 44. Dataset-specific settings are in [configs/final.json](configs/final.json). Normalization uses training windows. Validation macro-F1 selects the checkpoint saved as `best.pt`. The output directory also contains the training history, normalization statistics, and checkpoint selection metadata.
