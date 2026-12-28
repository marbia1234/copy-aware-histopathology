# Classifier source code

This folder holds the classifier code used in the Colab notebooks:

- `src/common.py`: class names, seeding, device and JSON helpers
- `src/data.py`: dataset and manifest loading (224 × 224, ImageNet normalisation)
- `src/model.py`: ResNet-18 builder
- `src/train.py`: training for experiments E1–E7 (augmentation, weighted sampling, synthetic data)
- evaluation scripts for the external CRC-VAL-HE-7K test and FID/KID

Classes are ordered TUM, NORM, STR, LYM. Checkpoints are saved as `outputs/final_fixed/E{n}_tum20_seed{s}/best.pt` with key `model_state`.

## 1. Dataset layout

Extract the datasets so that each split has class folders, for example:

```text
data/
  NCT-CRC-HE-100K/
    TUM/
    NORM/
    STR/
    LYM/
    ADI/ ... (other classes ignored)
  CRC-VAL-HE-7K/
    TUM/
    NORM/
    STR/
    LYM/
```

The script searches recursively for image files inside each class folder. If your extracted
folder names differ, pass the correct paths with command-line arguments.

## 2. Install

Recommended: Google Colab with a GPU runtime. Upload/extract the datasets to Drive or
the Colab filesystem, then install:

```bash
pip install -r requirements.txt
```

## 3. Create fixed splits

```bash
python -m src.prepare_data \
  --nct-root data/NCT-CRC-HE-100K \
  --crc-root data/CRC-VAL-HE-7K \
  --out-dir data/processed \
  --val-fraction 0.2 \
  --seed 42
```

This creates:
- `nct_train_pool.csv`: NCT images available for training/subset selection
- `nct_val.csv`: held-out NCT validation images
- `crc_external_test.csv`: CRC-VAL external evaluation manifest

The training pool is class-stratified and the validation split is fixed. The 20/50/100
TUM settings are selected from the same training pool. CRC-VAL is not used for training,
threshold tuning or model selection.

## 4. Train a baseline

```bash
python -m src.train \
  --train-manifest data/processed/nct_train_pool.csv \
  --val-manifest data/processed/nct_val.csv \
  --experiment E1 \
  --tum-count 20 \
  --epochs 10 \
  --seeds 42 43 44 \
  --output-dir outputs
```

E2 uses on-the-fly conventional augmentation. E3 uses weighted sampling to oversample
minority classes. E4/E5/E6 accept a synthetic manifest (CSV with `path,label` columns).
For E4 use all generated images; for E5 pass only images retained by DINOv2+SSCD;
for E6 pass only images retained by both copy-risk and class-relevance screening.

Example:
```bash
python -m src.train \
  --train-manifest data/processed/nct_train_pool.csv \
  --val-manifest data/processed/nct_val.csv \
  --synthetic-manifest data/synthetic/E5_retained.csv \
  --experiment E5 --tum-count 20 --epochs 10 \
  --seeds 42 43 44 --output-dir outputs
```

Important: the synthetic CSV must contain exactly the selected generated samples intended
for that experiment. Do not include CRC-VAL images.

## 5. Evaluate the final external test set

After all design choices and model selection are complete, evaluate the chosen checkpoint
on CRC-VAL once:

```bash
python -m src.evaluate_external \
  --manifest data/processed/crc_external_test.csv \
  --checkpoint outputs/E1_tum20_seed42/best.pt
```

Do not repeatedly tune based on CRC-VAL results.

## 6. Expected class names

Folder names and labels must be exactly: `TUM`, `NORM`, `STR`, `LYM`.
The code maps them to integer IDs in this order:
`TUM=0, NORM=1, STR=2, LYM=3`.

## Notes
- This is the first implementation stage. FID/KID and Gradio are added after the
  classifier/data pipeline is confirmed.
- ResNet-18 class-relevance filtering should use a threshold/rule selected on the NCT
  validation partition, then frozen. Do not invent a confidence threshold in advance.
- If the dataset's actual folder structure differs, inspect it and adjust paths rather than
  silently mixing training and validation images.


## 7. Google Colab free-runtime safety

Use Google Drive as the persistent location. Mount Drive in every new Colab session,
and set `--output-dir` to a folder under `/content/drive/MyDrive/`.

Example:
```bash
python -m src.train \
  --train-manifest data/processed/nct_train_pool.csv \
  --val-manifest data/processed/nct_val.csv \
  --experiment E1 --tum-count 20 --epochs 10 \
  --seeds 42 43 44 \
  --output-dir /content/drive/MyDrive/HistologyProject/outputs
```

The trainer saves:
- `last.pt` after every completed epoch (model + optimizer + epoch + best score)
- `best.pt` whenever validation macro-F1 improves
- `best_validation_metrics.json`
- experiment summary CSV

If Colab disconnects, reconnect, remount Drive, return to the project directory, and rerun
the same command with `--resume`. It resumes from `last.pt` for each seed/run folder.
If a run completed all epochs, it has no remaining epochs to run; omit `--resume` only
when intentionally starting a fresh run or delete/rename that run folder after backing it up.

Important: checkpointing protects completed epochs, not the current unfinished epoch.
Keep the output directory on mounted Drive, not `/content`.
