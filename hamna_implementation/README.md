# Classifier source code

This folder holds the classifier code used in the Colab notebooks:

- `src/common.py`: class names, seeding, device and JSON helpers
- `src/data.py`: dataset and manifest loading (224 × 224, ImageNet normalisation)
- `src/model.py`: ResNet-18 builder
- `src/train.py`: training for experiments E1–E7 (augmentation, weighted sampling, synthetic data)
- evaluation scripts for the external CRC-VAL-HE-7K test and FID/KID

Classes are ordered TUM, NORM, STR, LYM. Checkpoints are saved as `outputs/final_fixed/E{n}_tum20_seed{s}/best.pt` with key `model_state`.
