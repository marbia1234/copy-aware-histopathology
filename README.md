# Copy-Aware Synthetic Histopathology Image Generation for Imbalanced Tissue Classification

Semester project for **CSE848 Generative AI & Applications** (Fall 2026), School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST).

**Team:** Hamna Shehzadi · Marbia Sohail
**Supervisor:** Prof. Dr. Yasar Ayaz

---

## Overview

Tissue classifiers perform poorly on classes with few training images. Generating synthetic images can help, but a diffusion model fine-tuned on very few images can **memorise** them and output near-copies. A copy adds no new information and may leak patient data.

This project builds a **copy-aware** synthetic data pipeline for colorectal histopathology:

1. **Generate:** fine-tune Stable Diffusion 1.5 with LoRA on small real subsets (5, 20, 50 or 100 tumour images + 100 each of three other classes), then generate class-conditioned images.
2. **Copy check:** compare every generated image with every training image using **DINOv2** and **SSCD**, in all 8 orientations. Thresholds are calibrated as the 99th percentile of 1,000 unseen real images per class.
3. **Class check:** three ResNet-18 models trained on real data must recognise the image as its intended class.
4. **Classify:** train a ResNet-18 on real + accepted synthetic images and test it on the external **CRC-VAL-HE-7K** set.

![Pipeline](figures/pipeline.png)

## Key results

| Finding | Result |
|---|---|
| Copy detector validation (edited training copies) | SSCD detected **82–100%** of every edit type; DINOv2 only 10–14% of 50%-crop copies |
| Generated TUM images flagged (TUM 20 / 50 / 100) | **0%** (0 of 300 per run) |
| Memorisation stress test (TUM 5) | 1 of 300 flagged; SSCD gap over real images rose 0.033 → 0.067 → 0.080 during training |
| Variety (effective number of nearest training images, TUM 20) | 7.4 generated vs 14.6 unseen real |
| TUM recall, real only (E1) → + synthetic (E4), TUM 20 | **69.3% → 78.4%** |
| Macro-F1, E1 → E4 | 88.4% → 90.5% (conventional augmentation E2: 93.6%) |
| E7 size sweep | Synthetic data helps at 20 real TUM images; no gain at 50 or 100 |
| FID / KID (TUM 20 / 50 / 100) | 112.1 / 121.7 / 131.9 and 0.090 / 0.102 / 0.122 |

### Classification on CRC-VAL-HE-7K (3,029 images, TUM 20 setting, mean ± std over 3 seeds, %)

| Exp. | Training data | Macro-F1 | TUM recall | TUM F1 |
|---|---|---|---|---|
| E1 | Real only | 88.36 ± 1.73 | 69.29 ± 5.60 | 81.22 ± 4.07 |
| E2 | Random flips and rotations | **93.58 ± 2.05** | **89.27 ± 3.46** | **92.97 ± 1.87** |
| E3 | Weighted oversampling | 87.51 ± 2.51 | 67.86 ± 9.33 | 80.15 ± 6.63 |
| E4 | + 20 synthetic TUM (unfiltered) | 90.52 ± 0.90 | 78.43 ± 2.24 | 86.75 ± 1.51 |
| E5 / E6 | Copy-screened / copy + class screened | identical to E4 (all images passed) | | |

<p align="center">
  <img src="figures/generated_samples.jpg" width="80%"><br>
  <em>Generated samples, one row per class: TUM, NORM, STR, LYM</em>
</p>

## Repository structure

```
copy-aware-histopathology/
├── notebooks/
│   ├── generator/      # Kaggle notebooks with outputs (generator + copy screening)
│   │   ├── 01-generator-pilot-tum20.ipynb
│   │   ├── 02-generator-full-tum{5,20,50,100}.ipynb
│   │   └── 03-copy-risk-screening.ipynb
│   ├── classifier/     # Colab notebooks with outputs (data prep, E1–E7, evaluation)
│   └── demo/           # Gradio application
├── runs/tum{5,20,50,100}/
│   ├── lora_final/pytorch_lora_weights.safetensors
│   ├── config.json, timing.json, train_log.csv
│   └── training_images.csv, generated_index.csv
├── hamna_implementation/   # classifier source code (src/)
├── data/manifests/     # fixed train/validation splits and low-data subsets
├── results/
│   ├── copy_risk/      # thresholds, detector validation, concentration, summary
│   └── classification/ # E1–E7 external results, FID/KID
├── figures/            # all figures used in the report
├── docs/               # project report and proposal
└── requirements.txt
```

## Data

Images are **not** included in this repository. Download them from the original source:

- **NCT-CRC-HE-100K** (training/validation) and **CRC-VAL-HE-7K** (external test): Kather, Halama & Marx (2018), Zenodo, https://doi.org/10.5281/zenodo.1214456

Only four classes are used: TUM, NORM, STR, LYM. The split files in `data/manifests/` reproduce our exact splits (seed 42): training pool 36,064 images, validation 9,019 images; `train_tum20/50/100.csv` are nested low-data subsets. The TUM 5 subset is the first five TUM rows of `train_tum20.csv`.

## How to run

### 1. Generator and copy screening (Kaggle, one T4 GPU)
1. Add NCT-CRC-HE-100K and the manifests in `data/manifests/` as Kaggle inputs; turn on Internet.
2. Run `02-generator-full-tum20.ipynb` (set `TUM_SIZE` to 5, 20, 50 or 100). One run takes about 82 min of training and 56 min of generation; peak GPU memory is 3.6 GB.
3. Attach the run outputs to `03-copy-risk-screening.ipynb` and run it. It computes thresholds, screens all images, validates the detectors and writes the manifests of accepted images.

| Generator setting | Value |
|---|---|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| LoRA | rank 16, alpha 16, on `to_q`, `to_k`, `to_v`, `to_out.0` of the UNet |
| Training | 3,000 steps, batch 4, 512 px, AdamW, lr 1e-4, class-balanced sampling, seed 42 |
| Generation | DPM-Solver, 30 steps, guidance 5.0, seeds 100000 + i |

### 2. Classifier experiments (Google Colab)
Run `notebooks/classifier/GenAI_HistologyProject.ipynb` with the code in `hamna_implementation/`. ResNet-18 (ImageNet weights), 224 px, AdamW lr 1e-4, batch 32, 10 epochs, seeds 42/43/44, checkpoint selected by validation macro-F1.

### 3. Demo
Open `notebooks/demo/04-gradio-demo.ipynb` in Colab. It loads `runs/tum20/lora_final/`, the thresholds and the E1 classifier checkpoints, then starts a Gradio app with two tabs: **Generate** (class + seed → image, copy scores, class probabilities, decision) and **Screen an uploaded image**.

| | |
|---|---|
| ![Accepted](figures/demo/accepted.jpg) | ![Rejected copy](figures/demo/rejected_copy.jpg) |
| Generated image, accepted | Real training image, rejected as a copy |

## Limitations

- The screen detects whole-patch copies, not partial memorisation or membership inference.
- Generated images are less varied than real data.
- The external test set is from the same source (different patients), not another hospital.
- Classifiers used 3 seeds; each generator was trained once per subset size.

## Main references

- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024
- Pizzi et al., *A Self-Supervised Descriptor for Image Copy Detection*, CVPR 2022
- Kather et al., *Predicting survival from colorectal cancer histology slides using deep learning*, PLOS Medicine 2019

The full report with all references is in [`docs/CSE848_Project_Report.docx`](docs/CSE848_Project_Report.docx).

## Contributions

- **Hamna Shehzadi:** dataset preparation and splits, ResNet-18 classifier, class-relevance screening, experiments E1–E7, external evaluation, FID/KID, Gradio application.
- **Marbia Sohail:** Stable Diffusion + LoRA fine-tuning (TUM 5/20/50/100), image generation, DINOv2/SSCD copy screening, threshold calibration, detector validation, memorisation and concentration analysis, Gradio application.

*This is a research project, not a diagnostic tool.*
