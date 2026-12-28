# Data manifests

| File | Contents |
|---|---|
| `nct_train_pool.csv` | 36,064 NCT-CRC-HE-100K images (TUM, NORM, STR, LYM) available for training |
| `nct_val.csv` | 9,019 validation images, used for model selection and threshold calibration |
| `train_tum20.csv` | 20 TUM + 100 each of NORM, STR, LYM |
| `train_tum50.csv` | 50 TUM + 100 each of NORM, STR, LYM (contains `train_tum20`) |
| `train_tum100.csv` | 100 TUM + 100 each of NORM, STR, LYM (contains `train_tum50`) |

The TUM 5 subset is the first five TUM rows of `train_tum20.csv`. Splits use seed 42 and share no image paths with each other or with the external test set. Paths point to the original dataset folders; download the images from https://doi.org/10.5281/zenodo.1214456.
