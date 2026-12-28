import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .common import CLASSES, IMAGE_EXTS

def collect_class_images(root: Path, class_name: str):
    class_dir = root / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Missing class directory: {class_dir}")
    return sorted(str(p.resolve()) for p in class_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nct-root", required=True)
    ap.add_argument("--crc-root", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    nct_root, crc_root = Path(args.nct_root), Path(args.crc_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, crc_rows = [], [], []
    for cls in CLASSES:
        paths = collect_class_images(nct_root, cls)
        if len(paths) < 2:
            raise ValueError(f"Not enough NCT images for {cls}: {len(paths)}")
        tr, va = train_test_split(paths, test_size=args.val_fraction,
                                  random_state=args.seed, shuffle=True)
        train_rows.extend({"path": p, "label": cls} for p in tr)
        val_rows.extend({"path": p, "label": cls} for p in va)

        ext_paths = collect_class_images(crc_root, cls)
        crc_rows.extend({"path": p, "label": cls} for p in ext_paths)

        print(f"{cls}: NCT train pool={len(tr)}, NCT val={len(va)}, CRC external={len(ext_paths)}")

    pd.DataFrame(train_rows).to_csv(out / "nct_train_pool.csv", index=False)
    pd.DataFrame(val_rows).to_csv(out / "nct_val.csv", index=False)
    pd.DataFrame(crc_rows).to_csv(out / "crc_external_test.csv", index=False)
    print(f"\nSaved fixed manifests to: {out.resolve()}")
    print("Keep crc_external_test.csv untouched until final evaluation.")

if __name__ == "__main__":
    main()
