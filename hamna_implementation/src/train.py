
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .common import CLASSES, set_seed, get_device, save_json
from .data import HistologyDataset, read_manifest
from .model import build_resnet18
from .metrics import calculate_metrics


def subset_real(train_df, tum_count, seed):
    parts = []

    for cls in CLASSES:
        class_df = train_df[train_df.label == cls]

        n = min(
            tum_count if cls == "TUM" else 100,
            len(class_df)
        )

        if n == 0:
            raise ValueError(f"No training images available for {cls}")

        parts.append(class_df.sample(n=n, random_state=seed))

    return (
        pd.concat(parts)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def add_synthetic(real_df, synthetic_manifest, experiment, tum_count, seed):
    if experiment not in {"E4", "E5", "E6"}:
        return real_df

    if not synthetic_manifest:
        raise ValueError(f"{experiment} requires --synthetic-manifest")

    syn = read_manifest(synthetic_manifest)
    syn = syn[syn.label == "TUM"].copy()

    if syn.empty:
        raise ValueError("Synthetic manifest contains no TUM images.")

    syn = syn.sample(
        n=min(len(syn), tum_count),
        random_state=seed
    )

    return pd.concat([real_df, syn], ignore_index=True)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    y_true = []
    y_pred = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for x, y in tqdm(loader, leave=False):
            x = x.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            pred = logits.argmax(1)

            total_loss += loss.item() * y.size(0)
            correct += (pred == y).sum().item()
            total += y.size(0)

            y_true.extend(y.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())

    return (
        total_loss / max(total, 1),
        correct / max(total, 1),
        y_true,
        y_pred
    )


def atomic_torch_save(payload, path):
    path = Path(path)
    temp_path = path.with_name(path.stem + ".tmp" + path.suffix)

    torch.save(payload, temp_path)
    temp_path.replace(path)


def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(history)
    temp_path = path.with_name(path.stem + ".tmp.csv")

    df.to_csv(temp_path, index=False)
    temp_path.replace(path)


def flatten_metrics(metrics, prefix):
    result = {
        f"{prefix}_accuracy": metrics["accuracy"],
        f"{prefix}_macro_precision": metrics["macro_precision"],
        f"{prefix}_macro_recall": metrics["macro_recall"],
        f"{prefix}_macro_f1": metrics["macro_f1"],
    }

    for cls, values in metrics["per_class"].items():
        for metric_name in ["precision", "recall", "f1"]:
            result[f"{prefix}_{cls}_{metric_name}"] = values[metric_name]

    return result


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--synthetic-manifest")

    ap.add_argument(
        "--experiment",
        choices=["E1", "E2", "E3", "E4", "E5", "E6"],
        default="E1"
    )

    ap.add_argument(
        "--tum-count",
        type=int,
        choices=[20, 50, 100],
        default=20
    )

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")

    args = ap.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    if args.lr <= 0:
        raise ValueError("--lr must be positive")

    if args.experiment in {"E4", "E5", "E6"} and not args.synthetic_manifest:
        raise ValueError(f"{args.experiment} requires --synthetic-manifest")

    train_pool = read_manifest(args.train_manifest)
    val_df = read_manifest(args.val_manifest)

    device = get_device()
    print("Device:", device)
    print("Training pool:", len(train_pool))
    print("Validation images:", len(val_df))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_seed_metrics = []

    for seed in args.seeds:
        print(f"\nStarting {args.experiment}, TUM={args.tum_count}, seed={seed}")

        set_seed(seed)

        real_df = subset_real(
            train_pool,
            args.tum_count,
            seed
        )

        combined_df = add_synthetic(
            real_df,
            args.synthetic_manifest,
            args.experiment,
            args.tum_count,
            seed
        )

        print("Training image counts:")
        print(combined_df.label.value_counts().reindex(CLASSES, fill_value=0))

        sampler = None
        shuffle = True

        if args.experiment == "E3":
            counts = real_df.label.value_counts().to_dict()

            weights = [
                1.0 / counts[label]
                for label in real_df.label
            ]

            sampler = WeightedRandomSampler(
                weights,
                num_samples=len(weights),
                replacement=True
            )

            shuffle = False

        train_ds = HistologyDataset(
            combined_df,
            train=True,
            conventional_aug=(args.experiment == "E2")
        )

        val_ds = HistologyDataset(
            val_df,
            train=False
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda")
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda")
        )

        model = build_resnet18(
            pretrained=not args.no_pretrained
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr
        )

        criterion = nn.CrossEntropyLoss()

        run_dir = (
            output_dir /
            f"{args.experiment}_tum{args.tum_count}_seed{seed}"
        )

        run_dir.mkdir(parents=True, exist_ok=True)

        last_path = run_dir / "last.pt"
        best_path = run_dir / "best.pt"
        history_path = run_dir / "epoch_history.csv"

        best_f1 = -1.0
        start_epoch = 1
        history = []

        if args.resume:
            if not last_path.exists():
                raise FileNotFoundError(
                    f"Cannot resume: checkpoint not found: {last_path}"
                )

            checkpoint = torch.load(
                last_path,
                map_location=device,
                weights_only=False
            )

            expected = {
                "experiment": args.experiment,
                "tum_count": args.tum_count,
                "seed": seed
            }

            for key, expected_value in expected.items():
                if checkpoint.get(key) != expected_value:
                    raise ValueError(
                        f"Checkpoint mismatch for {key}: "
                        f"expected {expected_value}, "
                        f"found {checkpoint.get(key)}"
                    )

            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])

            start_epoch = checkpoint["epoch"] + 1
            best_f1 = checkpoint["best_f1"]

            if history_path.exists():
                history = pd.read_csv(history_path).to_dict("records")
            elif checkpoint["epoch"] > 0:
                raise FileNotFoundError(
                    "Checkpoint exists but epoch history is missing. "
                    "Do not resume until the history file is recovered."
                )

            print(f"Resuming from epoch {start_epoch}")

        else:
            # Start a fresh run rather than mixing old and new results.
            history = []

        for epoch in range(start_epoch, args.epochs + 1):

            tr_loss, tr_acc, tr_true, tr_pred = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                True
            )

            va_loss, va_acc, y_true, y_pred = run_epoch(
                model,
                val_loader,
                criterion,
                None,
                device,
                False
            )

            train_metrics = calculate_metrics(
                tr_true,
                tr_pred,
                CLASSES
            )

            val_metrics = calculate_metrics(
                y_true,
                y_pred,
                CLASSES
            )

            print(
                f"{args.experiment} seed={seed} "
                f"epoch={epoch}/{args.epochs} "
                f"train_loss={tr_loss:.4f} "
                f"train_acc={tr_acc:.4f} "
                f"val_loss={va_loss:.4f} "
                f"val_acc={va_acc:.4f} "
                f"val_macro_f1={val_metrics['macro_f1']:.4f}"
            )

            epoch_row = {
                "epoch": epoch,
                "seed": seed,
                "experiment": args.experiment,
                "tum_count": args.tum_count,
                "train_loss": tr_loss,
                "train_accuracy": tr_acc,
                "val_loss": va_loss,
                "val_accuracy": va_acc
            }

            epoch_row.update(flatten_metrics(train_metrics, "train"))
            epoch_row.update(flatten_metrics(val_metrics, "val"))

            history.append(epoch_row)

            # Save history after every completed epoch.
            save_history(history, history_path)

            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]

                best_payload = {
                    "model_state": model.state_dict(),
                    "class_names": CLASSES,
                    "seed": seed,
                    "experiment": args.experiment,
                    "tum_count": args.tum_count,
                    "epoch": epoch,
                    "best_f1": best_f1
                }

                atomic_torch_save(best_payload, best_path)

                save_json(
                    val_metrics,
                    run_dir / "best_validation_metrics.json"
                )

                pd.DataFrame(
                    val_metrics["confusion_matrix"],
                    index=CLASSES,
                    columns=CLASSES
                ).to_csv(run_dir / "confusion_matrix.csv")

            # Save the latest completed epoch for recovery.
            last_payload = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "class_names": CLASSES,
                "seed": seed,
                "experiment": args.experiment,
                "tum_count": args.tum_count,
                "epoch": epoch,
                "best_f1": best_f1
            }

            atomic_torch_save(last_payload, last_path)

        if not best_path.exists():
            raise RuntimeError(
                f"No best checkpoint found for seed {seed}. "
                "Check whether training completed at least one epoch."
            )

        all_seed_metrics.append({
            "seed": seed,
            "experiment": args.experiment,
            "tum_count": args.tum_count,
            "best_validation_macro_f1": best_f1,
            "best_epoch": int(
                pd.read_csv(history_path)
                .loc[
                    pd.read_csv(history_path)["val_macro_f1"].idxmax(),
                    "epoch"
                ]
            ),
            "checkpoint": str(best_path.resolve())
        })

    summary_path = (
        output_dir /
        f"{args.experiment}_tum{args.tum_count}_summary.csv"
    )

    pd.DataFrame(all_seed_metrics).to_csv(
        summary_path,
        index=False
    )

    scores = [
        x["best_validation_macro_f1"]
        for x in all_seed_metrics
    ]

    if len(scores) > 1:
        std = np.std(scores, ddof=1)

        print(
            f"\nMean validation macro-F1: "
            f"{np.mean(scores):.4f} ± {std:.4f}"
        )
    else:
        print(
            f"\nValidation macro-F1: {scores[0]:.4f}"
        )

    print("\nSummary saved to:", summary_path)


if __name__ == "__main__":
    main()
