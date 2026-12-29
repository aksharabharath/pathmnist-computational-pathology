"""Try simple image augmentation on the small CNN baseline.

I only used flips and 90-degree rotations because I think the histology class
should not depend on which way the patch is oriented. Validation and test data
are not augmented.

Run from the project root:
    python src/train_augmented.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_baseline import (
    CLASS_NAMES,
    PathMNISTDataset,
    SmallCNN,
    evaluate,
    save_confusion_matrix,
)


def augment_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply random flips and 90-degree rotations to a batch of images."""
    batch_size = images.size(0)

    horizontal = torch.rand(batch_size) < 0.5
    if horizontal.any():
        images[horizontal] = torch.flip(images[horizontal], dims=[3])

    vertical = torch.rand(batch_size) < 0.5
    if vertical.any():
        images[vertical] = torch.flip(images[vertical], dims=[2])

    rotations = torch.randint(0, 4, (batch_size,))
    for index in range(batch_size):
        turns = int(rotations[index])
        if turns:
            images[index] = torch.rot90(images[index], turns, dims=[1, 2])

    return images


def train_one_epoch_augmented(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = augment_batch(images).to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/pathmnist.npz"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    data = np.load(args.data)
    train_dataset = PathMNISTDataset(data["train_images"], data["train_labels"])
    val_dataset = PathMNISTDataset(data["val_images"], data["val_labels"])
    test_dataset = PathMNISTDataset(data["test_images"], data["test_labels"])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = SmallCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_accuracy = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_accuracy = train_one_epoch_augmented(
            model, train_loader, optimizer, criterion, device
        )
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": elapsed,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} | train acc {train_accuracy:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | val acc {val_metrics['accuracy']:.4f} | "
            f"val macro F1 {val_metrics['macro_f1']:.4f} | {elapsed:.1f}s"
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch
            torch.save(model.state_dict(), models_dir / "augmented_cnn.pt")

    model.load_state_dict(torch.load(models_dir / "augmented_cnn.pt", map_location=device))
    val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
    test_metrics, _, _ = evaluate(model, test_loader, criterion, device)

    results = {
        "model": "SmallCNN + flips and 90-degree rotations",
        "augmentations": ["random horizontal flip", "random vertical flip", "random 90-degree rotation"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "seed": args.seed,
        "class_names": CLASS_NAMES,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "validation": val_metrics,
        "test": test_metrics,
    }

    with (reports_dir / "augmented_metrics.json").open("w") as handle:
        json.dump(results, handle, indent=2)

    save_confusion_matrix(
        reports_dir / "augmented_test_confusion_matrix.csv",
        np.array(test_metrics["confusion_matrix"]),
    )

    print("Best epoch:", best_epoch)
    print("Best validation accuracy:", f"{best_val_accuracy:.4f}")
    print("Test accuracy:", f"{test_metrics['accuracy']:.4f}")
    print("Test macro F1:", f"{test_metrics['macro_f1']:.4f}")
    print("Saved metrics to reports/augmented_metrics.json")


if __name__ == "__main__":
    main()
