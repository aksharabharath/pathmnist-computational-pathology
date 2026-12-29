"""Train a slightly stronger CNN on PathMNIST.

This is my next experiment after the small baseline and the augmented run.
I wanted to see if a slightly bigger model helps: more channels (32 -> 64 -> 128),
BatchNorm after each convolution, and a small dropout before the classifier.
Everything else stays the same as the earlier runs so the comparison is fair:
same preprocessing, Adam with lr 0.001, batch size 128, seed 42, and the same
random flips and 90-degree rotations from train_augmented.py.

Run from the project root:
    python src/train_stronger.py

Quick smoke test on a small part of the training set (not a real result):
    python src/train_stronger.py --epochs 1 --max-train-samples 256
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

from train_augmented import augment_batch, train_one_epoch_augmented
from train_baseline import (
    CLASS_NAMES,
    PathMNISTDataset,
    evaluate,
    save_confusion_matrix,
)

DROPOUT = 0.3
CHANNELS = (32, 64, 128)


class StrongerCNN(nn.Module):
    """The baseline CNN with more channels, BatchNorm, and a little dropout."""

    def __init__(self, num_classes: int = 9, dropout: float = DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, CHANNELS[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(CHANNELS[0]),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(CHANNELS[0], CHANNELS[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(CHANNELS[1]),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(CHANNELS[1], CHANNELS[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(CHANNELS[2]),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # Dropout goes right before the final linear layer (the classifier).
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CHANNELS[2], num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@torch.no_grad()
def predict_probabilities(model, loader, device):
    """Return softmax probabilities and true labels for a whole loader.

    I am saving these so I can check calibration later without having to
    train the model again.
    """
    model.eval()
    all_probabilities = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        all_probabilities.append(probabilities.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    return np.concatenate(all_probabilities), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/pathmnist.npz"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")
    print("Using device:", device)

    data = np.load(args.data)
    train_images = data["train_images"]
    train_labels = data["train_labels"]
    val_images = data["val_images"]
    val_labels = data["val_labels"]
    test_images = data["test_images"]
    test_labels = data["test_labels"]

    if args.max_train_samples is not None:
        # Only the training set is cut down. Validation and test stay the same
        # as the real runs, so this is only meant for a quick smoke test.
        train_images = train_images[: args.max_train_samples]
        train_labels = train_labels[: args.max_train_samples]
        print("Smoke test mode: using only", args.max_train_samples, "training samples")

    train_dataset = PathMNISTDataset(train_images, train_labels)
    val_dataset = PathMNISTDataset(val_images, val_labels)
    test_dataset = PathMNISTDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = StrongerCNN(num_classes=len(CLASS_NAMES)).to(device)
    print(model)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "stronger_cnn.pt"
    predictions_path = reports_dir / "stronger_predictions.npz"

    history = []
    best_val_accuracy = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        # This is the same training step as the augmented run, so the
        # flips and rotations are exactly the same.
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
            torch.save(model.state_dict(), model_path)

    # Reload the epoch with the best validation accuracy before checking test data.
    model.load_state_dict(torch.load(model_path, map_location=device))
    val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
    test_metrics, _, _ = evaluate(model, test_loader, criterion, device)

    # Save probabilities and labels for the later calibration task.
    val_probabilities, saved_val_labels = predict_probabilities(model, val_loader, device)
    test_probabilities, saved_test_labels = predict_probabilities(model, test_loader, device)
    np.savez(
        predictions_path,
        class_names=np.array(CLASS_NAMES),
        val_probabilities=val_probabilities,
        val_labels=saved_val_labels,
        test_probabilities=test_probabilities,
        test_labels=saved_test_labels,
    )

    results = {
        "model": "StrongerCNN (32-64-128 channels, BatchNorm after each conv, dropout 0.3 before classifier, no pretrained weights)",
        "channels": list(CHANNELS),
        "batch_norm": True,
        "dropout": DROPOUT,
        "augmentations": ["random horizontal flip", "random vertical flip", "random 90-degree rotation"],
        "preprocessing": "uint8 / 255.0, HWC to CHW float32 (same as baseline)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "seed": args.seed,
        "max_train_samples": args.max_train_samples,
        "train_samples_used": len(train_dataset),
        "class_names": CLASS_NAMES,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "validation": val_metrics,
        "test": test_metrics,
        "predictions_file": str(predictions_path),
        "predictions_keys": ["class_names", "val_probabilities", "val_labels", "test_probabilities", "test_labels"],
    }

    with (reports_dir / "stronger_metrics.json").open("w") as handle:
        json.dump(results, handle, indent=2)

    save_confusion_matrix(
        reports_dir / "stronger_test_confusion_matrix.csv",
        np.array(test_metrics["confusion_matrix"]),
    )

    print("Best epoch:", best_epoch)
    print("Best validation accuracy:", f"{best_val_accuracy:.4f}")
    print("Test accuracy:", f"{test_metrics['accuracy']:.4f}")
    print("Test macro F1:", f"{test_metrics['macro_f1']:.4f}")
    print("Saved metrics to reports/stronger_metrics.json")
    print("Saved model to models/stronger_cnn.pt")
    print("Saved probabilities and labels to reports/stronger_predictions.npz")


if __name__ == "__main__":
    main()
