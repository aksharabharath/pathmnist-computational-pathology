"""Train a small CNN baseline on PathMNIST.

I am using this script to get a first baseline before trying augmentation or
transfer learning. The model is intentionally small so it can run on CPU.

Run from the project root:
    python src/train_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
]


class PathMNISTDataset(Dataset):
    """Small wrapper around the arrays in pathmnist.npz."""

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels.reshape(-1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        # Images are stored as H x W x C uint8. PyTorch wants C x H x W float.
        image = self.images[index].astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return image, label


class SmallCNN(nn.Module):
    """A basic three-convolution baseline. No pretrained weights."""

    def __init__(self, num_classes: int = 9):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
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


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_true = []
    all_pred = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        all_true.append(labels.cpu().numpy())
        all_pred.append(logits.argmax(dim=1).cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(y_true)
    return metrics, y_true, y_pred


def compute_metrics(y_true, y_pred):
    """Accuracy, per-class F1, macro F1, and a confusion matrix."""
    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(y_true, y_pred):
        cm[int(true_label), int(predicted_label)] += 1

    accuracy = float(np.trace(cm) / cm.sum())
    precision = []
    recall = []
    f1 = []

    for class_id in range(num_classes):
        true_positive = cm[class_id, class_id]
        predicted_total = cm[:, class_id].sum()
        actual_total = cm[class_id, :].sum()

        p = true_positive / predicted_total if predicted_total else 0.0
        r = true_positive / actual_total if actual_total else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        precision.append(float(p))
        recall.append(float(r))
        f1.append(float(f))

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "support": cm.sum(axis=1).astype(int).tolist(),
    }


def save_confusion_matrix(path: Path, cm):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual \\ predicted"] + CLASS_NAMES)
        for name, row in zip(CLASS_NAMES, cm):
            writer.writerow([name] + list(row))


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
        train_images = train_images[: args.max_train_samples]
        train_labels = train_labels[: args.max_train_samples]

    train_dataset = PathMNISTDataset(train_images, train_labels)
    val_dataset = PathMNISTDataset(val_images, val_labels)
    test_dataset = PathMNISTDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = SmallCNN(num_classes=len(CLASS_NAMES)).to(device)
    print(model)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_accuracy = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_accuracy = train_one_epoch(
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
            torch.save(model.state_dict(), models_dir / "baseline_cnn.pt")

    # Reload the epoch with the best validation accuracy before checking test data.
    model.load_state_dict(torch.load(models_dir / "baseline_cnn.pt", map_location=device))
    val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
    test_metrics, _, _ = evaluate(model, test_loader, criterion, device)

    results = {
        "model": "SmallCNN (16-32-64 channels, no pretrained weights)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "seed": args.seed,
        "train_samples_used": len(train_dataset),
        "class_names": CLASS_NAMES,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "validation": val_metrics,
        "test": test_metrics,
    }

    with (reports_dir / "baseline_metrics.json").open("w") as handle:
        json.dump(results, handle, indent=2)

    save_confusion_matrix(reports_dir / "baseline_val_confusion_matrix.csv", np.array(val_metrics["confusion_matrix"]))
    save_confusion_matrix(reports_dir / "baseline_test_confusion_matrix.csv", np.array(test_metrics["confusion_matrix"]))

    print("Best epoch:", best_epoch)
    print("Best validation accuracy:", f"{best_val_accuracy:.4f}")
    print("Test accuracy:", f"{test_metrics['accuracy']:.4f}")
    print("Test macro F1:", f"{test_metrics['macro_f1']:.4f}")
    print("Saved metrics to reports/baseline_metrics.json")


if __name__ == "__main__":
    main()
