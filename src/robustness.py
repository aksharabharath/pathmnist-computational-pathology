"""Test how the stronger CNN handles blurry, noisy, and color-shifted test images.

I trained the stronger CNN on clean PathMNIST patches only. Here I want to see
what happens when the test images change a little, the way they might if they
came from a different scanner, stain, or lab. I do not train anything new. I
load the saved best checkpoint (models/stronger_cnn.pt, epoch 2) and score it
on the clean test set and on simple corrupted copies of the same test set.

Every corruption is applied to the raw uint8 test images before the normal
preprocessing (uint8 / 255.0), and the result is clipped to [0, 1]:

    - Gaussian blur: PIL GaussianBlur with radius 0.5, 1.0, or 2.0 pixels.
    - Gaussian noise: add zero-mean random noise with standard deviation
      0.02, 0.05, or 0.10 on the 0-1 pixel scale.
    - Brightness change: multiply every pixel by 0.5, 0.75, 0.9, 1.1, 1.25,
      or 1.5 (below 1 is darker, above 1 is brighter).
    - Contrast change: scale every pixel's distance from the mean pixel value
      of its own patch by 0.5, 0.75, 0.9, 1.1, 1.25, or 1.5 (below 1 is lower
      contrast, above 1 is higher contrast).

For each condition I report accuracy and macro F1. I also save the mean
confidence and the confusion matrix so I can look closer later.

Run this from the project root with the project's Python environment (the one
with torch, numpy, and Pillow installed):
    python src/robustness.py

Outputs:
    reports/robustness_metrics.json
The summary figure is drawn separately by src/plot_robustness.py, which only
needs matplotlib and reads the JSON file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from train_baseline import CLASS_NAMES, compute_metrics
from train_stronger import StrongerCNN

SEED = 42
BLUR_RADII = (0.5, 1.0, 2.0)
NOISE_STDS = (0.02, 0.05, 0.10)
BRIGHTNESS_FACTORS = (0.5, 0.75, 0.9, 1.1, 1.25, 1.5)
CONTRAST_FACTORS = (0.5, 0.75, 0.9, 1.1, 1.25, 1.5)

# Gaussian noise is random, so I repeat each noise level with a few other
# seeds to check that the result is not just one unlucky draw.
NOISE_CHECK_SEEDS = (0, 1, 123)


def to_model_input(images_u8: np.ndarray) -> np.ndarray:
    """Same preprocessing as training: uint8 / 255.0 as float32 in [0, 1]."""
    return images_u8.astype(np.float32) / 255.0


def gaussian_blur(images_u8: np.ndarray, radius: float) -> np.ndarray:
    """Blur every patch with PIL's Gaussian blur. Radius is in pixels."""
    blurred = np.empty_like(images_u8)
    for index in range(len(images_u8)):
        image = Image.fromarray(images_u8[index])
        blurred[index] = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=radius)))
    return to_model_input(blurred)


def gaussian_noise(images_u8: np.ndarray, std: float, seed: int = SEED) -> np.ndarray:
    """Add zero-mean Gaussian noise on the 0-1 pixel scale, then clip to [0, 1]."""
    clean = to_model_input(images_u8)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=std, size=clean.shape).astype(np.float32)
    return np.clip(clean + noise, 0.0, 1.0).astype(np.float32)


def change_brightness(images_u8: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every pixel by factor (below 1 is darker, above 1 is brighter)."""
    clean = to_model_input(images_u8)
    return np.clip(clean * factor, 0.0, 1.0).astype(np.float32)


def change_contrast(images_u8: np.ndarray, factor: float) -> np.ndarray:
    """Move every pixel toward (factor < 1) or away from (factor > 1) its patch mean."""
    clean = to_model_input(images_u8)
    patch_mean = clean.mean(axis=(1, 2, 3), keepdims=True)
    changed = patch_mean + factor * (clean - patch_mean)
    return np.clip(changed, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def predict(model, images: np.ndarray, batch_size: int, device):
    """Return predicted labels and their confidence for images in [0, 1] HWC float32."""
    model.eval()
    all_predicted = []
    all_confidence = []

    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().to(device)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)
        all_predicted.append(predicted.cpu().numpy())
        all_confidence.append(confidence.cpu().numpy())

    return np.concatenate(all_predicted), np.concatenate(all_confidence)


def build_conditions():
    """Every condition I evaluate: the clean test set plus each corruption level."""
    conditions = []

    conditions.append({
        "name": "clean",
        "family": "clean",
        "label": "Clean test set",
        "description": "No corruption. This is the normal test set, and it should match reports/stronger_metrics.json.",
        "parameters": {},
        "corrupt": to_model_input,
    })

    for radius in BLUR_RADII:
        conditions.append({
            "name": f"gaussian_blur_{radius:g}",
            "family": "gaussian_blur",
            "label": f"Gaussian blur, radius {radius:g} px",
            "description": f"PIL GaussianBlur with radius {radius:g} pixels on each 28 x 28 patch.",
            "parameters": {"radius_px": radius},
            "corrupt": (lambda images_u8, radius=radius: gaussian_blur(images_u8, radius)),
        })

    for std in NOISE_STDS:
        conditions.append({
            "name": f"gaussian_noise_{std:g}",
            "family": "gaussian_noise",
            "label": f"Gaussian noise, std {std:g}",
            "description": (
                f"Add zero-mean Gaussian noise with standard deviation {std:g} on the 0-1 pixel scale "
                f"(about {std * 255:.1f} grey levels out of 255), then clip to [0, 1]."
            ),
            "parameters": {"std": std, "std_grey_levels": round(std * 255, 1), "seed": SEED},
            "corrupt": (lambda images_u8, std=std: gaussian_noise(images_u8, std, seed=SEED)),
        })

    for factor in BRIGHTNESS_FACTORS:
        direction = "darker" if factor < 1 else "brighter"
        conditions.append({
            "name": f"brightness_x{factor:g}",
            "family": "brightness",
            "label": f"Brightness x{factor:g} ({direction})",
            "description": f"Multiply every pixel by {factor:g} ({direction}), then clip to [0, 1].",
            "parameters": {"factor": factor},
            "corrupt": (lambda images_u8, factor=factor: change_brightness(images_u8, factor)),
        })

    for factor in CONTRAST_FACTORS:
        direction = "lower" if factor < 1 else "higher"
        conditions.append({
            "name": f"contrast_x{factor:g}",
            "family": "contrast",
            "label": f"Contrast x{factor:g} ({direction})",
            "description": (
                f"Scale every pixel's distance from the mean pixel value of its own patch by {factor:g} "
                f"({direction} contrast), then clip to [0, 1]."
            ),
            "parameters": {"factor": factor},
            "corrupt": (lambda images_u8, factor=factor: change_contrast(images_u8, factor)),
        })

    return conditions


def check_noise_seeds(model, test_images, test_labels, device, batch_size):
    """Repeat each Gaussian noise level with other seeds to check it is stable."""
    rows = []
    seeds = [SEED, *NOISE_CHECK_SEEDS]
    for std in NOISE_STDS:
        accuracies = []
        macro_f1s = []
        for seed in seeds:
            images = gaussian_noise(test_images, std, seed=seed)
            predicted, _ = predict(model, images, batch_size=batch_size, device=device)
            metrics = compute_metrics(test_labels, predicted)
            accuracies.append(float(metrics["accuracy"]))
            macro_f1s.append(float(metrics["macro_f1"]))
        rows.append({
            "std": std,
            "seeds": seeds,
            "accuracies": accuracies,
            "macro_f1": macro_f1s,
            "accuracy_min": min(accuracies),
            "accuracy_max": max(accuracies),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Robustness tests for the stronger CNN on PathMNIST test images.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/pathmnist.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/stronger_cnn.pt"))
    parser.add_argument("--stronger-metrics", type=Path, default=Path("reports/stronger_metrics.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/robustness_metrics.json"))
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    print("Using device:", device)

    data = np.load(args.data)
    test_images = data["test_images"]
    test_labels = data["test_labels"].reshape(-1).astype(np.int64)
    print(f"Test images: {len(test_labels)}")

    model = StrongerCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    print("Loaded model from", args.checkpoint)

    conditions = build_conditions()
    results = []
    clean_accuracy = None
    clean_macro_f1 = None
    start_all = time.time()

    for condition in conditions:
        start = time.time()
        images = condition["corrupt"](test_images)
        predicted, confidence = predict(model, images, batch_size=args.batch_size, device=device)
        metrics = compute_metrics(test_labels, predicted)
        accuracy = float(metrics["accuracy"])
        macro_f1 = float(metrics["macro_f1"])
        mean_confidence = float(confidence.mean())

        if condition["family"] == "clean":
            clean_accuracy = accuracy
            clean_macro_f1 = macro_f1

        result = {
            "name": condition["name"],
            "family": condition["family"],
            "label": condition["label"],
            "description": condition["description"],
            "parameters": condition["parameters"],
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "mean_confidence": mean_confidence,
            "delta_accuracy": accuracy - clean_accuracy,
            "delta_macro_f1": macro_f1 - clean_macro_f1,
            "per_class_f1": [float(value) for value in metrics["f1"]],
            "per_class_recall": [float(value) for value in metrics["recall"]],
            "support": [int(value) for value in metrics["support"]],
            "confusion_matrix": [[int(value) for value in row] for row in metrics["confusion_matrix"]],
        }
        results.append(result)
        print(
            f"{condition['label']:34s} | accuracy {accuracy:.4f} | macro F1 {macro_f1:.4f} | "
            f"mean confidence {mean_confidence:.4f} | {time.time() - start:.1f}s"
        )

    # The clean test set should give exactly the numbers from the stronger CNN run.
    clean_check = {}
    if args.stronger_metrics.exists():
        with args.stronger_metrics.open() as handle:
            saved_metrics = json.load(handle)
        saved_accuracy = float(saved_metrics["test"]["accuracy"])
        saved_macro_f1 = float(saved_metrics["test"]["macro_f1"])
        clean_check = {
            "source": str(args.stronger_metrics),
            "saved_test_accuracy": saved_accuracy,
            "saved_test_macro_f1": saved_macro_f1,
            "clean_accuracy_here": clean_accuracy,
            "clean_macro_f1_here": clean_macro_f1,
            "accuracy_difference": clean_accuracy - saved_accuracy,
            "macro_f1_difference": clean_macro_f1 - saved_macro_f1,
            "matches_saved_metrics": bool(
                abs(clean_accuracy - saved_accuracy) < 1e-9 and abs(clean_macro_f1 - saved_macro_f1) < 1e-9
            ),
        }
        if clean_check["matches_saved_metrics"]:
            print("Clean check: accuracy and macro F1 match", args.stronger_metrics)
        else:
            print("WARNING: clean numbers do not match", args.stronger_metrics)

    print("Checking that the noise results are stable across random seeds...")
    noise_seed_check = check_noise_seeds(model, test_images, test_labels, device, args.batch_size)
    for row in noise_seed_check:
        print(
            f"  noise std {row['std']:g} | accuracy over seeds {row['seeds']}: "
            f"{row['accuracy_min']:.4f} to {row['accuracy_max']:.4f}"
        )

    corrupted = [result for result in results if result["family"] != "clean"]
    lowest_accuracy = min(corrupted, key=lambda result: result["accuracy"])
    lowest_macro_f1 = min(corrupted, key=lambda result: result["macro_f1"])
    highest_accuracy = max(corrupted, key=lambda result: result["accuracy"])

    report = {
        "title": "Robustness tests for the stronger CNN on PathMNIST test images",
        "model": "StrongerCNN (32-64-128 channels, BatchNorm after each conv, dropout 0.3 before classifier, no pretrained weights)",
        "checkpoint": str(args.checkpoint),
        "checkpoint_note": "Best validation accuracy checkpoint (epoch 2) saved by src/train_stronger.py. No new training was done for these tests.",
        "data_file": str(args.data),
        "split": "test",
        "test_images": int(len(test_labels)),
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "chance_accuracy": 1.0 / len(CLASS_NAMES),
        "preprocessing": "uint8 / 255.0, HWC to CHW float32 (same as training)",
        "how_corruptions_work": (
            "Each corruption is applied to the raw uint8 test images before the normal preprocessing. "
            "Blur uses PIL and returns 8-bit pixels. Noise, brightness, and contrast are done in float and "
            "clipped to [0, 1]. Nothing is corrupted during training; the model never saw these changes."
        ),
        "random_seed": SEED,
        "clean_check": clean_check,
        "conditions": results,
        "noise_seed_check": noise_seed_check,
        "summary": {
            "clean_accuracy": clean_accuracy,
            "clean_macro_f1": clean_macro_f1,
            "best_corrupted_condition": {"name": highest_accuracy["name"], "accuracy": highest_accuracy["accuracy"]},
            "lowest_accuracy_condition": {"name": lowest_accuracy["name"], "accuracy": lowest_accuracy["accuracy"]},
            "lowest_macro_f1_condition": {"name": lowest_macro_f1["name"], "macro_f1": lowest_macro_f1["macro_f1"]},
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w") as handle:
        json.dump(report, handle, indent=2)

    print(f"Saved robustness metrics to {args.report} ({time.time() - start_all:.1f}s total)")


if __name__ == "__main__":
    main()
