"""Make Grad-CAM examples for the stronger CNN on PathMNIST.

Grad-CAM is a way to see which parts of an image pushed the model toward the
class it predicted. I load a few test images, compute a Grad-CAM heat map from
the last convolution feature map, and save one composite figure that shows the
original image next to the Grad-CAM overlay.

I used the torch environment for this script because the notebook environment
does not have torch. Run from the project root:
    /opt/anaconda3/envs/synthstrip/bin/python src/gradcam_examples.py

Outputs:
    figures/05_gradcam_examples.png
    reports/gradcam_examples.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from train_baseline import CLASS_NAMES
from train_stronger import StrongerCNN

CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

# I chose these examples on purpose, not at random, so the figure is easy to
# read. For the correct examples I take the most confident correct test image
# from each of these five classes.
CORRECT_CLASSES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "colorectal adenocarcinoma epithelium",
]

# For the wrong examples I take the most confident test image for each of these
# five common mistake types (true class -> predicted class).
WRONG_PAIRS = [
    ("mucus", "background"),
    ("mucus", "adipose"),
    ("normal colon mucosa", "colorectal adenocarcinoma epithelium"),
    ("cancer-associated stroma", "smooth muscle"),
    ("debris", "cancer-associated stroma"),
]

GREEN = (46, 125, 50)
RED = (198, 40, 40)
DARK = (33, 33, 33)
GRAY = (100, 100, 100)
WHITE = (255, 255, 255)

FONT_CANDIDATES = {
    "regular": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
}


class GradCAM:
    """Grad-CAM on the last convolution block of the stronger CNN.

    The last convolution feature map comes from model.features[10], which is
    the ReLU output after the third convolution and BatchNorm. It has shape
    128 x 7 x 7 before the adaptive average pooling.
    """

    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        # Save the gradient that flows back into this feature map.
        output.register_hook(self._save_gradients)

    def _save_gradients(self, gradient):
        self.gradients = gradient

    def generate(self, image_tensor, target_class):
        """Return a 7 x 7 Grad-CAM map in [0, 1] for one image."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor.unsqueeze(0))
        if int(logits.argmax(dim=1).item()) != target_class:
            raise RuntimeError("Grad-CAM target class is not the predicted class")
        logits[0, target_class].backward()

        activations = self.activations[0].detach()
        gradients = self.gradients[0].detach()

        # One weight per channel: the average gradient over the 7 x 7 map.
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=0))

        # Normalize so the strongest pixel is 1.0 and the map is in [0, 1].
        max_value = cam.max()
        if max_value > 0:
            cam = cam / max_value
        return cam

    def close(self):
        self._handle.remove()


@torch.no_grad()
def predict_test_set(model, images, batch_size=256):
    """Run the model on all test images and return predictions and confidence."""
    model.eval()
    all_predicted = []
    all_confidence = []

    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].astype(np.float32) / 255.0
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)
        all_predicted.append(predicted.numpy())
        all_confidence.append(confidence.numpy())

    return np.concatenate(all_predicted), np.concatenate(all_confidence)


def jet_colormap(values):
    """Simple jet colormap (blue -> cyan -> yellow -> red) without matplotlib."""
    values = np.clip(values, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def upsample_cam(cam, size=(28, 28)):
    """Stretch the 7 x 7 heat map up to the image size."""
    return F.interpolate(
        cam[None, None], size=size, mode="bilinear", align_corners=False
    )[0, 0]


def make_overlay(image, cam, alpha=0.45):
    """Blend the original image with the colored heat map."""
    original = image.astype(np.float32) / 255.0
    heat = jet_colormap(cam)
    blended = (1.0 - alpha) * original + alpha * heat
    return (np.clip(blended, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def load_font(kind, size):
    for path in FONT_CANDIDATES[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_composite(examples, output_path, tile=196, margin=28, gap_tiles=12, gap_blocks=44, row_gap=24):
    """Draw the composite figure with PIL (original + overlay for each example)."""
    title_font = load_font("bold", 23)
    subtitle_font = load_font("regular", 15)
    label_font = load_font("regular", 16)
    badge_font = load_font("bold", 14)
    caption_font = load_font("regular", 12)
    small_font = load_font("regular", 13)

    block_width = 2 * tile + gap_tiles
    num_rows = max(len(examples["correct"]), len(examples["wrong"]))
    width = 2 * margin + 2 * block_width + gap_blocks
    header_height = 92
    block_height = 98 + tile
    colorbar_height = 76
    height = margin + header_height + num_rows * block_height + (num_rows - 1) * row_gap + colorbar_height + margin

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    title = "Grad-CAM examples: stronger CNN on PathMNIST test images"
    title_width = draw.textlength(title, font=title_font)
    draw.text(((width - title_width) / 2, margin - 4), title, fill=DARK, font=title_font)
    subtitle = "Each example shows the original 28 x 28 patch and the Grad-CAM overlay for the predicted class (red = more important)."
    subtitle_width = draw.textlength(subtitle, font=subtitle_font)
    draw.text(((width - subtitle_width) / 2, margin + 30), subtitle, fill=GRAY, font=subtitle_font)

    top = margin + header_height
    for column, key in enumerate(["correct", "wrong"]):
        block_x = margin + column * (block_width + gap_blocks)
        for row, example in enumerate(examples[key]):
            y = top + row * (block_height + row_gap)

            badge_text = "CORRECT" if example["correct"] else "WRONG"
            badge_color = GREEN if example["correct"] else RED
            badge_width = int(draw.textlength(badge_text, font=badge_font) + 20)
            draw.rounded_rectangle([block_x, y, block_x + badge_width, y + 24], radius=6, fill=badge_color)
            draw.text((block_x + 10, y + 4), badge_text, fill=WHITE, font=badge_font)
            draw.text(
                (block_x + badge_width + 10, y + 4),
                f"confidence {example['confidence'] * 100:.1f}%",
                fill=DARK,
                font=small_font,
            )

            draw.text((block_x, y + 30), f"True: {example['true_name']}", fill=DARK, font=label_font)
            draw.text((block_x, y + 52), f"Predicted: {example['predicted_name']}", fill=DARK, font=label_font)

            for i, caption in enumerate(["original image", "Grad-CAM overlay"]):
                tile_x = block_x + i * (tile + gap_tiles)
                caption_width = draw.textlength(caption, font=caption_font)
                draw.text((tile_x + (tile - caption_width) / 2, y + 78), caption, fill=GRAY, font=caption_font)

            tile_y = y + 98
            original_tile = Image.fromarray(example["original"]).resize((tile, tile), Image.Resampling.NEAREST)
            overlay_tile = Image.fromarray(example["overlay"]).resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(original_tile, (block_x, tile_y))
            canvas.paste(overlay_tile, (block_x + tile + gap_tiles, tile_y))

    # Shared color bar at the bottom.
    colorbar_y = top + num_rows * block_height + (num_rows - 1) * row_gap + 34
    bar_width = 480
    bar_height = 18
    bar_x = int((width - bar_width) / 2)
    gradient = jet_colormap(np.linspace(0.0, 1.0, bar_width))
    gradient_image = Image.fromarray((gradient * 255).round().astype(np.uint8)[None, :, :].repeat(bar_height, axis=0))
    canvas.paste(gradient_image, (bar_x, int(colorbar_y)))
    draw.rectangle([bar_x - 1, colorbar_y - 1, bar_x + bar_width, colorbar_y + bar_height], outline=DARK)
    draw.text((bar_x - 32, colorbar_y + 1), "low", fill=GRAY, font=caption_font)
    draw.text((bar_x + bar_width + 8, colorbar_y + 1), "high", fill=GRAY, font=caption_font)
    label = "Grad-CAM importance for the predicted class (blue = low, red = high)"
    label_width = draw.textlength(label, font=small_font)
    draw.text(((width - label_width) / 2, colorbar_y + bar_height + 8), label, fill=DARK, font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/pathmnist.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/stronger_cnn.pt"))
    parser.add_argument("--figure", type=Path, default=Path("figures/05_gradcam_examples.png"))
    parser.add_argument("--report", type=Path, default=Path("reports/gradcam_examples.json"))
    args = parser.parse_args()

    torch.manual_seed(42)
    data = np.load(args.data)
    test_images = data["test_images"]
    test_labels = data["test_labels"].reshape(-1).astype(np.int64)

    model = StrongerCNN(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()
    print("Loaded model from", args.checkpoint)

    predicted, confidence = predict_test_set(model, test_images)
    accuracy = float((predicted == test_labels).mean())
    print(f"Predicted {len(test_labels)} test images (accuracy {accuracy:.4f})")

    # Pick the examples using fixed, repeatable rules.
    correct_indices = []
    for name in CORRECT_CLASSES:
        class_index = CLASS_TO_INDEX[name]
        candidates = np.flatnonzero((test_labels == class_index) & (predicted == class_index))
        if len(candidates) == 0:
            raise RuntimeError(f"No correct test examples found for {name}")
        correct_indices.append(int(candidates[np.argmax(confidence[candidates])]))

    wrong_indices = []
    for true_name, predicted_name in WRONG_PAIRS:
        true_index = CLASS_TO_INDEX[true_name]
        predicted_index = CLASS_TO_INDEX[predicted_name]
        candidates = np.flatnonzero((test_labels == true_index) & (predicted == predicted_index))
        if len(candidates) == 0:
            raise RuntimeError(f"No test examples found for {true_name} -> {predicted_name}")
        wrong_indices.append(int(candidates[np.argmax(confidence[candidates])]))

    # Grad-CAM on the ReLU output of the last convolution block.
    gradcam = GradCAM(model, model.features[10])
    examples = {"correct": [], "wrong": []}
    for key, indices in [("correct", correct_indices), ("wrong", wrong_indices)]:
        for index in indices:
            image = test_images[index]
            true_label = int(test_labels[index])
            predicted_label = int(predicted[index])
            image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)

            cam_small = gradcam.generate(image_tensor, predicted_label)
            cam = upsample_cam(cam_small, size=image.shape[:2]).numpy()
            overlay = make_overlay(image, cam)

            example = {
                "index": index,
                "true_label": true_label,
                "true_name": CLASS_NAMES[true_label],
                "predicted_label": predicted_label,
                "predicted_name": CLASS_NAMES[predicted_label],
                "confidence": float(confidence[index]),
                "correct": predicted_label == true_label,
                "highlighted_fraction": float((cam > 0.5).mean()),
                "original": image,
                "overlay": overlay,
            }
            examples[key].append(example)
            print(
                f"{key:7s} | test index {index:4d} | true {CLASS_NAMES[true_label]:36s} | "
                f"predicted {CLASS_NAMES[predicted_label]:36s} | confidence {confidence[index]:.3f}"
            )
    gradcam.close()

    canvas = build_composite(examples, args.figure)
    print("Saved figure", args.figure, "with size", canvas.size)

    def public_example(example):
        return {
            "index": example["index"],
            "true_label": example["true_label"],
            "true_name": example["true_name"],
            "predicted_label": example["predicted_label"],
            "predicted_name": example["predicted_name"],
            "confidence": round(example["confidence"], 4),
            "correct": example["correct"],
            "highlighted_fraction": round(example["highlighted_fraction"], 3),
        }

    report = {
        "model": "StrongerCNN (32-64-128 channels, BatchNorm, dropout 0.3), best validation checkpoint (epoch 2)",
        "checkpoint": str(args.checkpoint),
        "figure": str(args.figure),
        "gradcam_layer": "model.features[10]: ReLU output after the third convolution and BatchNorm (128 x 7 x 7 feature map)",
        "gradcam_target": "logit of the predicted class",
        "selection_rule": "Not a random sample. Correct examples: the highest-confidence correctly classified test image for each of five classes. Wrong examples: the highest-confidence test image for each of five common mistake pairs.",
        "test_images": int(len(test_labels)),
        "test_accuracy": round(accuracy, 4),
        "correct_examples": [public_example(example) for example in examples["correct"]],
        "wrong_examples": [public_example(example) for example in examples["wrong"]],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w") as handle:
        json.dump(report, handle, indent=2)
    print("Saved example list to", args.report)


if __name__ == "__main__":
    main()
