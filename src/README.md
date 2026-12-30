# Source

This folder holds the scripts for the project:

- `train_baseline.py` - small CNN baseline and the shared dataset/metric helpers
- `train_augmented.py` - same model with flips and 90-degree rotations
- `train_stronger.py` - larger CNN with BatchNorm and dropout (called the larger CNN in the report)
- `gradcam_examples.py` - Grad-CAM heat-map examples
- `robustness.py` - tests with blurry, noisy, brighter/darker, and contrast-changed images
- `plot_robustness.py` - draws the robustness summary figure from the saved JSON
