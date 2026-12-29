# PathMNIST: Computational Pathology Imaging Pipeline

Independent computational-pathology project exploring medical image classification on colorectal histology patches.

**Status:** Repository scaffolded. Baseline models, evaluation, and results will be added in subsequent commits.

## Research question

Can a compact CNN or transfer-learning pipeline classify colorectal histology patches reliably across nine tissue classes, and where does it fail under class imbalance, staining variation, and common image corruptions?

## Dataset

**PathMNIST** from the MedMNIST collection: colorectal cancer histology patches with nine tissue classes.

- Dataset documentation: https://medmnist.com/
- The raw dataset is **not** committed to this repository.
- Download through the official `medmnist` Python package or the MedMNIST project page.
- Check the dataset's license and citation requirements before redistributing images.

## Planned experiments

1. **Exploratory data analysis:** class balance, image examples, pixel statistics.
2. **Baseline:** small CNN trained from scratch.
3. **Improved model:** transfer learning or a deeper CNN with augmentation.
4. **Evaluation:** accuracy, macro-F1, one-vs-rest AUROC, confusion matrix, and calibration.
5. **Explainability:** Grad-CAM or saliency examples for correct and incorrect predictions.
6. **Robustness:** evaluate under blur, noise, contrast changes, and color shifts.
7. **Error analysis:** identify systematic confusions and discuss dataset limitations.

## Evaluation metrics

- Accuracy and macro-F1
- One-vs-rest AUROC
- Confusion matrix
- Expected calibration error and reliability curve
- Class-wise error rates
- Performance degradation under corruption

## Repository layout

```text
pathmnist-computational-pathology/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── data/                 # Data documentation only; raw data ignored
├── notebooks/            # Numbered analysis notebooks
├── src/                  # Reusable Python modules
├── scripts/              # Download and reproducibility helpers
├── figures/              # Selected figures for reports
└── reports/              # Technical brief and results notes
```

## Reproducibility

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Raw data and trained weights are intentionally excluded from Git. The final README will include exact download and run instructions.

## Limitations and responsible use

- This is an educational computational-pathology project, not a clinical diagnostic system.
- Histology datasets may contain staining, site, and acquisition biases.
- Performance on held-out patches does not establish clinical validity or fairness.
- Do not use this repository to make medical decisions.
