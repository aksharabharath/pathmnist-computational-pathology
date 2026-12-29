# PathMNIST Project

This is my first project in computational pathology. I am using PathMNIST to learn how to train an image classifier on histology images and, more importantly, how to tell whether the model is actually working.

I am a high school student, so I am treating this as a learning project. I want to understand each step instead of only chasing the highest accuracy.

## What I want to find out

Can a small CNN classify colorectal histology patches into the nine PathMNIST classes, and where does it make mistakes?

I also want to see what happens when the images are blurry, noisy, or have different colors. Medical images can look different depending on the scanner, stain, or lab, so a model that only works on one clean dataset might not be very useful.

## Dataset

I am using **PathMNIST** from MedMNIST. It contains 28 x 28 color images of colorectal cancer histology patches.

- Dataset page: https://medmnist.com/
- The data file is large, so I am not uploading it to GitHub.
- I download it with `scripts/download_pathmnist.py` and keep it in `data/raw/`.
- I need to check the MedMNIST/PathMNIST license and citation before sharing any images or derived figures.

## Plan

1. Download the data and check that the file is valid.
2. Look at the class distribution and some example images.
3. Train a small CNN as a baseline.
4. Try augmentation and a slightly stronger model.
5. Evaluate accuracy, macro-F1, AUROC, and calibration.
6. Make Grad-CAM or saliency examples to see what the model looks at.
7. Test the model on blurry, noisy, and color-shifted images.
8. Write down what I learned and what I would do next.

## Progress

- [x] Repository setup
- [x] Download and check PathMNIST
- [x] Exploratory data analysis
- [ ] Baseline CNN
- [ ] Stronger model and augmentation
- [ ] Calibration and error analysis
- [ ] Grad-CAM examples
- [ ] Robustness tests
- [ ] Final report

## What I have found so far

The train/validation classes are somewhat imbalanced, but the bigger issue is that the test set has a different class distribution. The MedMNIST description says the test set comes from a different clinical center, so I need to report per-class results and not just overall accuracy.

See `notebooks/01_explore_pathmnist.ipynb` for the first look at the data.

## Repository layout

```text
pathmnist-computational-pathology/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── data/                 # data notes; raw files are ignored by git
├── notebooks/            # my analysis notebooks
├── src/                  # reusable code
├── scripts/              # download and helper scripts
├── figures/              # selected plots for the report
└── reports/              # short write-ups
```

## Running it

I used Python 3.12 with the packages in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_pathmnist.py
```

## Limitations

This is a classroom-style project, not a clinical tool. PathMNIST is a benchmark dataset, and good results on it do not mean a model would work in a hospital. The dataset may also have biases from how the images were collected. I will try to keep those limitations in mind when I interpret my results.
