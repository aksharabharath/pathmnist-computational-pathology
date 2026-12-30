# PathMNIST Project

This is my first project in computational pathology. I am using PathMNIST to learn how to train an image classifier on histology images and, more importantly, how to tell whether the model is actually working.

This was a two-day learning project, so I kept the models small and simple on purpose.

**Start here:** [Final report](reports/final_report.md) · [Key results summary](#final-summary)

**Short version:** my baseline CNN got 74.6% test accuracy (macro F1 0.671). The larger CNN had the best test macro F1 (0.694) but 74.4% accuracy, was overconfident on test, and got worse when I made the test images blurry, noisy, brighter, darker, or lower/higher contrast.

## What I want to find out

Can a small CNN classify colorectal histology patches into the nine PathMNIST classes, and where does it make mistakes?

I also want to see what happens when the images are blurry, noisy, or have different colors. Medical images can look different depending on the scanner, stain, or lab, so a model that only works on one clean dataset might not be very useful.

## Dataset

I am using **PathMNIST** from MedMNIST. It contains 28 x 28 color images of colorectal cancer histology patches.

- Dataset page: https://medmnist.com/
- The data file is large, so I am not uploading it to GitHub.
- I download it with `scripts/download_pathmnist.py` and keep it in `data/raw/`.
- The dataset is CC BY 4.0. See [`data/README.md`](data/README.md) for the citation and license notes.

## Plan

1. Download the data and check that the file is valid.
2. Look at the class distribution and some example images.
3. Train a small CNN as a baseline.
4. Try augmentation and a slightly larger CNN.
5. Evaluate accuracy, macro-F1, and calibration (I did not get to AUROC).
6. Make Grad-CAM or saliency examples to see what the model looks at.
7. Test the model on blurry, noisy, brighter/darker, and lower/higher-contrast images.
8. Write down what I learned and what I would do next.

## Progress

- [x] Repository setup
- [x] Download and check PathMNIST
- [x] Exploratory data analysis
- [x] Baseline CNN
- [x] Simple augmentation
- [x] Slightly larger CNN
- [x] Calibration and error analysis
- [x] Grad-CAM examples
- [x] Robustness tests
- [x] Final report

## What I have found so far

The train/validation classes are somewhat imbalanced, but the bigger issue is that the test set has a different class distribution. The MedMNIST description says the test set comes from a different clinical center, so I need to report per-class results and not just overall accuracy.

See `notebooks/01_explore_pathmnist.ipynb` for the first look at the data.

## Baseline result

I trained a small three-layer CNN from scratch for 5 epochs. The best validation accuracy was at epoch 4:

- Validation accuracy: 70.9%
- Validation macro F1: 0.697
- Test accuracy: 74.6%
- Test macro F1: 0.671

Test accuracy was higher than validation accuracy, but test macro F1 was lower. The test set has a different class distribution, so I think the overall accuracy is hiding some weak classes. `debris` was the worst class (test F1 0.208), and `cancer-associated stroma` also did poorly (test F1 0.413).

The code is in `src/train_baseline.py`, the saved numbers are in `reports/baseline_metrics.json`, and the plots are in `notebooks/02_baseline_cnn.ipynb`.

## Augmentation result

I tried random horizontal flips, vertical flips, and 90-degree rotations during training, using the same model and settings as the baseline.

- Validation accuracy: 72.1% (baseline 70.9%)
- Validation macro F1: 0.712 (baseline 0.697)
- Test accuracy: 73.5% (baseline 74.6%)
- Test macro F1: 0.681 (baseline 0.671)

This was mixed. Test macro F1 improved and 7 of 9 classes got better, including `debris` and `cancer-associated stroma`. But test accuracy went down, and `adipose` and `smooth muscle` became more confused. I am only using one seed, so I do not want to call this a clear win yet. The comparison is in `notebooks/03_augmentation.ipynb`.

## Larger CNN result

I tried a slightly larger model (the script and result files call it the stronger CNN): channels 32 -> 64 -> 128, BatchNorm after each convolution, and a small dropout (0.3) before the classifier. I kept the same preprocessing, the same flips and 90-degree rotations, and the same optimizer settings as the earlier runs. The best validation accuracy was at epoch 2:

- Validation accuracy: 84.5% (augmented 72.1%)
- Validation macro F1: 0.833 (augmented 0.712)
- Test accuracy: 74.4% (augmented 73.5%)
- Test macro F1: 0.694 (augmented 0.681)

The validation scores jumped a lot, but the test scores only improved a little. On test, `mucus` got much worse (F1 0.393, down from 0.893 in the augmented run), and `normal colon mucosa` and `background` also went down. `debris` (0.639), `smooth muscle` (0.790), `adipose` (0.870), and `lymphocytes` (0.934) got better. Validation also got unstable after epoch 2: accuracy dropped to 56.4% at epoch 3 and 63.2% at epoch 5 even though training accuracy kept rising. So this is not a clear win yet either. The code is in `src/train_stronger.py` and the saved numbers are in `reports/stronger_metrics.json`.

## Calibration and error analysis

Accuracy does not tell me whether the model's confidence is honest. A model is calibrated if, when it says it is 80% sure, it is right about 80% of the time. I used the saved validation and test probabilities from the larger CNN (best epoch 2) to check this. The notebook is `notebooks/04_calibration_and_errors.ipynb`, the saved probabilities are in `reports/stronger_predictions.npz`, and the plots are `figures/04_reliability_curves.png`, `figures/04_confidence_histogram.png`, and `figures/04_per_class_error.png`.

- Validation: accuracy 84.5%, mean confidence 85.7%, ECE 0.015, Brier score 0.223. On validation the model is well calibrated.
- Test: accuracy 74.4%, mean confidence 85.6%, ECE 0.113, Brier score 0.396. On test the model is overconfident by about 11 points on average.
- High-confidence predictions (confidence at least 0.9) were wrong 2.6% of the time on validation and 12.2% of the time on test, even though about 60% of predictions are that confident in both splits.
- Most test errors come from `mucus` (73.2% error rate, 41% of all test errors), `normal colon mucosa` (69.2%), and `cancer-associated stroma` (55.3%). Together they are 82% of all test errors, and the model is most overconfident on exactly these classes.

This is only one seed, and I have not tried temperature scaling or AUROC yet. Follow-up idea: fit a temperature on the validation set and see if it lowers the test ECE. The Grad-CAM examples are in the next section.

## Grad-CAM examples

I used Grad-CAM to see which parts of a test patch pushed the larger CNN toward its predicted class. The code is in `src/gradcam_examples.py`, the figure is `figures/05_gradcam_examples.png`, the example list is `reports/gradcam_examples.json`, and the notebook is `notebooks/05_gradcam.ipynb`.

- I showed five correct and five wrong test examples. I picked them on purpose as the most confident examples of their type, so they are not a random sample.
- The heat maps are coarse (7 x 7 stretched to 28 x 28) and often cover a large part of the patch: on average about 70% of pixels are above half of the maximum heat. Grad-CAM shows roughly where the model looked, not exactly which feature it used.
- For patches with clear structure the hot area often sits on something sensible: the dark strand in `adipose`, the dark blob in `background`, the dense dots in `lymphocytes`, and the gland-like tissue in `colorectal adenocarcinoma epithelium`. For `debris` the map is mostly one big blob.
- The wrong examples look similar to the correct ones and were all high confidence (87% to 100%). For `normal colon mucosa` predicted as `colorectal adenocarcinoma epithelium` the hot area is on the gland-like ring, which might explain the confusion. For `mucus` predicted as `background` or `adipose` the hot area is on the pale, empty-looking parts of the patch.

This is only ten hand-picked examples, so I cannot use them to prove why the model fails on `mucus` or `normal colon mucosa`. The robustness tests below check what happens with blurry, noisy, brighter or darker, and lower or higher contrast images.

## Robustness tests

I tested how the larger CNN handles test images that are blurry, noisy, brighter or darker, or have different contrast. I did not train anything new: I loaded the same checkpoint (best epoch 2) and scored it on the clean test set and on corrupted copies of the same 7,180 test images. The code is in `src/robustness.py`, the saved numbers are in `reports/robustness_metrics.json`, the figure is `figures/06_robustness.png` (drawn by `src/plot_robustness.py`), and the notebook is `notebooks/06_robustness.ipynb`.

- Clean test set: accuracy 74.4%, macro F1 0.694. This matches `reports/stronger_metrics.json` exactly.
- All 18 corrupted conditions were worse than clean on both accuracy and macro F1. Even the mildest change in each group (blur radius 0.5 px, noise std 0.02, brightness x0.9, contrast x1.1) cost about 8 to 18 accuracy points and 0.08 to 0.25 macro F1.
- Gaussian blur: accuracy fell to 56.7% at radius 0.5 px, 40.5% at radius 1.0 px, and 29.1% at radius 2.0 px (macro F1 0.447, 0.285, and 0.193).
- Gaussian noise was the worst. Accuracy was 60.0% at std 0.02 (about 5 grey levels out of 255), then dropped to 12.2% at std 0.05 and 8.4% at std 0.10 (macro F1 0.090 and 0.029). The std 0.05 accuracy is only just above random guessing (11.1%) and its macro F1 is already below chance; at std 0.10 both are below chance. Three other random seeds gave almost the same numbers.
- Brightness: darker images gave 60.4% (x0.9), 40.9% (x0.75), and 32.9% (x0.5); brighter images were worse, with 37.7% (x1.1), 19.6% (x1.25), and 14.3% (x1.5).
- Contrast: lower contrast gave 65.3% (x0.9), 52.0% (x0.75), and 29.2% (x0.5); higher contrast gave 66.5% (x1.1, the best corrupted result), 45.4% (x1.25), and 24.5% (x1.5).
- The model stayed confident while it was wrong: mean confidence was between 67.9% and 92.7% in every condition. On blur radius 2.0 it was 92.7% confident with 29.1% accuracy.
- When the images were corrupted, the model pushed most patches into a few "easy" classes: `background` and `adipose` for blurry, darker, or washed-out images, and `debris` and `smooth muscle` for noisy or brighter images. Classes like `lymphocytes`, `normal colon mucosa`, and `colorectal adenocarcinoma epithelium` were often abandoned completely (F1 0), which is why macro F1 usually fell more than accuracy.

I only tested one trained model and a few simple made-up changes, one at a time. I did not test hue or stain color shifts yet, and I did not retrain with corrupted images, so this shows how fragile the current model is, not how to fix it. Follow-up idea: train with random blur, noise, brightness, and contrast changes and compare the baseline and augmented CNNs on the same tests.

## Final summary

I wrote the full project up in [`reports/final_report.md`](reports/final_report.md). The short version: my best test macro F1 was 0.694 (larger CNN, best epoch 2), only a little better than the 0.671 baseline, and its 74.4% test accuracy was 0.2 points below the baseline's 74.6%. The larger CNN looked much better on validation (84.5%) than on test (74.4%), was overconfident on test (ECE 0.113), and got worse on all 18 corrupted conditions in the robustness tests. So it is a useful first step, not something to trust on images that look different from training. The report also lists what is still missing: AUROC, temperature scaling, hue/stain shifts, and repeated runs with more seeds.

## Repository layout

```text
pathmnist-computational-pathology/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── data/                 # data notes; raw files are ignored by git
├── notebooks/            # my analysis notebooks
├── src/                  # training, Grad-CAM, and robustness scripts
├── scripts/              # download and helper scripts
├── tests/                # small tests for metrics and corruption helpers
├── figures/              # selected plots for the report
└── reports/              # final report and saved metrics
```

## Running it

I used Python 3.12. The torch scripts ran with Python 3.12.16, torch 2.15.0, NumPy 2.5.5, and Pillow 13.0.0. The notebooks and plotting script ran with Python 3.12.4, NumPy 1.26.4, pandas 2.2.2, Matplotlib 3.8.4, and Pillow 10.3.0. Pinned packages are listed in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_pathmnist.py
python src/train_baseline.py --epochs 5
python src/train_augmented.py --epochs 5
python src/train_stronger.py --epochs 5
python src/gradcam_examples.py
python src/robustness.py
python src/plot_robustness.py
```

To run the small tests (in the environment that has torch):

```bash
python -m unittest discover -s tests -v
```
