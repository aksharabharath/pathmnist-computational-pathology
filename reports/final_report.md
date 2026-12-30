# PathMNIST: Final Report

**Akshara Bharath** · December 29, 2026

This is the final report for my first computational-pathology project. It pulls together the baseline CNN, the augmentation experiment, the stronger CNN, the calibration and error analysis, the Grad-CAM examples, and the robustness tests. All numbers come from the saved files in this `reports/` folder and match the README and notebooks.

## Short version

I trained three small convolutional neural networks from scratch on PathMNIST, a dataset of 28 × 28 colour images of colorectal tissue patches. My question was whether a small CNN can classify the nine tissue classes, and where it makes mistakes. My strongest model was a slightly larger CNN with more channels, BatchNorm, and dropout. On the held-out test set it got **74.4% accuracy** and **0.694 macro F1**, compared with **74.6% accuracy** and **0.671 macro F1** for my tiny baseline.

That looks like a small gain, and it hides a lot. The stronger model scored **84.5%** on validation but only **74.4%** on test. On test it was overconfident: its average confidence was **85.6%** when it was right only **74.4%** of the time, and its calibration error (ECE) was **0.113**. It also fell apart when I made the test images blurry, noisy, brighter, darker, or flatter in contrast. All **18** corrupted conditions were worse than clean on both accuracy and macro F1, and even a 10% brightening cost about 37 accuracy points.

My main finding is that overall accuracy alone would have fooled me. The model looks good on validation images that look like training images, and it is much less trustworthy on test images that come from a different clinical center or that look different from what it saw during training.

## 1. The question

Can a small CNN classify colorectal histology patches into the nine PathMNIST classes, and where does it make mistakes? I also wanted to know what happens when the images are blurry, noisy, or have different brightness or contrast. Medical images can look different depending on the scanner, stain, or lab, so a model that only works on one clean dataset might not be very useful.

## 2. Dataset and the test-set distribution shift

PathMNIST is part of the MedMNIST collection. Each image is a 28 × 28 RGB patch, and each label is one of nine tissue classes. I downloaded the data with [`scripts/download_pathmnist.py`](../scripts/download_pathmnist.py) and kept the raw file out of git (see [`data/README.md`](../data/README.md)).

- Training set: **89,996** images
- Validation set: **10,004** images
- Test set: **7,180** images

The first thing I noticed is that the splits do not have the same class balance. Validation has almost exactly the same proportions as training, but the test set is much more uneven. The MedMNIST description says the test set comes from a different clinical center, so this is not a random split. That means overall accuracy can hide weak classes, and I should report per-class results and macro F1 too.

| Class | Train count | Train share | Test count | Test share | Test share ÷ train share |
| --- | ---: | ---: | ---: | ---: | ---: |
| adipose | 9,366 | 10.41% | 1,338 | 18.64% | 1.79× |
| background | 9,509 | 10.57% | 847 | 11.80% | 1.12× |
| debris | 10,360 | 11.51% | 339 | 4.72% | 0.41× |
| lymphocytes | 10,401 | 11.56% | 634 | 8.83% | 0.76× |
| mucus | 8,006 | 8.90% | 1,035 | 14.42% | 1.62× |
| smooth muscle | 12,182 | 13.54% | 592 | 8.25% | 0.61× |
| normal colon mucosa | 7,886 | 8.76% | 741 | 10.32% | 1.18× |
| cancer-associated stroma | 9,401 | 10.45% | 421 | 5.86% | 0.56× |
| colorectal adenocarcinoma epithelium | 12,885 | 14.32% | 1,233 | 17.17% | 1.20× |
| **Total** | **89,996** | **100%** | **7,180** | **100%** | |

For example, `debris` is 11.5% of training but only 4.7% of test, and `adipose` is 10.4% of training but 18.6% of test. Validation matches training almost exactly (for example, `debris` is 11.52% of validation), so validation is a good check of how well the model fits the training distribution, but it is not a fair preview of the test set. The counts come from the raw file and from [`notebooks/01_explore_pathmnist.ipynb`](../notebooks/01_explore_pathmnist.ipynb); the class distribution figure is [`figures/01_class_distribution.png`](../figures/01_class_distribution.png).

![Class counts by split](../figures/01_class_distribution.png)

## 3. What I trained

All three models are small CNNs trained from scratch on a CPU. I used the same basic recipe so the comparisons are fair:

- Pixels scaled from 0–255 to 0–1; images kept as 28 × 28 × 3 colour patches
- Cross-entropy loss, Adam optimizer, learning rate 0.001, batch size 128, seed 42
- 5 epochs, saving the epoch with the best validation accuracy
- No pretrained weights, no class weights, no learning-rate schedule

| Run | Model | Augmentation during training | Trainable parameters | Best epoch (by validation accuracy) |
| --- | --- | --- | ---: | ---: |
| Baseline | SmallCNN, 16 → 32 → 64 channels, ReLU + max pooling | None | 24,169 | 4 |
| Augmented | Same SmallCNN | Random horizontal flip, vertical flip, 90° rotation | 24,169 | 5 |
| Stronger | StrongerCNN, 32 → 64 → 128 channels, BatchNorm after each convolution, dropout 0.3 before the classifier | Same flips and 90° rotations | 94,857 | 2 |

The scripts are [`src/train_baseline.py`](../src/train_baseline.py), [`src/train_augmented.py`](../src/train_augmented.py), and [`src/train_stronger.py`](../src/train_stronger.py). The saved metrics are [`reports/baseline_metrics.json`](baseline_metrics.json), [`reports/augmented_metrics.json`](augmented_metrics.json), and [`reports/stronger_metrics.json`](stronger_metrics.json).

## 4. Results at a glance

| Run | Best epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 | Test loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4 | 70.9% | 0.697 | 74.6% | 0.671 | 0.884 |
| Augmented | 5 | 72.1% | 0.712 | 73.5% | 0.681 | 0.867 |
| Stronger | 2 | 84.5% | 0.833 | 74.4% | 0.694 | 1.000 |

The test macro F1 column goes up from 0.671 to 0.681 to 0.694, but the test accuracy barely moves: 74.6%, 73.5%, 74.4%. The stronger model's huge validation jump (70.9% → 84.5%) does not show up on test. That gap is the main story of this project.

### Per-class test F1

| Class | Baseline | Augmented | Stronger |
| --- | ---: | ---: | ---: |
| adipose | 0.886 | 0.766 | 0.870 |
| background | 0.959 | 0.978 | 0.774 |
| debris | 0.208 | 0.262 | 0.639 |
| lymphocytes | 0.778 | 0.831 | 0.934 |
| mucus | 0.850 | 0.893 | 0.393 |
| smooth muscle | 0.557 | 0.446 | 0.790 |
| normal colon mucosa | 0.605 | 0.650 | 0.470 |
| cancer-associated stroma | 0.413 | 0.507 | 0.548 |
| colorectal adenocarcinoma epithelium | 0.781 | 0.797 | 0.829 |

No single run is best at everything. The stronger model is much better at `debris`, `lymphocytes`, and `smooth muscle`, but much worse at `mucus`, and it also drops on `background` and `normal colon mucosa`.

## 5. Baseline result

I trained a small three-layer CNN (16 → 32 → 64 channels, 24,169 parameters) with no augmentation. Validation accuracy rose from 51.6% at epoch 1 to a best of **70.9%** at epoch 4, with validation macro F1 **0.697**. Epoch 5 got worse on validation (accuracy 68.5%, loss rose from 0.777 to 0.877) even though training loss kept falling, so I used the epoch 4 checkpoint.

- Validation accuracy: **70.9%**, validation macro F1: **0.697**
- Test accuracy: **74.6%**, test macro F1: **0.671**

Test accuracy was higher than validation accuracy, but test macro F1 was lower. Because the test classes are uneven, the overall accuracy is flattering the model: it does well on the classes that are common in test and badly on some small ones. The worst classes on test were:

- `debris`: F1 **0.208**, recall **0.212**. Out of 339 debris images, 227 were predicted as `smooth muscle`.
- `cancer-associated stroma`: F1 **0.413**, recall **0.292**. Of its 421 test images, 123 were correct; most of the missed ones were called `debris` (111), `smooth muscle` (100), or `colorectal adenocarcinoma epithelium` (56).
- `smooth muscle`: F1 **0.557**; `normal colon mucosa`: F1 **0.605**.
- The strongest classes were `background` (0.959), `adipose` (0.886), and `mucus` (0.850). `normal colon mucosa` and `colorectal adenocarcinoma epithelium` were confused in both directions.

The baseline is a starting point, not a final model. See [`notebooks/02_baseline_cnn.ipynb`](../notebooks/02_baseline_cnn.ipynb), [`figures/02_training_curves.png`](../figures/02_training_curves.png), [`figures/02_per_class_f1.png`](../figures/02_per_class_f1.png), and [`figures/02_test_confusion_matrix.png`](../figures/02_test_confusion_matrix.png).

## 6. Augmentation result

For the second run I kept the same SmallCNN, optimizer, learning rate, batch size, seed, and 5 epochs. The only change was training-time augmentation: random horizontal flips, random vertical flips, and random 90-degree rotations. Validation and test images were not augmented.

| Metric | Baseline | Augmented | Change |
| --- | ---: | ---: | ---: |
| Validation accuracy | 70.9% | 72.1% | +1.2 points |
| Validation macro F1 | 0.697 | 0.712 | +0.015 |
| Test accuracy | 74.6% | 73.5% | −1.1 points |
| Test macro F1 | 0.671 | 0.681 | +0.010 |

This was mixed. Test macro F1 improved, and **7 of 9 classes** got better on test F1, including the difficult ones: `debris` went from 0.208 to 0.262, `cancer-associated stroma` from 0.413 to 0.507, and `normal colon mucosa` from 0.605 to 0.650. But test accuracy went down, and `adipose` (0.886 → 0.766) and `smooth muscle` (0.557 → 0.446) got worse. The augmented run predicted `smooth muscle` for 377 adipose test images, compared with 92 in the baseline. That is a new mistake pattern, and with only one seed I cannot tell whether it comes from the flips, the rotations, or just this training run.

The validation curve also jumped around more: 70.9% at epoch 3, 65.4% at epoch 4, then 72.1% at epoch 5. So the best augmented epoch was slightly better than the best baseline epoch on validation, but I do not want to call this a clear win. See [`notebooks/03_augmentation.ipynb`](../notebooks/03_augmentation.ipynb), [`figures/03_baseline_vs_augmented_curves.png`](../figures/03_baseline_vs_augmented_curves.png), and [`figures/03_per_class_f1_comparison.png`](../figures/03_per_class_f1_comparison.png).

## 7. Stronger model result

For the third run I tried a slightly stronger model: channels 32 → 64 → 128, BatchNorm after each convolution, and dropout 0.3 before the classifier. It has 94,857 trainable parameters, about four times the baseline. I kept the same preprocessing, the same flips and 90-degree rotations, and the same optimizer settings.

| Metric | Augmented | Stronger | Change |
| --- | ---: | ---: | ---: |
| Validation accuracy | 72.1% | 84.5% | +12.4 points |
| Validation macro F1 | 0.712 | 0.833 | +0.121 |
| Test accuracy | 73.5% | 74.4% | +0.9 points |
| Test macro F1 | 0.681 | 0.694 | +0.013 |

The validation scores jumped a lot, but the test scores only improved a little. Compared with the baseline, the stronger model's test accuracy is actually **0.2 points lower** (74.4% vs 74.6%), although its test macro F1 is the best of the three runs (0.694 vs 0.671).

On test, `mucus` got much worse: F1 fell from 0.893 in the augmented run to **0.393** (recall 0.268). `background` fell from 0.978 to **0.774**, and `normal colon mucosa` from 0.650 to **0.470**. The classes that got better were `debris` (0.639), `smooth muscle` (0.790), `adipose` (0.870), `lymphocytes` (0.934), `cancer-associated stroma` (0.548), and `colorectal adenocarcinoma epithelium` (0.829).

Validation also became unstable after epoch 2. Training accuracy kept rising (86.5% at epoch 2 → 89.2% → 90.8% → 91.7%), but validation accuracy dropped to **56.4%** at epoch 3, came back to 81.4% at epoch 4, and fell to **63.2%** at epoch 5. Validation loss jumped to 1.939 at epoch 3 and 2.045 at epoch 5. That looks like overfitting or unstable BatchNorm statistics, so I kept the epoch 2 checkpoint. This is not a clear win either. See [`notebooks/04_calibration_and_errors.ipynb`](../notebooks/04_calibration_and_errors.ipynb) for the probabilities and [`reports/stronger_metrics.json`](stronger_metrics.json) for the full history.

## 8. Calibration findings

Accuracy tells me how often the model is right. Calibration tells me whether its confidence is honest: when it says it is 90% sure, is it right about 90% of the time? I used the saved validation and test probabilities from the stronger CNN (best epoch 2, in [`reports/stronger_predictions.npz`](stronger_predictions.npz)) and did not train anything new. I put predictions into 15 equal-width confidence bins and computed ECE (the average gap between confidence and accuracy, weighted by bin size) and the Brier score (the average squared distance between the predicted probability vector and the true class; lower is better, and 0.889 is what always guessing 1/9 for each class would give).

| Split | Accuracy | Mean confidence | Overconfidence gap | ECE (15 bins) | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 84.5% | 85.7% | +1.2 points | 0.015 | 0.223 |
| Test | 74.4% | 85.6% | +11.2 points | 0.113 | 0.396 |

On validation the model is well calibrated: it was right 84.5% of the time and its average confidence was 85.7%. On test it is overconfident by about 11 points on average. The test ECE is almost the same with 10, 15, or 20 bins (about 0.113), so the result is not just an artifact of my bin choice.

Other things I found:

- **The confidence histogram looks almost the same in both splits.** About 60% of predictions have confidence of at least 0.9 (59.7% on validation, 60.7% on test), and most predictions pile up near 1.0. If I only looked at the histogram, I would not notice anything wrong on test.
- **High-confidence predictions are much less reliable on test.** On validation, 156 of the 5,969 predictions with confidence ≥ 0.9 were wrong (2.6%). On test, 533 of the 4,358 high-confidence predictions were wrong (12.2%), and those mistakes are 29.0% of all test errors. The average confidence of wrong predictions rose from 0.648 on validation to 0.728 on test.
- **The most confident bin is the problem.** On test, the bin with confidence 0.933–1.000 holds 3,986 of the 7,180 predictions (55.5% of the whole test set). Its average confidence was 98.7% but its accuracy was only 88.8%. In the 0.733–0.800 bin the model was right 56.5% of the time while its average confidence was 76.8%.
- **The errors are concentrated.** On test, `mucus` had a 73.2% error rate (758 of 1,035 missed; 41.3% of all test errors), `normal colon mucosa` 69.2% (513 of 741 missed), and `cancer-associated stroma` 55.3% (233 of 421 missed). Together these three classes are **81.9%** of all 1,837 test errors. The model called 480 mucus patches `background` and 274 `adipose`.
- **The overconfidence is on exactly those classes.** On test, true `mucus` images had mean confidence 0.787 but recall only 0.268; `normal colon mucosa` had mean confidence 0.636 vs recall 0.308; `cancer-associated stroma` 0.723 vs recall 0.447. On validation these same classes were much better calibrated (for example, `mucus` mean confidence 0.775 and recall 0.785).

A likely reason is the distribution shift: the test patches come from a different clinical center, and the model has not learned to be unsure on new-looking patches. That is a guess, not something I proved. See [`notebooks/04_calibration_and_errors.ipynb`](../notebooks/04_calibration_and_errors.ipynb), [`figures/04_reliability_curves.png`](../figures/04_reliability_curves.png), [`figures/04_confidence_histogram.png`](../figures/04_confidence_histogram.png), and [`figures/04_per_class_error.png`](../figures/04_per_class_error.png).

![Reliability curves](../figures/04_reliability_curves.png)

## 9. Grad-CAM examples

I used Grad-CAM to see which parts of a test patch pushed the stronger CNN toward its predicted class. I took the last convolution feature map (128 maps of size 7 × 7), weighted each map by how strongly the predicted-class score depended on it, kept positive values, stretched the 7 × 7 result to 28 × 28, and overlaid it on the patch. Red areas pushed the predicted class score up the most. The code is [`src/gradcam_examples.py`](../src/gradcam_examples.py), the saved examples are [`reports/gradcam_examples.json`](gradcam_examples.json), and the figure is [`figures/05_gradcam_examples.png`](../figures/05_gradcam_examples.png).

![Grad-CAM examples](../figures/05_gradcam_examples.png)

**How I picked them:** these are not a random sample. For the five correct examples I took the most confident correctly classified test image from five classes (`adipose`, `background`, `debris`, `lymphocytes`, `colorectal adenocarcinoma epithelium`). For the five wrong examples I took the most confident test image for five common mistake pairs: `mucus → background`, `mucus → adipose`, `normal colon mucosa → colorectal adenocarcinoma epithelium`, `cancer-associated stroma → smooth muscle`, and `debris → cancer-associated stroma`. All five correct examples had confidence 100.0%; the wrong ones had confidence 100.0%, 99.9%, 99.8%, 98.1%, and 87.0%.

What the examples show:

- **The heat maps are coarse and cover a lot of the patch.** The 7 × 7 map stretched to 28 × 28 is blurry, and on average **69.8%** of pixels are above half of the maximum heat value (72.2% for the correct examples, 67.4% for the wrong ones). Grad-CAM shows roughly where the model looked, not exactly which feature it used.
- **When a patch has clear structure, the hot area often sits on something sensible.** In the correct `adipose` example, the strongest red is on the pink tissue and the dark strand in the lower middle. For `background`, the hot area is centered on the dark blob. For `lymphocytes`, the hot patches cover the dense purple dots (the nuclei). For `colorectal adenocarcinoma epithelium`, the hot area sits on the purple gland-like tissue rather than the white gaps.
- **For `debris` the map is mostly one big blob.** The patch is almost uniform purple, and the heat map just highlights a large rounded area in the middle. There is no clear object to point to.
- **The wrong examples look a lot like the correct ones.** For `normal colon mucosa` predicted as `colorectal adenocarcinoma epithelium`, the hot area sits on the gland-like ring structure, so both classes may share gland shapes. For `mucus` predicted as `background` or `adipose`, the hot area sits on the pale, mostly empty-looking parts of the patch. For `cancer-associated stroma` predicted as `smooth muscle`, the map is diffuse over the pink tissue. For `debris` predicted as `cancer-associated stroma`, it covers the speckled dots on the right half.

These are ten hand-picked, very confident examples, so they cannot tell me how often the model looks at the right thing. Grad-CAM only shows where the predicted-class score was sensitive; a red area on a gland does not mean the model understands glands. See [`notebooks/05_gradcam.ipynb`](../notebooks/05_gradcam.ipynb).

## 10. Robustness findings

I tested how the stronger CNN handles test images that are blurry, noisy, brighter or darker, or have different contrast. I did not train anything new. I loaded the same checkpoint (best epoch 2, `models/stronger_cnn.pt`) and scored it on the clean test set and on corrupted copies of the same 7,180 test images. Each corruption was applied to the raw image before the normal scaling to 0–1, and pixel values were clipped to the valid range. The code is [`src/robustness.py`](../src/robustness.py), the saved numbers are [`reports/robustness_metrics.json`](robustness_metrics.json), the figure is [`figures/06_robustness.png`](../figures/06_robustness.png), and the notebook is [`notebooks/06_robustness.ipynb`](../notebooks/06_robustness.ipynb).

The clean row matches the stronger-model test numbers exactly (accuracy 74.42%, macro F1 0.6940; difference 0.0 on both). Every corrupted condition is compared with that clean row.

| Condition | Accuracy | Macro F1 | Mean confidence | Accuracy vs clean | Macro F1 vs clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean test set | 74.4% | 0.694 | 85.6% | — | — |
| Gaussian blur, radius 0.5 px | 56.7% | 0.447 | 86.6% | −17.7 pts | −0.247 |
| Gaussian blur, radius 1.0 px | 40.5% | 0.285 | 87.4% | −34.0 pts | −0.409 |
| Gaussian blur, radius 2.0 px | 29.1% | 0.193 | 92.7% | −45.4 pts | −0.501 |
| Gaussian noise, std 0.02 | 60.0% | 0.554 | 74.6% | −14.4 pts | −0.140 |
| Gaussian noise, std 0.05 | 12.2% | 0.090 | 67.9% | −62.2 pts | −0.604 |
| Gaussian noise, std 0.10 | 8.4% | 0.029 | 78.0% | −66.0 pts | −0.665 |
| Brightness ×0.5 (darker) | 32.9% | 0.191 | 83.3% | −41.5 pts | −0.503 |
| Brightness ×0.75 (darker) | 40.9% | 0.269 | 89.9% | −33.5 pts | −0.425 |
| Brightness ×0.9 (darker) | 60.4% | 0.488 | 88.4% | −14.0 pts | −0.206 |
| Brightness ×1.1 (brighter) | 37.7% | 0.312 | 77.4% | −36.7 pts | −0.382 |
| Brightness ×1.25 (brighter) | 19.6% | 0.127 | 79.6% | −54.8 pts | −0.567 |
| Brightness ×1.5 (brighter) | 14.3% | 0.093 | 77.0% | −60.1 pts | −0.601 |
| Contrast ×0.5 (lower) | 29.2% | 0.124 | 86.2% | −45.2 pts | −0.570 |
| Contrast ×0.75 (lower) | 52.0% | 0.415 | 84.7% | −22.5 pts | −0.279 |
| Contrast ×0.9 (lower) | 65.3% | 0.558 | 88.0% | −9.1 pts | −0.136 |
| Contrast ×1.1 (higher) | 66.5% | 0.618 | 81.7% | −7.9 pts | −0.076 |
| Contrast ×1.25 (higher) | 45.4% | 0.407 | 85.2% | −29.0 pts | −0.287 |
| Contrast ×1.5 (higher) | 24.5% | 0.214 | 82.9% | −50.0 pts | −0.480 |

![Robustness summary](../figures/06_robustness.png)

What the table shows:

- **Every one of the 18 corrupted conditions was worse than clean on both accuracy and macro F1.** The mildest change in each group (blur radius 0.5, noise std 0.02, brightness ×0.9, contrast ×1.1) cost about 8 to 18 accuracy points and 0.08 to 0.25 macro F1. The best corrupted condition was contrast ×1.1, still 7.9 accuracy points and 0.076 macro F1 below clean.
- **Gaussian noise was the worst.** Accuracy was 60.0% at std 0.02 (about 5 grey levels out of 255), then collapsed to 12.2% at std 0.05 and 8.4% at std 0.10, with macro F1 0.090 and 0.029. At std 0.05 the accuracy is only slightly above the 11.1% random-guessing level and the macro F1 is already below the 0.111 chance level; at std 0.10 both are clearly below chance. Repeating the noise levels with three other random seeds (0, 1, 123) gave almost identical numbers: 59.4–60.0% at std 0.02, 12.1–12.3% at std 0.05, and 8.4% at std 0.10, with macro F1 changing by less than 0.01. So this is not one unlucky draw.
- **Blur removes small structures.** Accuracy fell from 74.4% to 56.7% at radius 0.5, 40.5% at radius 1.0, and 29.1% at radius 2.0; macro F1 fell 0.694 → 0.447 → 0.285 → 0.193. At radius 0.5 the `lymphocytes` F1 fell from 0.934 to 0.022, so the model almost stopped seeing lymphocytes. At radius 1.0 it predicted `background` for 58.0% of all patches, and at radius 2.0 for 78.0%.
- **Brightness hurts in both directions, but brighter is worse.** Darker images gave 60.4% (×0.9), 40.9% (×0.75), and 32.9% (×0.5). Brighter images gave 37.7% (×1.1), 19.6% (×1.25), and 14.3% (×1.5). A 10% brightening was much worse than a 10% darkening (37.7% vs 60.4%).
- **Contrast also hurts in both directions.** Lower contrast gave 65.3% (×0.9), 52.0% (×0.75), and 29.2% (×0.5). Higher contrast gave 66.5% (×1.1), 45.4% (×1.25), and 24.5% (×1.5).
- **The model stayed confident while it was wrong.** Mean confidence stayed between 67.9% and 92.7% in every condition while accuracy ranged from 8.4% to 74.4%. The overconfidence gap was 11.2 points on clean test; on 12 of the 18 corrupted copies it was about 40 to 70 points. With blur radius 2.0 the model was 92.7% confident with 29.1% accuracy; with noise std 0.10 it was 78.0% confident with 8.4% accuracy.
- **Predictions collapsed into a few "easy" classes.** On clean test the predictions are spread out (22.9% `adipose`, 22.4% `colorectal adenocarcinoma epithelium`, 18.7% `background`, 8.9% `lymphocytes`, 8.7% `smooth muscle`, 6.2% `debris`, 5.2% `mucus`, 3.7% `cancer-associated stroma`, 3.2% `normal colon mucosa`). Under corruption, blur pushed patches into `background` and `adipose`; noise pushed 93.2% into `debris` or `smooth muscle` at std 0.05 and 98.9% at std 0.10; darker and lower-contrast images went to `adipose` and `background` (96.1% together for contrast ×0.5); brighter images went to `debris` and `smooth muscle` (45.9% and 32.4% at brightness ×1.5). Classes like `lymphocytes`, `normal colon mucosa`, `colorectal adenocarcinoma epithelium`, `mucus`, and `cancer-associated stroma` were often abandoned completely (F1 = 0), which is why macro F1 usually fell more than accuracy.

I only tested one trained model and a few simple synthetic changes, one at a time. I did not test hue or stain color shifts yet (the "color" changes here are brightness and contrast only), and I did not retrain with corrupted images. So this shows how fragile the current model is, not how to fix it.

## 11. What went wrong or was mixed

This project did not end with one model that is clearly better than the rest. The honest summary is a list of mixed results:

1. **Augmentation was mixed.** Validation accuracy (70.9% → 72.1%), validation macro F1 (0.697 → 0.712), and test macro F1 (0.671 → 0.681) improved, and 7 of 9 classes got better. But test accuracy fell (74.6% → 73.5%), `adipose` and `smooth muscle` got worse, and one seed is not enough to call it a win.
2. **The stronger model looked great on validation and only okay on test.** Validation accuracy jumped to 84.5% and validation macro F1 to 0.833, but test accuracy was 74.4% (0.2 points below the tiny baseline) and test macro F1 was 0.694. The validation-to-test gap is 10.1 points. Validation also bounced around after epoch 2 (56.4% at epoch 3, 81.4% at epoch 4, 63.2% at epoch 5) while training accuracy kept rising to 91.7%, which looks like overfitting and possibly unstable BatchNorm statistics.
3. **The stronger model traded one weak class for another.** It fixed a lot of `debris` (F1 0.208 → 0.639) and `smooth muscle` (0.557 → 0.790), but `mucus` collapsed from 0.893 in the augmented run to 0.393, and `background` and `normal colon mucosa` also dropped. A higher macro F1 does not mean every class got better.
4. **Calibration looked fine on validation and was wrong on test.** Validation ECE was 0.015, but test ECE was 0.113, with an 11-point overconfidence gap. High-confidence predictions were wrong 2.6% of the time on validation and 12.2% of the time on test. I did not try temperature scaling, so I only measured the problem; I did not fix it.
5. **Grad-CAM was too coarse and too hand-picked to prove much.** The 7 × 7 heat maps covered about 70% of each patch, and the ten examples were chosen as the most confident of their type, not at random. They are useful pictures for a presentation, but they do not prove why `mucus` or `normal colon mucosa` fail.
6. **The model is fragile.** All 18 corrupted conditions were worse than clean, even a 10% brightening (37.7% accuracy) or a 0.5-pixel blur (56.7%). Noise at std 0.05 or 0.10 pushed accuracy to 12.2% or 8.4%, and the model stayed 67.9–92.7% confident while doing so. The failures are not random: predictions pile up in `adipose`, `background`, `debris`, and `smooth muscle`, and several classes are abandoned completely.
7. **Some things are still missing.** I did not compute AUROC (it is on the roadmap but not done), did not try temperature scaling, did not test hue or stain shifts, and did not repeat the training runs with more seeds. I only checked calibration, Grad-CAM, and robustness for the stronger CNN, not for the baseline or augmented models.

## 12. Limitations

- **One seed, one split.** Every training run used seed 42 and one train/validation/test split. Small differences (like 74.6% vs 74.4% test accuracy) are within the noise of a single run. I cannot claim one model is truly better without repeating the runs with several seeds.
- **Small images and small from-scratch models.** The patches are only 28 × 28, so fine detail is lost. I trained small CNNs from scratch for 5 epochs on CPU, with no pretrained weights, no class weights, no learning-rate schedule, and no hyperparameter search. A pretrained model or longer training would probably do better.
- **The test set is shifted and uneven.** It comes from a different clinical center and has a different class balance from training. Some test classes are small (`debris` 339 images, `cancer-associated stroma` 421), so per-class scores on those classes are less stable. Overall accuracy is dominated by the larger test classes.
- **The validation set is not a fair preview of test.** Validation matches the training distribution, which is why validation scores are so much higher than test scores for the stronger model. The validation calibration numbers may also look a little better than they would on a fresh validation set because I picked the checkpoint with the best validation accuracy.
- **Calibration is only for one model and one binning choice.** ECE depends on the number and width of the bins; I checked 10, 15, and 20 bins and got about 0.113 on test each time, but I did not try other calibration metrics like adaptive binning or per-class calibration.
- **Grad-CAM is a rough, hand-picked illustration.** Ten examples chosen as the most confident of their type cannot estimate average behaviour. The heat maps are coarse, and Grad-CAM only shows sensitivity for the predicted class, not whether the model understands the tissue.
- **Robustness tests are synthetic and narrow.** I changed one thing at a time at a few fixed levels, only for the stronger CNN, and only on the test set. Real scanner or stain differences can change colour (hue), sharpness, and brightness together. I did not test hue or stain shifts, did not retrain on corrupted images, and did not compare the baseline or augmented models on the same corruptions. The noise results use random draws, though four seeds gave very stable numbers.
- **This is a classroom-style project, not a clinical tool.** PathMNIST is a benchmark dataset. Good numbers on it do not mean a model would work in a hospital, and the dataset may have biases from how the images were collected. I still need to check the PathMNIST license and citation before sharing any images or derived figures.

## 13. Next steps

1. **Repeat the training runs with several seeds** (for example, 3–5 seeds for each of the baseline, augmented, and stronger models) and report the mean and spread, not a single number. Choose the checkpoint on validation only.
2. **Stabilise the stronger model.** Try early stopping, a learning-rate schedule, weight decay, or slightly different dropout/BatchNorm settings to stop the validation accuracy from collapsing after epoch 2. Save and compare the best checkpoint on both validation and test.
3. **Help the weak classes.** Try class weights or a loss that focuses on hard examples for `mucus`, `normal colon mucosa`, and `cancer-associated stroma`, and look at more misclassified patches from those classes.
4. **Finish the calibration work.** Compute AUROC (macro one-vs-rest and per class) from the saved probabilities, then try temperature scaling: fit one temperature on validation, apply it to test, and check whether test ECE and Brier score drop. Also check per-class calibration.
5. **Train with corruptions and compare fairly.** Add random blur, noise, brightness, and contrast changes to training, then re-run the same 18 robustness tests. Compare the baseline, augmented, and stronger models on the same corruptions to see whether the bigger model is more or less fragile.
6. **Test real colour shifts.** Try hue shifts and stain-like colour changes, and consider standardising each patch's brightness and contrast (or stain normalisation) before the model sees it.
7. **Try a pretrained model.** Compare against a standard pretrained CNN or a MedMNIST baseline to see how far a small from-scratch CNN is from the usual starting point.
8. **Improve the explanations.** Average Grad-CAM maps over many test patches per class instead of ten hand-picked examples, and compare the map for the predicted class with the map for the true class on wrong examples.
9. **If this ever goes further toward real use:** test on an external set from another lab or scanner, add a way for the model to say "I am not sure" or abstain, and get pathologist feedback on the error cases. Until then, treat it as a learning project, not a diagnostic tool.

## 14. Where everything lives

| What | Where |
| --- | --- |
| Main README and progress | [`../README.md`](../README.md) |
| Roadmap | [`../ROADMAP.md`](../ROADMAP.md) |
| Data notes | [`../data/README.md`](../data/README.md) |
| Notebooks (01–06) | [`../notebooks/`](../notebooks/) |
| Figures (01–06) | [`../figures/`](../figures/) |
| Saved metrics | [`baseline_metrics.json`](baseline_metrics.json), [`augmented_metrics.json`](augmented_metrics.json), [`stronger_metrics.json`](stronger_metrics.json), [`robustness_metrics.json`](robustness_metrics.json), [`gradcam_examples.json`](gradcam_examples.json) |
| Confusion matrices (CSV) | [`baseline_test_confusion_matrix.csv`](baseline_test_confusion_matrix.csv), [`baseline_val_confusion_matrix.csv`](baseline_val_confusion_matrix.csv), [`augmented_test_confusion_matrix.csv`](augmented_test_confusion_matrix.csv), [`stronger_test_confusion_matrix.csv`](stronger_test_confusion_matrix.csv) |
| Saved probabilities (stronger CNN) | [`stronger_predictions.npz`](stronger_predictions.npz) |
| Training and analysis code | [`../src/`](../src/) |
| Download script | [`../scripts/download_pathmnist.py`](../scripts/download_pathmnist.py) |

## 15. One-sentence takeaway

A small CNN can get about three quarters of PathMNIST test patches right, but its high validation score and high confidence are not trustworthy on a different clinical center's images or on blurry, noisy, or brightness- and contrast-shifted patches; per-class metrics and calibration tests told me much more than overall accuracy did.
