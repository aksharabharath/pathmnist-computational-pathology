# PathMNIST Project: Walkthrough Script

This is a short script I can use when presenting the project. It follows the same order as [`final_report.md`](final_report.md). The result numbers below match [`final_report.md`](final_report.md) and the saved files in this `reports/` folder.

## Opening

Hi, I am Akshara. For my first computational-pathology project, I wanted to answer one question: can a small CNN classify 28 x 28 colorectal histology patches into the nine PathMNIST classes, and where does it make mistakes? I also wanted to see what happens when the test images are blurry, noisy, brighter, darker, or have different contrast.

## 1. The data and the test-set shift

PathMNIST is part of MedMNIST. It has 89,996 training images, 10,004 validation images, and 7,180 test images. Each image is a small 28 x 28 RGB patch.

The first thing I noticed is that the test set has a different class mix from training. For example, `debris` is 11.5% of training but only 4.7% of test, while `adipose` is 10.4% of training and 18.6% of test. The MedMNIST description says the test set comes from a different clinical center, so this is not a random split. That is why I report per-class results and macro F1 as well as overall accuracy.

Show [`01_class_distribution.png`](../figures/01_class_distribution.png).

## 2. What I trained

I trained three small CNNs from scratch on a CPU. All three used the same preprocessing, Adam with learning rate 0.001, batch size 128, seed 42, and 5 epochs. I saved the epoch with the best validation accuracy.

- **Baseline:** a three-layer SmallCNN with 16, 32, and 64 channels and 24,169 trainable parameters. No augmentation.
- **Augmented:** the same SmallCNN, with random horizontal flips, vertical flips, and 90-degree rotations during training.
- **Stronger:** 32, 64, and 128 channels, BatchNorm after each convolution, and dropout 0.3 before the classifier. It has 94,857 trainable parameters and used the same flips and rotations.

The main results are:

| Run | Best epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4 | 70.9% | 0.697 | 74.6% | 0.671 |
| Augmented | 5 | 72.1% | 0.712 | 73.5% | 0.681 |
| Stronger | 2 | 84.5% | 0.833 | 74.4% | 0.694 |

## 3. Baseline result

Show [`02_training_curves.png`](../figures/02_training_curves.png), [`02_per_class_f1.png`](../figures/02_per_class_f1.png), and [`02_test_confusion_matrix.png`](../figures/02_test_confusion_matrix.png).

The baseline reached 70.9% validation accuracy at epoch 4 and 74.6% test accuracy. But its test macro F1 was only 0.671, lower than its validation macro F1 of 0.697. The weakest test class was `debris` (F1 0.208), followed by `cancer-associated stroma` (0.413). Overall accuracy was hiding weak classes.

## 4. Augmentation result

Show [`03_baseline_vs_augmented_curves.png`](../figures/03_baseline_vs_augmented_curves.png) and [`03_per_class_f1_comparison.png`](../figures/03_per_class_f1_comparison.png).

Augmentation was mixed. Validation accuracy rose from 70.9% to 72.1%, validation macro F1 from 0.697 to 0.712, and test macro F1 from 0.671 to 0.681. Seven of the nine test classes improved. But test accuracy fell from 74.6% to 73.5%, and `adipose` and `smooth muscle` got worse. The augmented model predicted `smooth muscle` for 377 adipose test images, compared with 92 for the baseline. With one seed, I cannot call this a clear win.

## 5. Stronger model result

The stronger model jumped to 84.5% validation accuracy and 0.833 validation macro F1, but on test it got 74.4% accuracy and 0.694 macro F1. Its test accuracy was 0.2 points below the tiny baseline, although its test macro F1 was the best of the three runs. It did much better on `debris` (0.639) and `smooth muscle` (0.790), but `mucus` fell from 0.893 in the augmented run to 0.393. Validation also became unstable after epoch 2: accuracy fell to 56.4% at epoch 3 and 63.2% at epoch 5 even though training accuracy kept rising. I kept the epoch 2 checkpoint.

## 6. Calibration and error analysis

Show [`04_reliability_curves.png`](../figures/04_reliability_curves.png), [`04_confidence_histogram.png`](../figures/04_confidence_histogram.png), and [`04_per_class_error.png`](../figures/04_per_class_error.png).

Calibration asks whether the model's confidence is honest. I used the saved probabilities from the stronger CNN and put them into 15 confidence bins. ECE measures the average gap between confidence and accuracy, and the Brier score measures squared probability error; lower is better for both.

- **Validation:** accuracy 84.5%, mean confidence 85.7%, ECE 0.015, Brier score 0.223.
- **Test:** accuracy 74.4%, mean confidence 85.6%, ECE 0.113, Brier score 0.396.

So the model looked well calibrated on validation but was overconfident by about 11 points on test. About 60% of predictions had confidence of at least 0.9 in both splits, but high-confidence predictions were wrong 2.6% of the time on validation and 12.2% of the time on test.

The errors were concentrated in three classes: `mucus` (73.2% error rate), `normal colon mucosa` (69.2%), and `cancer-associated stroma` (55.3%). Together they made up 82% of all test errors. For true `mucus` images on test, mean confidence was 0.787 but recall was only 0.268.

## 7. Grad-CAM examples

Show [`05_gradcam_examples.png`](../figures/05_gradcam_examples.png).

Grad-CAM highlights which parts of a patch pushed the model toward its predicted class. I picked five correct and five wrong examples on purpose: the most confident ones of their type, not a random sample. The wrong examples had confidence from 87.0% to 100.0%.

The heat maps come from a 128 x 7 x 7 feature map stretched to 28 x 28. On average 69.8% of pixels were above half of the maximum heat value, so the maps are coarse and cover a lot of each patch. They are useful pictures, but ten hand-picked examples cannot prove why the model fails.

## 8. Robustness tests

Show [`06_robustness.png`](../figures/06_robustness.png).

I loaded the same stronger CNN checkpoint and tested the same 7,180 test images under 18 corrupted conditions. The clean row matched the stronger-model test result exactly: 74.4% accuracy and 0.694 macro F1. Every corrupted condition was worse than clean on both accuracy and macro F1.

- **Gaussian blur:** accuracy fell to 56.7% at radius 0.5, 40.5% at radius 1.0, and 29.1% at radius 2.0. Macro F1 fell to 0.447, 0.285, and 0.193.
- **Gaussian noise:** accuracy was 60.0% at std 0.02, then collapsed to 12.2% at std 0.05 and 8.4% at std 0.10. Macro F1 fell to 0.090 and 0.029 at the two stronger noise levels. Three other random seeds gave almost the same numbers.
- **Brightness:** darker images gave 60.4%, 40.9%, and 32.9% accuracy at factors 0.9, 0.75, and 0.5. Brighter images were worse: 37.7%, 19.6%, and 14.3% at 1.1, 1.25, and 1.5.
- **Contrast:** lower contrast gave 65.3%, 52.0%, and 29.2% at factors 0.9, 0.75, and 0.5. Higher contrast gave 66.5%, 45.4%, and 24.5% at 1.1, 1.25, and 1.5. The best corrupted result was contrast x1.1 at 66.5%, still 7.9 accuracy points below clean.

The model stayed confident while it was wrong: mean confidence stayed between 67.9% and 92.7% across the conditions. With blur radius 2.0 it was 92.7% confident with 29.1% accuracy. Predictions also bunched into a few classes: `background` and `adipose` for blurry or washed-out images, and `debris` and `smooth muscle` for noisy or brighter images.

## 9. Limitations and next steps

I used one seed and one split, small models trained for 5 epochs, ten hand-picked Grad-CAM examples, and simple synthetic corruptions tested one at a time. I only ran calibration, Grad-CAM, and robustness for the stronger CNN.

I did not compute AUROC, try temperature scaling, test hue or stain shifts, or repeat the training runs with more seeds. Next I would repeat the runs with several seeds, stabilise the stronger model, help the weak classes, finish the calibration work with AUROC and temperature scaling, and train with corruptions so I can compare all three models on the same tests.

## Closing

My main finding is that accuracy alone would have fooled me. The stronger model looked great on validation and very confident on test, but its test accuracy was only 74.4%, its test ECE was 0.113, and every corrupted condition hurt it. Per-class metrics, calibration, and robustness tests gave a much more honest picture than overall accuracy did.
