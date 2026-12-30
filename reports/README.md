# Reports

This folder holds the saved metrics and confusion matrices from each run, plus my final report:

- [`final_report.md`](final_report.md) - my full project report: the question, data, results, calibration, Grad-CAM, robustness, limitations, and next steps
- `baseline_metrics.json`, `augmented_metrics.json`, `stronger_metrics.json`, `robustness_metrics.json`, `gradcam_examples.json` - the saved results used by the report and notebooks
- `stronger_predictions.npz` - saved validation and test probabilities and labels for the larger CNN (called "stronger" in the file name), used by notebook 04
- `*_confusion_matrix.csv` - saved test (and baseline validation) confusion matrices

The numbers in the report and README come from these files.
