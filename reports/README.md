# Reports

This directory holds the saved metrics and confusion matrices from each run, plus the final write-ups:

- [`final_report.md`](final_report.md) - the full project report: question, data, all results, calibration, Grad-CAM, robustness, limitations, and next steps
- [`walkthrough_script.md`](walkthrough_script.md) - a short plain-language script for presenting the project and its figures
- `baseline_metrics.json`, `augmented_metrics.json`, `stronger_metrics.json`, `robustness_metrics.json`, `gradcam_examples.json` - the saved results referenced by the report and notebooks
- `stronger_predictions.npz` - saved validation and test probabilities and labels for the stronger CNN, used by notebook 04
- `*_confusion_matrix.csv` - saved test (and baseline validation) confusion matrices

Reports should state the question, data, methods, results, limitations, and personal contribution.
