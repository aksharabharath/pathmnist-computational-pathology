# Data

The data comes from **PathMNIST**, which is part of the MedMNIST collection.

- Dataset page and documentation: https://medmnist.com/
- MedMNIST code and documentation: https://github.com/MedMNIST/MedMNIST
- File used here: `pathmnist.npz` (205 MB)
- Official download link: https://zenodo.org/records/10519652/files/pathmnist.npz
- MD5: `a8b06965200029087d5bd730944a56c1`

The raw file is not stored in this repository. Run `python scripts/download_pathmnist.py` from the project root. The script puts the file in `data/raw/` and checks its MD5 hash.

## License and terms

- The MedMNIST datasets are released under the Creative Commons Attribution 4.0 International license (CC BY 4.0), except DermaMNIST, which is CC BY-NC 4.0. PathMNIST is one of the CC BY 4.0 datasets. License summary: https://creativecommons.org/licenses/by/4.0/
- The MedMNIST code is under the Apache-2.0 license. The dataset terms and citation instructions are in the MedMNIST repository and at https://medmnist.com/.
- PathMNIST was built from the NCT-CRC-HE-100K and CRC-VAL-HE-7K colorectal histology datasets from Kather et al. If you reuse the images, cite the MedMNIST papers and the original data papers below, and give credit as required by CC BY 4.0.
- The MedMNIST documentation says the datasets are for research and education only, not for clinical use.
- The code in this repository is licensed under the MIT License (see [`../LICENSE`](../LICENSE)). That license does not cover the dataset. The PathMNIST/MedMNIST data, and any images or figures made from it, remain subject to the MedMNIST/PathMNIST terms (CC BY 4.0).

## Citation

If you use PathMNIST or this project, please cite:

- Yang, J., Shi, R., Wei, D. et al. "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification." Scientific Data 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
- Yang, J., Shi, R., Ni, B. "MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis." IEEE International Symposium on Biomedical Imaging (ISBI), 2021, pp. 191-195.
- Kather, J.N. et al. "Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study." PLOS Medicine 16(1): e1002730 (2019). https://doi.org/10.1371/journal.pmed.1002730
- Kather, J.N., Halama, N., Marx, A. "100,000 histological images of human colorectal cancer and healthy tissue." Zenodo (2018). https://doi.org/10.5281/zenodo.1214456
