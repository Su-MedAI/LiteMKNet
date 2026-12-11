# LiteMKNet

Official implementation of **LiteMKNet** for medical image segmentation.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-orange)
![License](https://img.shields.io/badge/License-MIT-green)
## Overview

LiteMKNet is a lightweight encoder-decoder network for medical image segmentation that integrates convolutional feature extraction, Mamba-based global modeling, and Kolmogorov-Arnold Network (KAN)-based feature refinement.

This repository provides the official implementation of LiteMKNet, including model architecture, data preprocessing, training and testing scripts, and trained model weights on the ISIC 2017 and ISIC 2018 datasets.

## Network Architecture

<p align="center">
  <img src="assets/fig2.png" width="95%">
</p>

<p align="center">
  <em>Figure 2. Overall architecture of LiteMKNet.</em>
</p>

## Main Components

- **PLGM:** Combines local convolutional feature extraction with bidirectional Mamba modeling along horizontal and vertical serpentine scan paths.

- **BRM:** Adaptively recalibrates the contributions of four feature branches using feature magnitude and energy statistics.

- **AE-KAN:** Enhances multi-level skip features through spatial attention and KAN-based channel recalibration, incorporating SAB and KSE.

## Repository Structure

```text
LiteMKNet/
├── assets/
│   ├── fig1.png
│   ├── fig2.jpg
│   └── fig3.png
├── configs/
│   └── config_setting.py
├── dataprepare/
│   ├── prepare_ISIC2017.py
│   └── prepare_ISIC2018.py
├── models/
│   └── LiteMKNet.py
├── results/
│   ├── ISIC2017/
│   └── ISIC2018/
├── engine.py
├── loader.py
├── train.py
├── test.py
├── utils.py
├── requirements.txt
├── LICENSE
└── README.md
```
## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Su-MedAI/LiteMKNet.git
cd LiteMKNet
```

### 2. Create a virtual environment

```bash
conda create -n litemknet python=3.9 -y
conda activate litemknet
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```


## Dataset Preparation

The experiments are conducted on two publicly
available skin lesion segmentation datasets:

- [ISIC 2017](https://challenge.isic-archive.com/data/)
- [ISIC 2018](https://challenge.isic-archive.com/data/)

### Data Preprocessing

Download and extract the original datasets.
Run the corresponding preprocessing script
from the repository root:

```bash
# ISIC 2017
python dataprepare/prepare_ISIC2017.py

# ISIC 2018
python dataprepare/prepare_ISIC2018.py
```

### Start Training

```bash
python train.py
```

The training logs, model checkpoints, and
segmentation results are saved in the
corresponding experiment directory under `results/`.

The best model is selected according to
the validation loss.

## Pretrained Weights

The trained model weights are available below.

| Dataset | Model Weights |
| :--- | :---: |
| ISIC 2017  | [Download](results/ISIC2017/checkpoints/best-epoch121-loss0.2106.pth) |
| ISIC 2018  | [Download](results/ISIC2018/checkpoints/best-epoch79-loss0.3267.pth) |

## Testing
Run the following command for evaluation:

```bash
python test.py
```

### Evaluation Metrics

- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU)
- Accuracy (ACC)
- Sensitivity (SE)
- Specificity (SP)

The predicted segmentation masks and
visualization results are saved in the
corresponding output directory.

### Qualitative Results

<p align="center">
  <img src="assets/fig3.png" width="100%">
</p>

<p align="center">
  <em>Qualitative segmentation results of LiteMKNet.</em>
</p>

## Acknowledgements

We gratefully acknowledge the authors of Mamba,
PyTorch, and the ISIC Challenge for their valuable
open-source contributions and publicly available datasets.

## License

This project is licensed under the
[MIT License](LICENSE).

Third-party software and datasets are subject to
their respective licenses and terms of use.







