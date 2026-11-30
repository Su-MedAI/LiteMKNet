LiteMKNet
Official implementation of LiteMKNet for medical image segmentation.
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-green)
Overview
LiteMKNet is a lightweight encoder–decoder network for medical image segmentation that combines convolutional feature extraction, Mamba-based sequence modeling, and Kolmogorov–Arnold Network (KAN)-based feature refinement. The implementation includes four-branch local and global feature modeling (PLGM), branch reweighting (BRM), and spatial and channel refinement of multi-level skip features (AEKAN, including SAB and KSE).
This repository provides the model implementation, dataset preparation scripts, training and evaluation code, and trained checkpoints for ISIC 2017 and ISIC 2018.
Network Architecture
<p align="center">
  <img src="assets/fig1.png" width="100%" alt="Overall architecture of LiteMKNet">
</p>
<p align="center"><em>Figure 1. Overall architecture of LiteMKNet.</em></p>
Additional figures: Figure 2 · Figure 3.
The main components are implemented in `models/LiteMKNet.py`:
PLGM: combines depthwise convolutions with shared bidirectional Mamba processing along horizontal and vertical serpentine scan paths.
BRM: adaptively recalibrates four feature branches using magnitude and energy statistics.
AEKAN: refines multi-level skip features using shared spatial attention (SAB) and KAN-based channel recalibration (KSE).
Repository Structure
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
│   ├── ISIC2017/checkpoints/
│   └── ISIC2018/checkpoints/
├── engine.py
├── loader.py
├── train.py
├── test.py
├── utils.py
├── requirements.txt
├── LICENSE
└── README.md
```
Installation
Clone the repository and create a dedicated Python environment:
```bash
git clone https://github.com/Su-MedAI/LiteMKNet.git
cd LiteMKNet
conda create -n litemknet python=3.9 -y
conda activate litemknet
```
Python 3.9 is a suggested environment. The training and testing scripts use CUDA and are intended for an NVIDIA GPU. Install a CUDA-compatible PyTorch build and the remaining dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```
Key dependency versions specified in the repository:
Package	Version
PyTorch	2.6.0
torchvision	0.21.0
mamba-ssm	2.2.4
causal-conv1d	1.5.0.post8
timm	0.4.12
NumPy	1.24.3
SciPy	1.10.1
The Mamba and causal-conv1d extensions may require compatible CUDA/PyTorch builds or compilation. Refer to the Mamba project for installation guidance. The preprocessing scripts use legacy SciPy image functions and need separate handling as described below.
Dataset Preparation
Download the skin lesion segmentation datasets (Task 1) from the ISIC Challenge data portal:
Dataset	Training	Validation	Testing
ISIC 2017	1,250	150	600
ISIC 2018	1,815	259	520
These are the custom splits implemented in the provided preprocessing scripts, not the official challenge splits. The scripts split the images according to the order returned by `glob.glob`; use the same sample ordering or saved split arrays as the original experiments for exact reproduction.
The scripts resize images and masks to 256 × 256 and save NumPy arrays. Raw images are not included in this repository. Follow the original dataset terms of use.
Preprocessing
Run the preparation scripts from the repository root. For example, arrange the extracted ISIC 2017 files as follows (for ISIC 2018, use the corresponding 2018 names):
```text
ISIC2017/
├── ISIC2017_Task1-2_Training_Input/
└── ISIC2017_Task1_Training_GroundTruth/
```
Compatibility note: `prepare_ISIC2017.py` and `prepare_ISIC2018.py` call `scipy.misc.imread` and `scipy.misc.imresize`, which are not available in SciPy 1.10.1. Use a separate legacy preprocessing environment with SciPy 1.2.1 and a compatible Python/NumPy/Pillow stack, or adapt the scripts to a modern image library while preserving the original preprocessing and split protocol. Do not downgrade SciPy in the main training environment.
Run one dataset at a time:
```bash
python dataprepare/prepare_ISIC2017.py
# OR
python dataprepare/prepare_ISIC2018.py
```
Move the six generated `.npy` files from the current working directory into the matching dataset folder before preparing another dataset, since the scripts use the same output filenames.
The training and testing loader expects the following layout:
```text
data/
├── ISIC2017/
│   ├── data_train.npy
│   ├── mask_train.npy
│   ├── data_val.npy
│   ├── mask_val.npy
│   ├── data_test.npy
│   └── mask_test.npy
└── ISIC2018/
    ├── data_train.npy
    ├── mask_train.npy
    ├── data_val.npy
    ├── mask_val.npy
    ├── data_test.npy
    └── mask_test.npy
```
The loader expects RGB image arrays with shape `(N, H, W, 3)` and mask arrays with shape `(N, H, W)`. Images are scaled by 255 and masks are binarized using a threshold of zero.
Training
Before running the current source code, check that the model filename and class names are consistent (Python imports are case-sensitive on Linux). The model file is `models/LiteMKNet.py` and the class is `LiteMkNet`. In both `train.py` and `test.py`, use:
```python
from models.LiteMKNet import LiteMkNet
```
In the constructor of `LiteMkNet` in `models/LiteMKNet.py`, use `super().__init__()` rather than `super(LiteMKNet, self).__init__()`.
Select the dataset in `configs/config_setting.py`:
```python
datasets = 'ISIC2017'  # or 'ISIC2018'
```
Check `data_path`, GPU settings and the other parameters before starting training. The default configuration is:
Parameter	Value
Input resolution	256 × 256
Input channels / output classes	3 / 1
Stage channels	[16, 32, 48, 64, 96, 128]
Batch size	8
Epochs	150
Optimizer	AdamW
Initial learning rate	1e-3
Weight decay	1e-2
Scheduler	CosineAnnealingLR (T_max=50, eta_min=1e-5)
Loss	BCE + Dice loss
Random seed	42
Prediction threshold	0.5
Start training from the repository root:
```bash
python train.py
```
Checkpoints, logs and prediction visualizations are stored in the timestamped experiment directory under `results/`. The script saves `latest.pth`, selects the best checkpoint by validation loss, and evaluates the best model on the test split after training. To resume a run, set `work_dir` to its existing directory (with a trailing slash) so the script can find `checkpoints/latest.pth`.
Evaluation and Trained Models
The following trained checkpoints are provided in the repository:
Dataset	Best checkpoint	Epoch
ISIC 2017	best-epoch121-loss0.2106.pth	121
ISIC 2018	best-epoch79-loss0.3267.pth	79
Select the matching dataset in `configs/config_setting.py`. The current `test.py` requires setting `resume_model` explicitly to the desired checkpoint. For ISIC 2017, replace the empty assignment with:
```python
resume_model = 'results/ISIC2017/checkpoints/best-epoch121-loss0.2106.pth'
```
For ISIC 2018, use:
```python
resume_model = 'results/ISIC2018/checkpoints/best-epoch79-loss0.3267.pth'
```
Then run:
```bash
python test.py
```
The evaluation script reports foreground IoU (logged as `miou`), Dice/F1, accuracy, sensitivity and specificity, calculated from the aggregated pixel-level confusion matrix. Predictions and visualizations are saved under the configured experiment output directory.
Citation
Bibliographic information will be added when it becomes available. If you use this implementation in your research, please acknowledge the LiteMKNet repository.
Acknowledgements
We acknowledge the Mamba and PyTorch projects and the ISIC Challenge organizers for their publicly available software and datasets.
License
This repository includes an MIT License. Third-party software and datasets remain subject to their respective licenses and terms of use.
Contact
For questions or feedback, please open an issue in this repository.
This implementation is intended for research use.

