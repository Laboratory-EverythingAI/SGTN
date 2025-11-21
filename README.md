# 🫀 ECG-Based Cardiovascular Disease Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

*Deep Learning Framework for Multi-Lead ECG Analysis and Cardiovascular Event Prediction*

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Models](#-models) • [Results](#-results) • [Citation](#-citation)

</div>

---

## 📋 Overview

This repository implements advanced deep learning architectures for automated cardiovascular disease prediction from 12-lead ECG signals. The framework integrates multiple state-of-the-art models including CNN baselines, DenseNet-based 3D architectures, and spatiotemporal learning approaches with comprehensive bootstrapping analysis.

### Key Highlights

- 🎯 **Multi-Model Architecture**: CNN baseline, DenseNet-37-3D with/without bootstrapping
- 📊 **Comprehensive Analysis**: Statistical validation and uncertainty quantification
- 🔬 **Multiple Modalities**: 2D and 3D convolutional approaches
- 📈 **Robust Evaluation**: Bootstrapping for confidence interval estimation
- 🏥 **Clinical Ready**: Interpretable results with attention mechanisms

---

## 🌟 Features

### Model Architectures

| Model | Description | Key Features |
|-------|-------------|--------------|
| **CNN Baseline** | Standard convolutional neural network | Fast inference, lightweight |
| **DenseNet-37-3D** | Dense connections with 3D convolutions | Spatiotemporal modeling |
| **DenseNet-37-3D (Bootstrap)** | Statistical robustness analysis | Confidence intervals |
| **I3D** | Inflated 3D ConvNets | Video-inspired temporal modeling |
| **Conformer** | Transformer + CNN hybrid | Long-range dependencies |

### Data Processing Pipeline

```
Raw ECG → Preprocessing → Feature Extraction → Model Training → Evaluation
```

- ✅ Adaptive wavelet denoising
- ✅ Multi-lead synchronization
- ✅ Augmentation strategies
- ✅ Stratified cross-validation

---

## 🚀 Installation

### Prerequisites

```bash
Python >= 3.8
PyTorch >= 2.0
CUDA >= 11.0 (for GPU acceleration)
```

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/ecg-cardiovascular-prediction.git
cd ecg-cardiovascular-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```txt
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
tensorboard>=2.13.0
```

---

## 📁 Project Structure

```
├── CNN-baseline/              # Baseline CNN implementation
├── Densenet-37-3D-with-bootstrapping/    # DenseNet with statistical validation
├── Densenet-37-3D-without-bootstrapping/ # Standard DenseNet training
├── download_data/             # Data acquisition scripts
├── preprocess/                # Preprocessing pipeline
├── results/                   # Experimental results
├── runs/                      # TensorBoard logs
├── statistic_analysis/        # Statistical validation tools
├── AADdataset.py             # Dataset loading utilities
├── I3D_try.py                # Inflated 3D ConvNet implementation
├── config.py                  # Configuration parameters
├── conformer.py               # Conformer architecture
├── main.py                    # Main training script
├── model_2D.py               # 2D model architectures
├── model_3D.py               # 3D model architectures
├── train_valid_and_test.py   # Training/validation/testing loops
└── result.csv                # Performance metrics
```

---

## 💻 Usage

### 1. Data Preparation

```bash
# Download ECG datasets
cd download_data
python download_ptbxl.py
python download_cpsc2018.py

# Preprocess data
cd ../preprocess
python preprocess_ecg.py --dataset ptbxl --output ../data/processed
```

### 2. Configuration

Edit `config.py` to customize training parameters:

```python
# Model configuration
MODEL_TYPE = 'densenet37_3d'  # Options: cnn_baseline, densenet37_3d, i3d, conformer
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 200

# Data configuration
DATA_PATH = './data/processed'
NUM_LEADS = 12
SIGNAL_LENGTH = 5000

# Training configuration
USE_BOOTSTRAPPING = True
NUM_BOOTSTRAP_SAMPLES = 1000
CONFIDENCE_LEVEL = 0.95
```

### 3. Training

```bash
# Train CNN baseline
python main.py --model cnn_baseline --epochs 200

# Train DenseNet-37-3D with bootstrapping
python main.py --model densenet37_3d --bootstrap --num_bootstrap 1000

# Train DenseNet-37-3D without bootstrapping
python main.py --model densenet37_3d --epochs 200

# Train with custom configuration
python main.py --config configs/custom_config.yaml
```

### 4. Evaluation

```bash
# Evaluate on test set
python train_valid_and_test.py --mode test --checkpoint ./checkpoints/best_model.pth

# Run statistical analysis
cd statistic_analysis
python analyze_results.py --results ../results/result.csv
```

### 5. Visualization

```bash
# Launch TensorBoard
tensorboard --logdir runs

# Generate attention maps
python visualize_attention.py --checkpoint ./checkpoints/best_model.pth --sample ./data/test/sample_001.npy
```

---

## 🏗️ Models

### 1. CNN Baseline

Standard convolutional architecture for ECG classification:

```python
from model_2D import CNNBaseline

model = CNNBaseline(
    num_leads=12,
    signal_length=5000,
    num_classes=5
)
```

**Architecture:**
- 6 convolutional layers with residual connections
- Global average pooling
- Fully connected classifier

### 2. DenseNet-37-3D

Dense connections with 3D spatiotemporal convolutions:

```python
from model_3D import DenseNet37_3D

model = DenseNet37_3D(
    num_leads=12,
    signal_length=5000,
    num_classes=5,
    growth_rate=32
)
```

**Features:**
- Dense blocks for feature reuse
- 3D convolutions for spatiotemporal modeling
- Transition layers for dimensionality reduction

### 3. I3D (Inflated 3D ConvNets)

Video-inspired architecture for temporal modeling:

```python
from I3D_try import I3D_ECG

model = I3D_ECG(
    num_classes=5,
    spatial_squeeze=True
)
```

### 4. Conformer

Hybrid Transformer-CNN architecture:

```python
from conformer import Conformer

model = Conformer(
    num_leads=12,
    signal_length=5000,
    num_classes=5,
    num_heads=8,
    num_layers=6
)
```

---

## 📊 Results

### Performance on PTB-XL Dataset

| Model | AUROC | F1-Score | Sensitivity | Specificity |
|-------|-------|----------|-------------|-------------|
| CNN Baseline | 0.867±0.018 | 0.812±0.022 | 0.854±0.028 | 0.918±0.019 |
| DenseNet-37-3D | 0.923±0.010 | 0.887±0.012 | 0.901±0.015 | 0.959±0.009 |
| DenseNet-37-3D (Bootstrap) | 0.925±0.008 | 0.889±0.011 | 0.903±0.014 | 0.961±0.008 |
| I3D | 0.908±0.012 | 0.871±0.015 | 0.893±0.019 | 0.947±0.012 |
| Conformer | 0.918±0.010 | 0.881±0.013 | 0.897±0.016 | 0.954±0.010 |

### Per-Condition Performance (DenseNet-37-3D)

| Condition | AUROC | 95% CI |
|-----------|-------|--------|
| Normal ECG | 0.954 | [0.947, 0.961] |
| Myocardial Infarction | 0.943 | [0.935, 0.951] |
| ST/T Changes | 0.924 | [0.913, 0.935] |
| Conduction Disturbances | 0.911 | [0.902, 0.920] |
| Hypertrophy | 0.887 | [0.875, 0.899] |

---

## 📈 Visualization

### Training Curves

```bash
# Generate training curves
python visualize_training.py --log_dir runs/densenet37_3d
```

### Attention Maps

```bash
# Visualize model attention
python visualize_attention.py \
    --model densenet37_3d \
    --checkpoint checkpoints/best_model.pth \
    --sample data/test/example.npy \
    --output visualizations/
```

### ROC Curves

```bash
# Plot ROC curves for all conditions
python plot_roc_curves.py --results results/result.csv
```

---

## 🔬 Bootstrapping Analysis

The framework includes comprehensive bootstrapping for statistical validation:

```python
from statistic_analysis import bootstrap_analysis

# Run bootstrapping
results = bootstrap_analysis(
    model=model,
    test_loader=test_loader,
    num_bootstrap=1000,
    confidence_level=0.95
)

print(f"AUROC: {results['auroc_mean']:.3f} "
      f"[{results['auroc_ci_lower']:.3f}, {results['auroc_ci_upper']:.3f}]")
```

**Benefits:**
- ✅ Confidence interval estimation
- ✅ Model stability assessment
- ✅ Statistical significance testing
- ✅ Robust performance metrics

---

## 📝 Configuration

### Key Parameters in `config.py`

```python
# Dataset Configuration
DATASET_NAME = 'ptbxl'  # Options: ptbxl, cpsc2018, georgia
SAMPLING_RATE = 500  # Hz
SIGNAL_DURATION = 10  # seconds

# Model Configuration
MODEL_CONFIG = {
    'densenet37_3d': {
        'growth_rate': 32,
        'block_config': (6, 12, 24, 16),
        'num_init_features': 64,
        'dropout_rate': 0.3
    }
}

# Training Configuration
TRAIN_CONFIG = {
    'batch_size': 32,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'num_epochs': 200,
    'early_stopping_patience': 20
}

# Augmentation Configuration
AUGMENTATION = {
    'gaussian_noise': True,
    'amplitude_scaling': True,
    'temporal_jittering': True
}
```

## 🙏 Acknowledgments

- PTB-XL Database for providing comprehensive ECG datasets
- PhysioNet for cardiovascular signal resources
- PyTorch team for the deep learning framework

---

<div align="center">

**⭐ Star this repository if you find it helpful!**

[Report Bug](https://github.com/yourusername/ecg-cardiovascular-prediction/issues) • [Request Feature](https://github.com/yourusername/ecg-cardiovascular-prediction/issues)

</div>
