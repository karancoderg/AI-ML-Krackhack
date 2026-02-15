# Off-Road Terrain Segmentation

A semantic segmentation project for off-road terrain classification using an ensemble of deep learning models. This project achieves robust segmentation by combining predictions from **UNet++** and **SAM2** architectures.

## 🎯 Project Overview

This repository contains training and testing pipelines for semantic segmentation of off-road terrain images into 10 distinct classes:

| Class ID | Class Name     | Description              |
| -------- | -------------- | ------------------------ |
| 0        | Background     | General background       |
| 1        | Trees          | Tree vegetation          |
| 2        | Lush Bushes    | Dense green bushes       |
| 3        | Dry Grass      | Dried grass areas        |
| 4        | Dry Bushes     | Dried bush vegetation    |
| 5        | Ground Clutter | Small debris and clutter |
| 6        | Logs           | Fallen logs and wood     |
| 7        | Rocks          | Rocky surfaces           |
| 8        | Landscape      | General terrain          |
| 9        | Sky            | Sky regions              |

## 🏆 Performance

**Ensemble Model Results (UNet++ + SAM2-LARGE):**
- **Mean IoU: 0.4001**

### Per-Class IoU:
| Class          | IoU Score |
| -------------- | --------- |
| Trees          | 0.4535    |
| Lush Bushes    | 0.0072    |
| Dry Grass      | 0.5211    |
| Dry Bushes     | 0.4429    |
| Ground Clutter | 0.0000    |
| Logs           | 0.0000    |
| Rocks          | 0.0553    |
| Landscape      | 0.7503    |
| Sky            | 0.9855    |

## 🏗️ Architecture

### Ensemble Approach

The final segmentation system uses an **ensemble of two complementary models**:

1. **UNet++ (EfficientNet-B4 encoder)**
   - Input resolution: 544×960
   - Pre-trained on ImageNet
   - Individual IoU: ~0.3819
   - Strengths: Efficient feature extraction, good for fine details

2. **SAM2-LARGE (Segment Anything Model 2)**
   - Input resolution: 1024×1024
   - Custom segmentation head with progressive upsampling
   - Individual IoU: ~0.3729
   - Strengths: Strong visual understanding, robust to diverse scenarios

### Ensemble Strategy

- **Method**: Soft-voting (averaged softmax probabilities)
- **Test-Time Augmentation (TTA)**: Horizontal flip for both models
- **Weights**: Configurable (default: 50% UNet++ + 50% SAM2)
- **Final prediction**: `argmax(w1 * probs_unet + w2 * probs_sam2)`

## 📁 Repository Structure

```
.
├── Ensemble_test.py             # Ensemble testing script
├── Train_SAM_2.py              # SAM2 training (H100 optimized)
├── Train_Unet++.py             # UNet++ training with HPO
├── checkpoints/                # Model weights directory
│   ├── best_model.pth         # Trained UNet++ model
│   └── best_sam2_h100.pth     # Trained SAM2 model
└── predictions/                # Test outputs
    ├── masks/                 # Raw prediction masks
    ├── masks_color/           # Colorized masks
    ├── comparisons/           # Side-by-side visualizations
    ├── evaluation_metrics.txt # Detailed metrics
    └── per_class_metrics.png  # Performance chart
```

**Note**: The training and test datasets are automatically downloaded when running the scripts - they are not included in the repository.

## 🚀 Getting Started

### Prerequisites

```bash
# Core dependencies
pip install torch torchvision
pip install segmentation-models-pytorch
pip install numpy pillow tqdm matplotlib

# For SAM2
pip install git+https://github.com/facebookresearch/segment-anything-2.git

# For hyperparameter tuning (optional)
pip install optuna

# For dataset download
pip install gdown
```

### Dataset

The training dataset is automatically downloaded when running the training scripts. It contains:
- **Training set**: Off-road terrain images with segmentation masks
- **Validation set**: Separate validation split
- **Test set**: Evaluation images

## 🎓 Training

### Option 1: Train UNet++ with Optuna HPO

This script performs hyperparameter optimization followed by final training:

```bash
# Full pipeline: HPO + training
python Train_Unet++.py --n-trials 20 --tune-epochs 6 --final-epochs 30

# Skip HPO and use saved best parameters
python Train_Unet++.py --skip-tune
```

**Hyperparameters tuned:**
- Encoder architecture (efficientnet-b3/b4, resnet50, mobilenet_v2)
- Learning rate
- Weight decay
- Batch size
- Loss function (CE vs Combined CE+Dice)
- Augmentation scale

**Outputs:**
- `checkpoints/best_model.pth` - Best UNet++ model
- `checkpoints/best_params.json` - Optimal hyperparameters
- `checkpoints/training_history.json` - Training curves

### Option 2: Train SAM2 (H100 Optimized)

High-performance training script optimized for H100 GPUs:

```bash
python Train_SAM_2.py
```

**Features:**
- Progressive encoder unfreezing
- Multi-scale training
- Advanced augmentation (Mixup, CutMix)
- Focal Loss + Dice Loss combination
- Gradient accumulation
- Mixed precision training (AMP)
- TF32 acceleration

**Outputs:**
- `checkpoints/best_sam2_h100.pth` - Best SAM2 model

## 🧪 Testing (Ensemble)

Run inference using the ensemble of both trained models:

```bash
python Ensemble_test.py \
    --unetpp_path checkpoints/best_model.pth \
    --sam2_path checkpoints/best_sam2_h100.pth \
    --data_dir Offroad_Segmentation_testImages \
    --output_dir predictions \
    --batch_size 2 \
    --num_samples 5 \
    --w1 0.50  # UNet++ weight (w2 = 1 - w1 for SAM2)
```

**Arguments:**
- `--unetpp_path`: Path to trained UNet++ checkpoint
- `--sam2_path`: Path to trained SAM2 checkpoint
- `--data_dir`: Test images directory
- `--output_dir`: Where to save predictions
- `--batch_size`: Batch size for inference
- `--num_samples`: Number of comparison visualizations to generate
- `--w1`: Ensemble weight for UNet++ (default: 0.5)

**Outputs:**
The script generates:
1. **Raw masks** (`masks/`) - Grayscale prediction masks
2. **Colored masks** (`masks_color/`) - Visualization-friendly colored masks
3. **Comparisons** (`comparisons/`) - Side-by-side input/GT/prediction
4. **Metrics** (`evaluation_metrics.txt`) - Detailed performance report
5. **Charts** (`per_class_metrics.png`) - Per-class IoU visualization

## 📊 Key Features

### Training Features
- ✅ Automated dataset download from Google Drive
- ✅ Hyperparameter optimization with Optuna
- ✅ Class-weighted loss functions for imbalanced data
- ✅ Advanced data augmentation (geometric + photometric)
- ✅ Test-time augmentation (TTA)
- ✅ Early stopping with patience
- ✅ Cosine annealing learning rate schedule
- ✅ Mixed precision training (FP16)
- ✅ Gradient accumulation for larger effective batch sizes

### Inference Features
- ✅ Ensemble predictions from multiple models
- ✅ Configurable ensemble weights
- ✅ TTA for both models
- ✅ Comprehensive metrics (IoU, Dice, Pixel Accuracy)
- ✅ Automatic visualization generation
- ✅ Per-class performance analysis

## 🔧 Model Checkpoints

The testing and inference scripts will **automatically download** the trained model checkpoints on first run. No manual setup needed!

```
checkpoints/
├── best_model.pth           # UNet++ (EfficientNet-B4)
├── best_sam2_h100.pth      # SAM2-LARGE
├── best_params.json        # Optimal hyperparameters from Optuna
└── training_history.json   # Training logs
```

> [!NOTE]
> If the automatic download fails (e.g., network issues or Google Drive rate limits), manually download the checkpoints from:
>
> 👉 **[Download Checkpoints from Google Drive](https://drive.google.com/drive/folders/1ac8pvmmEKza1YeqZw1Nz8r2kOYtwOFy1?usp=sharing)**
>
> Place the downloaded files (`best_model.pth` and `best_sam2_h100.pth`) into the `checkpoints/` folder.

## 📈 Training Configuration

### UNet++ Configuration
- **Encoder**: EfficientNet-B4 (tunable)
- **Input size**: 544×960
- **Batch size**: 2-6 (tunable)
- **Loss**: Combined CE + Dice (tunable)
- **Optimizer**: AdamW
- **Learning rate**: 1e-5 to 5e-4 (tunable)

### SAM2 Configuration
- **Architecture**: SAM2-LARGE (Hiera backbone)
- **Input size**: 1024×1024
- **Batch size**: 6 (effective: 24 with gradient accumulation)
- **Loss**: Focal Loss (γ=2.0) + Dice Loss
- **Optimizer**: AdamW (differential LR for encoder/decoder)
- **Epochs**: 60 (with early stopping)

## 🎨 Visualization

The testing script generates colorized segmentation masks using a carefully chosen color palette:

- **Background**: Black
- **Trees**: Forest Green
- **Lush Bushes**: Lime Green
- **Dry Grass**: Tan
- **Dry Bushes**: Brown
- **Ground Clutter**: Olive
- **Logs**: Dark Brown
- **Rocks**: Gray
- **Landscape**: Sienna
- **Sky**: Sky Blue