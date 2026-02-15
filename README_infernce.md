# Inference Guide - Off-Road Segmentation

Quick guide to run the trained ensemble model on your own images.

## 🎯 What This Does

The `inference.py` script lets you:
- ✅ Segment **any off-road images** using the trained UNet++ + SAM2 ensemble
- ✅ Run on a **single image** or **batch of images**
- ✅ **No ground-truth masks required** — just point to your images
- ✅ Optionally evaluate against ground-truth masks if available
- ✅ Use the full ensemble or individual models (UNet++ only, SAM2 only)

## 📋 Prerequisites

```bash
# Install dependencies (if not already installed)
pip install torch torchvision pillow numpy tqdm matplotlib
pip install segmentation-models-pytorch timm
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

**Trained Model Checkpoints:**

The script will **automatically download** the trained model checkpoints (`best_model.pth` and `best_sam2_h100.pth`) into the `checkpoints/` folder on first run. No manual setup needed!

> [!NOTE]
> If the automatic download fails (e.g., due to network issues or Google Drive rate limits), you can **manually download** the checkpoints from:
> 
> 👉 **[Download Checkpoints from Google Drive](https://drive.google.com/drive/folders/1ac8pvmmEKza1YeqZw1Nz8r2kOYtwOFy1?usp=sharing)**
> 
> After downloading, place the files in the `checkpoints/` folder:
> ```
> checkpoints/
> ├── best_model.pth          # UNet++ (EfficientNet-B4)
> └── best_sam2_h100.pth      # SAM2-Large
> ```

## 🚀 Quick Start

### Run on a folder of images

```bash
python inference.py --image_dir /path/to/your/images
```

### Run on a single image

```bash
python inference.py --image_path photo.jpg
```

### With ground-truth masks for evaluation

```bash
python inference.py --image_dir /path/to/images --mask_dir /path/to/masks
```

## 📖 Usage Examples

### Basic Usage

```bash
# Process all images in a directory
python inference.py --image_dir ./my_offroad_images

# Process a single image
python inference.py --image_path ./test_image.jpg

# Specify custom output directory
python inference.py --image_dir ./images --output_dir ./results
```

### Advanced Options

```bash
# Use only UNet++ model (faster)
python inference.py --image_dir ./images --model unetpp

# Use only SAM2 model
python inference.py --image_dir ./images --model sam2

# Adjust ensemble weights (default: 50-50)
python inference.py --image_dir ./images --w1 0.6  # 60% UNet++, 40% SAM2

# Disable Test-Time Augmentation for faster inference
python inference.py --image_dir ./images --no_tta

# Save semi-transparent overlays on original images
python inference.py --image_dir ./images --save_overlay
```

### Evaluation Mode

If you have ground-truth segmentation masks:

```bash
# Evaluate predictions against ground-truth
python inference.py \
    --image_dir ./test_images \
    --mask_dir ./test_masks \
    --output_dir ./evaluation_results
```

**Note:** Mask filenames must match image filenames (e.g., `image1.jpg` → `image1.png`)

## 🎛️ Command-Line Arguments

### Input Options (choose one)

| Argument       | Description                            |
| -------------- | -------------------------------------- |
| `--image_dir`  | Directory containing images to segment |
| `--image_path` | Path to a single image file            |

### Output Options

| Argument         | Default              | Description                                     |
| ---------------- | -------------------- | ----------------------------------------------- |
| `--output_dir`   | `./inference_output` | Directory to save results                       |
| `--save_overlay` | Off                  | Save semi-transparent overlay on original image |

### Model Options

| Argument        | Default                          | Description                                   |
| --------------- | -------------------------------- | --------------------------------------------- |
| `--model`       | `ensemble`                       | Model to use: `ensemble`, `unetpp`, or `sam2` |
| `--unetpp_path` | `checkpoints/best_model.pth`     | Path to UNet++ checkpoint                     |
| `--sam2_path`   | `checkpoints/best_sam2_h100.pth` | Path to SAM2 checkpoint                       |
| `--w1`          | `0.50`                           | Weight for UNet++ in ensemble (0.0-1.0)       |
| `--no_tta`      | Off                              | Disable Test-Time Augmentation (faster)       |

### Evaluation Options

| Argument     | Description                                    |
| ------------ | ---------------------------------------------- |
| `--mask_dir` | Directory of ground-truth masks for evaluation |

## 📂 Output Structure

After running inference, you'll find these outputs in the specified `--output_dir`:

```
inference_output/
├── masks/                   # Raw prediction masks (grayscale, class IDs 0-9)
│   ├── image1_pred.png
│   ├── image2_pred.png
│   └── ...
├── masks_color/            # Color-coded visualization masks
│   ├── image1_color.png
│   ├── image2_color.png
│   └── ...
├── overlays/               # (Optional) Semi-transparent overlays
│   ├── image1_overlay.png
│   └── ...
├── class_legend.png        # Class-to-color reference chart
└── evaluation_metrics.txt  # (If masks provided) Performance metrics
```

## 🎨 Output Files Explained

### 1. Raw Masks (`masks/`)
- Grayscale PNG images
- Each pixel value = class ID (0-9)
- Use these for downstream processing or analysis

### 2. Color Masks (`masks_color/`)
- RGB visualization of segmentation
- Each class has a distinct color (see legend)
- Use these for visual inspection

### 3. Overlays (`overlays/`) — Optional
- Semi-transparent segmentation overlaid on original image
- Helps verify prediction quality
- Enable with `--save_overlay` flag

### 4. Class Legend (`class_legend.png`)
- Visual reference showing class ID → color mapping
- Always generated for convenience

### 5. Evaluation Metrics (`evaluation_metrics.txt`) — If masks provided
- Mean IoU across all images
- Per-class IoU breakdown
- Only generated when `--mask_dir` is provided

## 🏷️ Class Labels

The model predicts 10 terrain classes:

| ID  | Class Name     | Color        |
| --- | -------------- | ------------ |
| 0   | Background     | Black        |
| 1   | Trees          | Forest Green |
| 2   | Lush Bushes    | Bright Green |
| 3   | Dry Grass      | Tan          |
| 4   | Dry Bushes     | Brown        |
| 5   | Ground Clutter | Olive        |
| 6   | Logs           | Dark Brown   |
| 7   | Rocks          | Gray         |
| 8   | Landscape      | Sienna       |
| 9   | Sky            | Sky Blue     |

## 📊 Performance Tips

### Speed vs Quality Trade-offs

**Fastest** (lowest quality):
```bash
python inference.py --image_dir ./images --model unetpp --no_tta
```
- Uses only UNet++ (lighter model)
- No Test-Time Augmentation
- ~2-3x faster than ensemble

**Balanced** (recommended):
```bash
python inference.py --image_dir ./images
```
- Uses ensemble (both models)
- TTA enabled (horizontal flip)
- Best quality-speed trade-off

**Best Quality** (slowest):
```bash
python inference.py --image_dir ./images --w1 0.5
```
- Full ensemble with TTA
- Most robust predictions
- Use for final results

### GPU Recommendations

- **CPU only**: Use `--model unetpp --no_tta` for acceptable speed
- **GPU (4GB+)**: Default settings work well
- **GPU (8GB+)**: Can process larger batches efficiently

## 🔧 Troubleshooting

### "Checkpoint not found" error
**Solution**: Ensure model checkpoints are in the `checkpoints/` folder:
```bash
checkpoints/
├── best_model.pth          # UNet++ model (required)
└── best_sam2_h100.pth     # SAM2 model (required for ensemble)
```

### "No images found" error
**Solution**: Check that your image directory contains supported formats:
- Supported: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`
- File extensions are case-insensitive

### Out of memory error
**Solutions**:
1. Use a single model: `--model unetpp`
2. Disable TTA: `--no_tta`
3. Process images one at a time using `--image_path`

### Evaluation masks not found
**Solution**: Ensure mask filenames match image filenames exactly:
```
images/
  photo1.jpg
masks/
  photo1.png    ✅ Correct
  photo1.jpg    ✅ Also works
  Photo1.png    ❌ Case mismatch
  mask1.png     ❌ Name mismatch
```

## 💡 Tips for Best Results

1. **Input Image Quality**: Higher resolution images (1280×720 or above) work best
2. **Lighting Conditions**: Model trained on various lighting; works in most conditions
3. **Similar Terrain**: Best results on off-road terrain similar to training data
4. **Ensemble Weights**: Default 50-50 works well; adjust `--w1` if one model consistently performs better on your data

## 📈 Example Workflows

### Workflow 1: Quick Test on Sample Images

```bash
# Test on a few images to verify setup
python inference.py --image_path sample1.jpg
python inference.py --image_path sample2.jpg
```

### Workflow 2: Batch Processing

```bash
# Process all images in a directory
python inference.py \
    --image_dir ./raw_images \
    --output_dir ./segmented \
    --save_overlay
```

### Workflow 3: Model Comparison

```bash
# Compare UNet++ vs SAM2 vs Ensemble
python inference.py --image_dir ./test --output_dir ./results_unetpp --model unetpp
python inference.py --image_dir ./test --output_dir ./results_sam2 --model sam2
python inference.py --image_dir ./test --output_dir ./results_ensemble --model ensemble
```

### Workflow 4: Validation with Ground Truth

```bash
# Evaluate on labeled test set
python inference.py \
    --image_dir ./validation/images \
    --mask_dir ./validation/masks \
    --output_dir ./validation_results
```

## 🎓 Understanding the Output

### Reading Raw Masks
```python
from PIL import Image
import numpy as np

# Load a raw prediction mask
mask = np.array(Image.open('inference_output/masks/image1_pred.png'))

# Count pixels per class
unique, counts = np.unique(mask, return_counts=True)
for class_id, count in zip(unique, counts):
    print(f"Class {class_id}: {count} pixels")
```

### Using Masks Programmatically
```python
# Example: Extract only the "Sky" class (class ID = 9)
sky_mask = (mask == 9)

# Example: Combine similar classes (Trees + Lush Bushes)
vegetation_mask = (mask == 1) | (mask == 2)
```

## 📞 Need Help?

Common issues are usually:
1. Missing checkpoint files
2. Incorrect file paths
3. Unsupported image format

Check the error message carefully — it will guide you to the solution!

---

**Happy Segmenting! 🚗🌲**