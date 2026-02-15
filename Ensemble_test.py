"""
Ensemble Segmentation Test Script
Combines predictions from:
  1. UNet++ (EfficientNet-B4) - IOU 0.3628
  2. SAM2-LARGE             - IOU 0.3729
Uses soft-voting (averaged softmax probabilities) + TTA for both models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import numpy as np
import os
import random
import argparse
import zipfile
import warnings
from tqdm import tqdm
from PIL import Image

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# SAM2 Setup
# ============================================================================
def install_sam2():
    try:
        from sam2.build_sam import build_sam2
        return True
    except ImportError:
        print("📦 Installing SAM2...")
        os.system('pip install git+https://github.com/facebookresearch/segment-anything-2.git')
        return True

install_sam2()
from sam2.build_sam import build_sam2

# ============================================================================
# Test Dataset Download
# ============================================================================
def download_test_dataset(dataset_dir):
    """Download the test dataset from Google Drive if it doesn't exist."""
    zip_path = dataset_dir + ".zip"
    url = 'https://drive.google.com/file/d/1YfWU_a5EVyEQ9LChd81wYwxRPKbVPRQT/view?usp=drivesdk'

    print(f"Test dataset not found at {dataset_dir}. Attempting to download...")
    os.makedirs(os.path.dirname(dataset_dir), exist_ok=True)

    try:
        import gdown
    except ImportError:
        os.system('pip install gdown')
        import gdown

    gdown.download(url, zip_path, quiet=False, fuzzy=True)

    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(os.path.dirname(dataset_dir))

    if os.path.exists(zip_path):
        os.remove(zip_path)
    print("Test dataset ready!")

def download_sam2_checkpoint(model_cfg):
    checkpoint_urls = {
        'sam2_hiera_l': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt',
    }
    checkpoint_names = {
        'sam2_hiera_l': 'sam2_hiera_large.pt',
    }
    checkpoint_path = checkpoint_names.get(model_cfg)
    if checkpoint_path and not os.path.exists(checkpoint_path):
        print(f"📥 Downloading SAM2 checkpoint: {model_cfg}...")
        url = checkpoint_urls.get(model_cfg)
        if url:
            os.system(f'wget -q --show-progress {url}')
    return checkpoint_path

def download_checkpoints(checkpoint_dir):
    """Download trained model checkpoints from Google Drive if not present."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    unetpp_path = os.path.join(checkpoint_dir, 'best_model.pth')
    sam2_path = os.path.join(checkpoint_dir, 'best_sam2_h100.pth')

    if os.path.exists(unetpp_path) and os.path.exists(sam2_path):
        print("✅ Trained model checkpoints already exist")
        return

    try:
        import gdown
    except ImportError:
        os.system('pip install gdown')
        import gdown

    folder_url = 'https://drive.google.com/drive/folders/1ac8pvmmEKza1YeqZw1Nz8r2kOYtwOFy1?usp=sharing'
    print("📥 Downloading trained model checkpoints from Google Drive...")
    gdown.download_folder(folder_url, output=checkpoint_dir, quiet=False)
    print("✅ Checkpoints downloaded!")

# ============================================================================
# Reproducibility
# ============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ============================================================================
# Mask Conversion
# ============================================================================
VALUE_MAP = {0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9}
IGNORE_INDEX = 255
NUM_CLASSES = 10

MAX_VAL = max(VALUE_MAP.keys()) + 1
LOOKUP_TABLE = np.full(MAX_VAL, IGNORE_INDEX, dtype=np.uint8)
for k, v in VALUE_MAP.items():
    LOOKUP_TABLE[k] = v

def convert_mask_fast(mask):
    arr = np.array(mask)
    arr_safe = np.clip(arr, 0, MAX_VAL - 1)
    new_arr = LOOKUP_TABLE[arr_safe]
    new_arr[arr >= MAX_VAL] = IGNORE_INDEX
    return Image.fromarray(new_arr)

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

color_palette = np.array([
    [0, 0, 0], [34, 139, 34], [0, 255, 0], [210, 180, 140], [139, 90, 43],
    [128, 128, 0], [139, 69, 19], [128, 128, 128], [160, 82, 45], [135, 206, 235],
], dtype=np.uint8)

def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(NUM_CLASSES):
        color_mask[mask == class_id] = color_palette[class_id]
    return color_mask

# ============================================================================
# SAM2 Model Architecture (from IOU(0.3729)/main.py)
# ============================================================================
def get_encoder_output_dim(sam2_model, device):
    sam2_model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, 3, 1024, 1024).to(device)
        out = sam2_model.image_encoder(dummy)
        if isinstance(out, dict):
            out = out.get('vision_features', out.get('image_embed', list(out.values())[-1]))
        return out.shape[1]

class SAM2SegmentationHead(nn.Module):
    def __init__(self, encoder_embed_dim, num_classes):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(encoder_embed_dim, 512, 1), nn.GroupNorm(32, 512), nn.GELU(),
            nn.ConvTranspose2d(512, 256, 2, 2), nn.GroupNorm(32, 256), nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(32, 256), nn.GELU(),
            nn.ConvTranspose2d(256, 128, 2, 2), nn.GroupNorm(16, 128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 2, 2), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 2, 2), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, num_classes, 1)
        )

    def forward(self, x):
        return self.decoder(x)

class SAM2ForSemanticSegmentation(nn.Module):
    def __init__(self, sam2_model, num_classes, device, freeze_encoder=False):
        super().__init__()
        self.sam2 = sam2_model
        self.num_classes = num_classes
        if hasattr(self.sam2, 'prompt_encoder'):
            for p in self.sam2.prompt_encoder.parameters(): p.requires_grad = False
        if hasattr(self.sam2, 'mask_decoder'):
            for p in self.sam2.mask_decoder.parameters(): p.requires_grad = False
        encoder_dim = get_encoder_output_dim(sam2_model, device)
        self.seg_head = SAM2SegmentationHead(encoder_dim, num_classes)

    def forward(self, x):
        B, C, H, W = x.shape
        if H != 1024 or W != 1024:
            x = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
        emb = self.sam2.image_encoder(x)
        if isinstance(emb, dict):
            emb = emb.get('vision_features', emb.get('image_embed', list(emb.values())[-1]))
        logits = self.seg_head(emb)
        if H != 1024 or W != 1024:
            logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
        return logits

# ============================================================================
# Dataset - Returns raw PIL for flexible per-model preprocessing
# ============================================================================
class TestDataset(Dataset):
    """Returns raw PIL images + masks. Each model applies its own transforms."""
    def __init__(self, data_dir):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.data_ids = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        img_path = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.masks_dir, data_id)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        mask = convert_mask_fast(mask)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        return image, mask, data_id

def collate_fn(batch):
    """Custom collate that keeps PIL images as a list."""
    images, masks, data_ids = zip(*batch)
    return list(images), list(masks), list(data_ids)

# ============================================================================
# Per-Model Preprocessing
# ============================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def preprocess_for_unetpp(pil_images, target_size=(544, 960)):
    """Preprocess PIL images for UNet++ (544x960)."""
    tensors = []
    for img in pil_images:
        img = TF.resize(img, target_size, interpolation=TF.InterpolationMode.BILINEAR)
        t = TF.to_tensor(img)
        t = TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        tensors.append(t)
    return torch.stack(tensors)

def preprocess_for_sam2(pil_images, target_size=(1024, 1024)):
    """Preprocess PIL images for SAM2 (1024x1024)."""
    tensors = []
    for img in pil_images:
        img = TF.resize(img, target_size, interpolation=TF.InterpolationMode.BILINEAR)
        t = TF.to_tensor(img)
        t = TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        tensors.append(t)
    return torch.stack(tensors)

# ============================================================================
# TTA + Ensemble Inference
# ============================================================================
def predict_with_tta(model, imgs_tensor, output_size, device):
    """Run model with TTA (original + horizontal flip) and return softmax probs at output_size."""
    imgs = imgs_tensor.to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            logits = model(imgs)
        probs = F.interpolate(logits, size=output_size, mode='bilinear', align_corners=False)
        probs = F.softmax(probs, dim=1)

        # Horizontal flip TTA
        imgs_flip = torch.flip(imgs, dims=[3])
        with torch.cuda.amp.autocast():
            logits_flip = model(imgs_flip)
        probs_flip = F.interpolate(logits_flip, size=output_size, mode='bilinear', align_corners=False)
        probs_flip = F.softmax(probs_flip, dim=1)
        probs_flip = torch.flip(probs_flip, dims=[3])

    return (probs + probs_flip) / 2.0

# ============================================================================
# Metrics
# ============================================================================
def compute_iou(pred, target, num_classes=10, ignore_index=255):
    pred = pred.detach().cpu().numpy().flatten()
    target = target.detach().cpu().numpy().flatten()
    iou_per_class = []
    for c in range(num_classes):
        if c == ignore_index: continue
        p, t = pred == c, target == c
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        iou_per_class.append(inter / union if union > 0 else np.nan)
    return np.nanmean(iou_per_class), iou_per_class

def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    pred = pred.detach().cpu().numpy().flatten()
    target = target.detach().cpu().numpy().flatten()
    dice_per_class = []
    for c in range(num_classes):
        p, t = pred == c, target == c
        inter = np.logical_and(p, t).sum()
        dice_per_class.append((2. * inter + smooth) / (p.sum() + t.sum() + smooth))
    return np.mean(dice_per_class), dice_per_class

def compute_pixel_accuracy(pred, target):
    return (pred == target).float().mean().cpu().numpy()

# ============================================================================
# Visualization
# ============================================================================
def save_prediction_comparison(img_pil, gt_mask, pred_mask, output_path, data_id):
    if not MATPLOTLIB_AVAILABLE: return
    img = np.array(img_pil.resize((pred_mask.shape[1], pred_mask.shape[0]))) / 255.0
    gt_color = mask_to_color(gt_mask.cpu().numpy().astype(np.uint8))
    pred_color = mask_to_color(pred_mask.cpu().numpy().astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img); axes[0].set_title('Input'); axes[0].axis('off')
    axes[1].imshow(gt_color); axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_color); axes[2].set_title('Ensemble Prediction'); axes[2].axis('off')
    plt.suptitle(f'Sample: {data_id}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_metrics_summary(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("EVALUATION RESULTS (ENSEMBLE: UNet++ + SAM2-LARGE)\n")
        f.write("=" * 50 + "\n")
        f.write(f"Mean IoU:          {results['mean_iou']:.4f}\n")
        f.write("=" * 50 + "\n\n")
        f.write("Per-Class IoU:\n")
        f.write("-" * 40 + "\n")
        for name, iou in zip(class_names, results['class_iou']):
            f.write(f"  {name:<20}: {f'{iou:.4f}' if not np.isnan(iou) else 'N/A'}\n")
    print(f"\nSaved evaluation metrics to {filepath}")

    if MATPLOTLIB_AVAILABLE:
        fig, ax = plt.subplots(figsize=(10, 6))
        valid_iou = [iou if not np.isnan(iou) else 0 for iou in results['class_iou']]
        ax.bar(range(NUM_CLASSES), valid_iou, color=[color_palette[i]/255 for i in range(NUM_CLASSES)], edgecolor='black')
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_ylabel('IoU'); ax.set_ylim(0, 1)
        ax.set_title(f'Ensemble Per-Class IoU (Mean: {results["mean_iou"]:.4f})')
        ax.axhline(y=results['mean_iou'], color='red', linestyle='--', label='Mean')
        ax.legend(); ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'per_class_metrics.png'), dpi=150, bbox_inches='tight')
        plt.close()

# ============================================================================
# Main
# ============================================================================
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description='Ensemble Segmentation (UNet++ + SAM2)')
    parser.add_argument('--unetpp_path', type=str,
                        default=os.path.join(script_dir, 'checkpoints/best_model.pth'),
                        help='Path to UNet++ checkpoint')
    parser.add_argument('--sam2_path', type=str,
                        default=os.path.join(script_dir, 'checkpoints/best_sam2_h100.pth'),
                        help='Path to SAM2 checkpoint')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.join(script_dir, 'Offroad_Segmentation_testImages'),
                        help='Path to test dataset')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Directory to save predictions')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of comparison visualizations')
    parser.add_argument('--w1', type=float, default=0.50,
                        help='Weight for UNet++ model (w2 = 1 - w1)')
    args = parser.parse_args()

    # Download trained checkpoints if not present
    checkpoint_dir = os.path.dirname(args.unetpp_path)
    download_checkpoints(checkpoint_dir)

    if not os.path.exists(args.data_dir):
        download_test_dataset(args.data_dir)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    w1, w2 = args.w1, 1.0 - args.w1

    # ==================================================================
    # Load Model 1: UNet++ (EfficientNet-B4) from IOU(0.3628)/main.py
    # ==================================================================
    print("\n🏗️  [1/2] Loading UNet++ (EfficientNet-B4)...")
    try:
        import timm
    except ImportError:
        os.system("pip install timm")
        import timm

    model1 = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        decoder_use_batchnorm=True
    )
    model1.to(device)

    ckpt1 = torch.load(args.unetpp_path, map_location=device, weights_only=False)
    if isinstance(ckpt1, dict) and 'model_state_dict' in ckpt1:
        model1.load_state_dict(ckpt1['model_state_dict'])
    else:
        model1.load_state_dict(ckpt1)
    model1.eval()
    print(f"   ✅ Loaded from {args.unetpp_path}")
    if isinstance(ckpt1, dict) and 'best_iou' in ckpt1:
        print(f"   📊 Checkpoint IoU: {ckpt1['best_iou']:.4f}")

    # ==================================================================
    # Load Model 2: SAM2-LARGE from IOU(0.3729)/main.py
    # ==================================================================
    print("\n🏗️  [2/2] Loading SAM2-LARGE...")
    sam2_cfg = "sam2_hiera_l"
    sam2_base_ckpt = download_sam2_checkpoint(sam2_cfg)
    sam2_base = build_sam2(sam2_cfg, sam2_base_ckpt, device=str(device))
    model2 = SAM2ForSemanticSegmentation(sam2_base, num_classes=NUM_CLASSES, device=device)
    model2.to(device)

    ckpt2 = torch.load(args.sam2_path, map_location=device, weights_only=False)
    if isinstance(ckpt2, dict) and 'model_state_dict' in ckpt2:
        model2.load_state_dict(ckpt2['model_state_dict'])
    else:
        model2.load_state_dict(ckpt2)
    model2.eval()
    print(f"   ✅ Loaded from {args.sam2_path}")
    if isinstance(ckpt2, dict) and 'best_iou' in ckpt2:
        print(f"   📊 Checkpoint IoU: {ckpt2['best_iou']:.4f}")

    print(f"\n🎯 Ensemble weights: UNet++={w1:.2f}, SAM2={w2:.2f}")

    # ==================================================================
    # Dataset
    # ==================================================================
    print(f"\nLoading dataset from {args.data_dir}...")
    dataset = TestDataset(args.data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True, collate_fn=collate_fn)
    print(f"Loaded {len(dataset)} samples")

    # Output subdirectories
    masks_dir = os.path.join(args.output_dir, 'masks')
    masks_color_dir = os.path.join(args.output_dir, 'masks_color')
    comparisons_dir = os.path.join(args.output_dir, 'comparisons')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_color_dir, exist_ok=True)
    os.makedirs(comparisons_dir, exist_ok=True)

    # ==================================================================
    # Run Ensemble Inference
    # ==================================================================
    # Use the original mask size as the common output resolution
    # We'll determine it from the first sample
    sample_img, sample_mask, _ = dataset[0]
    output_h, output_w = sample_mask.shape[0], sample_mask.shape[1]
    output_size = (output_h, output_w)
    print(f"Output resolution: {output_size}")

    print(f"\n🚀 Running ensemble evaluation on {len(dataset)} images...")

    iou_scores, dice_scores, pixel_accs = [], [], []
    all_class_iou, all_class_dice = [], []
    sample_count = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Ensemble (UNet++ + SAM2)", unit="batch")
        for pil_images, masks, data_ids in pbar:
            B = len(pil_images)
            labels = torch.stack(masks).to(device)

            # Model 1: UNet++ at 544x960
            imgs1 = preprocess_for_unetpp(pil_images, target_size=(544, 960))
            probs1 = predict_with_tta(model1, imgs1, output_size, device)

            # Model 2: SAM2 at 1024x1024
            imgs2 = preprocess_for_sam2(pil_images, target_size=(1024, 1024))
            probs2 = predict_with_tta(model2, imgs2, output_size, device)

            # Ensemble: weighted average of softmax probabilities
            ensemble_probs = w1 * probs1 + w2 * probs2
            predicted_masks = torch.argmax(ensemble_probs, dim=1)

            # Safe label handling
            if labels.ndim == 4:
                labels = labels.squeeze(1)
            labels = labels.long()

            # Metrics
            iou, class_iou = compute_iou(predicted_masks, labels, NUM_CLASSES, IGNORE_INDEX)
            dice, class_dice = compute_dice(predicted_masks, labels, NUM_CLASSES)
            pixel_acc = compute_pixel_accuracy(predicted_masks, labels)

            iou_scores.append(iou)
            dice_scores.append(dice)
            pixel_accs.append(pixel_acc)
            all_class_iou.append(class_iou)
            all_class_dice.append(class_dice)

            # Save predictions
            for i in range(B):
                data_id = data_ids[i]
                base_name = os.path.splitext(data_id)[0]

                pred_mask = predicted_masks[i].cpu().numpy().astype(np.uint8)
                Image.fromarray(pred_mask).save(os.path.join(masks_dir, f'{base_name}_pred.png'))

                pred_color = mask_to_color(pred_mask)
                if CV2_AVAILABLE:
                    cv2.imwrite(os.path.join(masks_color_dir, f'{base_name}_pred_color.png'),
                                cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR))
                else:
                    Image.fromarray(pred_color).save(os.path.join(masks_color_dir, f'{base_name}_pred_color.png'))

                if sample_count < args.num_samples:
                    save_prediction_comparison(
                        pil_images[i], labels[i], predicted_masks[i],
                        os.path.join(comparisons_dir, f'sample_{sample_count}_comparison.png'),
                        data_id
                    )
                sample_count += 1

            pbar.set_postfix(iou=f"{iou:.3f}")

    # Aggregate
    mean_iou = np.nanmean(iou_scores)
    mean_dice = np.nanmean(dice_scores)
    mean_pixel_acc = np.mean(pixel_accs)
    avg_class_iou = np.nanmean(all_class_iou, axis=0)

    results = {'mean_iou': mean_iou, 'class_iou': avg_class_iou}

    print("\n" + "=" * 55)
    print("  ENSEMBLE RESULTS (UNet++ + SAM2-LARGE)")
    print("=" * 55)
    print(f"  Mean IoU:          {mean_iou:.4f}")
    print(f"  Mean Dice:         {mean_dice:.4f}")
    print(f"  Pixel Accuracy:    {mean_pixel_acc:.4f}")
    print(f"  Weights:           UNet++={w1:.2f}, SAM2={w2:.2f}")
    print("=" * 55)

    print("\n  Per-Class IoU:")
    print("  " + "-" * 35)
    for name, iou in zip(class_names, avg_class_iou):
        print(f"    {name:<20}: {f'{iou:.4f}' if not np.isnan(iou) else 'N/A'}")

    save_metrics_summary(results, args.output_dir)

    print(f"\n✅ Ensemble complete! Processed {len(dataset)} images.")
    print(f"   Outputs: {args.output_dir}/")
    print(f"     - masks/           : Raw prediction masks")
    print(f"     - masks_color/     : Colored prediction masks")
    print(f"     - comparisons/     : Side-by-side comparisons ({args.num_samples} samples)")
    print(f"     - evaluation_metrics.txt")
    print(f"     - per_class_metrics.png")


if __name__ == "__main__":
    main()
