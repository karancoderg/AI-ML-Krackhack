"""
Inference Script for Reviewers
==============================
Run the trained UNet++ + SAM2-Large ensemble on YOUR OWN images.
No ground-truth masks required — just point to a folder of images.

Usage:
    # Minimal (folder of images)
    python inference.py --image_dir /path/to/your/images

    # With ground-truth masks for evaluation
    python inference.py --image_dir /path/to/images --mask_dir /path/to/masks

    # Single image
    python inference.py --image_path /path/to/single_image.jpg

    # Adjust ensemble weights or disable TTA
    python inference.py --image_dir ./my_images --w1 0.6 --no_tta

    # Use only one model
    python inference.py --image_dir ./my_images --model unetpp
    python inference.py --image_dir ./my_images --model sam2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
import os
import sys
import glob
import argparse
import warnings
from PIL import Image
from tqdm import tqdm

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# SAM2 Setup
# ============================================================================
def install_sam2():
    try:
        from sam2.build_sam import build_sam2  # noqa: F401
        return True
    except ImportError:
        print("📦 Installing SAM2...")
        os.system('pip install git+https://github.com/facebookresearch/segment-anything-2.git')
        return True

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
# Constants
# ============================================================================
NUM_CLASSES = 10
IGNORE_INDEX = 255
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

COLOR_PALETTE = np.array([
    [0, 0, 0],         # Background  — Black
    [34, 139, 34],     # Trees       — Forest green
    [0, 255, 0],       # Lush Bushes — Bright green
    [210, 180, 140],   # Dry Grass   — Tan
    [139, 90, 43],     # Dry Bushes  — Brown
    [128, 128, 0],     # Ground Clutter — Olive
    [139, 69, 19],     # Logs        — Saddle brown
    [128, 128, 128],   # Rocks       — Gray
    [160, 82, 45],     # Landscape   — Sienna
    [135, 206, 235],   # Sky         — Sky blue
], dtype=np.uint8)

# Mask value → class ID mapping (only needed when ground-truth masks are provided)
VALUE_MAP = {0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9}
MAX_VAL = max(VALUE_MAP.keys()) + 1
LOOKUP_TABLE = np.full(MAX_VAL, IGNORE_INDEX, dtype=np.uint8)
for k, v in VALUE_MAP.items():
    LOOKUP_TABLE[k] = v

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

# ============================================================================
# SAM2 Model Architecture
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
            for p in self.sam2.prompt_encoder.parameters():
                p.requires_grad = False
        if hasattr(self.sam2, 'mask_decoder'):
            for p in self.sam2.mask_decoder.parameters():
                p.requires_grad = False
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
# Helpers
# ============================================================================
def mask_to_color(mask):
    """Convert class-ID mask to RGB color mask."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(NUM_CLASSES):
        color_mask[mask == class_id] = COLOR_PALETTE[class_id]
    return color_mask


def convert_mask_fast(mask):
    """Convert raw pixel-value ground-truth mask to class IDs."""
    arr = np.array(mask)
    arr_safe = np.clip(arr, 0, MAX_VAL - 1)
    new_arr = LOOKUP_TABLE[arr_safe]
    new_arr[arr >= MAX_VAL] = IGNORE_INDEX
    return new_arr


def preprocess(pil_image, target_size):
    """Resize + normalize a PIL image and return a (1, 3, H, W) tensor."""
    img = TF.resize(pil_image, target_size, interpolation=TF.InterpolationMode.BILINEAR)
    t = TF.to_tensor(img)
    t = TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return t.unsqueeze(0)


def predict_with_tta(model, imgs_tensor, output_size, device):
    """Run model with TTA (original + horizontal flip) and return averaged softmax."""
    imgs = imgs_tensor.to(device)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(imgs)
        probs = F.interpolate(logits, size=output_size, mode='bilinear', align_corners=False)
        probs = F.softmax(probs, dim=1)

        # Horizontal flip TTA
        imgs_flip = torch.flip(imgs, dims=[3])
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits_flip = model(imgs_flip)
        probs_flip = F.interpolate(logits_flip, size=output_size, mode='bilinear', align_corners=False)
        probs_flip = F.softmax(probs_flip, dim=1)
        probs_flip = torch.flip(probs_flip, dims=[3])

    return (probs + probs_flip) / 2.0


def predict_no_tta(model, imgs_tensor, output_size, device):
    """Run model without TTA, return softmax probabilities."""
    imgs = imgs_tensor.to(device)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(imgs)
        probs = F.interpolate(logits, size=output_size, mode='bilinear', align_corners=False)
        probs = F.softmax(probs, dim=1)
    return probs


def compute_iou(pred, target, num_classes=10, ignore_index=255):
    """Compute per-class and mean IoU between prediction and ground-truth."""
    pred = pred.flatten()
    target = target.flatten()
    valid = target != ignore_index
    pred, target = pred[valid], target[valid]
    iou_per_class = []
    for c in range(num_classes):
        p, t = pred == c, target == c
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        iou_per_class.append(inter / union if union > 0 else np.nan)
    return np.nanmean(iou_per_class), iou_per_class


def collect_image_paths(image_dir=None, image_path=None):
    """Collect image file paths from either a directory or a single path."""
    paths = []
    if image_path:
        if os.path.isfile(image_path):
            paths.append(image_path)
        else:
            print(f"❌ File not found: {image_path}")
            sys.exit(1)
    elif image_dir:
        if not os.path.isdir(image_dir):
            print(f"❌ Directory not found: {image_dir}")
            sys.exit(1)
        for ext in IMAGE_EXTENSIONS:
            paths.extend(glob.glob(os.path.join(image_dir, f'*{ext}')))
            paths.extend(glob.glob(os.path.join(image_dir, f'*{ext.upper()}')))
        paths = sorted(set(paths))
    return paths


def save_legend(output_dir):
    """Save a class-color legend image for reference."""
    if not MATPLOTLIB_AVAILABLE:
        return
    fig, ax = plt.subplots(figsize=(4, 3))
    for i, (name, color) in enumerate(zip(CLASS_NAMES, COLOR_PALETTE)):
        ax.barh(i, 1, color=color / 255.0, edgecolor='black', linewidth=0.5)
        ax.text(0.5, i, f'{i}: {name}', ha='center', va='center', fontsize=8,
                color='white' if np.mean(color) < 128 else 'black', fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(CLASS_NAMES) - 0.5)
    ax.invert_yaxis()
    ax.axis('off')
    ax.set_title('Class Legend', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_legend.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# Model Loaders
# ============================================================================
def load_unetpp(checkpoint_path, device):
    """Load UNet++ (EfficientNet-B4) model from checkpoint."""
    try:
        import segmentation_models_pytorch as smp
    except ImportError:
        os.system("pip install segmentation_models_pytorch")
        import segmentation_models_pytorch as smp
    try:
        import timm  # noqa: F401
    except ImportError:
        os.system("pip install timm")

    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        decoder_use_batchnorm=True,
    )
    model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    info = ""
    if isinstance(ckpt, dict) and 'best_iou' in ckpt:
        info = f" (val IoU: {ckpt['best_iou']:.4f})"
    print(f"   ✅ UNet++ loaded{info}")
    return model


def load_sam2(checkpoint_path, device):
    """Load SAM2-Large model from checkpoint."""
    install_sam2()
    from sam2.build_sam import build_sam2

    sam2_cfg = "sam2_hiera_l"
    sam2_base_ckpt = download_sam2_checkpoint(sam2_cfg)
    sam2_base = build_sam2(sam2_cfg, sam2_base_ckpt, device=str(device))

    model = SAM2ForSemanticSegmentation(sam2_base, num_classes=NUM_CLASSES, device=device)
    model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    info = ""
    if isinstance(ckpt, dict) and 'best_iou' in ckpt:
        info = f" (val IoU: {ckpt['best_iou']:.4f})"
    print(f"   ✅ SAM2-Large loaded{info}")
    return model


# ============================================================================
# Main Inference
# ============================================================================
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description="Offroad Segmentation Inference — UNet++ + SAM2 Ensemble",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on a folder of images (no masks needed)
  python inference.py --image_dir /path/to/images

  # Run on a single image
  python inference.py --image_path photo.jpg

  # Run with ground-truth masks for evaluation
  python inference.py --image_dir /path/to/images --mask_dir /path/to/masks

  # Use only UNet++
  python inference.py --image_dir ./imgs --model unetpp

  # Use only SAM2
  python inference.py --image_dir ./imgs --model sam2

  # Disable TTA for faster inference
  python inference.py --image_dir ./imgs --no_tta
"""
    )

    # Input options (at least one required)
    input_group = parser.add_argument_group('Input (provide one)')
    input_group.add_argument('--image_dir', type=str, default=None,
                             help='Directory containing images to segment')
    input_group.add_argument('--image_path', type=str, default=None,
                             help='Path to a single image')

    # Optional ground-truth for evaluation
    parser.add_argument('--mask_dir', type=str, default=None,
                        help='(Optional) Directory of ground-truth masks for evaluation. '
                             'Mask filenames must match image filenames.')

    # Output
    parser.add_argument('--output_dir', type=str,
                        default=os.path.join(script_dir, 'inference_output'),
                        help='Directory to save outputs (default: ./inference_output)')

    # Model options
    parser.add_argument('--model', type=str, default='ensemble',
                        choices=['ensemble', 'unetpp', 'sam2'],
                        help='Which model(s) to use (default: ensemble)')
    parser.add_argument('--unetpp_path', type=str,
                        default=os.path.join(script_dir, 'checkpoints', 'best_model.pth'),
                        help='Path to UNet++ checkpoint')
    parser.add_argument('--sam2_path', type=str,
                        default=os.path.join(script_dir, 'checkpoints', 'best_sam2_h100.pth'),
                        help='Path to SAM2 checkpoint')

    # Ensemble / inference settings
    parser.add_argument('--w1', type=float, default=0.50,
                        help='Weight for UNet++ in ensemble (SAM2 weight = 1-w1)')
    parser.add_argument('--no_tta', action='store_true',
                        help='Disable Test-Time Augmentation (faster)')
    parser.add_argument('--save_overlay', action='store_true',
                        help='Save semi-transparent overlay on original image')

    args = parser.parse_args()

    # ── Validate input ────────────────────────────────────────────────────
    if not args.image_dir and not args.image_path:
        parser.error("Provide either --image_dir or --image_path")

    image_paths = collect_image_paths(args.image_dir, args.image_path)
    if len(image_paths) == 0:
        print(f"❌ No images found. Supported formats: {', '.join(IMAGE_EXTENSIONS)}")
        sys.exit(1)

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predict_fn = predict_no_tta if args.no_tta else predict_with_tta

    # ── Output dirs ───────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    masks_dir = os.path.join(args.output_dir, 'masks')
    color_dir = os.path.join(args.output_dir, 'masks_color')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(color_dir, exist_ok=True)
    if args.save_overlay:
        overlay_dir = os.path.join(args.output_dir, 'overlays')
        os.makedirs(overlay_dir, exist_ok=True)

    # ── Print banner ──────────────────────────────────────────────────────
    print("=" * 60)
    print("  Offroad Segmentation — Inference")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Model       : {args.model}")
    if args.model == 'ensemble':
        print(f"  Weights     : UNet++={args.w1:.2f}, SAM2={1-args.w1:.2f}")
    print(f"  TTA         : {'OFF' if args.no_tta else 'ON (horizontal flip)'}")
    print(f"  Images      : {len(image_paths)}")
    print(f"  Evaluation  : {'YES (masks provided)' if args.mask_dir else 'NO (prediction only)'}")
    print(f"  Output      : {args.output_dir}")
    print("=" * 60)

    # ── Download checkpoints if needed ─────────────────────────────────
    checkpoint_dir = os.path.dirname(args.unetpp_path)
    download_checkpoints(checkpoint_dir)

    # ── Load model(s) ────────────────────────────────────────────────────
    use_unetpp = args.model in ('ensemble', 'unetpp')
    use_sam2 = args.model in ('ensemble', 'sam2')

    model_unetpp, model_sam2 = None, None

    if use_unetpp:
        print("\n🏗️  Loading UNet++ (EfficientNet-B4)...")
        if not os.path.exists(args.unetpp_path):
            print(f"   ❌ Checkpoint not found: {args.unetpp_path}")
            print("   Please ensure the checkpoint was downloaded correctly.")
            sys.exit(1)
        model_unetpp = load_unetpp(args.unetpp_path, device)

    if use_sam2:
        print("\n🏗️  Loading SAM2-Large...")
        if not os.path.exists(args.sam2_path):
            print(f"   ❌ Checkpoint not found: {args.sam2_path}")
            print("   Please ensure the checkpoint was downloaded correctly.")
            sys.exit(1)
        model_sam2 = load_sam2(args.sam2_path, device)

    # ── Inference loop ───────────────────────────────────────────────────
    print(f"\n🚀 Running inference on {len(image_paths)} image(s)...\n")

    # For optional evaluation
    evaluate = args.mask_dir is not None and os.path.isdir(args.mask_dir)
    all_iou, all_class_iou = [], []

    for img_path in tqdm(image_paths, desc="Inference", unit="img"):
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]

        # Load image
        pil_image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil_image.size
        output_size = (orig_h, orig_w)

        # ── Predict ──────────────────────────────────────────────────
        probs_list = []
        weights = []

        if model_unetpp is not None:
            inp = preprocess(pil_image, target_size=(544, 960)).to(device)
            probs_unetpp = predict_fn(model_unetpp, inp, output_size, device)
            probs_list.append(probs_unetpp)
            weights.append(args.w1 if args.model == 'ensemble' else 1.0)

        if model_sam2 is not None:
            inp = preprocess(pil_image, target_size=(1024, 1024)).to(device)
            probs_sam2 = predict_fn(model_sam2, inp, output_size, device)
            probs_list.append(probs_sam2)
            weights.append((1.0 - args.w1) if args.model == 'ensemble' else 1.0)

        # Weighted average
        ensemble_probs = sum(w * p for w, p in zip(weights, probs_list))
        if args.model == 'ensemble':
            ensemble_probs = ensemble_probs  # weights already sum to 1
        pred_mask = torch.argmax(ensemble_probs, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # ── Save outputs ─────────────────────────────────────────────
        # Raw class-ID mask
        Image.fromarray(pred_mask).save(os.path.join(masks_dir, f'{base_name}_pred.png'))

        # Color mask
        color_mask = mask_to_color(pred_mask)
        Image.fromarray(color_mask).save(os.path.join(color_dir, f'{base_name}_color.png'))

        # Optional overlay
        if args.save_overlay:
            img_resized = pil_image.resize((pred_mask.shape[1], pred_mask.shape[0]))
            img_arr = np.array(img_resized).astype(np.float32)
            overlay = (0.55 * img_arr + 0.45 * color_mask.astype(np.float32)).astype(np.uint8)
            Image.fromarray(overlay).save(os.path.join(overlay_dir, f'{base_name}_overlay.png'))

        # ── Optional evaluation ──────────────────────────────────────
        if evaluate:
            mask_path = os.path.join(args.mask_dir, filename)
            if not os.path.exists(mask_path):
                # Try common alternative extensions
                for alt_ext in ['.png', '.jpg', '.tif', '.bmp']:
                    alt_path = os.path.join(args.mask_dir, base_name + alt_ext)
                    if os.path.exists(alt_path):
                        mask_path = alt_path
                        break
            if os.path.exists(mask_path):
                gt_mask = np.array(Image.open(mask_path))
                gt_mask = convert_mask_fast(Image.fromarray(gt_mask))
                # Resize prediction to match GT if needed
                if gt_mask.shape != pred_mask.shape:
                    pred_resized = np.array(
                        Image.fromarray(pred_mask).resize(
                            (gt_mask.shape[1], gt_mask.shape[0]),
                            resample=Image.NEAREST
                        )
                    )
                else:
                    pred_resized = pred_mask
                miou, ciou = compute_iou(pred_resized, gt_mask)
                all_iou.append(miou)
                all_class_iou.append(ciou)

    # ── Save legend ──────────────────────────────────────────────────────
    save_legend(args.output_dir)

    # ── Print summary ────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  ✅ Inference complete — {len(image_paths)} images processed")
    print(f"{'=' * 60}")
    print(f"  📂 Outputs saved to: {args.output_dir}/")
    print(f"     masks/       — Raw prediction masks (class IDs)")
    print(f"     masks_color/ — Color-coded segmentation maps")
    if args.save_overlay:
        print(f"     overlays/    — Semi-transparent overlays on originals")
    print(f"     class_legend.png — Class-to-color reference")

    # ── Evaluation report ────────────────────────────────────────────────
    if evaluate and len(all_iou) > 0:
        mean_iou = np.nanmean(all_iou)
        avg_class_iou = np.nanmean(all_class_iou, axis=0)

        print(f"\n{'=' * 60}")
        print(f"  📊 EVALUATION RESULTS")
        print(f"{'=' * 60}")
        print(f"  Evaluated on : {len(all_iou)} images with ground-truth")
        print(f"  Mean IoU     : {mean_iou:.4f}")
        print(f"\n  Per-Class IoU:")
        print(f"  {'─' * 35}")
        for name, iou in zip(CLASS_NAMES, avg_class_iou):
            val = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
            print(f"    {name:<20}: {val}")
        print(f"{'=' * 60}")

        # Save evaluation to file
        eval_path = os.path.join(args.output_dir, 'evaluation_metrics.txt')
        with open(eval_path, 'w') as f:
            model_label = args.model.upper()
            f.write(f"EVALUATION RESULTS ({model_label})\n")
            f.write("=" * 50 + "\n")
            f.write(f"Mean IoU:          {mean_iou:.4f}\n")
            f.write("=" * 50 + "\n\n")
            f.write("Per-Class IoU:\n")
            f.write("-" * 40 + "\n")
            for name, iou in zip(CLASS_NAMES, avg_class_iou):
                val = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
                f.write(f"  {name:<20}: {val}\n")
        print(f"\n  Saved to: {eval_path}")


if __name__ == "__main__":
    main()
