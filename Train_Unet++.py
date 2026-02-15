"""
Offroad Segmentation - Training Script with Optuna Hyperparameter Tuning
=========================================================================
PHASE 1 ─ Optuna HPO:   N_TRIALS trials × TUNE_EPOCHS each on GPU
                         MedianPruner kills bad trials early.
PHASE 2 ─ Final Train:  Retrain with best params for FINAL_EPOCHS.

Usage:
    python train_with_optuna.py             # run tuning + final training
    python train_with_optuna.py --skip-tune # skip tuning, use saved best_params.json
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import numpy as np
import os
import random
import zipfile
import json
import warnings
import argparse
from tqdm import tqdm
from PIL import Image

# ── Optuna ────────────────────────────────────────────────────────────────────
try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError:
    print("Optuna not found. Installing …")
    os.system("pip install optuna")
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# ⚙️  GLOBAL TUNING CONFIG  (edit here)
# ============================================================================
N_TRIALS        = 20          # How many Optuna trials to run
TUNE_EPOCHS     = 6           # Epochs per trial (keep low for speed)
FINAL_EPOCHS    = 30          # Epochs for the final best-param run
BEST_PARAMS_FILE = "best_params.json"

# Image resolution (keep fixed across all trials for fair comparison)
H, W = 544, 960

# ============================================================================
# 🔁  REPRODUCIBILITY
# ============================================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed(42)

# ============================================================================
# 📂  DATASET DOWNLOAD
# ============================================================================
def download_dataset(dataset_dir: str):
    zip_path = dataset_dir + ".zip"
    file_id  = "1ULLTCsjH4HEaB-stWzeDQq9_dY8UEyr7"
    url      = f"https://drive.google.com/uc?id={file_id}"
    print(f"Dataset not found at {dataset_dir}. Downloading …")
    os.makedirs(os.path.dirname(dataset_dir), exist_ok=True)
    try:
        import gdown
    except ImportError:
        os.system("pip install gdown"); import gdown
    gdown.download(url, zip_path, quiet=False)
    print(f"Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(os.path.dirname(dataset_dir))
    if os.path.exists(zip_path):
        os.remove(zip_path)
    print("Dataset ready!")

# ============================================================================
# 🗺️  MASK CONVERSION
# ============================================================================
VALUE_MAP = {
    0: 0,       # background
    100: 1,     # Trees
    200: 2,     # Lush Bushes
    300: 3,     # Dry Grass
    500: 4,     # Dry Bushes
    550: 5,     # Ground Clutter
    700: 6,     # Logs
    800: 7,     # Rocks
    7100: 8,    # Landscape
    10000: 9,   # Sky
}

def convert_mask(mask: Image.Image) -> Image.Image:
    arr     = np.array(mask)
    if arr.ndim == 3 and arr.shape[2] == 3:
        raise RuntimeError("RGB mask detected. Define a COLOR_MAP for RGB→ClassID mapping.")
    new_arr = np.full_like(arr, 255, dtype=np.uint8)
    for raw, cls in VALUE_MAP.items():
        new_arr[arr == raw] = cls
    return Image.fromarray(new_arr)

# ============================================================================
# 📦  DATASET
# ============================================================================
class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None, augment=False,
                 aug_scale=(0.9, 1.1)):
        self.image_dir      = os.path.join(data_dir, "Color_Images")
        self.masks_dir      = os.path.join(data_dir, "Segmentation")
        self.transform      = transform
        self.mask_transform = mask_transform
        self.augment        = augment
        self.aug_scale      = aug_scale                     # ← tunable
        self.data_ids       = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id  = self.data_ids[idx]
        image    = Image.open(os.path.join(self.image_dir, data_id)).convert("RGB")
        mask     = Image.open(os.path.join(self.masks_dir, data_id))
        mask     = convert_mask(mask)

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)
            if random.random() > 0.5:
                i, j, h, w = transforms.RandomResizedCrop.get_params(
                    image, scale=self.aug_scale, ratio=(1.0, 1.0)
                )
                image = TF.resized_crop(image, i, j, h, w, size=image.size,
                                        interpolation=TF.InterpolationMode.BILINEAR)
                mask  = TF.resized_crop(mask,  i, j, h, w, size=image.size,
                                        interpolation=TF.InterpolationMode.NEAREST)
            if random.random() > 0.2:
                image = transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05)(image)

        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        mask = torch.from_numpy(np.array(mask)).long()
        return image, mask

# ============================================================================
# 📐  IoU METRIC
# ============================================================================
def compute_iou(pred, target, num_classes=10, ignore_index=255) -> float:
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    iou_list = []
    for cls in range(num_classes):
        p = pred   == cls
        t = target == cls
        inter = (p & t).sum().float()
        union = (p | t).sum().float()
        if union == 0:
            iou_list.append(float("nan"))
        else:
            iou_list.append((inter / union).item())
    return float(np.nanmean(iou_list))

# ============================================================================
# 🎲  LOSS FUNCTIONS
# ============================================================================
class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth      = smooth

    def forward(self, logits, targets):
        probs      = torch.softmax(logits, dim=1)
        valid_mask = targets != 255
        tgt_safe   = targets.clone(); tgt_safe[~valid_mask] = 0
        tgt_oh     = torch.nn.functional.one_hot(tgt_safe, self.num_classes) \
                         .permute(0, 3, 1, 2).float()
        tgt_oh    *= valid_mask.unsqueeze(1).float()
        dims       = (0, 2, 3)
        inter      = torch.sum(probs * tgt_oh, dim=dims)
        card       = torch.sum(probs + tgt_oh, dim=dims)
        dice       = (2.0 * inter + self.smooth) / (card + self.smooth)
        return 1.0 - torch.mean(dice)


class CombinedLoss(nn.Module):
    def __init__(self, num_classes: int, alpha: float = 0.7, beta: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.ce    = nn.CrossEntropyLoss(ignore_index=255)
        self.dice  = DiceLoss(num_classes)

    def forward(self, logits, targets):
        return self.alpha * self.ce(logits, targets) + \
               self.beta  * self.dice(logits, targets)

# ============================================================================
# 🏗️  MODEL FACTORY
# ============================================================================
SUPPORTED_ENCODERS = [
    "efficientnet-b3",
    "efficientnet-b4",
    "resnet50",
    "mobilenet_v2",
]

def build_model(encoder_name: str, num_classes: int, device) -> nn.Module:
    try:
        import timm  # noqa: F401
    except ImportError:
        os.system("pip install timm"); import timm  # noqa: F401
    model = smp.UnetPlusPlus(
        encoder_name    = encoder_name,
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = num_classes,
        decoder_use_batchnorm = True,
    )
    return model.to(device)

# ============================================================================
# 🔧  TRANSFORMS FACTORY
# ============================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_transforms():
    img_tf = transforms.Compose([
        transforms.Resize((H, W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    mask_tf = transforms.Compose([
        transforms.Resize((H, W), interpolation=transforms.InterpolationMode.NEAREST),
    ])
    return img_tf, mask_tf

# ============================================================================
# 🔄  TRAIN / VALIDATE LOOPS
# ============================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, num_classes):
    model.train()
    total_loss = 0.0
    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        if labels.ndim == 4:
            labels = labels.squeeze(1)
        labels = labels.long()
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)
        assert not torch.isnan(loss), "NaN loss detected!"
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss, iou_scores = 0.0, []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Val", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if labels.ndim == 4:
                labels = labels.squeeze(1)
            labels = labels.long()
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss   = criterion(logits, labels)
            total_loss += loss.item()
            iou_scores.append(compute_iou(logits, labels, num_classes))
    return total_loss / len(loader), float(np.mean(iou_scores))

# ============================================================================
# 🔬  OPTUNA OBJECTIVE
# ============================================================================
def objective(trial: optuna.Trial, data_dir: str, val_dir: str,
              num_classes: int, device) -> float:
    """
    Samples a hyperparameter configuration, trains for TUNE_EPOCHS,
    and returns the best validation IoU achieved.
    Pruned trials are terminated early by MedianPruner.
    """
    # ── 1. Sample Hyperparameters ─────────────────────────────────────────
    encoder      = trial.suggest_categorical("encoder",      SUPPORTED_ENCODERS)
    lr           = trial.suggest_float("lr",           1e-5,  5e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6,  1e-3, log=True)
    batch_size   = trial.suggest_categorical("batch_size",   [2, 4, 6])
    loss_type    = trial.suggest_categorical("loss_type",    ["ce", "combined"])
    alpha        = trial.suggest_float("alpha",        0.4,   0.9)  # CE weight in combined
    aug_min      = trial.suggest_float("aug_scale_min", 0.75,  0.95)

    beta = 1.0 - alpha   # Dice weight in combined

    print(f"\n[Trial {trial.number}] "
          f"encoder={encoder}, lr={lr:.2e}, wd={weight_decay:.2e}, "
          f"bs={batch_size}, loss={loss_type}(α={alpha:.2f}), "
          f"aug_min={aug_min:.2f}")

    # ── 2. Data ───────────────────────────────────────────────────────────
    img_tf, mask_tf = get_transforms()
    trainset = MaskDataset(data_dir, transform=img_tf, mask_transform=mask_tf,
                           augment=True, aug_scale=(aug_min, 1.1))
    valset   = MaskDataset(val_dir,  transform=img_tf, mask_transform=mask_tf,
                           augment=False)
    # Use fewer workers inside Optuna to avoid resource contention
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(valset,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True, drop_last=False)

    # ── 3. Model ──────────────────────────────────────────────────────────
    model = build_model(encoder, num_classes, device)

    # ── 4. Loss ───────────────────────────────────────────────────────────
    if loss_type == "ce":
        criterion = nn.CrossEntropyLoss(ignore_index=255).to(device)
    else:
        criterion = CombinedLoss(num_classes, alpha=alpha, beta=beta).to(device)

    # ── 5. Optimizer & Scheduler ──────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TUNE_EPOCHS, eta_min=lr * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # ── 6. Short Training Loop with Pruning ───────────────────────────────
    best_iou = 0.0
    for epoch in range(TUNE_EPOCHS):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, num_classes)
        val_loss, mean_iou = validate(
            model, val_loader, criterion, device, num_classes)
        scheduler.step()

        if mean_iou > best_iou:
            best_iou = mean_iou

        print(f"  Epoch {epoch+1}/{TUNE_EPOCHS} │ "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"IoU={mean_iou:.4f}  (best={best_iou:.4f})")

        # Report to Optuna and check for pruning
        trial.report(mean_iou, step=epoch)
        if trial.should_prune():
            print(f"  ✂️  Trial {trial.number} pruned at epoch {epoch+1}.")
            raise optuna.exceptions.TrialPruned()

    # Free GPU memory between trials
    del model, optimizer, scaler, criterion
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_iou

# ============================================================================
# 🏆  FINAL TRAINING WITH BEST PARAMS
# ============================================================================
def final_train(best_params: dict, data_dir: str, val_dir: str,
                num_classes: int, device, output_dir: str):
    print("\n" + "="*60)
    print("🏁  FINAL TRAINING WITH BEST HYPERPARAMETERS")
    print("="*60)
    print(json.dumps(best_params, indent=2))

    encoder      = best_params["encoder"]
    lr           = best_params["lr"]
    weight_decay = best_params["weight_decay"]
    batch_size   = best_params["batch_size"]
    loss_type    = best_params["loss_type"]
    alpha        = best_params["alpha"]
    aug_min      = best_params["aug_scale_min"]
    beta         = 1.0 - alpha

    # ── Transforms & Data ─────────────────────────────────────────────────
    img_tf, mask_tf = get_transforms()
    trainset = MaskDataset(data_dir, transform=img_tf, mask_transform=mask_tf,
                           augment=True, aug_scale=(aug_min, 1.1))
    valset   = MaskDataset(val_dir,  transform=img_tf, mask_transform=mask_tf,
                           augment=False)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(valset,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True, drop_last=False)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(encoder, num_classes, device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Encoder: {encoder}  │  Trainable params: {total_params:,}")

    # ── Loss ──────────────────────────────────────────────────────────────
    if loss_type == "ce":
        criterion = nn.CrossEntropyLoss(ignore_index=255).to(device)
    else:
        criterion = CombinedLoss(num_classes, alpha=alpha, beta=beta).to(device)

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINAL_EPOCHS, eta_min=lr * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_iou = 0.0
    history  = []

    for epoch in range(FINAL_EPOCHS):
        print(f"\nEpoch {epoch+1}/{FINAL_EPOCHS}")
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, num_classes)
        val_loss, mean_iou = validate(
            model, val_loader, criterion, device, num_classes)
        scheduler.step()

        history.append({"epoch": epoch+1,
                         "train_loss": train_loss,
                         "val_loss": val_loss,
                         "mean_iou": mean_iou})
        print(f"Train Loss: {train_loss:.4f}  │  "
              f"Val Loss: {val_loss:.4f}  │  Mean IoU: {mean_iou:.4f}")

        if mean_iou > best_iou:
            best_iou = mean_iou
            ckpt = {
                "epoch"              : epoch + 1,
                "model_state_dict"   : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_iou"           : best_iou,
                "best_params"        : best_params,
            }
            torch.save(ckpt, os.path.join(output_dir, "best_model.pth"))
            print(f"🚀  New Best IoU: {best_iou:.4f} → saved.")

    # Save training history
    hist_path = os.path.join(output_dir, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n✅  Training complete.  Best Mean IoU: {best_iou:.4f}")
    print(f"📊  History saved to {hist_path}")
    return best_iou

# ============================================================================
# 🚀  MAIN
# ============================================================================
def main():
    # Declare globals at the very top — Python requires this before any use
    global TUNE_EPOCHS, FINAL_EPOCHS

    parser = argparse.ArgumentParser(description="Offroad Segmentation + Optuna HPO")
    parser.add_argument("--skip-tune", action="store_true",
                        help="Skip Optuna tuning and load best_params.json directly.")
    parser.add_argument("--n-trials",  type=int, default=N_TRIALS,
                        help=f"Number of Optuna trials (default: {N_TRIALS}).")
    parser.add_argument("--tune-epochs", type=int, default=TUNE_EPOCHS,
                        help=f"Epochs per trial (default: {TUNE_EPOCHS}).")
    parser.add_argument("--final-epochs", type=int, default=FINAL_EPOCHS,
                        help=f"Epochs for final training (default: {FINAL_EPOCHS}).")
    args = parser.parse_args()

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Paths ─────────────────────────────────────────────────────────────
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    root_data    = os.path.join(script_dir, "Offroad_Segmentation_Training_Dataset")
    data_dir     = os.path.join(root_data, "train")
    val_dir      = os.path.join(root_data, "val")
    output_dir   = os.path.join(script_dir, "checkpoints")
    os.makedirs(output_dir, exist_ok=True)

    params_path  = os.path.join(output_dir, BEST_PARAMS_FILE)
    num_classes  = 10

    # Optionally auto-download
    if not os.path.exists(data_dir):
        download_dataset(root_data)

    # ── Phase 1: Optuna HPO ───────────────────────────────────────────────
    if args.skip_tune:
        if not os.path.exists(params_path):
            raise FileNotFoundError(
                f"--skip-tune requested but {params_path} not found. "
                "Run without --skip-tune first."
            )
        print(f"⏭️  Skipping tuning. Loading params from {params_path}")
        with open(params_path) as f:
            best_params = json.load(f)
    else:
        # Update module-level constants from CLI args
        TUNE_EPOCHS   = args.tune_epochs
        FINAL_EPOCHS  = args.final_epochs

        print(f"\n{'='*60}")
        print(f"🔬  PHASE 1: Optuna Hyperparameter Tuning")
        print(f"    Trials: {args.n_trials}  |  Epochs/trial: {TUNE_EPOCHS}")
        print(f"{'='*60}\n")

        study = optuna.create_study(
            direction = "maximize",
            sampler   = TPESampler(seed=42),
            pruner    = MedianPruner(
                n_startup_trials  = 5,    # Don't prune the first 5 trials
                n_warmup_steps    = 2,    # Don't prune within first 2 epochs
                interval_steps    = 1,
            ),
            study_name = "offroad_seg_hpo",
        )

        study.optimize(
            lambda trial: objective(
                trial, data_dir, val_dir, num_classes, device),
            n_trials   = args.n_trials,
            gc_after_trial = True,        # Force GC + CUDA cache clear between trials
        )

        # ── Report Results ────────────────────────────────────────────────
        print("\n" + "="*60)
        print("📋  OPTUNA TUNING RESULTS")
        print("="*60)
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        pruned    = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.PRUNED]
        print(f"  Completed trials : {len(completed)}")
        print(f"  Pruned trials    : {len(pruned)}")
        print(f"\n  Best IoU         : {study.best_value:.4f}")
        print(f"  Best Params:")
        for k, v in study.best_params.items():
            print(f"    {k:20s}: {v}")

        best_params = study.best_params
        with open(params_path, "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"\n💾  Best params saved → {params_path}")

        # Optional: save full Optuna summary
        summary_path = os.path.join(output_dir, "optuna_trials_summary.json")
        summary = []
        for t in study.trials:
            summary.append({
                "number"    : t.number,
                "state"     : str(t.state),
                "value"     : t.value,
                "params"    : t.params,
                "duration_s": (t.datetime_complete - t.datetime_start
                               ).total_seconds() if t.datetime_complete else None,
            })
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"📑  Full trials summary saved → {summary_path}")

    # ── Phase 2: Final Training ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"🏁  PHASE 2: Final Training  ({FINAL_EPOCHS} epochs)")
    print(f"{'='*60}")
    final_train(best_params, data_dir, val_dir, num_classes, device, output_dir)


if __name__ == "__main__":
    main()