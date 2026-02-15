import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import numpy as np
import os
import random
import zipfile
import warnings
from tqdm import tqdm
from PIL import Image
import torch.nn.functional as F

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# INSTALL SAM2
# ============================================================================
def install_sam2():
    try:
        from sam2.build_sam import build_sam2
        print("✅ SAM2 already installed")
        return True
    except ImportError:
        print("📦 Installing SAM2...")
        os.system('pip install git+https://github.com/facebookresearch/segment-anything-2.git')
        return True

install_sam2()
from sam2.build_sam import build_sam2

# ============================================================================
# H100-OPTIMIZED CONFIGURATION
# ============================================================================
class Config:
    SAM2_MODEL_CFG = "sam2_hiera_l"
    SAM2_CHECKPOINT = None
    
    FREEZE_IMAGE_ENCODER = False
    USE_PROGRESSIVE_UNFREEZING = True
    
    BATCH_SIZE = 6
    GRADIENT_ACCUMULATION_STEPS = 4
    
    USE_MULTISCALE_TRAINING = True
    SCALES = [(896, 896), (1024, 1024), (1152, 1152)]
    
    NUM_EPOCHS = 60
    WARMUP_EPOCHS = 3
    LEARNING_RATE = 5e-5
    ENCODER_LR = 1e-5
    MIN_LR = 1e-7
    WEIGHT_DECAY = 1e-4
    
    IMG_HEIGHT = 1024
    IMG_WIDTH = 1024
    NUM_CLASSES = 10
    IGNORE_INDEX = 255
    
    CLASS_WEIGHTS = [1.0, 2.0, 10.0, 1.5, 3.0, 15.0, 5.0, 8.0, 1.0, 0.5]
    
    USE_FOCAL_LOSS = True
    FOCAL_GAMMA = 2.0
    USE_LABEL_SMOOTHING = True
    SMOOTHING = 0.1
    USE_DICE = True
    DICE_WEIGHT = 0.5
    CE_WEIGHT = 0.5
    
    USE_ADVANCED_AUG = True
    MIXUP_PROB = 0.3
    CUTMIX_PROB = 0.3
    
    # torch.compile disabled due to CUDA graphs incompatibility with SAM2 + gradient accumulation
    # Active optimizations: Mixed Precision (AMP), TF32, Gradient Accumulation, Pin Memory, Persistent Workers
    COMPILE_MODEL = False  # DISABLED: torch.compile has CUDA graphs issues with SAM2 + gradient accumulation
    USE_FLASH_ATTENTION = True
    
    EARLY_STOPPING_PATIENCE = 15
    SEED = 42
    NUM_WORKERS = 8

config = Config()

def get_script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.getcwd()

def download_sam2_checkpoint(model_cfg):
    checkpoint_urls = {
        'sam2_hiera_t': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt',
        'sam2_hiera_s': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt',
        'sam2_hiera_b+': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt',
        'sam2_hiera_l': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt',
    }
    checkpoint_names = {
        'sam2_hiera_t': 'sam2_hiera_tiny.pt',
        'sam2_hiera_s': 'sam2_hiera_small.pt',
        'sam2_hiera_b+': 'sam2_hiera_base_plus.pt',
        'sam2_hiera_l': 'sam2_hiera_large.pt',
    }
    
    checkpoint_path = checkpoint_names.get(model_cfg)
    if checkpoint_path and not os.path.exists(checkpoint_path):
        print(f"📥 Downloading SAM2 checkpoint: {model_cfg}...")
        url = checkpoint_urls.get(model_cfg)
        if url:
            os.system(f'wget -q --show-progress {url}')
    return checkpoint_path

def download_dataset(dataset_dir):
    """Fixed Google Drive download using gdown"""
    if os.path.exists(dataset_dir) and os.path.exists(os.path.join(dataset_dir, 'train')):
        print("✅ Dataset already exists")
        return
    
    zip_path = dataset_dir + ".zip"
    file_id = '1ULLTCsjH4HEaB-stWzeDQq9_dY8UEyr7'
    
    print(f"📥 Downloading dataset...")
    os.makedirs(os.path.dirname(dataset_dir) if os.path.dirname(dataset_dir) else '.', exist_ok=True)
    
    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        os.system('pip install -q gdown')
        import gdown
    
    url = f'https://drive.google.com/uc?id={file_id}'
    
    try:
        gdown.download(url, zip_path, quiet=False)
    except Exception as e:
        print(f"gdown failed: {e}")
        print("Trying alternative method...")
        os.system(f'gdown {file_id} -O {zip_path}')
    
    if not os.path.exists(zip_path):
        raise RuntimeError(f"Failed to download dataset. Please download manually from: {url}")
    
    if os.path.getsize(zip_path) < 10000:
        os.remove(zip_path)
        raise RuntimeError(f"Download failed. File too small. Please download manually from: {url}")
    
    print(f"📦 Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(os.path.dirname(dataset_dir) if os.path.dirname(dataset_dir) else '.')
    
    if os.path.exists(zip_path):
        os.remove(zip_path)
    
    print("✅ Dataset ready!")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

set_seed(config.SEED)

# ============================================================================
# DATA PROCESSING
# ============================================================================
VALUE_MAP = {0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9}

MAX_VAL = max(VALUE_MAP.keys()) + 1
LOOKUP_TABLE = np.full(MAX_VAL, config.IGNORE_INDEX, dtype=np.uint8)
for k, v in VALUE_MAP.items():
    LOOKUP_TABLE[k] = v

def convert_mask_fast(mask):
    arr = np.array(mask)
    arr_safe = np.clip(arr, 0, MAX_VAL - 1)
    new_arr = LOOKUP_TABLE[arr_safe]
    new_arr[arr >= MAX_VAL] = config.IGNORE_INDEX
    return Image.fromarray(new_arr)

# ============================================================================
# AUGMENTATION
# ============================================================================
def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y):
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    lam = np.random.beta(1.0, 1.0)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    y_a, y_b = y, y[index]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

# ============================================================================
# SAM2 MODEL
# ============================================================================
def get_encoder_output_dim(sam2_model, device):
    sam2_model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 1024, 1024).to(device)
        encoder_output = sam2_model.image_encoder(dummy_input)
        
        if isinstance(encoder_output, dict):
            if 'vision_features' in encoder_output:
                encoder_output = encoder_output['vision_features']
            elif 'image_embed' in encoder_output:
                encoder_output = encoder_output['image_embed']
            else:
                encoder_output = list(encoder_output.values())[-1]
        
        return encoder_output.shape[1]

class SAM2SegmentationHead(nn.Module):
    def __init__(self, encoder_embed_dim, num_classes):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Conv2d(encoder_embed_dim, 512, 1),
            nn.GroupNorm(32, 512),
            nn.GELU(),
            
            nn.ConvTranspose2d(512, 256, 2, 2),
            nn.GroupNorm(32, 256),
            nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(32, 256),
            nn.GELU(),
            
            nn.ConvTranspose2d(256, 128, 2, 2),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            
            nn.ConvTranspose2d(128, 64, 2, 2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            
            nn.ConvTranspose2d(64, 32, 2, 2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            
            nn.Conv2d(32, num_classes, 1)
        )
    
    def forward(self, x):
        return self.decoder(x)

class SAM2ForSemanticSegmentation(nn.Module):
    def __init__(self, sam2_model, num_classes, device, freeze_encoder=False):
        super().__init__()
        self.sam2 = sam2_model
        self.num_classes = num_classes
        self.freeze_encoder = freeze_encoder
        
        if hasattr(self.sam2, 'prompt_encoder'):
            for param in self.sam2.prompt_encoder.parameters():
                param.requires_grad = False
        
        if hasattr(self.sam2, 'mask_decoder'):
            for param in self.sam2.mask_decoder.parameters():
                param.requires_grad = False
        
        if freeze_encoder:
            for param in self.sam2.image_encoder.parameters():
                param.requires_grad = False
            print("🔒 Encoder frozen (will unfreeze progressively)")
        else:
            print("🔓 Training full model")
        
        encoder_dim = get_encoder_output_dim(sam2_model, device)
        print(f"   Encoder dim: {encoder_dim}")
        self.seg_head = SAM2SegmentationHead(encoder_dim, num_classes)
    
    def unfreeze_encoder(self):
        if self.freeze_encoder:
            for param in self.sam2.image_encoder.parameters():
                param.requires_grad = True
            self.freeze_encoder = False
            print("🔓 Encoder unfrozen!")
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        if H != 1024 or W != 1024:
            x = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
        
        image_embeddings = self.sam2.image_encoder(x)
        
        if isinstance(image_embeddings, dict):
            if 'vision_features' in image_embeddings:
                image_embeddings = image_embeddings['vision_features']
            elif 'image_embed' in image_embeddings:
                image_embeddings = image_embeddings['image_embed']
            else:
                image_embeddings = list(image_embeddings.values())[-1]
        
        logits = self.seg_head(image_embeddings)
        
        if H != 1024 or W != 1024:
            logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
        
        return logits

# ============================================================================
# DATASET
# ============================================================================
class MaskDataset(Dataset):
    def __init__(self, data_dir, img_size=(1024, 1024), augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.img_size = img_size
        self.augment = augment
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

        if self.augment:
            if random.random() > 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() > 0.5:
                image, mask = TF.vflip(image), TF.vflip(mask)
            if random.random() > 0.5:
                angle = random.uniform(-30, 30)
                image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=config.IGNORE_INDEX)
            if random.random() > 0.3:
                i, j, h, w = transforms.RandomResizedCrop.get_params(
                    image, scale=(0.7, 1.0), ratio=(0.85, 1.15))
                image = TF.resized_crop(image, i, j, h, w, size=image.size, interpolation=TF.InterpolationMode.BILINEAR)
                mask = TF.resized_crop(mask, i, j, h, w, size=image.size, interpolation=TF.InterpolationMode.NEAREST)
            if random.random() > 0.2:
                jitter = transforms.ColorJitter(0.5, 0.5, 0.5, 0.2)
                image = jitter(image)
            if random.random() > 0.5:
                image = TF.gaussian_blur(image, random.choice([3, 5, 7]), random.uniform(0.1, 2.5))
            if random.random() > 0.5:
                image = TF.adjust_sharpness(image, random.uniform(0.5, 2.5))

        image = TF.resize(image, self.img_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.img_size, interpolation=TF.InterpolationMode.NEAREST)
        
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        
        return image, mask

# ============================================================================
# LOSS - FIXED DEVICE HANDLING
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=255, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.class_weights = class_weights
        
    def forward(self, inputs, targets):
        # FIXED: Move weights to correct device
        weights = self.class_weights.to(inputs.device) if self.class_weights is not None else None
        
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', 
                                  ignore_index=self.ignore_index,
                                  weight=weights)
        
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        valid_mask = (targets != self.ignore_index)
        return focal_loss[valid_mask].mean() if valid_mask.sum() > 0 else focal_loss.mean()

class ImbalancedCombinedLoss(nn.Module):
    def __init__(self, num_classes, class_weights, alpha=0.5, beta=0.5, gamma=2.0):
        super().__init__()
        self.alpha, self.beta, self.num_classes, self.smooth = alpha, beta, num_classes, 1e-6
        self.class_weights = torch.FloatTensor(class_weights)
        self.focal = FocalLoss(alpha=0.25, gamma=gamma, ignore_index=config.IGNORE_INDEX, class_weights=self.class_weights)

    def dice_loss(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        valid_mask = (targets != config.IGNORE_INDEX)
        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0
        targets_one_hot = F.one_hot(targets_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        targets_one_hot = targets_one_hot * valid_mask.unsqueeze(1).float()
        
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        
        if self.class_weights.device != dice.device:
            self.class_weights = self.class_weights.to(dice.device)
        dice = dice * self.class_weights
        return 1.0 - dice.sum() / self.class_weights.sum()

    def forward(self, logits, targets):
        if self.class_weights.device != logits.device:
            self.class_weights = self.class_weights.to(logits.device)
        return self.alpha * self.focal(logits, targets) + self.beta * self.dice_loss(logits, targets)

# ============================================================================
# METRICS
# ============================================================================
def compute_iou(pred, target, num_classes=10, ignore_index=255):
    pred = torch.argmax(pred, dim=1).detach().cpu().numpy().flatten()
    target = target.detach().cpu().numpy().flatten()
    
    iou_per_class = []
    for class_id in range(num_classes):
        if class_id == ignore_index: continue
        pred_inds, target_inds = pred == class_id, target == class_id
        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()
        iou_per_class.append(intersection / union if union > 0 else np.nan)
    return np.nanmean(iou_per_class)

# ============================================================================
# TRAINING
# ============================================================================
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)
    optimizer.zero_grad(set_to_none=True)
    
    for i, (imgs, labels) in enumerate(pbar):
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        use_mixup = False
        if config.USE_ADVANCED_AUG:
            r = random.random()
            if r < config.MIXUP_PROB:
                imgs, labels_a, labels_b, lam = mixup_data(imgs, labels)
                use_mixup = True
            elif r < config.MIXUP_PROB + config.CUTMIX_PROB:
                imgs, labels_a, labels_b, lam = cutmix_data(imgs, labels)
                use_mixup = True
        
        with torch.cuda.amp.autocast():
            logits = model(imgs)
            loss = (lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)) if use_mixup else criterion(logits, labels)
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS

        scaler.scale(loss).backward()
        
        if (i + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        
        current_loss = loss.item() * config.GRADIENT_ACCUMULATION_STEPS
        total_loss += current_loss
        pbar.set_postfix(loss=f"{current_loss:.4f}")
        
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    total_val_loss, iou_scores = 0.0, []
    
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Validation", leave=False):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            total_val_loss += loss.item()
            iou_scores.append(compute_iou(logits, labels, config.NUM_CLASSES, config.IGNORE_INDEX))
            
    return total_val_loss / len(dataloader), np.nanmean(iou_scores)

# ============================================================================
# MAIN
# ============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*80)
    print("🚀 H100-OPTIMIZED SAM2 TRAINING")
    print("="*80)
    print(f"Device: {device}")
    print(f"Model: SAM2-LARGE")
    print(f"Batch: {config.BATCH_SIZE} (Eff: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS})")
    print("="*80 + "\n")
    
    script_dir = get_script_dir()
    root_data_dir = os.path.join(script_dir, 'Offroad_Segmentation_Training_Dataset')
    output_dir = os.path.join(script_dir, 'checkpoints')
    os.makedirs(output_dir, exist_ok=True)
    
    download_dataset(root_data_dir)
    
    data_dir = os.path.join(root_data_dir, 'train')
    val_dir = os.path.join(root_data_dir, 'val')
    
    current_scale = config.SCALES[1] if config.USE_MULTISCALE_TRAINING else (config.IMG_HEIGHT, config.IMG_WIDTH)
    
    trainset = MaskDataset(data_dir, img_size=current_scale, augment=True)
    valset = MaskDataset(val_dir, img_size=(config.IMG_HEIGHT, config.IMG_WIDTH), augment=False)
    
    train_loader = DataLoader(trainset, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(valset, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=True)

    print(f"📁 Dataset: Train={len(trainset)}, Val={len(valset)}\n")
    
    print(f"🏗️  Loading SAM2-LARGE...")
    if config.SAM2_CHECKPOINT is None:
        config.SAM2_CHECKPOINT = download_sam2_checkpoint(config.SAM2_MODEL_CFG)
    
    sam2_model = build_sam2(config.SAM2_MODEL_CFG, config.SAM2_CHECKPOINT, device=str(device))
    
    model = SAM2ForSemanticSegmentation(sam2_model, num_classes=config.NUM_CLASSES, device=device, freeze_encoder=config.FREEZE_IMAGE_ENCODER)
    model.to(device)
    
    if config.COMPILE_MODEL and hasattr(torch, 'compile'):
        print("⚡ Compiling model...")
        model = torch.compile(model, mode='reduce-overhead')
    else:
        if not config.COMPILE_MODEL:
            print("ℹ️  torch.compile disabled (has CUDA graphs issues with SAM2 + gradient accumulation)")
            print("   Training will still be fast with: AMP, TF32, gradient accumulation, efficient data loading")
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable: {trainable_params:,}\n")

    loss_fn = ImbalancedCombinedLoss(config.NUM_CLASSES, config.CLASS_WEIGHTS, config.CE_WEIGHT, config.DICE_WEIGHT, config.FOCAL_GAMMA)
    loss_fn.to(device)

    encoder_params, decoder_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (encoder_params if 'image_encoder' in name else decoder_params).append(param)
    
    param_groups = []
    if encoder_params: param_groups.append({'params': encoder_params, 'lr': config.ENCODER_LR, 'weight_decay': config.WEIGHT_DECAY})
    if decoder_params: param_groups.append({'params': decoder_params, 'lr': config.LEARNING_RATE, 'weight_decay': config.WEIGHT_DECAY})
    
    optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=config.MIN_LR)
    scaler = torch.cuda.amp.GradScaler()

    best_iou, patience_counter = 0.0, 0
    
    print("🎯 Starting Training\n")
    
    for epoch in range(config.NUM_EPOCHS):
        if config.USE_MULTISCALE_TRAINING and epoch % 5 == 0 and epoch > 0:
            current_scale = random.choice(config.SCALES)
            trainset.img_size = current_scale
            print(f"📐 Scale: {current_scale}")
        
        if config.USE_PROGRESSIVE_UNFREEZING and config.FREEZE_IMAGE_ENCODER and epoch == 5:
            model.unfreeze_encoder()
            encoder_params = [p for n, p in model.named_parameters() if 'image_encoder' in n]
            optimizer.add_param_group({'params': encoder_params, 'lr': config.ENCODER_LR, 'weight_decay': config.WEIGHT_DECAY})
        
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, epoch+1)
        val_loss, mean_iou = validate(model, val_loader, loss_fn, device)
        
        scheduler.step()
        
        print(f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | IoU: {mean_iou:.4f}")
        
        if mean_iou > best_iou:
            print(f"🎉 Best: {mean_iou:.4f} (↑{mean_iou - best_iou:.4f})")
            best_iou, patience_counter = mean_iou, 0
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'best_iou': best_iou},
                      os.path.join(output_dir, "best_sam2_h100.pth"))
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print("\n🛑 Early stopping!")
                break
    
    print(f"\n✅ Complete! Best: {best_iou:.4f}")

if __name__ == "__main__":
    main()