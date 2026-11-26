"""
Test the U-Net model on all scenes in the samples_prepared folder.

Matches the preprocessing pipeline from ml_methods.ipynb:
  - 12 bands + 5 spectral indices = 17 features per pixel
  - Indices: NDVI, MOISTURE, NDWI, NDBI, BSI
  - Output one classification TIFF per scene with integer labels 1-4.
  - Do NOT assign unknown (0) — argmax over all 4 classes for every pixel.
  - The TIFF pixel values match the mask convention: 1=Greenery, 2=Sand,
    3=Water, 4=Cement.

Also produces (optional, for your own review):
  - Thematic map PNG per scene
  - Confusion matrix PNG + metrics (only when a Mask.tif is present)
  - Overall mIoU summary (only when masks are available)
"""

import os
import glob
import numpy as np
import torch
import rasterio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLES_FOLDER  = 'samples_prepared'
MODEL_FOLDER    = 'models'
BEST_MODEL_PATH = os.path.join(MODEL_FOLDER, 'unet_best.pth')
OUTPUT_FOLDER   = os.path.join(MODEL_FOLDER, 'samples_results')
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

PATCH_SIZE   = 128
STRIDE       = 64
CLASS_NAMES  = ['Greenery', 'Sand', 'Water', 'Cement']
CLASS_LABELS = [1, 2, 3, 4]

IN_CHANNELS = 17   # 12 bands + 5 spectral indices
NUM_CLASSES = 4

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

# ── Colour map ────────────────────────────────────────────────────────────────
COLORS = ['black', 'darkgreen', 'yellow', 'darkblue', 'gray']
CMAP   = mcolors.ListedColormap(COLORS)
NORM   = mcolors.BoundaryNorm([0, 1, 2, 3, 4, 5], CMAP.N)


# ═════════════════════════════════════════════════════════════════════════════
# Spectral indices  (5 indices → 17 features total)
# ═════════════════════════════════════════════════════════════════════════════

def compute_indices(bands):
    B2  = bands[1].astype(float)
    B3  = bands[2].astype(float)
    B4  = bands[3].astype(float)
    B8  = bands[7].astype(float)
    B8A = bands[8].astype(float)
    B11 = bands[10].astype(float)
    e   = 1e-10

    # NDVI: vegetation index — high for green areas, low for cities and water
    NDVI     = (B8  - B4)  / (B8  + B4  + e)
    # Moisture Index — detects water stress in plants
    MOISTURE = (B8A - B11) / (B8A + B11 + e)
    # NDWI: water index — high for water bodies
    NDWI     = (B3  - B8)  / (B3  + B8  + e)
    # NDBI: built-up index — high for urban/cement areas
    NDBI     = (B11 - B8)  / (B11 + B8  + e)
    # BSI: bare soil index — helps separate sand from cement
    BSI      = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + e)

    return np.stack([NDVI, MOISTURE, NDWI, NDBI, BSI], axis=0)


# ═════════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════════

def load_sample(location_name):
    """
    Load spectral TIFF and optional mask TIFF from
    samples_prepared/<location_name>/.
    Returns: features (17, H, W) float32, mask (H, W) or None, profile
    """
    spectral_path = os.path.join(SAMPLES_FOLDER, location_name,
                                 f'{location_name}_Spectral.tif')
    mask_path     = os.path.join(SAMPLES_FOLDER, location_name,
                                 f'{location_name}_Mask.tif')

    with rasterio.open(spectral_path) as src:
        bands   = src.read().astype(np.float32)
        profile = src.profile

    mask = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
        H = min(bands.shape[1], mask.shape[0])
        W = min(bands.shape[2], mask.shape[1])
        bands = bands[:, :H, :W]
        mask  = mask[:H, :W]

    bands = np.clip(bands / 10000.0, 0, 1)
    bands = np.nan_to_num(bands, nan=0.0, posinf=0.0, neginf=0.0)

    indices  = compute_indices(bands)
    indices  = np.nan_to_num(indices, nan=0.0, posinf=0.0, neginf=0.0)
    features = np.concatenate([bands, indices], axis=0)   # (17, H, W)

    return features, mask, profile


# ═════════════════════════════════════════════════════════════════════════════
# U-Net architecture  (must match the saved checkpoint exactly)
# ═════════════════════════════════════════════════════════════════════════════

import torch.nn as nn


def double_conv(in_ch, out_ch, dropout=0.0):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    layers += [
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


def make_layer(in_ch, out_ch, n_blocks, stride=1):
    layers = [ResBlock(in_ch, out_ch, stride=stride)]
    for _ in range(1, n_blocks):
        layers.append(ResBlock(out_ch, out_ch))
    return nn.Sequential(*layers)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (ratio=16)."""
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // ratio, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // ratio, 4), channels),
            nn.Sigmoid(),
        )
    def forward(self, x):
        scale = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1  = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv6  = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=6,  dilation=6,  bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv12 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv18 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=18, dilation=18, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * 5, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(0.1))

    def forward(self, x):
        h, w = x.shape[2:]
        gp = torch.nn.functional.interpolate(
            self.global_pool(x), size=(h, w), mode='bilinear', align_corners=False)
        return self.project(torch.cat(
            [self.conv1(x), self.conv6(x), self.conv12(x), self.conv18(x), gp], dim=1))


class UNet(nn.Module):
    """
    U-Net with ResNet34 encoder + ASPP bottleneck + SE decoder attention.
    Input  : (B, IN_CHANNELS, H, W)
    Output : (B, NUM_CLASSES, H, W)
    """
    def __init__(self, in_channels=17, num_classes=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.enc1 = make_layer(64,  64,  n_blocks=3, stride=1)
        self.enc2 = make_layer(64,  128, n_blocks=4, stride=2)
        self.enc3 = make_layer(128, 256, n_blocks=6, stride=2)
        self.enc4 = make_layer(256, 512, n_blocks=3, stride=2)

        self.pool       = nn.MaxPool2d(2)
        self.bottleneck = ASPPModule(512, 1024)

        DROP = 0.25
        self.up4  = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = double_conv(1024, 512, dropout=DROP)
        self.se4  = SEBlock(512)

        self.up3  = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = double_conv(512,  256, dropout=DROP)
        self.se3  = SEBlock(256)

        self.up2  = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = double_conv(256,  128, dropout=DROP)
        self.se2  = SEBlock(128)

        self.up1  = nn.ConvTranspose2d(128,  64, kernel_size=2, stride=2)
        self.dec1 = double_conv(128,   64, dropout=DROP)
        self.se1  = SEBlock(64)

        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        bn = self.bottleneck(self.pool(s4))

        x = self.se4(self.dec4(torch.cat([self.up4(bn), s4], dim=1)))
        x = self.se3(self.dec3(torch.cat([self.up3(x),  s3], dim=1)))
        x = self.se2(self.dec2(torch.cat([self.up2(x),  s2], dim=1)))
        x = self.se1(self.dec1(torch.cat([self.up1(x),  s1], dim=1)))
        return self.out_conv(x)


# ═════════════════════════════════════════════════════════════════════════════
# Load model
# ═════════════════════════════════════════════════════════════════════════════

print(f'Loading U-Net from {BEST_MODEL_PATH}')
model = UNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
model.eval()
print('Model loaded OK')


# ═════════════════════════════════════════════════════════════════════════════
# Sliding-window inference with TTA
# ═════════════════════════════════════════════════════════════════════════════

def _tta_augment(patch_np):
    variants = []
    for k in range(4):
        rot = np.rot90(patch_np, k=k, axes=(1, 2))
        variants.append((rot.copy(), k))
        flipped = rot[:, :, ::-1].copy()
        variants.append((flipped, (k, 'flip')))
    return variants


def _tta_invert_logits(logit_np, transform_id):
    if isinstance(transform_id, tuple):
        k        = transform_id[0]
        logit_np = logit_np[:, :, ::-1].copy()
    else:
        k = transform_id
    return np.rot90(logit_np, k=(4 - k) % 4, axes=(1, 2)).copy()


def _sliding_positions(size, patch_size, stride):
    positions = list(range(0, size - patch_size, stride))
    positions.append(size - patch_size)
    seen = set()
    return [p for p in positions if not (p in seen or seen.add(p))]


def sliding_window_predict(features_np, patch_size=128, stride=64, use_tta=True):
    """
    Full-scene inference.
    Returns (H, W) with integer labels 1-4 (ready to write to TIFF).
    """
    model.eval()
    _, H, W   = features_np.shape
    logit_sum = np.zeros((NUM_CLASSES, H, W), dtype=np.float32)
    count_map = np.zeros((H, W),              dtype=np.float32)

    rows = _sliding_positions(H, patch_size, stride)
    cols = _sliding_positions(W, patch_size, stride)

    with torch.no_grad():
        for r in rows:
            for c in cols:
                patch = features_np[:, r:r+patch_size, c:c+patch_size]

                if use_tta:
                    aug_sum = np.zeros((NUM_CLASSES, patch_size, patch_size), dtype=np.float32)
                    for aug_patch, tid in _tta_augment(patch):
                        t     = torch.from_numpy(aug_patch).unsqueeze(0).to(DEVICE)
                        logit = model(t).squeeze(0).cpu().numpy()
                        aug_sum += _tta_invert_logits(logit, tid)
                    patch_logit = aug_sum / 8.0
                else:
                    t           = torch.from_numpy(patch).unsqueeze(0).to(DEVICE)
                    patch_logit = model(t).squeeze(0).cpu().numpy()

                logit_sum[:, r:r+patch_size, c:c+patch_size] += patch_logit
                count_map[r:r+patch_size, c:c+patch_size]    += 1.0

    # Every pixel must have been visited at least once
    assert count_map.min() >= 1, \
        f'BUG: {(count_map == 0).sum()} pixels were never covered by any patch!'

    avg_logit = logit_sum / count_map[np.newaxis, :, :]
    pred = avg_logit.argmax(axis=0).astype(np.int32) + 1   # values 1-4
    return pred


def save_classification_tiff(pred, profile, out_path):
    out_profile = profile.copy()
    out_profile.update(dtype=rasterio.int32, count=1, compress='lzw', nodata=0)
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(pred.astype(np.int32)[np.newaxis, :, :])


# ═════════════════════════════════════════════════════════════════════════════
# mIoU helper
# ═════════════════════════════════════════════════════════════════════════════

def compute_miou(true_labels, predicted_labels):
    iou_scores = {}
    for c in CLASS_LABELS:
        tp = ((predicted_labels == c) & (true_labels == c)).sum()
        fp = ((predicted_labels == c) & (true_labels != c)).sum()
        fn = ((predicted_labels != c) & (true_labels == c)).sum()
        iou_scores[c] = float(tp) / (tp + fp + fn + 1e-10)
    return iou_scores, float(np.mean(list(iou_scores.values())))


# ═════════════════════════════════════════════════════════════════════════════
# Main loop
# ═════════════════════════════════════════════════════════════════════════════

spectral_paths = sorted(glob.glob(
    os.path.join(SAMPLES_FOLDER, '**', '*_Spectral.tif'), recursive=True
))
scene_names = [os.path.basename(os.path.dirname(p)) for p in spectral_paths]
print(f'Found {len(scene_names)} scenes: {scene_names}\n')

all_preds_global   = []
all_targets_global = []
scene_results      = {}

for loc in scene_names:
    print(f'{"="*65}')
    print(f'Scene: {loc}')
    print(f'{"="*65}')

    try:
        features, mask, profile = load_sample(loc)
    except Exception as e:
        print(f'  ERROR loading {loc}: {e}')
        continue

    print(f'  Features: {features.shape}   Mask: {mask.shape if mask is not None else "None (no Mask.tif)"}')

    # ── Predict ──────────────────────────────────────────────────────────────
    pred_img = sliding_window_predict(features.astype(np.float32), use_tta=False)

    # ── Zero out unknown border pixels ────────────────────────────────────────
    if mask is not None:
        pred_img[mask == 0] = 0

    # ── Save classification TIFF ──────────────────────────────────────────────
    tiff_path = os.path.join(OUTPUT_FOLDER, f'{loc}_classification.tif')
    save_classification_tiff(pred_img, profile, tiff_path)
    print(f'  Classification TIFF saved → {tiff_path}')
    print(f'  Unique labels in output: {np.unique(pred_img).tolist()}')

    # ── Thematic map PNG ──────────────────────────────────────────────────────
    if mask is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(mask,     cmap=CMAP, norm=NORM)
        axes[0].set_title('Ground Truth'); axes[0].axis('off')
        im = axes[1].imshow(pred_img, cmap=CMAP, norm=NORM)
        axes[1].set_title('U-Net Prediction'); axes[1].axis('off')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        im = ax.imshow(pred_img, cmap=CMAP, norm=NORM)
        ax.set_title('U-Net Prediction'); ax.axis('off')
        axes = [ax]

    cbar = plt.colorbar(im, ax=axes, ticks=[0.5, 1.5, 2.5, 3.5, 4.5],
                        fraction=0.02, pad=0.04)
    cbar.ax.set_yticklabels(['Unknown', 'Greenery', 'Sand', 'Water', 'Cement'])
    plt.suptitle(f'U-Net Land Cover Map — {loc}')
    plt.tight_layout()
    map_path = os.path.join(OUTPUT_FOLDER, f'{loc}_unet_prediction.png')
    plt.savefig(map_path, dpi=150)
    plt.close()
    print(f'  Thematic map PNG saved → {map_path}')

    # ── Metrics (only when mask is available) ─────────────────────────────────
    if mask is not None:
        valid   = mask.flatten() > 0
        targets = mask.flatten()[valid]
        preds   = pred_img.flatten()[valid]

        all_preds_global.append(preds)
        all_targets_global.append(targets)

        iou_dict, miou = compute_miou(targets, preds)
        scene_results[loc] = {'miou': miou, 'iou': iou_dict}

        print(f'\n  mIoU: {miou:.4f}')
        for label, name in zip(CLASS_LABELS, CLASS_NAMES):
            print(f'    {name:<12}: IoU = {iou_dict[label]:.4f}')

        cm = confusion_matrix(targets, preds, labels=CLASS_LABELS)
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap='Greens')
        ax.set_title(f'U-Net Confusion Matrix — {loc}')
        plt.tight_layout()
        cm_path = os.path.join(OUTPUT_FOLDER, f'{loc}_confusion_matrix.png')
        plt.savefig(cm_path, dpi=150); plt.close()
        print(f'  Confusion matrix saved → {cm_path}')

        print(f'\n  Errors of omission:')
        for i, name in enumerate(CLASS_NAMES):
            err = 1 - cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
            print(f'    {name}: {err:.4f}')

        print(f'\n  Errors of commission:')
        for i, name in enumerate(CLASS_NAMES):
            err = 1 - cm[i, i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0
            print(f'    {name}: {err:.4f}')

        print(f'\n{classification_report(targets, preds, target_names=CLASS_NAMES, labels=CLASS_LABELS)}')
    else:
        print('  (No mask available — skipping accuracy metrics)')


# ═════════════════════════════════════════════════════════════════════════════
# Overall summary
# ═════════════════════════════════════════════════════════════════════════════

if all_preds_global:
    print('\n' + '='*65)
    print('OVERALL SUMMARY (scenes with ground-truth masks)')
    print('='*65)

    all_preds_cat   = np.concatenate(all_preds_global)
    all_targets_cat = np.concatenate(all_targets_global)
    iou_dict_all, miou_all = compute_miou(all_targets_cat, all_preds_cat)

    print(f'\n{"Scene":<20} {"mIoU":>8}  ' + '  '.join(f'{n:>10}' for n in CLASS_NAMES))
    print('-'*80)
    for loc, res in scene_results.items():
        ious = '  '.join(f'{res["iou"][c]:>10.4f}' for c in CLASS_LABELS)
        print(f'{loc:<20} {res["miou"]:>8.4f}  {ious}')
    print('-'*80)
    print(f'{"OVERALL":<20} {miou_all:>8.4f}  ' +
          '  '.join(f'{iou_dict_all[c]:>10.4f}' for c in CLASS_LABELS))

    summary_path = os.path.join(OUTPUT_FOLDER, 'samples_summary.txt')
    with open(summary_path, 'w') as f:
        f.write('U-Net evaluation on samples_prepared\n')
        f.write('='*80 + '\n')
        f.write(f'{"Scene":<20} {"mIoU":>8}  ' +
                '  '.join(f'{n:>10}' for n in CLASS_NAMES) + '\n')
        f.write('-'*80 + '\n')
        for loc, res in scene_results.items():
            ious = '  '.join(f'{res["iou"][c]:>10.4f}' for c in CLASS_LABELS)
            f.write(f'{loc:<20} {res["miou"]:>8.4f}  {ious}\n')
        f.write('-'*80 + '\n')
        f.write(f'{"OVERALL":<20} {miou_all:>8.4f}  ' +
                '  '.join(f'{iou_dict_all[c]:>10.4f}' for c in CLASS_LABELS) + '\n')
    print(f'\nSummary saved → {summary_path}')
else:
    print('\nNo masks found — skipping summary (TIFF outputs are ready for submission).')

print('\nDone.')
