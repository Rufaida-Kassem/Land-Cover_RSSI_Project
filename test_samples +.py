"""
Test U-Net AND Minimum Distance Classifier (MDC) on all scenes
in the samples_prepared folder.

KEY REQUIREMENTS (from instructor):
  - Output one classification TIFF per scene per model with integer labels 1-4.
  - Do NOT assign unknown (0) — argmax over all 4 classes for every pixel.
  - The TIFF pixel values: 1=Greenery, 2=Sand, 3=Water, 4=Cement.

MDC:
  - Loads models/mdc_model.pkl + models/scaler.pkl (saved in the notebook).
  - Per-pixel classification using the same 17-feature vector.

U-Net:
  - Loads models/unet_best.pth (trained in the notebook).
  - Sliding-window inference — every pixel covered, no border artifact.
  - Architecture: ResNet34 encoder + ASPP bottleneck + SE decoder (matches notebook).

Outputs per scene  (models/samples_results/):
  - {loc}_unet_classification.tif     ← submission TIFF (labels 1-4)
  - {loc}_mdc_classification.tif      ← submission TIFF (labels 1-4)
  - {loc}_comparison.png              — 3-panel: Ground Truth | MDC | U-Net (when mask exists)
  - {loc}_mdc_confusion.png           — MDC confusion matrix (when mask exists)
  - {loc}_unet_confusion.png          — U-Net confusion matrix (when mask exists)

Global outputs (when masks are available):
  - samples_summary.txt               — mIoU table for both models
  - samples_comparison_bar.png        — per-class IoU bar chart
"""

import os
import numpy as np
import torch
import torch.nn as nn
import rasterio
import joblib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLES_FOLDER  = 'samples_prepared'
MODEL_FOLDER    = 'models'
BEST_MODEL_PATH = os.path.join(MODEL_FOLDER, 'unet_best.pth')
MDC_MODEL_PATH  = os.path.join(MODEL_FOLDER, 'mdc_model.pkl')
SCALER_PATH     = os.path.join(MODEL_FOLDER, 'scaler.pkl')
OUTPUT_FOLDER   = os.path.join(MODEL_FOLDER, 'samples_results')
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

PATCH_SIZE   = 128
STRIDE       = 64
IN_CHANNELS  = 17
NUM_CLASSES  = 4
CLASS_NAMES  = ['Greenery', 'Sand', 'Water', 'Cement']
CLASS_LABELS = [1, 2, 3, 4]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

# ── Colour map ────────────────────────────────────────────────────────────────
COLORS = ['black', 'darkgreen', 'yellow', 'darkblue', 'gray']
CMAP   = mcolors.ListedColormap(COLORS)
NORM   = mcolors.BoundaryNorm([0, 1, 2, 3, 4, 5], CMAP.N)


# ═════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════════════════

def compute_indices(bands):
    B2  = bands[1].astype(float);  B3  = bands[2].astype(float)
    B4  = bands[3].astype(float);  B8  = bands[7].astype(float)
    B8A = bands[8].astype(float);  B11 = bands[10].astype(float)
    e   = 1e-10
    NDVI     = (B8  - B4)  / (B8  + B4  + e)
    MOISTURE = (B8A - B11) / (B8A + B11 + e)
    NDWI     = (B3  - B8)  / (B3  + B8  + e)
    NDBI     = (B11 - B8)  / (B11 + B8  + e)
    BSI      = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + e)
    return np.stack([NDVI, MOISTURE, NDWI, NDBI, BSI], axis=0)


def load_sample(location_name):
    """
    Load spectral TIFF and optional mask TIFF.
    Returns: features (17,H,W), mask (H,W) or None, bands (12,H,W), rasterio profile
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
        bands = bands[:, :H, :W];  mask = mask[:H, :W]
    # If no mask, use full band dimensions
    bands = np.clip(bands / 10000.0, 0, 1)
    bands = np.nan_to_num(bands, nan=0.0, posinf=0.0, neginf=0.0)
    indices  = compute_indices(bands)
    indices  = np.nan_to_num(indices,  nan=0.0, posinf=0.0, neginf=0.0)
    features = np.concatenate([bands, indices], axis=0)   # (17, H, W)
    return features, mask, bands, profile


def save_classification_tiff(pred, profile, out_path):
    """Write a single-band GeoTIFF with integer labels 1-4."""
    out_profile = profile.copy()
    out_profile.update(dtype=rasterio.int32, count=1, compress='lzw', nodata=0)
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(pred.astype(np.int32)[np.newaxis, :, :])


def compute_miou(true_labels, predicted_labels):
    iou_scores = {}
    for c in CLASS_LABELS:
        tp = ((predicted_labels == c) & (true_labels == c)).sum()
        fp = ((predicted_labels == c) & (true_labels != c)).sum()
        fn = ((predicted_labels != c) & (true_labels == c)).sum()
        iou_scores[c] = float(tp) / (tp + fp + fn + 1e-10)
    return iou_scores, float(np.mean(list(iou_scores.values())))


def save_confusion_matrix(cm, title, save_path, cmap_name):
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap=cmap_name)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150);  plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# MDC (load saved model + scaler from notebook)
# ═════════════════════════════════════════════════════════════════════════════

class MinimumDistanceClassifier:
    def __init__(self):
        self.signatures = {}

    def train(self, X, y):
        for label in np.unique(y):
            self.signatures[label] = X[y == label].mean(axis=0)
        return self

    def classify(self, X):
        labels     = np.array(list(self.signatures.keys()))
        means      = np.array(list(self.signatures.values()))
        batch_size = 50000
        predictions = []
        for start in range(0, len(X), batch_size):
            batch       = X[start:start + batch_size]
            differences = batch[:, np.newaxis, :] - means[np.newaxis, :, :]
            distances   = np.sqrt((differences ** 2).sum(axis=2))
            closest     = np.argmin(distances, axis=1)
            predictions.append(labels[closest])
        return np.concatenate(predictions)


print(f'Loading MDC    from {MDC_MODEL_PATH}')
print(f'Loading scaler from {SCALER_PATH}')
mdc    = joblib.load(MDC_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def mdc_predict_scene(features):
    """
    Scale features, run MDC, return (H, W) with labels 1-4.
    No unknown class — MDC always assigns one of 1-4.
    """
    _, H, W = features.shape
    X   = features.reshape(IN_CHANNELS, -1).T      # (H*W, 17)
    X_s = scaler.transform(X)
    X_s = np.nan_to_num(X_s, nan=0.0)
    pred = mdc.classify(X_s).reshape(H, W).astype(np.int32)
    return pred


# ═════════════════════════════════════════════════════════════════════════════
# U-Net architecture (must match notebook exactly for checkpoint to load)
# ═════════════════════════════════════════════════════════════════════════════

def double_conv(in_ch, out_ch, dropout=0.0):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    layers += [
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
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
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, max(channels // ratio, 4)), nn.ReLU(inplace=True),
            nn.Linear(max(channels // ratio, 4), channels), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(x).view(x.size(0), x.size(1), 1, 1)


class ASPPModule(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1  = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),                             nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv6  = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=6,  dilation=6,  bias=False),    nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv12 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False),    nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv18 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=18, dilation=18, bias=False),    nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * 5, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True), nn.Dropout2d(0.1))

    def forward(self, x):
        h, w = x.shape[2:]
        gp   = torch.nn.functional.interpolate(
            self.global_pool(x), size=(h, w), mode='bilinear', align_corners=False)
        return self.project(torch.cat(
            [self.conv1(x), self.conv6(x), self.conv12(x), self.conv18(x), gp], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels=17, num_classes=4):
        super().__init__()
        DROP = 0.15
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.enc1 = make_layer(64,  64,  n_blocks=3, stride=1)
        self.enc2 = make_layer(64,  128, n_blocks=4, stride=2)
        self.enc3 = make_layer(128, 256, n_blocks=6, stride=2)
        self.enc4 = make_layer(256, 512, n_blocks=3, stride=2)
        self.pool       = nn.MaxPool2d(2)
        self.bottleneck = ASPPModule(512, 1024)
        self.up4  = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = double_conv(1024, 512, dropout=DROP);  self.se4 = SEBlock(512)
        self.up3  = nn.ConvTranspose2d(512,  256, kernel_size=2, stride=2)
        self.dec3 = double_conv(512,  256, dropout=DROP);  self.se3 = SEBlock(256)
        self.up2  = nn.ConvTranspose2d(256,  128, kernel_size=2, stride=2)
        self.dec2 = double_conv(256,  128, dropout=DROP);  self.se2 = SEBlock(128)
        self.up1  = nn.ConvTranspose2d(128,   64, kernel_size=2, stride=2)
        self.dec1 = double_conv(128,   64, dropout=DROP);  self.se1 = SEBlock(64)
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x);   s1 = self.enc1(s0)
        s2 = self.enc2(s1);  s3 = self.enc3(s2);  s4 = self.enc4(s3)
        bn = self.bottleneck(self.pool(s4))
        x  = self.se4(self.dec4(torch.cat([self.up4(bn), s4], dim=1)))
        x  = self.se3(self.dec3(torch.cat([self.up3(x),  s3], dim=1)))
        x  = self.se2(self.dec2(torch.cat([self.up2(x),  s2], dim=1)))
        x  = self.se1(self.dec1(torch.cat([self.up1(x),  s1], dim=1)))
        return self.out_conv(x)


print(f'Loading U-Net from {BEST_MODEL_PATH}')
unet = UNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES).to(DEVICE)
unet.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
unet.eval()
print('U-Net loaded OK')


# ═════════════════════════════════════════════════════════════════════════════
# Sliding-window inference — covers EVERY pixel (fixed border bug)
# ═════════════════════════════════════════════════════════════════════════════

def _tta_augment(patch_np):
    variants = []
    for k in range(4):
        rot = np.rot90(patch_np, k=k, axes=(1, 2))
        variants.append((rot.copy(), k))
        variants.append((rot[:, :, ::-1].copy(), (k, 'flip')))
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


def unet_predict_scene(features_np, patch_size=128, stride=64, use_tta=True):
    """
    Full-scene inference.
    Returns (H, W) int32 with labels 1-4 — no unknown class.
    """
    unet.eval()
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
                        logit = unet(t).squeeze(0).cpu().numpy()
                        aug_sum += _tta_invert_logits(logit, tid)
                    patch_logit = aug_sum / 8.0
                else:
                    t           = torch.from_numpy(patch).unsqueeze(0).to(DEVICE)
                    patch_logit = unet(t).squeeze(0).cpu().numpy()

                logit_sum[:, r:r+patch_size, c:c+patch_size] += patch_logit
                count_map[r:r+patch_size, c:c+patch_size]    += 1.0

    uncovered = int((count_map == 0).sum())
    if uncovered > 0:
        print(f'  WARNING: {uncovered} pixels uncovered — check stride/patch_size.')
        count_map = np.maximum(count_map, 1)

    avg_logit = logit_sum / count_map[np.newaxis, :, :]
    # argmax 0-3 → labels 1-4, no zeroing
    return (avg_logit.argmax(axis=0) + 1).astype(np.int32)


# ═════════════════════════════════════════════════════════════════════════════
# Main evaluation loop
# ═════════════════════════════════════════════════════════════════════════════

scene_names = sorted([
    d for d in os.listdir(SAMPLES_FOLDER)
    if os.path.isdir(os.path.join(SAMPLES_FOLDER, d))
])
print(f'\nFound {len(scene_names)} scenes: {scene_names}\n')

mdc_preds_all,  mdc_targets_all  = [], []
unet_preds_all, unet_targets_all = [], []
mdc_scene_results  = {}
unet_scene_results = {}

for loc in scene_names:
    print(f'\n{"="*65}')
    print(f'Scene: {loc}')
    print(f'{"="*65}')

    try:
        features, mask, bands, profile = load_sample(loc)
    except Exception as e:
        print(f'  ERROR loading {loc}: {e}')
        continue

    print(f'  Features: {features.shape}  Mask: {mask.shape if mask is not None else "None"}')

    # ── Predict ──────────────────────────────────────────────────────────────
    mdc_pred  = mdc_predict_scene(features)
    unet_pred = unet_predict_scene(features.astype(np.float32))

    # ── Save classification TIFFs ─────────────────────────────────────────────
    mdc_tiff  = os.path.join(OUTPUT_FOLDER, f'{loc}_mdc_classification.tif')
    unet_tiff = os.path.join(OUTPUT_FOLDER, f'{loc}_unet_classification.tif')
    save_classification_tiff(mdc_pred,  profile, mdc_tiff)
    save_classification_tiff(unet_pred, profile, unet_tiff)
    print(f'  MDC  TIFF saved  → {mdc_tiff}')
    print(f'  UNet TIFF saved  → {unet_tiff}')
    print(f'  MDC  labels: {np.unique(mdc_pred).tolist()}')
    print(f'  UNet labels: {np.unique(unet_pred).tolist()}')

    # ── Comparison map PNG ────────────────────────────────────────────────────
    if mask is not None:
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        axes[0].imshow(mask,      cmap=CMAP, norm=NORM); axes[0].set_title('Ground Truth');   axes[0].axis('off')
        axes[1].imshow(mdc_pred,  cmap=CMAP, norm=NORM); axes[1].set_title('MDC Prediction'); axes[1].axis('off')
        im = axes[2].imshow(unet_pred, cmap=CMAP, norm=NORM); axes[2].set_title('U-Net Prediction'); axes[2].axis('off')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(mdc_pred,  cmap=CMAP, norm=NORM); axes[0].set_title('MDC Prediction');  axes[0].axis('off')
        im = axes[1].imshow(unet_pred, cmap=CMAP, norm=NORM); axes[1].set_title('U-Net Prediction'); axes[1].axis('off')

    cbar = plt.colorbar(im, ax=axes, ticks=[1.5, 2.5, 3.5, 4.5], fraction=0.015, pad=0.03)
    cbar.ax.set_yticklabels(['Greenery', 'Sand', 'Water', 'Cement'])
    plt.suptitle(f'Land Cover Map — {loc}')
    plt.tight_layout()
    cmp_path = os.path.join(OUTPUT_FOLDER, f'{loc}_comparison.png')
    plt.savefig(cmp_path, dpi=150); plt.close()
    print(f'  Comparison PNG saved → {cmp_path}')

    # ── Per-scene metrics (only when mask is available) ───────────────────────
    if mask is not None:
        valid   = mask.flatten() > 0
        targets = mask.flatten()[valid]

        for model_name, pred_img, results_dict, preds_acc, targets_acc, cm_color in [
            ('MDC',   mdc_pred,  mdc_scene_results,  mdc_preds_all,  mdc_targets_all,  'Blues'),
            ('U-Net', unet_pred, unet_scene_results, unet_preds_all, unet_targets_all, 'Greens'),
        ]:
            preds = pred_img.flatten()[valid]
            preds_acc.append(preds)
            targets_acc.append(targets)

            iou_dict, miou = compute_miou(targets, preds)
            results_dict[loc] = {'miou': miou, 'iou': iou_dict}

            cm_fname = f'{loc}_{model_name.lower().replace("-", "")}_confusion.png'
            save_confusion_matrix(
                confusion_matrix(targets, preds, labels=CLASS_LABELS),
                f'{model_name} Confusion Matrix — {loc}',
                os.path.join(OUTPUT_FOLDER, cm_fname),
                cm_color,
            )

            print(f'\n  [{model_name}] mIoU: {miou:.4f}')
            for label, name in zip(CLASS_LABELS, CLASS_NAMES):
                print(f'    {name:<12}: IoU = {iou_dict[label]:.4f}')
            print(f'\n{classification_report(targets, preds, target_names=CLASS_NAMES, labels=CLASS_LABELS)}')
    else:
        print('  (No mask — skipping accuracy metrics)')


# ═════════════════════════════════════════════════════════════════════════════
# Global summary (only when masks were available)
# ═════════════════════════════════════════════════════════════════════════════

if mdc_preds_all:
    print('\n' + '='*75)
    print('OVERALL SUMMARY — MDC vs U-Net across all samples_prepared scenes')
    print('='*75)

    mdc_iou_all,  mdc_miou_all  = compute_miou(np.concatenate(mdc_targets_all),
                                               np.concatenate(mdc_preds_all))
    unet_iou_all, unet_miou_all = compute_miou(np.concatenate(unet_targets_all),
                                               np.concatenate(unet_preds_all))

    print(f'\n{"Scene":<20} {"MDC mIoU":>10} {"UNet mIoU":>10}')
    print('-' * 44)
    for loc in scene_names:
        if loc not in mdc_scene_results:
            continue
        print(f'{loc:<20} {mdc_scene_results[loc]["miou"]:>10.4f} '
              f'{unet_scene_results[loc]["miou"]:>10.4f}')
    print('-' * 44)
    print(f'{"OVERALL":<20} {mdc_miou_all:>10.4f} {unet_miou_all:>10.4f}')

    print(f'\nPer-class IoU (overall):\n  {"Class":<12} {"MDC":>8} {"U-Net":>8}\n  ' + '-'*30)
    for label, name in zip(CLASS_LABELS, CLASS_NAMES):
        print(f'  {name:<12} {mdc_iou_all[label]:>8.4f} {unet_iou_all[label]:>8.4f}')

    # Bar chart
    x, width = np.arange(len(CLASS_NAMES)), 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, [mdc_iou_all[c]  for c in CLASS_LABELS], width,
           label='MDC',   color='steelblue',  alpha=0.85)
    ax.bar(x + width/2, [unet_iou_all[c] for c in CLASS_LABELS], width,
           label='U-Net', color='darkorange', alpha=0.85)
    ax.axhline(mdc_miou_all,  color='steelblue',  linestyle='--', linewidth=1.2,
               label=f'MDC mIoU  {mdc_miou_all:.3f}')
    ax.axhline(unet_miou_all, color='darkorange', linestyle='--', linewidth=1.2,
               label=f'U-Net mIoU {unet_miou_all:.3f}')
    ax.set_xticks(x);  ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel('IoU');  ax.set_ylim(0, 1)
    ax.set_title('Per-class IoU: MDC vs U-Net (samples_prepared)')
    ax.legend();  plt.tight_layout()
    bar_path = os.path.join(OUTPUT_FOLDER, 'samples_comparison_bar.png')
    plt.savefig(bar_path, dpi=150);  plt.close()
    print(f'\nBar chart saved → {bar_path}')

    # Text summary
    summary_path = os.path.join(OUTPUT_FOLDER, 'samples_summary.txt')
    with open(summary_path, 'w') as f:
        f.write('MDC vs U-Net evaluation on samples_prepared\n')
        f.write('=' * 65 + '\n')
        f.write(f'{"Metric":<35} {"MDC":>13} {"U-Net":>13}\n')
        f.write('=' * 65 + '\n')
        f.write(f'{"Overall mIoU":<35} {mdc_miou_all:>13.4f} {unet_miou_all:>13.4f}\n')
        for label, name in zip(CLASS_LABELS, CLASS_NAMES):
            f.write(f'  IoU — {name:<29} {mdc_iou_all[label]:>13.4f} {unet_iou_all[label]:>13.4f}\n')
        f.write('=' * 65 + '\n\nPer-scene mIoU\n' + '-'*45 + '\n')
        f.write(f'{"Scene":<20} {"MDC":>10} {"U-Net":>10}\n' + '-'*45 + '\n')
        for loc in scene_names:
            if loc not in mdc_scene_results:
                continue
            f.write(f'{loc:<20} {mdc_scene_results[loc]["miou"]:>10.4f} '
                    f'{unet_scene_results[loc]["miou"]:>10.4f}\n')
        f.write('-'*45 + '\n')
    print(f'Summary saved → {summary_path}')
else:
    print('\nNo masks found — TIFF outputs are ready for submission.')

print('\nDone.')
