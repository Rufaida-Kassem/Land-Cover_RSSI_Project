# model.py
import numpy as np
import torch
import torch.nn as nn

IN_CHANNELS = 17
NUM_CLASSES = 4

# ── Feature engineering ───────────────────────────────────────────────────────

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

# ── Building blocks ───────────────────────────────────────────────────────────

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
        self.conv1       = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),                            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv6       = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=6,  dilation=6,  bias=False),   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv12      = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False),   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv18      = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=18, dilation=18, bias=False),   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False),   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.project     = nn.Sequential(nn.Conv2d(out_ch * 5, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.Dropout2d(0.1))
    def forward(self, x):
        h, w = x.shape[2:]
        gp   = torch.nn.functional.interpolate(self.global_pool(x), size=(h, w), mode='bilinear', align_corners=False)
        return self.project(torch.cat([self.conv1(x), self.conv6(x), self.conv12(x), self.conv18(x), gp], dim=1))

class UNet(nn.Module):
    def __init__(self, in_channels=17, num_classes=4):
        super().__init__()
        DROP = 0.15
        self.stem       = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=7, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.enc1       = make_layer(64,  64,  n_blocks=3, stride=1)
        self.enc2       = make_layer(64,  128, n_blocks=4, stride=2)
        self.enc3       = make_layer(128, 256, n_blocks=6, stride=2)
        self.enc4       = make_layer(256, 512, n_blocks=3, stride=2)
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