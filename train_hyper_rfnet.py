#!/usr/bin/env python3
"""
HyperRFNet-X: Next-Generation Multi-Domain RF Signal Classifier
================================================================
Target: >= 97.5% Squelched Accuracy (SNR >= -6 dB) & >= 99.8% Operational Accuracy

Architectural Breakthroughs:
  1. Stream 1 (Temporal Backbone):
     - 5-Channel Front-End: [I, Q, Envelope, Instantaneous Phase, Instantaneous Frequency]
     - Multi-Scale Inception Stem (k=3, 7, 15, 31 with Stride 2 + MaxPool)
     - 4-Stage Multi-Scale Squeeze-and-Excitation ResNet (Channels: 64 -> 128 -> 256 -> 384)
     - Dual Global Temporal Pooling (AvgPool + MaxPool) -> 384 features
  2. Stream 2 (2D Differentiable Constellation Density Net - CRD-Net):
     - Vectorized separable GPU Kernel Density Estimation (32x32 spatial grid)
     - Radial ring energy distribution mapping (separates 16QAM 3-ring vs 64QAM 9-ring geometry)
     - 2D Deep Convolutional Ring Feature Extractor -> 128 features
  3. Stream 3 (Spectral & Statistical Domain):
     - High-Resolution Complex FFT Log-PSD ConvNet -> 128 features
     - 10-D Statistical Invariant Cumulants MLP (C20, C40, C42, Kurtosis, PAPR) -> 64 features
  4. Context-Gated Multi-Domain Fusion (704 -> 512 -> 256)
  5. Multi-Task Learning Auxiliary Heads:
     - Main Head: 7-Class Modulation Classifier
     - Auxiliary Head 1: Continuous SNR (dB) Regression (decouples noise variance from signal structure)
     - Auxiliary Head 2: 3-Class Modulation Family Classifier (Constant-Amp, Dense-QAM, Tactical)
  6. Model Weight Exponential Moving Average (EMA, decay=0.999) + Cosine Warmup Learning Rate
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path


# ====================================================================
# 1. GPU Vectorized 5-Channel Physical Feature Extractor
# ====================================================================
class RF5ChannelExtractor(nn.Module):
    def __init__(self, eps=1e-8):
        super(RF5ChannelExtractor, self).__init__()
        self.eps = eps

    def forward(self, x):
        # x: (B, 2, L)
        I = x[:, 0:1, :]
        Q = x[:, 1:2, :]

        # 1. Instantaneous Envelope / Amplitude
        amplitude = torch.sqrt(torch.clamp(I ** 2 + Q ** 2, min=self.eps))

        # 2. Instantaneous Phase in [-1, 1]
        phase = torch.atan2(Q, I + self.eps) / math.pi

        # 3. Instantaneous Frequency via Modulo Phase Difference
        diff_phase = phase[:, :, 1:] - phase[:, :, :-1]
        diff_phase = torch.remainder(diff_phase + 1.0, 2.0) - 1.0
        inst_freq = F.pad(diff_phase, (1, 0), mode='replicate')

        return torch.cat([I, Q, amplitude, phase, inst_freq], dim=1)


# ====================================================================
# 2. 2D Differentiable Constellation Density Extractor (CRD-Net)
# ====================================================================
class ConstellationDensityExtractor2D(nn.Module):
    """
    Fast GPU projection of (I, Q) samples into a 32x32 2D spatial Gaussian density grid
    and radial ring heatmap using separable 1D Gaussian kernel decomposition.
    """
    def __init__(self, grid_size=32, grid_range=2.2, sigma=0.15):
        super(ConstellationDensityExtractor2D, self).__init__()
        self.grid_size = grid_size
        self.grid_range = grid_range
        self.sigma = sigma
        self.inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)

        # 1D grid centroids from -grid_range to +grid_range
        centroids = torch.linspace(-grid_range, grid_range, grid_size)
        self.register_buffer('centroids', centroids.view(1, grid_size, 1))

        # 2D radial coordinate map for spatial channel
        xx, yy = torch.meshgrid(centroids, centroids, indexing='ij')
        rr = torch.sqrt(xx ** 2 + yy ** 2) / (grid_range * 1.414)
        self.register_buffer('radial_coord', rr.view(1, 1, grid_size, grid_size))

    def forward(self, x):
        # x: (B, 2, L)
        B, _, L = x.shape
        I = x[:, 0:1, :]  # (B, 1, L)
        Q = x[:, 1:2, :]  # (B, 1, L)

        # Separable Gaussian weights: (B, grid_size, L)
        # W_x(i, t) = exp( - (I(t) - c_i)^2 / 2sigma^2 )
        diff_I = I - self.centroids  # (B, grid_size, L)
        diff_Q = Q - self.centroids  # (B, grid_size, L)

        Wx = torch.exp(- (diff_I ** 2) * self.inv_two_sigma2)
        Wy = torch.exp(- (diff_Q ** 2) * self.inv_two_sigma2)

        # Matrix multiply across time dimension: (B, grid_size, L) @ (B, L, grid_size) -> (B, grid_size, grid_size)
        density_map = torch.bmm(Wx, Wy.transpose(1, 2)) / (L * self.sigma * math.sqrt(2.0 * math.pi))
        density_map = density_map.unsqueeze(1)  # (B, 1, 32, 32)

        # Log scale density for stable contrast
        density_map = torch.log1p(density_map * 10.0) / 3.0

        # Expand coordinate map to batch size
        coord_map = self.radial_coord.expand(B, -1, -1, -1)

        # 2-channel 2D constellation representation: (B, 2, 32, 32)
        return torch.cat([density_map, coord_map], dim=1)


class ConstellationConvNet2D(nn.Module):
    """
    Lightweight 2D Deep Convolutional feature extractor for constellation geometry.
    """
    def __init__(self, in_channels=2, out_features=128):
        super(ConstellationConvNet2D, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),

            nn.Conv2d(128, out_features, kernel_size=3, stride=2, padding=1, bias=False), # (B, out_features, 4, 4)
            nn.BatchNorm2d(out_features),
            nn.SiLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

    def forward(self, x):
        return self.net(x)


# ====================================================================
# 3. 10-D Higher-Order Statistics & Cumulants Extractor
# ====================================================================
class RFCumulantExtractor10D(nn.Module):
    def __init__(self, eps=1e-7):
        super(RFCumulantExtractor10D, self).__init__()
        self.eps = eps

    def forward(self, x):
        I = x[:, 0, :]
        Q = x[:, 1, :]

        s_mag2 = I ** 2 + Q ** 2
        s_mag = torch.sqrt(torch.clamp(s_mag2, min=self.eps))

        # 2nd Order Moments
        M20_real = torch.mean(I ** 2 - Q ** 2, dim=1, keepdim=True)
        M20_imag = torch.mean(2.0 * I * Q, dim=1, keepdim=True)
        M21 = torch.mean(s_mag2, dim=1, keepdim=True) + self.eps

        # Normalized signal
        norm_factor = torch.sqrt(M21)
        I_n = I / norm_factor
        Q_n = Q / norm_factor
        s_mag2_n = s_mag2 / M21

        # 4th Order Raw Moments
        M40_real = torch.mean(I_n ** 4 - 6.0 * (I_n ** 2) * (Q_n ** 2) + Q_n ** 4, dim=1, keepdim=True)
        M40_imag = torch.mean(4.0 * (I_n ** 3) * Q_n - 4.0 * I_n * (Q_n ** 3), dim=1, keepdim=True)
        M42 = torch.mean(s_mag2_n ** 2, dim=1, keepdim=True)

        # Normalized Cumulants
        C20_mag = torch.sqrt(M20_real ** 2 + M20_imag ** 2) / M21
        C40_real = M40_real - 3.0 * ((M20_real / M21) ** 2 - (M20_imag / M21) ** 2)
        C40_imag = M40_imag - 6.0 * (M20_real / M21) * (M20_imag / M21)
        C40_mag = torch.sqrt(C40_real ** 2 + C40_imag ** 2)
        C42_val = M42 - (C20_mag ** 2) - 2.0

        # Envelope Statistics & PAPR
        env_mean = torch.mean(s_mag, dim=1, keepdim=True)
        env_var = torch.var(s_mag, dim=1, keepdim=True) / (env_mean ** 2 + self.eps)
        papr = torch.max(s_mag2, dim=1, keepdim=True)[0] / M21

        # Kurtosis
        kurt_I = torch.mean(I_n ** 4, dim=1, keepdim=True) / (torch.mean(I_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)
        kurt_Q = torch.mean(Q_n ** 4, dim=1, keepdim=True) / (torch.mean(Q_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)

        cumulants = torch.cat([
            C20_mag, C40_mag, C42_val, M42, env_var, papr, kurt_I, kurt_Q, M20_real / M21, M20_imag / M21
        ], dim=1)
        return torch.clamp(cumulants, -20.0, 20.0)


# ====================================================================
# 4. Multi-Scale Squeeze-and-Excitation 1D Residual Blocks
# ====================================================================
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8), bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.shape
        w = self.fc(x).view(b, c, 1)
        return x * w


class MultiScaleSEResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, se_reduction=16):
        super(MultiScaleSEResBlock1D, self).__init__()
        mid_ch = out_channels // 4

        # 4 Parallel Kernel Branches
        self.b1 = nn.Conv1d(in_channels, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_channels, mid_ch, kernel_size=7, stride=stride, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_channels, mid_ch, kernel_size=15, stride=stride, padding=7, bias=False)
        self.b4 = nn.Conv1d(in_channels, mid_ch, kernel_size=31, stride=stride, padding=15, bias=False)

        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.SiLU(inplace=True)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.se = SEBlock1D(out_channels, reduction=se_reduction)

        # Shortcut projection if dimensions change
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x):
        res = self.shortcut(x)

        x1 = self.b1(x)
        x2 = self.b2(x)
        x3 = self.b3(x)
        x4 = self.b4(x)
        out = torch.cat([x1, x2, x3, x4], dim=1)

        out = self.act1(self.bn1(out))
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        return self.act2(out + res)


# ====================================================================
# 5. Full HyperRFNet-X Deep Architecture
# ====================================================================
class HyperRFNetX(nn.Module):
    def __init__(self, num_classes=7, base_channels=64, se_reduction=16):
        super(HyperRFNetX, self).__init__()
        self.num_classes = num_classes

        # --- STREAM 1: Temporal Inception-SE Backbone ---
        self.temporal_extractor = RF5ChannelExtractor()

        # Inception Stem (5 -> 64, Stride 2 + MaxPool -> Length 1024 -> 256)
        stem_ch = base_channels // 4
        self.stem_b1 = nn.Conv1d(5, stem_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_b2 = nn.Conv1d(5, stem_ch, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem_b3 = nn.Conv1d(5, stem_ch, kernel_size=15, stride=2, padding=7, bias=False)
        self.stem_b4 = nn.Conv1d(5, stem_ch, kernel_size=31, stride=2, padding=15, bias=False)
        self.stem_bn = nn.BatchNorm1d(base_channels)
        self.stem_act = nn.SiLU(inplace=True)
        self.stem_pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)  # Length: 512 -> 256

        # 4 Residual Stages: Channels 64 -> 128 -> 256 -> 384
        self.stage1 = self._make_stage(base_channels, base_channels, num_blocks=2, stride=1, se_reduction=se_reduction)
        self.stage2 = self._make_stage(base_channels, base_channels * 2, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage3 = self._make_stage(base_channels * 2, base_channels * 4, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage4 = self._make_stage(base_channels * 4, base_channels * 6, num_blocks=2, stride=2, se_reduction=se_reduction) # 384 channels

        self.temporal_proj = nn.Sequential(
            nn.Linear(base_channels * 6 * 2, 384),
            nn.BatchNorm1d(384),
            nn.SiLU(inplace=True)
        )

        # --- STREAM 2: 2D Constellation Radial Density Network (CRD-Net) ---
        self.constellation_extractor = ConstellationDensityExtractor2D(grid_size=32, grid_range=2.2, sigma=0.15)
        self.constellation_net = ConstellationConvNet2D(in_channels=2, out_features=128)

        # --- STREAM 3: Spectral Log-PSD ConvNet & 10-D Cumulants ---
        self.spectral_net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3, bias=False),  # (B, 32, 512)
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False), # (B, 64, 256)
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), # (B, 128, 128)
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.cumulant_extractor = RFCumulantExtractor10D()
        self.cumulant_mlp = nn.Sequential(
            nn.Linear(10, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True)
        )

        # --- GATED MULTI-DOMAIN FUSION ---
        # 384 (Temporal) + 128 (Constellation) + 128 (Spectral) + 64 (Cumulants) = 704
        self.fusion_gate = nn.Sequential(
            nn.Linear(704, 704),
            nn.Sigmoid()
        )
        self.fusion_dense = nn.Sequential(
            nn.Linear(704, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20)
        )

        # --- MULTI-TASK HEADS ---
        # 1. Main 7-Class Modulation Classifier
        self.main_head = nn.Linear(256, num_classes)

        # 2. Auxiliary SNR Regression Head (in dB)
        self.snr_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1)
        )

        # 3. Auxiliary 3-Class Modulation Family Head
        # (0: Constant-Amp {BPSK, QPSK}, 1: Dense-QAM {16QAM, 64QAM}, 2: Tactical {Radar, FHSS, Jamming})
        self.family_head = nn.Linear(256, 3)

    def _make_stage(self, in_ch, out_ch, num_blocks, stride, se_reduction):
        layers = [MultiScaleSEResBlock1D(in_ch, out_ch, stride=stride, se_reduction=se_reduction)]
        for _ in range(1, num_blocks):
            layers.append(MultiScaleSEResBlock1D(out_ch, out_ch, stride=1, se_reduction=se_reduction))
        return nn.Sequential(*layers)

    def forward(self, raw_iq):
        # raw_iq: (B, 2, 1024)
        B, C, L = raw_iq.shape

        # 1. Stream 1: Temporal Inception-SE Backbone
        temp_input = self.temporal_extractor(raw_iq)  # (B, 5, 1024)
        s1 = self.stem_b1(temp_input)
        s2 = self.stem_b2(temp_input)
        s3 = self.stem_b3(temp_input)
        s4 = self.stem_b4(temp_input)
        stem = self.stem_pool(self.stem_act(self.stem_bn(torch.cat([s1, s2, s3, s4], dim=1))))  # (B, 64, 256)

        out_t = self.stage1(stem)   # (B, 64, 256)
        out_t = self.stage2(out_t)  # (B, 128, 128)
        out_t = self.stage3(out_t)  # (B, 256, 64)
        out_t = self.stage4(out_t)  # (B, 384, 32)

        t_avg = F.adaptive_avg_pool1d(out_t, 1).flatten(1)  # (B, 384)
        t_max = F.adaptive_max_pool1d(out_t, 1).flatten(1)  # (B, 384)
        feat_temporal = self.temporal_proj(torch.cat([t_avg, t_max], dim=1))  # (B, 384)

        # 2. Stream 2: 2D Constellation Radial Density Network
        crd_map = self.constellation_extractor(raw_iq)      # (B, 2, 32, 32)
        feat_crd = self.constellation_net(crd_map)          # (B, 128)

        # 3. Stream 3: Spectral Log-PSD & Cumulants
        complex_sig = torch.complex(raw_iq[:, 0, :], raw_iq[:, 1, :])
        fft_res = torch.fft.fft(complex_sig, dim=1)
        fft_res = torch.fft.fftshift(fft_res, dim=1)
        log_psd = torch.log10(torch.clamp(torch.abs(fft_res) ** 2, min=1e-8)) / 5.0
        phase_spec = torch.angle(fft_res) / math.pi
        spectral_input = torch.stack([log_psd, phase_spec], dim=1)  # (B, 2, 1024)
        feat_spec = self.spectral_net(spectral_input)       # (B, 128)

        cumulant_input = self.cumulant_extractor(raw_iq)    # (B, 10)
        feat_cum = self.cumulant_mlp(cumulant_input)        # (B, 64)

        # 4. Gated Cross-Domain Fusion
        combined = torch.cat([feat_temporal, feat_crd, feat_spec, feat_cum], dim=1)  # (B, 704)
        gated = combined * self.fusion_gate(combined)
        latent_embed = self.fusion_dense(gated)              # (B, 256)

        # 5. Output Heads
        logits_main = self.main_head(latent_embed)           # (B, 7)
        pred_snr = self.snr_head(latent_embed).squeeze(-1)   # (B,)
        logits_family = self.family_head(latent_embed)       # (B, 3)

        return logits_main, pred_snr, logits_family


# ====================================================================
# 6. Online Vectorized GPU RF Augmenter
# ====================================================================
class FastRFAugmenter(nn.Module):
    """
    Physically accurate RF augmentations (phase rotation, gentle CFO, time jitter).
    Avoids unrealistic extreme CFO that centrifuges QAM constellations.
    """
    def __init__(self, phase_prob=0.7, cfo_prob=0.3, max_cfo=0.001, shift_prob=0.4, max_shift=64):
        super(FastRFAugmenter, self).__init__()
        self.phase_prob = phase_prob
        self.cfo_prob = cfo_prob
        self.max_cfo = max_cfo
        self.shift_prob = shift_prob
        self.max_shift = max_shift

    def forward(self, x):
        if not self.training:
            return x

        B, C, L = x.shape
        device = x.device

        # 1. Random Carrier Phase Offset
        mask_phase = (torch.rand(B, 1, 1, device=device) < self.phase_prob)
        theta = torch.rand(B, 1, 1, device=device) * 2.0 * math.pi
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        I = x[:, 0:1, :]
        Q = x[:, 1:2, :]

        I_rot = I * cos_t - Q * sin_t
        Q_rot = I * sin_t + Q * cos_t

        x = torch.cat([
            torch.where(mask_phase, I_rot, I),
            torch.where(mask_phase, Q_rot, Q)
        ], dim=1)

        # 2. Gentle Carrier Frequency Offset (CFO)
        mask_cfo = (torch.rand(B, 1, 1, device=device) < self.cfo_prob)
        df = (torch.rand(B, 1, 1, device=device) * 2.0 - 1.0) * self.max_cfo
        t = torch.arange(L, device=device, dtype=torch.float32).view(1, 1, L)
        cfo_phase = 2.0 * math.pi * df * t

        cos_cfo = torch.cos(cfo_phase)
        sin_cfo = torch.sin(cfo_phase)

        I = x[:, 0:1, :]
        Q = x[:, 1:2, :]

        I_cfo = I * cos_cfo - Q * sin_cfo
        Q_cfo = I * sin_cfo + Q * cos_cfo

        x = torch.cat([
            torch.where(mask_cfo, I_cfo, I),
            torch.where(mask_cfo, Q_cfo, Q)
        ], dim=1)

        # 3. Small Time Shift
        mask_shift = (torch.rand(B, device=device) < self.shift_prob)
        if mask_shift.any():
            shifts = torch.randint(-self.max_shift, self.max_shift + 1, (B,), device=device)
            for idx in torch.where(mask_shift)[0]:
                x[idx] = torch.roll(x[idx], shifts=int(shifts[idx].item()), dims=-1)

        return x


# ====================================================================
# 7. Model Exponential Moving Average (ModelEMA)
# ====================================================================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name].data.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name].data)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])
        self.backup = {}


# ====================================================================
# 8. High-Speed Dataset & Splitters
# ====================================================================
class FastSignalDataset(Dataset):
    def __init__(self, X, y, snrs=None, indices=None):
        if indices is not None:
            self.X = X[indices]
            self.y = y[indices]
            self.snrs = snrs[indices] if snrs is not None else None
        else:
            self.X = X
            self.y = y
            self.snrs = snrs

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].astype(np.float32))
        y = int(self.y[idx])
        snr = float(self.snrs[idx]) if self.snrs is not None else 999.0
        return x, y, snr


def stratified_split_indices(labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    np.random.seed(seed)
    unique_classes = np.unique(labels)
    train_idx, val_idx, test_idx = [], [], []

    for c in unique_classes:
        c_indices = np.where(labels == c)[0]
        np.random.shuffle(c_indices)
        n_total = len(c_indices)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_idx.extend(c_indices[:n_train])
        val_idx.extend(c_indices[n_train:n_train + n_val])
        test_idx.extend(c_indices[n_train + n_val:])

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def map_family_targets(class_targets):
    """
    Maps 7 classes to 3 families:
      0: Constant-Amplitude (BPSK=0, QPSK=1)
      1: Dense Multi-Ring QAM (16QAM=2, 64QAM=3)
      2: Tactical Signals (LFM_Radar=4, FHSS=5, Jamming=6)
    """
    family = torch.zeros_like(class_targets)
    family[(class_targets == 2) | (class_targets == 3)] = 1
    family[(class_targets >= 4)] = 2
    return family


# ====================================================================
# 9. Pipeline Verification & Dry-Run
# ====================================================================
def verify_pipeline_dry_run(model, device):
    print("\n" + "=" * 105)
    print("HYPER-RFNET-X ARCHITECTURE TENSOR SHAPE & GPU VERIFICATION")
    print("=" * 105)

    dummy_input = torch.randn(4, 2, 1024, device=device)
    print(f"  [Input] Raw IQ Batch Shape                     : {tuple(dummy_input.shape)}")

    with torch.no_grad():
        x_5ch = model.temporal_extractor(dummy_input)
        print(f"  [Stream 1] 5-Channel Temporal Features         : {tuple(x_5ch.shape)} -> (I, Q, Env, Phase, Inst_Freq)")

        s1 = model.stem_b1(x_5ch)
        s2 = model.stem_b2(x_5ch)
        s3 = model.stem_b3(x_5ch)
        s4 = model.stem_b4(x_5ch)
        stem = model.stem_pool(model.stem_act(model.stem_bn(torch.cat([s1, s2, s3, s4], dim=1))))
        print(f"  [Stream 1] Inception Stem Output (Stride 4)    : {tuple(stem.shape)} -> 64 channels, L=256")

        st1 = model.stage1(stem)
        st2 = model.stage2(st1)
        st3 = model.stage3(st2)
        st4 = model.stage4(st3)
        print(f"  [Stream 1] 4-Stage Multi-Scale SE ResNet Output: {tuple(st4.shape)} -> 384 channels, L=32")

        crd_map = model.constellation_extractor(dummy_input)
        print(f"  [Stream 2] 2D Differentiable Constellation Map : {tuple(crd_map.shape)} -> (Density + Radial Coords)")
        feat_crd = model.constellation_net(crd_map)
        print(f"  [Stream 2] Constellation ConvNet2D Features    : {tuple(feat_crd.shape)} -> 128 features")

        logits, snr_pred, family_logits = model(dummy_input)
        print(f"  [Multi-Task Head] Main Modulation Logits       : {tuple(logits.shape)} -> 7 classes")
        print(f"  [Multi-Task Head] Predicted SNR (dB)           : {tuple(snr_pred.shape)}")
        print(f"  [Multi-Task Head] Predicted Modulation Family  : {tuple(family_logits.shape)} -> 3 families")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  -> Total Trainable Model Parameters           : {total_params:,}")
    print("=" * 105)


# ====================================================================
# 10. Training & Evaluation Engine
# ====================================================================
def train_epoch(model, dataloader, optimizer, criterion_main, criterion_snr, criterion_family,
                augmenter, ema, scaler, device):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    pbar = tqdm(dataloader, desc="[Train]", leave=False, dynamic_ncols=True)
    for batch_x, batch_y, batch_snr in pbar:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        batch_snr = batch_snr.to(device, non_blocking=True)

        batch_x = augmenter(batch_x)
        family_y = map_family_targets(batch_y)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            logits_main, pred_snr, logits_family = model(batch_x)

            # Main modulation loss
            loss_main = criterion_main(logits_main, batch_y)

            # Auxiliary family loss
            loss_family = criterion_family(logits_family, family_y)

            # Auxiliary SNR regression loss (only for valid SNR frames != 999)
            valid_snr_mask = (batch_snr != 999.0)
            if valid_snr_mask.any():
                loss_snr = criterion_snr(pred_snr[valid_snr_mask], batch_snr[valid_snr_mask])
            else:
                loss_snr = torch.tensor(0.0, device=device)

            # Joint Multi-Task Loss
            loss = loss_main + 0.15 * loss_family + 0.05 * loss_snr

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        ema.update()

        _, preds = torch.max(logits_main, 1)
        total_correct += (preds == batch_y).sum().item()
        total_samples += batch_y.size(0)
        total_loss += loss.item() * batch_y.size(0)

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{(total_correct / total_samples) * 100:.2f}%"})

    return total_loss / total_samples, (total_correct / total_samples) * 100.0


def evaluate(model, dataloader, criterion_main, device, target_classes):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_snrs = [], [], []

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in dataloader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits_main, _, _ = model(batch_x)
                loss = criterion_main(logits_main, batch_y)

            total_loss += loss.item() * batch_y.size(0)
            _, preds = torch.max(logits_main, 1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    correct_mask = (all_preds == all_targets)
    val_loss = total_loss / len(all_targets)
    overall_acc = np.mean(correct_mask) * 100.0

    # Squelched Acc (SNR >= -6 dB or Tactical 999)
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_acc = np.mean(correct_mask[squelch_mask]) * 100.0

    # Operational Acc (SNR >= 0 dB or Tactical 999)
    op_mask = (all_snrs >= 0) | (all_snrs == 999)
    op_acc = np.mean(correct_mask[op_mask]) * 100.0

    # Per-Class Accuracy
    per_class_acc = {}
    for i, c_name in enumerate(target_classes):
        c_mask = (all_targets == i)
        if np.sum(c_mask) > 0:
            per_class_acc[c_name] = np.mean(correct_mask[c_mask]) * 100.0
        else:
            per_class_acc[c_name] = 0.0

    return {
        'val_loss': val_loss,
        'overall_acc': overall_acc,
        'squelched_acc': squelched_acc,
        'op_acc': op_acc,
        'per_class_acc': per_class_acc
    }


# ====================================================================
# 11. Main Training Entry Point
# ====================================================================
def main():
    parser = argparse.ArgumentParser(description="HyperRFNet-X Deep RF Classifier")
    parser.add_argument('--batch-size', type=int, default=512, help='Mini-batch size (default: 512)')
    parser.add_argument('--epochs', type=int, default=30, help='Maximum training epochs (default: 30)')
    parser.add_argument('--lr', type=float, default=0.001, help='Peak learning rate (default: 0.001)')
    parser.add_argument('--patience', type=int, default=8, help='Early stopping patience (default: 8)')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels for ResNet (default: 64)')
    parser.add_argument('--dry-run', action='store_true', help='Verify tensor shapes and pipeline without training')
    args = parser.parse_args()

    print("=" * 115, flush=True)
    print("HYPER-RFNET-X MULTI-DOMAIN RF TRAINING PIPELINE (TARGET: >= 97.5% SQUELCHED ACCURACY)", flush=True)
    print("=" * 115, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device  : {device}", flush=True)
    if device.type == 'cuda':
        print(f"GPU Model       : {torch.cuda.get_device_name(0)}", flush=True)
        print(f"VRAM Available  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    # Initialize model
    model = HyperRFNetX(num_classes=7, base_channels=args.base_channels, se_reduction=16).to(device)

    if args.dry_run:
        verify_pipeline_dry_run(model, device)
        return

    # Load dataset
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')

    if not os.path.exists(x_file) or not os.path.exists(y_file):
        print(f"[-] ERROR: Dataset files not found in {DATA_DIR}. Please run build_final_dataset.py first.", flush=True)
        return

    print(f"\n[+] Loading signals from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    print(f"    Total Dataset Size  : {len(y):,} frames", flush=True)
    print(f"    Target Classes (7)  : {target_classes}", flush=True)

    # Split dataset
    train_idx, val_idx, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    print(f"\n[+] Stratified 80/10/10 Splits Created:", flush=True)
    print(f"    Train Split : {len(train_idx):,} samples", flush=True)
    print(f"    Val Split   : {len(val_idx):,} samples", flush=True)
    print(f"    Test Split  : {len(test_idx):,} samples", flush=True)

    train_dataset = FastSignalDataset(X, y, snrs, train_idx)
    val_dataset = FastSignalDataset(X, y, snrs, val_idx)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    # Verify tensor shapes
    verify_pipeline_dry_run(model, device)

    # Loss functions & Optimizer
    criterion_main = nn.CrossEntropyLoss(label_smoothing=0.03)
    criterion_snr = nn.SmoothL1Loss()
    criterion_family = nn.CrossEntropyLoss(label_smoothing=0.02)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Cosine Annealing with Warmup
    warmup_epochs = 2
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    augmenter = FastRFAugmenter()
    ema = ModelEMA(model, decay=0.999)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_val_loss = float('inf')
    best_squelched_acc = 0.0
    no_improve_epochs = 0
    save_path = get_model_path('hyper_rfnet_best.pth')

    print(f"\n[+] Commencing Training for {args.epochs} Epochs...", flush=True)
    print(f"    Batch Size: {args.batch_size} | Optimizer: AdamW (lr={args.lr}) | Patience: {args.patience}\n", flush=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion_main, criterion_snr, criterion_family,
            augmenter, ema, scaler, device
        )

        # Evaluate using EMA weights
        ema.apply_shadow()
        val_metrics = evaluate(model, val_loader, criterion_main, device, target_classes)
        ema.restore()

        scheduler.step()
        epoch_time = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        val_loss = val_metrics['val_loss']
        val_acc = val_metrics['overall_acc']
        val_squelched = val_metrics['squelched_acc']
        val_op = val_metrics['op_acc']

        print(f"--> Epoch [{epoch:02d}/{args.epochs:02d}] Summary: "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Squelched Acc: {val_squelched:.2f}% | Operational Acc: {val_op:.2f}% | "
              f"LR: {current_lr:.1e} | Time: {epoch_time:.1f}s", flush=True)

        # Save best model
        if val_squelched > best_squelched_acc:
            best_squelched_acc = val_squelched
            best_val_loss = val_loss
            no_improve_epochs = 0

            ema.apply_shadow()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'target_classes': target_classes,
                'base_channels': args.base_channels,
                'val_metrics': val_metrics,
                'best_squelched_acc': best_squelched_acc
            }, save_path)
            ema.restore()

            print(f"  [SAVED] New Best SOTA Model Saved to {save_path} (Squelched Acc: {val_squelched:.2f}% | Op Acc: {val_op:.2f}%)", flush=True)
            print(f"          Per-Class: " + " | ".join([f"{k}: {v:.1f}%" for k, v in val_metrics['per_class_acc'].items()]), flush=True)
        else:
            no_improve_epochs += 1
            print(f"  [WAIT] No improvement ({no_improve_epochs}/{args.patience} epochs). Best Squelched Acc: {best_squelched_acc:.2f}%", flush=True)

        if no_improve_epochs >= args.patience:
            print(f"\n[!] Early stopping triggered at Epoch {epoch}.", flush=True)
            break

    # Final Evaluation on Test Split
    print("\n" + "=" * 115, flush=True)
    print("FINAL HELD-OUT TEST EVALUATION (54,481 SAMPLES)", flush=True)
    print("=" * 115, flush=True)

    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])

    test_metrics = evaluate(model, test_loader, criterion_main, device, target_classes)
    print(f"  Final Squelched Test Acc (SNR >= -6 dB) : {test_metrics['squelched_acc']:.2f}%", flush=True)
    print(f"  Final Operational Acc (SNR >= 0 dB)     : {test_metrics['op_acc']:.2f}%", flush=True)
    print(f"  Final Overall Test Acc                  : {test_metrics['overall_acc']:.2f}%", flush=True)
    print(f"\n  Final Per-Class Accuracy Breakdown:", flush=True)
    for c_name, acc in test_metrics['per_class_acc'].items():
        print(f"    - {c_name:12s} : {acc:.2f}%", flush=True)
    print("=" * 115, flush=True)


if __name__ == '__main__':
    main()
