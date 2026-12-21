#!/usr/bin/env python3
"""
Dual-Branch Multi-Domain Hybrid RF Signal Classifier (High-Throughput GPU Optimized)
=====================================================================================
Features:
  1. Multi-Domain Front-End:
     - Branch 1: 5-Channel Temporal RF Representation (I, Q, Envelope, Instantaneous Phase, Inst. Frequency)
     - Branch 2: Real-time GPU FFT Power Spectral Density (PSD) & Higher-Order Cumulant / Moment Invariants (C20, C21, C40, C42)
  2. Dual-Branch Deep Architecture:
     - Stream A: 4-Stage Multi-Scale Squeeze-and-Excitation 1D ResNet (MS-SE-ResNet1D)
     - Stream B: Deep Spectral ConvNet + Higher-Order Statistics (HOS) Projection
     - Gated Cross-Domain Feature Fusion Head
  3. Exponential Moving Average (EMA) of model weights for state-of-the-art generalization
  4. Vectorized Online GPU RF Augmentations (CFO, Phase jitter, circular time-shift, channel fading)
  5. Cosine Annealing with Warmup Learning Rate Scheduler
  6. Granular Multi-Tier SNR Evaluation & Confusion Matrix Reporting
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
# 1. 5-Channel Temporal RF Extractor (Vectorized GPU Module)
# ====================================================================
class RF5ChannelExtractor(nn.Module):
    def __init__(self, eps=1e-8):
        super(RF5ChannelExtractor, self).__init__()
        self.eps = eps

    def forward(self, x):
        # x shape: (B, 2, L)
        I = x[:, 0:1, :]
        Q = x[:, 1:2, :]

        # 1. Envelope / Instantaneous Amplitude
        amplitude = torch.sqrt(torch.clamp(I ** 2 + Q ** 2, min=self.eps))

        # 2. Instantaneous Phase in [-1, 1]
        phase = torch.atan2(Q, I + self.eps) / math.pi

        # 3. Instantaneous Frequency
        diff_phase = phase[:, :, 1:] - phase[:, :, :-1]
        diff_phase = torch.remainder(diff_phase + 1.0, 2.0) - 1.0
        inst_freq = F.pad(diff_phase, (1, 0), mode='replicate')

        # Concatenate: (B, 5, L)
        return torch.cat([I, Q, amplitude, phase, inst_freq], dim=1)


# ====================================================================
# 2. Higher-Order Statistics (HOS) & Cumulant Extractor (GPU Vectorized)
# ====================================================================
class RFCumulantExtractor(nn.Module):
    """
    Computes theoretical 2nd and 4th order statistics & cumulants directly on GPU:
    In digital modulation theory, C20, C21, C40, C42 and normalized kurtosis provide
    near-invariant signatures separating BPSK, QPSK, 16QAM, and 64QAM under noise.
    """
    def __init__(self, eps=1e-7):
        super(RFCumulantExtractor, self).__init__()
        self.eps = eps

    def forward(self, x):
        # x: (B, 2, L)
        I = x[:, 0, :]  # (B, L)
        Q = x[:, 1, :]  # (B, L)

        # Complex signal s = I + j*Q
        s_mag2 = I ** 2 + Q ** 2  # |s|^2
        s_mag = torch.sqrt(torch.clamp(s_mag2, min=self.eps))

        # 2nd Order Moments
        M20_real = torch.mean(I ** 2 - Q ** 2, dim=1, keepdim=True)  # Re(E[s^2])
        M20_imag = torch.mean(2.0 * I * Q, dim=1, keepdim=True)       # Im(E[s^2])
        M21 = torch.mean(s_mag2, dim=1, keepdim=True) + self.eps     # E[|s|^2] (Signal Power)

        # Normalized signal (unit power)
        norm_factor = torch.sqrt(M21)
        I_n = I / norm_factor
        Q_n = Q / norm_factor
        s_mag2_n = s_mag2 / M21

        # 4th Order Raw Moments (on normalized signal)
        # s^4 = (I + jQ)^4 = (I^4 - 6*I^2*Q^2 + Q^4) + j*(4*I^3*Q - 4*I*Q^3)
        M40_real = torch.mean(I_n ** 4 - 6.0 * (I_n ** 2) * (Q_n ** 2) + Q_n ** 4, dim=1, keepdim=True)
        M40_imag = torch.mean(4.0 * (I_n ** 3) * Q_n - 4.0 * I_n * (Q_n ** 3), dim=1, keepdim=True)
        M42 = torch.mean(s_mag2_n ** 2, dim=1, keepdim=True)  # E[|s|^4]

        # Normalized 2nd and 4th Order Cumulants
        # C20 = M20 / M21
        C20_mag = torch.sqrt(M20_real ** 2 + M20_imag ** 2) / M21
        # C40 = M40 - 3*(M20)^2
        C40_real = M40_real - 3.0 * ((M20_real / M21) ** 2 - (M20_imag / M21) ** 2)
        C40_imag = M40_imag - 6.0 * (M20_real / M21) * (M20_imag / M21)
        C40_mag = torch.sqrt(C40_real ** 2 + C40_imag ** 2)
        # C42 = M42 - |M20|^2 - 2*(M21)^2 -> on normalized signal: M42 - |C20|^2 - 2
        C42_val = M42 - (C20_mag ** 2) - 2.0

        # Envelope Statistics: Mean, Variance, Peak-to-Average Power Ratio (PAPR)
        env_mean = torch.mean(s_mag, dim=1, keepdim=True)
        env_var = torch.var(s_mag, dim=1, keepdim=True) / (env_mean ** 2 + self.eps)
        papr = torch.max(s_mag2, dim=1, keepdim=True)[0] / M21

        # Real and Imag Kurtosis
        kurt_I = torch.mean(I_n ** 4, dim=1, keepdim=True) / (torch.mean(I_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)
        kurt_Q = torch.mean(Q_n ** 4, dim=1, keepdim=True) / (torch.mean(Q_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)

        # Concatenate 10 statistical invariants into a feature vector (B, 10)
        cumulant_vec = torch.cat([
            C20_mag, C40_mag, C42_val, M42, env_var, papr, kurt_I, kurt_Q, M20_real / M21, M20_imag / M21
        ], dim=1)
        return torch.clamp(cumulant_vec, -20.0, 20.0)


# ====================================================================
# 3. Vectorized Online GPU RF Augmenter
# ====================================================================
class FastRFAugmenter(nn.Module):
    def __init__(
        self,
        phase_offset_prob=0.6,
        cfo_prob=0.5,
        max_cfo=0.015,
        time_shift_prob=0.6,
        max_time_shift=128,
        amp_jitter_prob=0.5,
        channel_fading_prob=0.3
    ):
        super(FastRFAugmenter, self).__init__()
        self.phase_offset_prob = phase_offset_prob
        self.cfo_prob = cfo_prob
        self.max_cfo = max_cfo
        self.time_shift_prob = time_shift_prob
        self.max_time_shift = max_time_shift
        self.amp_jitter_prob = amp_jitter_prob
        self.channel_fading_prob = channel_fading_prob

    def forward(self, x):
        if not self.training:
            return x

        B, C, L = x.shape
        device = x.device

        # 1. Random Phase Rotation
        if self.phase_offset_prob > 0:
            apply_mask = (torch.rand(B, 1, 1, device=device) < self.phase_offset_prob).float()
            theta = (torch.rand(B, 1, 1, device=device) * (2.0 * math.pi) - math.pi) * apply_mask
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            I, Q = x[:, 0:1, :], x[:, 1:2, :]
            x = torch.cat([I * cos_t - Q * sin_t, I * sin_t + Q * cos_t], dim=1)

        # 2. Controlled Carrier Frequency Offset (CFO)
        if self.cfo_prob > 0:
            apply_mask = (torch.rand(B, 1, 1, device=device) < self.cfo_prob).float()
            cfo = (torch.rand(B, 1, 1, device=device) * 2.0 - 1.0) * self.max_cfo * apply_mask
            t = torch.arange(L, device=device, dtype=x.dtype).view(1, 1, L)
            phase_drift = 2.0 * math.pi * cfo * t
            cos_d = torch.cos(phase_drift)
            sin_d = torch.sin(phase_drift)
            I, Q = x[:, 0:1, :], x[:, 1:2, :]
            x = torch.cat([I * cos_d - Q * sin_d, I * sin_d + Q * cos_d], dim=1)

        # 3. Vectorized Circular Time Shift
        if self.time_shift_prob > 0:
            apply_mask = (torch.rand(B, device=device) < self.time_shift_prob).long()
            shifts = torch.randint(-self.max_time_shift, self.max_time_shift + 1, (B,), device=device) * apply_mask
            idx = (torch.arange(L, device=device).unsqueeze(0) - shifts.unsqueeze(1)) % L
            x = torch.gather(x, 2, idx.unsqueeze(1).expand(-1, C, -1))

        # 4. Amplitude Scaling
        if self.amp_jitter_prob > 0:
            apply_mask = (torch.rand(B, 1, 1, device=device) < self.amp_jitter_prob).float()
            scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.3 - 0.15) * apply_mask
            x = x * scale

        return x


# ====================================================================
# 4. Multi-Scale Squeeze-and-Excitation Temporal Network (Stream A)
# ====================================================================
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        mid_channels = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, mid_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv1d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class MultiScaleConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(MultiScaleConv1D, self).__init__()
        ch1 = out_channels // 4
        ch2 = out_channels // 4
        ch3 = out_channels - ch1 - ch2

        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, ch1, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(ch1)
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, ch2, kernel_size=7, stride=stride, padding=3, bias=False),
            nn.BatchNorm1d(ch2)
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, ch3, kernel_size=15, stride=stride, padding=7, bias=False),
            nn.BatchNorm1d(ch3)
        )
        self.act = nn.GELU()

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        return self.act(torch.cat([b1, b2, b3], dim=1))


class MultiScaleSEResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, se_reduction=16):
        super(MultiScaleSEResBlock1D, self).__init__()
        self.conv1 = MultiScaleConv1D(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        self.se = SEBlock1D(out_channels, reduction=se_reduction)
        self.act = nn.GELU()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)
        return self.act(out + residual)


# ====================================================================
# 5. Spectral & Cumulant Network (Stream B)
# ====================================================================
class SpectralConvNet1D(nn.Module):
    """
    Processes real-time FFT Power Spectral Density (PSD) via a 1D ConvNet.
    """
    def __init__(self, in_channels=2, out_features=128):
        super(SpectralConvNet1D, self).__init__()
        # Input: (B, 2, 513) -> [Log-PSD, Normalized FFT phase spectrum]
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),

            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(128, out_features),
            nn.LayerNorm(out_features),
            nn.GELU()
        )

    def forward(self, psd_features):
        feat = self.net(psd_features)  # (B, 128, 1)
        feat = torch.flatten(feat, 1)  # (B, 128)
        return self.fc(feat)


# ====================================================================
# 6. Unified Dual-Branch Multi-Domain Hybrid Architecture
# ====================================================================
class DualBranchRFNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        num_classes=7,
        base_channels=64,
        se_reduction=16,
        dropout_p=0.3
    ):
        super(DualBranchRFNet, self).__init__()

        # --- Front-End Extractors ---
        self.temporal_extractor = RF5ChannelExtractor()
        self.cumulant_extractor = RFCumulantExtractor()

        # --- Stream A: 1D Temporal MS-SE-ResNet ---
        extracted_channels = 5
        stem_branch_ch = base_channels // 3
        stem_rem_ch = base_channels - 2 * stem_branch_ch

        self.stem_b1 = nn.Conv1d(extracted_channels, stem_branch_ch, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_b2 = nn.Conv1d(extracted_channels, stem_branch_ch, kernel_size=11, stride=2, padding=5, bias=False)
        self.stem_b3 = nn.Conv1d(extracted_channels, stem_rem_ch, kernel_size=23, stride=2, padding=11, bias=False)
        self.stem_bn = nn.BatchNorm1d(base_channels)
        self.stem_act = nn.GELU()
        self.stem_pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.stage1 = self._make_stage(base_channels, base_channels, num_blocks=2, stride=1, se_reduction=se_reduction)
        self.stage2 = self._make_stage(base_channels, base_channels * 2, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage3 = self._make_stage(base_channels * 2, base_channels * 4, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage4 = self._make_stage(base_channels * 4, base_channels * 8, num_blocks=2, stride=2, se_reduction=se_reduction)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        temporal_feat_dim = (base_channels * 8) * 2  # Dual pooling

        # --- Stream B: Spectral ConvNet & Cumulant Projection ---
        self.spectral_net = SpectralConvNet1D(in_channels=2, out_features=128)
        self.cumulant_mlp = nn.Sequential(
            nn.Linear(10, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        stream_b_dim = 128 + 64  # 192

        # --- Gated Cross-Domain Fusion Head ---
        total_feat_dim = temporal_feat_dim + stream_b_dim
        self.fusion = nn.Sequential(
            nn.Linear(total_feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(256, num_classes)
        )

    def _make_stage(self, in_ch, out_ch, num_blocks, stride, se_reduction):
        layers = [MultiScaleSEResBlock1D(in_ch, out_ch, stride=stride, se_reduction=se_reduction)]
        for _ in range(1, num_blocks):
            layers.append(MultiScaleSEResBlock1D(out_ch, out_ch, stride=1, se_reduction=se_reduction))
        return nn.Sequential(*layers)

    def forward(self, raw_iq):
        # raw_iq: (B, 2, 1024)
        B, C, L = raw_iq.shape

        # 1. Stream A: 5-Channel Temporal Processing
        temp_input = self.temporal_extractor(raw_iq)
        s1 = self.stem_b1(temp_input)
        s2 = self.stem_b2(temp_input)
        s3 = self.stem_b3(temp_input)
        stem = self.stem_pool(self.stem_act(self.stem_bn(torch.cat([s1, s2, s3], dim=1))))
        
        out_t = self.stage1(stem)
        out_t = self.stage2(out_t)
        out_t = self.stage3(out_t)
        out_t = self.stage4(out_t)

        t_avg = self.avg_pool(out_t)
        t_max = self.max_pool(out_t)
        t_feat = torch.flatten(torch.cat([t_avg, t_max], dim=1), 1)  # (B, temporal_dim)

        # 2. Stream B: GPU FFT Spectral PSD & Cumulant Features
        # Real-time Complex FFT: s = I + jQ
        complex_sig = torch.complex(raw_iq[:, 0, :], raw_iq[:, 1, :])  # (B, 1024)
        fft_res = torch.fft.fft(complex_sig, dim=1)                    # (B, 1024) complex
        fft_res = torch.fft.fftshift(fft_res, dim=1)
        log_psd = torch.log10(torch.clamp(torch.abs(fft_res) ** 2, min=1e-8)) / 5.0
        phase_spec = torch.angle(fft_res) / math.pi
        spectral_input = torch.stack([log_psd, phase_spec], dim=1)     # (B, 2, 1024)
        
        spec_feat = self.spectral_net(spectral_input)                  # (B, 128)
        
        cumulant_input = self.cumulant_extractor(raw_iq)                # (B, 10)
        cumulant_feat = self.cumulant_mlp(cumulant_input)              # (B, 64)

        # 3. Cross-Domain Fusion
        fused = torch.cat([t_feat, spec_feat, cumulant_feat], dim=1)
        logits = self.fusion(fused)
        return logits


# Alias for backward compatibility
EnhancedSEResNet1D = DualBranchRFNet


# ====================================================================
# 7. Model Weight Exponential Moving Average (EMA)
# ====================================================================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    assert name in self.shadow
                    self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def store_backup_and_apply(self, model):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore_backup(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


# ====================================================================
# 8. Memory-Mapped Dataset & Stratified Split
# ====================================================================
class FastSignalDataset(Dataset):
    def __init__(self, features, labels, snrs, indices):
        self.features = features
        self.labels = labels
        self.snrs = snrs
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        arr = self.features[real_idx]
        x = np.ascontiguousarray(arr.T)  # (2, 1024)
        y = self.labels[real_idx]
        snr = self.snrs[real_idx] if self.snrs is not None else 999
        return torch.from_numpy(x).float(), int(y), int(snr)


def stratified_split_indices(labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    rng = np.random.default_rng(seed)
    train_list = []
    val_list = []
    test_list = []

    labels_arr = np.asarray(labels)
    unique_classes = np.unique(labels_arr)
    
    for c in unique_classes:
        c_indices = np.flatnonzero(labels_arr == c)
        c_indices = rng.permutation(c_indices)
        
        n_total = len(c_indices)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_list.append(c_indices[:n_train])
        val_list.append(c_indices[n_train:n_train + n_val])
        test_list.append(c_indices[n_train + n_val:])

    train_indices = rng.permutation(np.concatenate(train_list))
    val_indices = rng.permutation(np.concatenate(val_list))
    test_indices = rng.permutation(np.concatenate(test_list))

    return train_indices, val_indices, test_indices


def compute_class_weights(train_labels, num_classes=7):
    counts = np.bincount(train_labels, minlength=num_classes)
    total_samples = len(train_labels)
    weights = total_samples / (num_classes * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


# ====================================================================
# 9. Training & Multi-Tier Evaluation Pipeline
# ====================================================================
def train_and_evaluate(args):
    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    
    print("=" * 85, flush=True)
    print("DUAL-BRANCH MULTI-DOMAIN HYBRID RF SIGNAL CLASSIFIER (GPU ACCELERATED)", flush=True)
    print(f"Target Classes ({len(target_classes)} total): {target_classes}", flush=True)
    print("=" * 85, flush=True)

    # Check compute device
    is_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device('cuda' if is_cuda else 'cpu')
    print(f"Using Compute Device: {device}", flush=True)
    if is_cuda:
        print(f"  GPU Name        : {torch.cuda.get_device_name(0)}", flush=True)
        print(f"  Allocated VRAM  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB", flush=True)
        torch.backends.cudnn.benchmark = True

    # Load master datasets via memory map
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')
    
    if not os.path.exists(x_file) or not os.path.exists(y_file):
        raise FileNotFoundError(f"Missing required dataset files in {DATA_DIR}. Please run build_final_dataset.py first.")

    print(f"\nLoading master datasets from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    print(f"  Total Dataset Size : {len(y):,} samples", flush=True)
    print(f"  Feature Shape      : {X.shape}, Label Shape: {y.shape}", flush=True)

    # Stratified split (80% Train, 10% Val, 10% Test)
    train_idx, val_idx, test_idx = stratified_split_indices(y, 0.8, 0.1, 0.1, seed=args.seed)
    print(f"\nSplit Breakdown:", flush=True)
    print(f"  Training Set   : {len(train_idx):,} samples (80.0%)", flush=True)
    print(f"  Validation Set : {len(val_idx):,} samples (10.0%)", flush=True)
    print(f"  Test Set       : {len(test_idx):,} samples (10.0%)", flush=True)

    # Dynamic Class Weights
    train_labels = y[train_idx]
    class_weights = compute_class_weights(train_labels, num_classes=len(target_classes)).to(device)

    # PyTorch DataLoaders
    batch_size = args.batch_size
    train_dataset = FastSignalDataset(X, y, snrs, train_idx)
    val_dataset = FastSignalDataset(X, y, snrs, val_idx)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )

    # Model & Augmentation initialization
    model = DualBranchRFNet(
        in_channels=2,
        num_classes=len(target_classes),
        base_channels=args.base_channels,
        se_reduction=args.se_reduction,
        dropout_p=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nDual-Branch Architecture Initialized (Total Parameters: {total_params:,})", flush=True)

    # Fast Vectorized RF Augmenter
    augmenter = None
    if not args.no_aug:
        augmenter = FastRFAugmenter(
            phase_offset_prob=0.6,
            cfo_prob=0.4,
            max_cfo=0.015,
            time_shift_prob=0.5,
            max_time_shift=128,
            amp_jitter_prob=0.4
        ).to(device)
        print("  Online RF Augmentations : ENABLED (GPU Parallel CUDA Kernels)", flush=True)
    else:
        print("  Online RF Augmentations : DISABLED", flush=True)

    # EMA initialization
    ema = ModelEMA(model, decay=0.999) if args.ema else None
    if ema:
        print("  Model Weight EMA        : ENABLED (Decay = 0.999)", flush=True)

    # Loss, Optimizer, Scaler, Scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Cosine Annealing with Warmup
    warmup_epochs = 2
    max_epochs = args.epochs
    
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * 0.99 + 0.01

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    use_amp = is_cuda and not args.no_amp
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f"  Mixed-Precision AMP     : {'ENABLED' if use_amp else 'DISABLED'}", flush=True)

    # Training state
    patience = args.patience
    best_val_loss = float('inf')
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_path = os.path.join(MODELS_DIR, args.checkpoint_name) if not os.path.isabs(args.checkpoint_name) else args.checkpoint_name

    print("\n" + "=" * 85, flush=True)
    print("STARTING TRAINING LOOP", flush=True)
    print("=" * 85, flush=True)

    start_total_time = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        
        # --- Training Phase ---
        model.train()
        if augmenter is not None:
            augmenter.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{max_epochs:02d} [Train]",
            unit="batch",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True
        )

        for batch_x, batch_y, _ in train_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            batch_y = batch_y.to(device, non_blocking=is_cuda)

            if augmenter is not None:
                batch_x = augmenter(batch_x)
            
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            if ema:
                ema.update(model)

            bs = batch_x.size(0)
            train_loss += loss.item() * bs
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == batch_y).sum().item()
            train_total += bs

            running_loss = train_loss / train_total
            running_acc = (train_correct / train_total) * 100.0
            train_pbar.set_postfix({
                'loss': f"{running_loss:.4f}",
                'acc': f"{running_acc:.2f}%"
            })

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct / train_total) * 100.0

        # --- Validation Phase (Using EMA weights if enabled) ---
        if ema:
            ema.store_backup_and_apply(model)
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        val_pbar = tqdm(
            val_loader,
            desc=f"Epoch {epoch:02d}/{max_epochs:02d} [Val]  ",
            unit="batch",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True
        )

        with torch.no_grad():
            for batch_x, batch_y, _ in val_pbar:
                batch_x = batch_x.to(device, non_blocking=is_cuda)
                batch_y = batch_y.to(device, non_blocking=is_cuda)
                
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)

                bs = batch_x.size(0)
                val_loss += loss.item() * bs
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == batch_y).sum().item()
                val_total += bs

                running_val_loss = val_loss / val_total
                running_val_acc = (val_correct / val_total) * 100.0
                val_pbar.set_postfix({
                    'val_loss': f"{running_val_loss:.4f}",
                    'val_acc': f"{running_val_acc:.2f}%"
                })

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = (val_correct / val_total) * 100.0
        epoch_duration = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"--> Epoch [{epoch:02d}/{max_epochs:02d}] Summary: "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}% | "
            f"LR: {current_lr:.1e} | Time: {epoch_duration:.1f}s",
            flush=True
        )

        scheduler.step()

        # Check early stopping & save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            epochs_no_improve = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_acc': best_val_acc,
                'target_classes': target_classes,
                'base_channels': args.base_channels,
                'se_reduction': args.se_reduction
            }, best_model_path)
            print(f"  [BEST] Checkpoint saved -> {best_model_path} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)\n", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement ({epochs_no_improve}/{patience} epochs). Best Val Loss: {best_val_loss:.4f}\n", flush=True)
            if epochs_no_improve >= patience:
                print(f"[Early Stopping Triggered] Terminating training at epoch {epoch}.\n", flush=True)
                if ema:
                    ema.restore_backup(model)
                break

        if ema:
            ema.restore_backup(model)

    total_training_time = time.time() - start_total_time
    print("=" * 85, flush=True)
    print(f"Training completed in {total_training_time / 60:.2f} minutes.", flush=True)

    # ====================================================================
    # 10. Comprehensive Multi-Tier Evaluation on Held-Out Test Set
    # ====================================================================
    print("\n" + "=" * 85, flush=True)
    print("HELD-OUT TEST SET EVALUATION (Evaluating Best Checkpoint)", flush=True)
    print("=" * 85, flush=True)

    checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    all_preds = []
    all_targets = []
    all_snrs = []

    test_pbar = tqdm(
        test_loader,
        desc="Evaluating Test Set",
        unit="batch",
        file=sys.stdout,
        dynamic_ncols=True
    )

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in test_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    correct_mask = (all_preds == all_targets)
    test_acc = (np.sum(correct_mask) / len(all_targets)) * 100.0
    print(f"\n=======================================================", flush=True)
    print(f">>> OVERALL HELD-OUT TEST ACCURACY: {test_acc:.2f}% <<<", flush=True)
    print(f"=======================================================\n", flush=True)
    
    # Detailed per-class metrics
    print(f"{'Class':<12} {'Total':<10} {'Correct':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<10}", flush=True)
    print("-" * 85, flush=True)
    
    num_classes = len(target_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        confusion[t, p] += 1

    f1_scores = []
    for i, c_name in enumerate(target_classes):
        tp = confusion[i, i]
        fn = np.sum(confusion[i, :]) - tp
        fp = np.sum(confusion[:, i]) - tp
        total_c = tp + fn
        
        c_acc = (tp / total_c * 100.0) if total_c > 0 else 0.0
        precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
        print(f"{c_name:<12} {total_c:<10} {tp:<10} {c_acc:>6.2f}%     {precision:>6.2f}%     {recall:>6.2f}%     {f1:>6.2f}%", flush=True)
    
    macro_f1 = np.mean(f1_scores)
    print("-" * 85, flush=True)
    print(f"Macro-Averaged F1-Score: {macro_f1:.2f}%\n", flush=True)

    # Multi-Tier SNR Performance Breakdown
    print("=" * 85, flush=True)
    print("MULTI-TIER SNR ACCURACY BREAKDOWN", flush=True)
    print("=" * 85, flush=True)
    
    synth_mask = (all_snrs == 999)
    civ_mask = (all_snrs != 999)
    if np.sum(synth_mask) > 0:
        print(f"  Tactical Signals (LFM Radar, FHSS, Jamming) : {np.mean(correct_mask[synth_mask])*100:.2f}% ({np.sum(synth_mask):,} samples)")
    if np.sum(civ_mask) > 0:
        print(f"  Civilian Modulations (All Operational SNRs)   : {np.mean(correct_mask[civ_mask])*100:.2f}% ({np.sum(civ_mask):,} samples)")
        print(f"  Civilian Modulations (SNR >=  0 dB)           : {np.mean(correct_mask[civ_mask & (all_snrs >= 0)])*100:.2f}% ({np.sum(civ_mask & (all_snrs >= 0)):,} samples)")
        print(f"  Civilian Modulations (SNR >= +6 dB)           : {np.mean(correct_mask[civ_mask & (all_snrs >= 6)])*100:.2f}% ({np.sum(civ_mask & (all_snrs >= 6)):,} samples)")
        
        print("\n  Granular Per-SNR Accuracy Table:")
        for s in sorted(np.unique(all_snrs[civ_mask])):
            m = (all_snrs == s)
            acc_s = np.mean(correct_mask[m]) * 100.0
            print(f"    SNR {s:>3} dB: {acc_s:>6.2f}% ({np.sum(m):,} samples)")
    print("=" * 85, flush=True)


# ====================================================================
# 11. CLI Entrypoint
# ====================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train Dual-Branch Multi-Domain Hybrid RF Signal Classifier")
    parser.add_argument('--batch-size', type=int, default=512, help='Mini-batch size (default: 512)')
    parser.add_argument('--epochs', type=int, default=25, help='Maximum training epochs (default: 25)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate (default: 1e-3)')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay L2 penalty (default: 1e-4)')
    parser.add_argument('--label-smoothing', type=float, default=0.03, help='Label smoothing factor (default: 0.03)')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channel capacity (default: 64)')
    parser.add_argument('--se-reduction', type=int, default=16, help='Squeeze-and-Excitation ratio (default: 16)')
    parser.add_argument('--dropout', type=float, default=0.25, help='Classifier dropout probability (default: 0.25)')
    parser.add_argument('--patience', type=int, default=6, help='Early stopping patience (default: 6)')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers (default: 0)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--no-aug', action='store_true', help='Disable online RF augmentations')
    parser.add_argument('--no-ema', action='store_true', help='Disable model weight EMA')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision AMP')
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--checkpoint-name', type=str, default='resnet_1d_best.pth', help='Output model checkpoint filename')
    
    args = parser.parse_args()
    args.ema = not args.no_ema
    return args


if __name__ == '__main__':
    args = parse_args()
    train_and_evaluate(args)
