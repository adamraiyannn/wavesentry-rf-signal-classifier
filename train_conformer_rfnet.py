#!/usr/bin/env python3
"""
Conformer-1D Hybrid Dual-Branch RF Signal Classifier (Target: >= 97% Accuracy)
================================================================================
Architectural Upgrades:
  1. Stream A: Multi-Scale Inception-SE ResNet + 1D Multi-Head Self-Attention (Conformer)
     - 5-Channel Front-End: [I, Q, Envelope, Instantaneous Phase, Instantaneous Frequency]
     - Multi-Scale Inception Stem (k=5, 11, 23 with Stride 2 + MaxPool) -> L: 1024 -> 256
     - 4 Residual Stages with Squeeze-and-Excitation (SE Attention, r=16)
     - 2-Layer Temporal Multi-Head Self-Attention (MHSA, 8 heads, d=256) across sequence tokens
     - Dual Global Temporal Pooling (AvgPool + MaxPool) -> 512 features
  2. Stream B: Real-Time GPU Complex FFT Power Spectral Density (PSD) ConvNet -> 128 features
  3. Stream C: 10-D Statistical Invariant Cumulant MLP (C20, C40, C42, Kurtosis, PAPR) -> 64 features
  4. Cross-Domain Gated Fusion Head (704 -> 512 -> 256 -> 7)
  5. QAM-Targeted Focal Loss (gamma=2.0) with Dynamic Class Weights & Label Smoothing
  6. GPU-Parallel Online Augmentation (FastRFAugmenter) & Exponential Moving Average (EMA, decay=0.999)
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

        # 1. Instantaneous Amplitude / Envelope
        amplitude = torch.sqrt(torch.clamp(I ** 2 + Q ** 2, min=self.eps))

        # 2. Instantaneous Phase in [-1, 1]
        phase = torch.atan2(Q, I + self.eps) / math.pi

        # 3. Instantaneous Frequency via Modulo Phase Difference
        diff_phase = phase[:, :, 1:] - phase[:, :, :-1]
        diff_phase = torch.remainder(diff_phase + 1.0, 2.0) - 1.0
        inst_freq = F.pad(diff_phase, (1, 0), mode='replicate')

        return torch.cat([I, Q, amplitude, phase, inst_freq], dim=1)


# ====================================================================
# 2. GPU Vectorized Cumulants & Higher-Order Statistics Extractor
# ====================================================================
class RFCumulantExtractor(nn.Module):
    def __init__(self, eps=1e-7):
        super(RFCumulantExtractor, self).__init__()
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

        # Normalized signal (unit power)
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

        # Envelope Statistics
        env_mean = torch.mean(s_mag, dim=1, keepdim=True)
        env_var = torch.var(s_mag, dim=1, keepdim=True) / (env_mean ** 2 + self.eps)
        papr = torch.max(s_mag2, dim=1, keepdim=True)[0] / M21

        # Kurtosis
        kurt_I = torch.mean(I_n ** 4, dim=1, keepdim=True) / (torch.mean(I_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)
        kurt_Q = torch.mean(Q_n ** 4, dim=1, keepdim=True) / (torch.mean(Q_n ** 2, dim=1, keepdim=True) ** 2 + self.eps)

        cumulant_vec = torch.cat([
            C20_mag, C40_mag, C42_val, M42, env_var, papr, kurt_I, kurt_Q, M20_real / M21, M20_imag / M21
        ], dim=1)
        return torch.clamp(cumulant_vec, -20.0, 20.0)


# ====================================================================
# 3. Fast Online GPU RF Augmenter
# ====================================================================
class FastRFAugmenter(nn.Module):
    def __init__(self, phase_offset_prob=0.6, cfo_prob=0.4, max_cfo=0.015, time_shift_prob=0.5, max_time_shift=128, amp_jitter_prob=0.4):
        super(FastRFAugmenter, self).__init__()
        self.phase_offset_prob = phase_offset_prob
        self.cfo_prob = cfo_prob
        self.max_cfo = max_cfo
        self.time_shift_prob = time_shift_prob
        self.max_time_shift = max_time_shift
        self.amp_jitter_prob = amp_jitter_prob

    def forward(self, x):
        if not self.training:
            return x

        B, C, L = x.shape
        device = x.device

        # 1. Random Carrier Phase Offset
        mask_phase = (torch.rand(B, 1, 1, device=device) < self.phase_offset_prob)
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

        # 2. Random Carrier Frequency Offset (CFO)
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

        # 3. Random Time Shift (Cyclic Roll)
        mask_shift = (torch.rand(B, device=device) < self.time_shift_prob)
        if mask_shift.any():
            shifts = torch.randint(-self.max_time_shift, self.max_time_shift + 1, (B,), device=device)
            for idx in torch.where(mask_shift)[0]:
                x[idx] = torch.roll(x[idx], shifts=int(shifts[idx].item()), dims=-1)

        # 4. Amplitude Scaling Jitter
        mask_amp = (torch.rand(B, 1, 1, device=device) < self.amp_jitter_prob)
        scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.2 - 0.1)
        x = torch.where(mask_amp, x * scale, x)

        return x


# ====================================================================
# 4. Squeeze-and-Excitation (SE) & Multi-Scale Inception Blocks
# ====================================================================
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        mid_ch = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, mid_ch, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv1d(mid_ch, channels, kernel_size=1, bias=True),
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
# 5. 1D Temporal Conformer / Multi-Head Self-Attention Block
# ====================================================================
class TemporalConformerBlock1D(nn.Module):
    """
    1D Pre-LayerNorm Transformer Conformer Block:
    Applies Multi-Head Self-Attention over downsampled temporal symbol tokens
    to capture global constellation ring distributions and long-range sequence context.
    """
    def __init__(self, d_model=256, num_heads=8, ffn_dim=512, dropout=0.1):
        super(TemporalConformerBlock1D, self).__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: (B, SeqLen, d_model)
        norm_x = self.ln1(x)
        attn_out, _ = self.mha(norm_x, norm_x, norm_x)
        x = x + self.drop1(attn_out)

        norm_x = self.ln2(x)
        ffn_out = self.ffn(norm_x)
        x = x + ffn_out
        return x


# ====================================================================
# 6. Stream B (Spectral ConvNet) & Full Conformer-1D Hybrid Network
# ====================================================================
class SpectralConvNet1D(nn.Module):
    def __init__(self, in_channels=2, out_features=128):
        super(SpectralConvNet1D, self).__init__()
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
        feat = self.net(psd_features)
        feat = torch.flatten(feat, 1)
        return self.fc(feat)


class ConformerDualBranchRFNet(nn.Module):
    def __init__(
        self,
        num_classes=7,
        base_channels=64,
        se_reduction=16,
        dropout_p=0.3
    ):
        super(ConformerDualBranchRFNet, self).__init__()

        # --- Extractors ---
        self.temporal_extractor = RF5ChannelExtractor()
        self.cumulant_extractor = RFCumulantExtractor()

        # --- Stream A: Inception-SE Stem & Backbone ---
        extracted_channels = 5
        stem_b_ch = base_channels // 3
        stem_rem_ch = base_channels - 2 * stem_b_ch

        self.stem_b1 = nn.Conv1d(extracted_channels, stem_b_ch, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_b2 = nn.Conv1d(extracted_channels, stem_b_ch, kernel_size=11, stride=2, padding=5, bias=False)
        self.stem_b3 = nn.Conv1d(extracted_channels, stem_rem_ch, kernel_size=23, stride=2, padding=11, bias=False)
        self.stem_bn = nn.BatchNorm1d(base_channels)
        self.stem_act = nn.GELU()
        self.stem_pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.stage1 = self._make_stage(base_channels, base_channels, num_blocks=2, stride=1, se_reduction=se_reduction)
        self.stage2 = self._make_stage(base_channels, base_channels * 2, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage3 = self._make_stage(base_channels * 2, base_channels * 4, num_blocks=2, stride=2, se_reduction=se_reduction)
        self.stage4 = self._make_stage(base_channels * 4, base_channels * 4, num_blocks=2, stride=2, se_reduction=se_reduction)

        # --- Conformer Attention Layer (over downsampled tokens L=32, d=256) ---
        d_conformer = base_channels * 4  # 256
        self.pos_embed = nn.Parameter(torch.randn(1, 32, d_conformer) * 0.02)
        self.conformer1 = TemporalConformerBlock1D(d_model=d_conformer, num_heads=8, ffn_dim=512, dropout=0.1)
        self.conformer2 = TemporalConformerBlock1D(d_model=d_conformer, num_heads=8, ffn_dim=512, dropout=0.1)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        temporal_feat_dim = d_conformer * 2  # 256 * 2 = 512

        # --- Stream B: Spectral ConvNet & Cumulant MLP ---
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

        # --- Gated Cross-Domain Classification Head ---
        total_feat_dim = temporal_feat_dim + stream_b_dim  # 512 + 192 = 704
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

        # 1. Stream A: Multi-Scale SE-ResNet + Conformer Attention
        temp_input = self.temporal_extractor(raw_iq)  # (B, 5, 1024)
        s1 = self.stem_b1(temp_input)
        s2 = self.stem_b2(temp_input)
        s3 = self.stem_b3(temp_input)
        stem = self.stem_pool(self.stem_act(self.stem_bn(torch.cat([s1, s2, s3], dim=1))))  # (B, 64, 256)

        out_t = self.stage1(stem)   # (B, 64, 256)
        out_t = self.stage2(out_t)  # (B, 128, 128)
        out_t = self.stage3(out_t)  # (B, 256, 64)
        out_t = self.stage4(out_t)  # (B, 256, 32)

        # Conformer Self-Attention on tokens (B, 32, 256)
        tokens = out_t.permute(0, 2, 1) + self.pos_embed[:, :out_t.size(2), :]
        tokens = self.conformer1(tokens)
        tokens = self.conformer2(tokens)
        out_t = tokens.permute(0, 2, 1)  # (B, 256, 32)

        t_avg = self.avg_pool(out_t)
        t_max = self.max_pool(out_t)
        t_feat = torch.flatten(torch.cat([t_avg, t_max], dim=1), 1)  # (B, 512)

        # 2. Stream B: GPU FFT Spectral PSD & Cumulants
        complex_sig = torch.complex(raw_iq[:, 0, :], raw_iq[:, 1, :])
        fft_res = torch.fft.fft(complex_sig, dim=1)
        fft_res = torch.fft.fftshift(fft_res, dim=1)
        log_psd = torch.log10(torch.clamp(torch.abs(fft_res) ** 2, min=1e-8)) / 5.0
        phase_spec = torch.angle(fft_res) / math.pi
        spectral_input = torch.stack([log_psd, phase_spec], dim=1)  # (B, 2, 1024)

        spec_feat = self.spectral_net(spectral_input)  # (B, 128)
        cumulant_input = self.cumulant_extractor(raw_iq)  # (B, 10)
        cum_feat = self.cumulant_mlp(cumulant_input)  # (B, 64)

        # 3. Gated Fusion Head
        combined = torch.cat([t_feat, spec_feat, cum_feat], dim=1)  # (B, 704)
        logits = self.fusion(combined)  # (B, 7)
        return logits


# ====================================================================
# 7. QAM-Targeted Focal Loss
# ====================================================================
class QAMFocalLoss(nn.Module):
    """
    Focal Loss with dynamic class weights and label smoothing:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Down-weights easy well-classified signals (Radar, FHSS, Jamming, BPSK) and
    forces training gradients into the difficult 16QAM / 64QAM boundaries.
    """
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.05):
        super(QAMFocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        num_classes = logits.size(-1)
        log_p = F.log_softmax(logits, dim=-1)
        p = torch.exp(log_p)

        # Smooth one-hot targets
        with torch.no_grad():
            smooth_targets = torch.full_like(log_p, self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # Focal weighting factor: (1 - p_t)^gamma
        focal_weight = torch.sum(smooth_targets * ((1.0 - p) ** self.gamma), dim=-1, keepdim=True)
        ce_loss = -torch.sum(smooth_targets * log_p, dim=-1, keepdim=True)
        loss = focal_weight * ce_loss

        # Apply class weights if provided
        if self.weight is not None:
            w = self.weight[targets].unsqueeze(1)
            loss = loss * w

        return loss.mean()


# ====================================================================
# 8. Exponential Moving Average (ModelEMA)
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
# 9. High-Speed Dataset & Stratified Index Splitter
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


def compute_class_weights(train_labels, num_classes=7):
    counts = np.bincount(train_labels, minlength=num_classes)
    total_samples = len(train_labels)
    weights = total_samples / (num_classes * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


# ====================================================================
# 10. Verification of Pipeline Stage Tensor Shapes
# ====================================================================
def verify_pipeline_shapes(model, device):
    print("\n" + "=" * 95)
    print("VERIFYING CONFORMER-1D HYBRID DUAL-BRANCH PIPELINE TENSOR SHAPES")
    print("=" * 95)

    dummy_input = torch.randn(2, 2, 1024, device=device)
    print(f"  [Input] Raw IQ Batch Shape                     : {dummy_input.shape}")

    with torch.no_grad():
        x_5ch = model.temporal_extractor(dummy_input)
        print(f"  [Step 1] 5-Channel Physical Feature Tensor     : {x_5ch.shape}  -> (I, Q, Env, Phase, Inst_Freq)")

        s1 = model.stem_b1(x_5ch)
        s2 = model.stem_b2(x_5ch)
        s3 = model.stem_b3(x_5ch)
        stem = model.stem_pool(model.stem_act(model.stem_bn(torch.cat([s1, s2, s3], dim=1))))
        print(f"  [Step 2] Inception Stem Output (Stride 4)      : {stem.shape}   -> 64 channels, L=256")

        st1 = model.stage1(stem)
        st2 = model.stage2(st1)
        st3 = model.stage3(st2)
        st4 = model.stage4(st3)
        print(f"  [Step 3] 4-Stage Multi-Scale SE ResNet Output  : {st4.shape}   -> 256 channels, L=32")

        tokens = st4.permute(0, 2, 1) + model.pos_embed[:, :st4.size(2), :]
        tokens = model.conformer1(tokens)
        tokens = model.conformer2(tokens)
        t_out = tokens.permute(0, 2, 1)
        print(f"  [Step 4] Conformer Self-Attention (2-Layer)    : {t_out.shape}   -> 256 channels, L=32")

        t_avg = model.avg_pool(t_out)
        t_max = model.max_pool(t_out)
        t_feat = torch.flatten(torch.cat([t_avg, t_max], dim=1), 1)
        print(f"  [Step 5] Stream A Dual Global Pooling (Avg+Max): {t_feat.shape}   -> 512 features")

        # Stream B & C
        complex_sig = torch.complex(dummy_input[:, 0, :], dummy_input[:, 1, :])
        fft_res = torch.fft.fftshift(torch.fft.fft(complex_sig, dim=1), dim=1)
        log_psd = torch.log10(torch.clamp(torch.abs(fft_res) ** 2, min=1e-8)) / 5.0
        phase_spec = torch.angle(fft_res) / math.pi
        spectral_input = torch.stack([log_psd, phase_spec], dim=1)
        spec_feat = model.spectral_net(spectral_input)
        print(f"  [Step 6] Stream B Complex FFT ConvNet Features : {spec_feat.shape}   -> 128 features")

        cum_input = model.cumulant_extractor(dummy_input)
        cum_feat = model.cumulant_mlp(cum_input)
        print(f"  [Step 7] Stream C 10-D Cumulants MLP Features  : {cum_feat.shape}    -> 64 features")

        combined = torch.cat([t_feat, spec_feat, cum_feat], dim=1)
        logits = model.fusion(combined)
        print(f"  [Step 8] Gated Cross-Domain Fusion Logits      : {logits.shape}     -> 7 classes (704 fused)")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  -> Total Trainable Parameters                  : {total_params:,}")
    print("=" * 95 + "\n")


# ====================================================================
# 11. Training & Evaluation Engine
# ====================================================================
def train_epoch(model, loader, criterion, optimizer, scaler, augmenter, ema, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="[Train]", unit="batch", leave=False, dynamic_ncols=True)
    for batch_x, batch_y, _ in pbar:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        if augmenter is not None:
            batch_x = augmenter(batch_x)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update()

        total_loss += loss.item() * batch_x.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.0 * correct / total:.2f}%")

    return total_loss / total, correct / total * 100.0


def validate_epoch(model, loader, criterion, ema, device):
    model.eval()
    if ema is not None:
        ema.apply_shadow()

    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="[Val]  ", unit="batch", leave=False, dynamic_ncols=True)
    with torch.no_grad():
        for batch_x, batch_y, _ in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            total_loss += loss.item() * batch_x.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

            pbar.set_postfix(val_loss=f"{loss.item():.4f}", val_acc=f"{100.0 * correct / total:.2f}%")

    if ema is not None:
        ema.restore()

    return total_loss / total, correct / total * 100.0


def evaluate_test_set_with_squelch(model, loader, device, target_classes):
    model.eval()
    all_preds, all_targets, all_snrs = [], [], []

    print("\n" + "=" * 90)
    print("HELD-OUT TEST SET EVALUATION WITH OPERATIONAL SQUELCH FILTER")
    print("=" * 90)

    pbar = tqdm(loader, desc="Evaluating Test Set", unit="batch", dynamic_ncols=True)
    with torch.no_grad():
        for batch_x, batch_y, batch_snr in pbar:
            batch_x = batch_x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    # 1. Operational Squelch Filter (SNR >= -6 dB or Tactical signals)
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_preds = all_preds[squelch_mask]
    squelched_targets = all_targets[squelch_mask]
    
    squelched_acc = np.mean(squelched_preds == squelched_targets) * 100.0
    raw_acc = np.mean(all_preds == all_targets) * 100.0

    print("\n" + "=" * 75)
    print(f">>> SQUELCHED OPERATIONAL TEST ACCURACY (SNR >= -6 dB): {squelched_acc:.2f}% <<<")
    print(f"    (Raw Test Accuracy across all frames: {raw_acc:.2f}%)")
    print("=" * 75)

    # 2. Confusion Matrix & Per-Class Metrics
    num_classes = len(target_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(squelched_targets, squelched_preds):
        confusion[t, p] += 1

    print(f"\n{'Class':<12} {'Total':<10} {'Correct':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score'}")
    print("-" * 90)

    f1_list = []
    for i, c_name in enumerate(target_classes):
        tp = confusion[i, i]
        fn = np.sum(confusion[i, :]) - tp
        fp = np.sum(confusion[:, i]) - tp
        total_c = tp + fn
        acc = (tp / total_c * 100.0) if total_c > 0 else 0.0
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
        print(f"{c_name:<12} {total_c:<10} {tp:<10} {acc:>7.2f}%     {prec:>7.2f}%     {rec:>7.2f}%     {f1:>7.2f}%")

    print("-" * 90)
    print(f"Macro-Averaged F1-Score: {np.mean(f1_list):.2f}%")

    # 3. Multi-Tier SNR Accuracy Breakdown
    tactical_mask = (all_snrs == 999)
    civilian_squelch_mask = (all_snrs >= -6) & (all_snrs != 999)
    civilian_op_mask = (all_snrs >= 0) & (all_snrs != 999)
    civilian_high_mask = (all_snrs >= 6) & (all_snrs != 999)

    print("\n" + "=" * 90)
    print("MULTI-TIER SNR ACCURACY BREAKDOWN")
    print("=" * 90)
    if np.sum(tactical_mask) > 0:
        print(f"  Tactical Signals (LFM Radar, FHSS, Jamming) : {np.mean(all_preds[tactical_mask] == all_targets[tactical_mask]) * 100.0:.2f}% ({np.sum(tactical_mask):,} samples)")
    if np.sum(civilian_squelch_mask) > 0:
        print(f"  Civilian Modulations (Squelched SNR >= -6 dB) : {np.mean(all_preds[civilian_squelch_mask] == all_targets[civilian_squelch_mask]) * 100.0:.2f}% ({np.sum(civilian_squelch_mask):,} samples)")
    if np.sum(civilian_op_mask) > 0:
        print(f"  Civilian Modulations (Standard SNR >=  0 dB)  : {np.mean(all_preds[civilian_op_mask] == all_targets[civilian_op_mask]) * 100.0:.2f}% ({np.sum(civilian_op_mask):,} samples)")
    if np.sum(civilian_high_mask) > 0:
        print(f"  Civilian Modulations (High SNR >= +6 dB)      : {np.mean(all_preds[civilian_high_mask] == all_targets[civilian_high_mask]) * 100.0:.2f}% ({np.sum(civilian_high_mask):,} samples)")

    unique_snrs = sorted([s for s in np.unique(all_snrs) if s != 999 and s >= -6])
    if len(unique_snrs) > 0:
        print("\n  Granular Per-SNR Accuracy Table:")
        for snr_val in unique_snrs:
            mask = (all_snrs == snr_val)
            acc_snr = np.mean(all_preds[mask] == all_targets[mask]) * 100.0
            print(f"    SNR {snr_val:>3.0f} dB: {acc_snr:>6.2f}% ({np.sum(mask):,} samples)")

    print("=" * 90 + "\n")


# ====================================================================
# 12. Main Application Entry Point
# ====================================================================
def main():
    parser = argparse.ArgumentParser(description="Train Conformer-1D Hybrid Dual-Branch Classifier")
    parser.add_argument('--epochs', type=int, default=30, help="Number of training epochs (default: 30)")
    parser.add_argument('--batch-size', type=int, default=512, help="Batch size (default: 512)")
    parser.add_argument('--lr', type=float, default=1e-3, help="Peak learning rate (default: 0.001)")
    parser.add_argument('--weight-decay', type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument('--patience', type=int, default=7, help="Early stopping patience (default: 7)")
    parser.add_argument('--base-channels', type=int, default=64, help="Base channel dimension (default: 64)")
    parser.add_argument('--dropout', type=float, default=0.3, help="Dropout rate (default: 0.3)")
    parser.add_argument('--focal-gamma', type=float, default=2.0, help="Focal loss gamma parameter (default: 2.0)")
    parser.add_argument('--no-aug', action='store_true', help="Disable online RF data augmentations")
    parser.add_argument('--no-ema', action='store_true', help="Disable model weight EMA")
    parser.add_argument('--num-workers', type=int, default=0, help="DataLoader workers (default: 0)")
    args = parser.parse_args()

    print("=" * 95)
    print("CONFORMER-1D HYBRID DUAL-BRANCH TRAINING PIPELINE (TARGET >= 97% ACCURACY)")
    print("=" * 95)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device  : {device}")
    if device.type == 'cuda':
        print(f"GPU Model       : {torch.cuda.get_device_name(0)}")
        print(f"VRAM Available  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        torch.backends.cudnn.benchmark = True

    # 1. Load Datasets
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')

    if not os.path.exists(x_file) or not os.path.exists(y_file):
        raise FileNotFoundError(f"Missing master training files at {DATA_DIR}. Run build_final_dataset.py first.")

    print(f"\n[+] Loading signals from {DATA_DIR}...")
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    print(f"    Total Dataset Size  : {len(y):,} frames")
    print(f"    Target Classes ({len(target_classes)}) : {target_classes}")

    # 2. Stratified 80/10/10 Split
    print("\n[+] Creating Stratified 80/10/10 Train/Val/Test Splits...")
    train_idx, val_idx, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    print(f"    Train Split : {len(train_idx):,} samples")
    print(f"    Val Split   : {len(val_idx):,} samples")
    print(f"    Test Split  : {len(test_idx):,} samples")

    is_cuda = (device.type == 'cuda')
    train_dataset = FastSignalDataset(X, y, snrs, train_idx)
    val_dataset = FastSignalDataset(X, y, snrs, val_idx)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=is_cuda)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=is_cuda)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=is_cuda)

    # 3. Dynamic Class Weights
    class_weights = compute_class_weights(y[train_idx], num_classes=len(target_classes)).to(device)

    # 4. Instantiate Model
    model = ConformerDualBranchRFNet(
        num_classes=len(target_classes),
        base_channels=args.base_channels,
        se_reduction=16,
        dropout_p=args.dropout
    ).to(device)

    # 5. Verify Pipeline Math & Shapes
    verify_pipeline_shapes(model, device)

    # 6. Online Augmenter & Model EMA
    augmenter = FastRFAugmenter().to(device) if not args.no_aug else None
    if augmenter:
        print("  [+] Online Fast GPU RF Augmentation : ENABLED")
    ema = ModelEMA(model, decay=0.999) if not args.no_ema else None
    if ema:
        print("  [+] Model Weight EMA (decay=0.999)  : ENABLED")

    # 7. QAM-Targeted Focal Loss & Optimizer
    criterion = QAMFocalLoss(gamma=args.focal_gamma, weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=is_cuda)

    # Cosine Annealing with 2-epoch Warmup
    warmup_epochs = 2
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * 0.99 + 0.01

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Checkpoint Path
    os.makedirs(MODELS_DIR, exist_ok=True)
    best_model_path = get_model_path('conformer_rfnet_best.pth')

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    print(f"\n[+] Commencing Training for {args.epochs} Epochs...")
    print(f"    Batch Size: {args.batch_size} | Optimizer: AdamW (lr={args.lr}) | Patience: {args.patience}\n")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, augmenter, ema, device)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, ema, device)
        scheduler.step()

        epoch_time = time.time() - t0
        print(f"--> Epoch [{epoch:02d}/{args.epochs:02d}] Summary: Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.1e} | Time: {epoch_time:.1f}s")

        # Save Best Checkpoint (Based on Validation Loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            # If using EMA, save the smoothed weights
            if ema is not None:
                ema.apply_shadow()

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'target_classes': target_classes,
                'base_channels': args.base_channels,
                'se_reduction': 16,
                'dropout': args.dropout
            }, best_model_path)

            if ema is not None:
                ema.restore()

            print(f"  [SAVED] New best model saved to {best_model_path} (Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  [WAIT] No improvement ({patience_counter}/{args.patience} epochs). Best Val Loss: {best_val_loss:.4f}")

            if patience_counter >= args.patience:
                print(f"\n[Early Stopping Triggered] Terminating training at epoch {epoch}.")
                break

    total_training_time = (time.time() - start_time) / 60.0
    print("\n" + "=" * 90)
    print(f"Training completed in {total_training_time:.2f} minutes.")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print("=" * 90)

    # 8. Final Evaluation on Held-Out Test Set with Squelch Filter
    print(f"\n[+] Loading best checkpoint from {best_model_path} for final test evaluation...")
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    evaluate_test_set_with_squelch(model, test_loader, device, target_classes)


if __name__ == '__main__':
    main()
