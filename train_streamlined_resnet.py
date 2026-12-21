#!/usr/bin/env python3
"""
Streamlined Multi-Scale Squeeze-and-Excitation ResNet (Streamlined 1D RF Classifier)
====================================================================================
Hyper-optimized, single-stream 1D RF architecture based on empirical feature ablation:
  1. On-the-fly 5-Channel DSP Feature Extractor:
     - Ch 0: I(t)
     - Ch 1: Q(t)
     - Ch 2: Instantaneous Amplitude / Envelope A(t) = sqrt(I^2 + Q^2 + eps)
     - Ch 3: Instantaneous Phase Phi(t) = atan2(Q, I) / pi
     - Ch 4: Instantaneous Frequency f_inst(t) = diff(unwrap(Phi))
  2. Multi-Scale Inception Stem with Early Downsampling:
     - Parallel Conv kernels (k=5, 11, 23 with stride 2) -> 64 channels
     - MaxPool1d(3, stride=2) -> Rapidly reduces 1024 raw samples to 256 symbol tokens
  3. 4 Progressive Residual Stages with Squeeze-and-Excitation (SE Attention, r=16):
     - Stage 1: 64 channels  (L = 256)
     - Stage 2: 128 channels (L = 128, stride 2)
     - Stage 3: 256 channels (L = 64, stride 2)
     - Stage 4: 512 channels (L = 32, stride 2)
  4. Dual Global Temporal Pooling (AvgPool + MaxPool) -> 1024 dense features
  5. Multi-Layer Classification Head with Dropout Regularization
  6. Comprehensive Operational Squelch Evaluation (SNR >= -6 dB) & Granular Per-SNR Metrics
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
# 1. On-the-Fly 5-Channel DSP Feature Extractor (GPU Vectorized)
# ====================================================================
class RF5ChannelExtractor(nn.Module):
    """
    Constructs a 5-channel physical feature tensor from raw (B, 2, 1024) I/Q data on GPU:
      Channel 0: I(t) (In-Phase component)
      Channel 1: Q(t) (Quadrature component)
      Channel 2: Instantaneous Amplitude / Envelope: A(t) = sqrt(I^2 + Q^2 + 1e-8)
      Channel 3: Instantaneous Phase: Phi(t) = atan2(Q, I) / pi in [-1, 1]
      Channel 4: Instantaneous Frequency: f_inst(t) = diff(unwrap(Phi)), padded to 1024
    """
    def __init__(self, eps=1e-8):
        super(RF5ChannelExtractor, self).__init__()
        self.eps = eps

    def forward(self, x):
        # x: (B, 2, L)
        I = x[:, 0:1, :]  # (B, 1, L)
        Q = x[:, 1:2, :]  # (B, 1, L)

        # 1. Instantaneous Amplitude / Envelope
        amplitude = torch.sqrt(torch.clamp(I ** 2 + Q ** 2, min=self.eps))

        # 2. Instantaneous Phase in [-1, 1]
        phase = torch.atan2(Q, I + self.eps) / math.pi

        # 3. Instantaneous Frequency via Modulo Phase Difference
        diff_phase = phase[:, :, 1:] - phase[:, :, :-1]
        diff_phase = torch.remainder(diff_phase + 1.0, 2.0) - 1.0  # Phase unwrap step
        inst_freq = F.pad(diff_phase, (1, 0), mode='replicate')     # (B, 1, L)

        # Concatenate: (B, 5, L)
        return torch.cat([I, Q, amplitude, phase, inst_freq], dim=1)


# ====================================================================
# 2. Squeeze-and-Excitation (SE) 1D Attention Block
# ====================================================================
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        mid_ch = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid_ch, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(mid_ch, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        B, C, _ = x.shape
        w = torch.mean(x, dim=2)        # (B, C)
        w = self.fc1(w)
        w = self.relu(w)
        w = self.fc2(w)
        w = self.sigmoid(w).view(B, C, 1)
        return x * w


# ====================================================================
# 3. Multi-Scale Inception 1D Convolution Layer
# ====================================================================
class MultiScaleInceptionConv1D(nn.Module):
    """
    Processes features across 4 parallel temporal kernel branches:
      Branch 1: Kernel 3  (Constellation transition edges)
      Branch 2: Kernel 7  (Symbol pulse shaping)
      Branch 3: Kernel 15 (Multi-symbol correlations)
      Branch 4: Kernel 31 (Chirp modulation & hop dynamics)
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(MultiScaleInceptionConv1D, self).__init__()
        b_ch = out_channels // 4
        rem_ch = out_channels - (3 * b_ch)

        self.branch1 = nn.Conv1d(in_channels, b_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.branch2 = nn.Conv1d(in_channels, b_ch, kernel_size=7, stride=stride, padding=3, bias=False)
        self.branch3 = nn.Conv1d(in_channels, b_ch, kernel_size=15, stride=stride, padding=7, bias=False)
        self.branch4 = nn.Conv1d(in_channels, rem_ch, kernel_size=31, stride=stride, padding=15, bias=False)

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)


# ====================================================================
# 4. Multi-Scale Squeeze-and-Excitation Residual Block
# ====================================================================
class MultiScaleSEResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, se_reduction=16):
        super(MultiScaleSEResBlock1D, self).__init__()
        self.inception = MultiScaleInceptionConv1D(in_channels, out_channels, stride=stride)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()

        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        self.se = SEBlock1D(out_channels, reduction=se_reduction)
        self.act2 = nn.GELU()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.inception(x)
        out = self.act1(self.bn1(out))
        out = self.conv2(out)
        out = self.se(out)
        return self.act2(out + residual)


# ====================================================================
# 5. Full Streamlined Multi-Scale SE-ResNet Architecture
# ====================================================================
class StreamlinedSEResNet1D(nn.Module):
    def __init__(
        self,
        num_classes=7,
        base_channels=64,
        se_reduction=16,
        dropout_p=0.3
    ):
        super(StreamlinedSEResNet1D, self).__init__()
        self.num_classes = num_classes
        self.base_channels = base_channels

        # 1. On-the-fly 5-Channel Feature Extractor
        self.extractor = RF5ChannelExtractor()

        # 2. Multi-Scale Inception Stem Layer with Stride-2 + MaxPool
        extracted_channels = 5
        stem_b_ch = base_channels // 3
        stem_rem_ch = base_channels - 2 * stem_b_ch

        self.stem_b1 = nn.Conv1d(extracted_channels, stem_b_ch, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_b2 = nn.Conv1d(extracted_channels, stem_b_ch, kernel_size=11, stride=2, padding=5, bias=False)
        self.stem_b3 = nn.Conv1d(extracted_channels, stem_rem_ch, kernel_size=23, stride=2, padding=11, bias=False)
        self.stem_bn = nn.BatchNorm1d(base_channels)
        self.stem_act = nn.GELU()
        self.stem_pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # 3. 4 Progressive Residual Stages with SE Attention
        # Stage 1: 64 channels, stride 1 (L: 256 -> 256)
        self.stage1 = self._make_stage(base_channels, base_channels, num_blocks=2, stride=1, se_reduction=se_reduction)
        # Stage 2: 128 channels, stride 2 (L: 256 -> 128)
        self.stage2 = self._make_stage(base_channels, base_channels * 2, num_blocks=2, stride=2, se_reduction=se_reduction)
        # Stage 3: 256 channels, stride 2 (L: 128 -> 64)
        self.stage3 = self._make_stage(base_channels * 2, base_channels * 4, num_blocks=2, stride=2, se_reduction=se_reduction)
        # Stage 4: 512 channels, stride 2 (L: 64 -> 32)
        self.stage4 = self._make_stage(base_channels * 4, base_channels * 8, num_blocks=2, stride=2, se_reduction=se_reduction)

        # 4. Dual Global Temporal Pooling (AvgPool + MaxPool)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        pooled_dim = (base_channels * 8) * 2  # 512 * 2 = 1024

        # 5. Multi-Layer Classification MLP Head
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 512),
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
        # 1. 5-Channel Feature Extraction
        x_5ch = self.extractor(raw_iq)        # (B, 5, 1024)

        # 2. Multi-Scale Inception Stem & Downsampling
        s1 = self.stem_b1(x_5ch)
        s2 = self.stem_b2(x_5ch)
        s3 = self.stem_b3(x_5ch)
        stem = self.stem_pool(self.stem_act(self.stem_bn(torch.cat([s1, s2, s3], dim=1))))  # (B, 64, 256)
        
        # 3. 4-Stage Multi-Scale SE Backbone
        out = self.stage1(stem)               # (B, 64, 256)
        out = self.stage2(out)                # (B, 128, 128)
        out = self.stage3(out)                # (B, 256, 64)
        out = self.stage4(out)                # (B, 512, 32)

        # 4. Dual Global Temporal Pooling
        avg_feat = self.avg_pool(out)         # (B, 512, 1)
        max_feat = self.max_pool(out)         # (B, 512, 1)
        pooled = torch.flatten(torch.cat([avg_feat, max_feat], dim=1), 1)  # (B, 1024)

        # 5. Classifier Logits
        logits = self.classifier(pooled)      # (B, num_classes)
        return logits


# ====================================================================
# 6. High-Speed Dataset & Stratified Index Splitter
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


# ====================================================================
# 7. Verification of Pipeline Stage Tensor Shapes
# ====================================================================
def verify_pipeline_shapes(model, device):
    print("\n" + "=" * 95)
    print("VERIFYING STREAMLINED MULTI-SCALE SE-RESNET PIPELINE TENSOR SHAPES")
    print("=" * 95)

    dummy_input = torch.randn(2, 2, 1024, device=device)
    print(f"  [Input] Raw IQ Batch Shape                 : {dummy_input.shape}")

    with torch.no_grad():
        x_5ch = model.extractor(dummy_input)
        print(f"  [Step 1] 5-Channel Extracted Tensor        : {x_5ch.shape}  -> (I, Q, Env, Phase, Inst_Freq)")

        s1 = model.stem_b1(x_5ch)
        s2 = model.stem_b2(x_5ch)
        s3 = model.stem_b3(x_5ch)
        stem = model.stem_pool(model.stem_act(model.stem_bn(torch.cat([s1, s2, s3], dim=1))))
        print(f"  [Step 2] Inception Stem Output (Stride 4)  : {stem.shape}   -> 64 channels, L=256")

        st1 = model.stage1(stem)
        print(f"  [Step 3] Stage 1 Output (Multi-Scale SE)   : {st1.shape}   -> 64 channels, L=256")

        st2 = model.stage2(st1)
        print(f"  [Step 4] Stage 2 Output (Stride 2)         : {st2.shape}   -> 128 channels, L=128")

        st3 = model.stage3(st2)
        print(f"  [Step 5] Stage 3 Output (Stride 2)         : {st3.shape}   -> 256 channels, L=64")

        st4 = model.stage4(st3)
        print(f"  [Step 6] Stage 4 Output (Stride 2)         : {st4.shape}   -> 512 channels, L=32")

        avg_f = model.avg_pool(st4)
        max_f = model.max_pool(st4)
        pooled = torch.flatten(torch.cat([avg_f, max_f], dim=1), 1)
        print(f"  [Step 7] Dual Global Pooling (Avg+Max)     : {pooled.shape}   -> 1024 dense features")

        logits = model.classifier(pooled)
        print(f"  [Step 8] Classifier Output Logits          : {logits.shape}     -> 7 class probabilities")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  -> Total Trainable Parameters              : {total_params:,}")
    print("=" * 95 + "\n")


# ====================================================================
# 8. Training & Evaluation Engine
# ====================================================================
def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="[Train]", unit="batch", leave=False, dynamic_ncols=True)
    for batch_x, batch_y, _ in pbar:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * batch_x.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.0 * correct / total:.2f}%")

    return total_loss / total, correct / total * 100.0


def validate_epoch(model, loader, criterion, device):
    model.eval()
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
# 9. Main Application Entry Point
# ====================================================================
def main():
    parser = argparse.ArgumentParser(description="Train Streamlined Multi-Scale SE-ResNet for RF Signal Classification")
    parser.add_argument('--epochs', type=int, default=30, help="Number of training epochs (default: 30)")
    parser.add_argument('--batch-size', type=int, default=512, help="Batch size (default: 512)")
    parser.add_argument('--lr', type=float, default=1e-3, help="Peak learning rate (default: 0.001)")
    parser.add_argument('--weight-decay', type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument('--patience', type=int, default=7, help="Early stopping patience (default: 7)")
    parser.add_argument('--base-channels', type=int, default=64, help="Base channel dimension (default: 64)")
    parser.add_argument('--dropout', type=float, default=0.3, help="Dropout rate (default: 0.3)")
    parser.add_argument('--num-workers', type=int, default=0, help="DataLoader workers (default: 0)")
    args = parser.parse_args()

    print("=" * 95)
    print("STREAMLINED MULTI-SCALE SE-RESNET TRAINING PIPELINE")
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

    # 3. Instantiate Model
    model = StreamlinedSEResNet1D(
        num_classes=len(target_classes),
        base_channels=args.base_channels,
        se_reduction=16,
        dropout_p=args.dropout
    ).to(device)

    # 4. Verify Pipeline Math & Shapes
    verify_pipeline_shapes(model, device)

    # 5. Optimizer, Scaler, Schedulers
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=is_cuda)

    # Cosine Annealing with 2-epoch Warmup
    warmup_epochs = 2
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Checkpoint Path
    os.makedirs(MODELS_DIR, exist_ok=True)
    best_model_path = get_model_path('streamlined_resnet_best.pth')

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    print(f"[+] Commencing Training for {args.epochs} Epochs...")
    print(f"    Batch Size: {args.batch_size} | Optimizer: AdamW (lr={args.lr}) | Patience: {args.patience}\n")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        epoch_time = time.time() - t0
        print(f"--> Epoch [{epoch:02d}/{args.epochs:02d}] Summary: Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.1e} | Time: {epoch_time:.1f}s")

        # Save Best Checkpoint (Based on Validation Loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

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

    # 6. Final Evaluation on Held-Out Test Set with Squelch Filter
    print(f"\n[+] Loading best checkpoint from {best_model_path} for final test evaluation...")
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    evaluate_test_set_with_squelch(model, test_loader, device, target_classes)


if __name__ == '__main__':
    main()
