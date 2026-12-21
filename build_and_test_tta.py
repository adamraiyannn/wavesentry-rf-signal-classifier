#!/usr/bin/env python3
"""
Self-Contained Test-Time Augmentation (TTA) Wrapper & Stress Test
==================================================================
1. Wraps our trained DualBranchRFNet inside a TTAResNet module.
2. Bakes in a 5-variation GPU parallel ensemble (Original, +90 deg, -90 deg, +4 shift, -4 shift).
3. Exports the new self-contained architecture to `models/final_overwatch_tta.pth`.
4. Executes a 70-sample inference stress test across all 7 signal classes (SNR >= -6 dB).
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path
from train_enhanced_resnet import DualBranchRFNet, stratified_split_indices


# ====================================================================
# 1. Baked-in Test-Time Augmentation (TTA) ResNet Module
# ====================================================================
class TTAResNet(nn.Module):
    """
    Self-Contained Test-Time Augmentation (TTA) RF Classifier.
    Automatically generates a 5-variation ensemble on GPU for every input batch:
      1. Original signal x
      2. Phase shifted +90 deg (pi/2) -> I' = -Q, Q' = I
      3. Phase shifted -90 deg (-pi/2) -> I' = Q, Q' = -I
      4. Time-shifted forward by +4 samples (circular roll)
      5. Time-shifted backward by -4 samples (circular roll)
    Computes all 5 variants in a single parallel tensor batch and averages logits.
    """
    def __init__(self, checkpoint_path=None, base_channels=64, se_reduction=16, num_classes=7):
        super(TTAResNet, self).__init__()
        self.base_model = DualBranchRFNet(
            in_channels=2,
            num_classes=num_classes,
            base_channels=base_channels,
            se_reduction=se_reduction
        )
        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            state_dict = ckpt.get('model_state_dict', ckpt)
            self.base_model.load_state_dict(state_dict)

    def forward(self, x):
        # x shape: (Batch, 2, 1024)
        B, C, L = x.shape
        
        # 1. Original
        x0 = x
        
        # 2. Phase-shifted +90 deg: I' = -Q, Q' = I
        x1 = torch.stack([-x[:, 1, :], x[:, 0, :]], dim=1)
        
        # 3. Phase-shifted -90 deg: I' = Q, Q' = -I
        x2 = torch.stack([x[:, 1, :], -x[:, 0, :]], dim=1)
        
        # 4. Time-shifted forward by +4 samples
        x3 = torch.roll(x, shifts=4, dims=-1)
        
        # 5. Time-shifted backward by -4 samples
        x4 = torch.roll(x, shifts=-4, dims=-1)
        
        # Stack all 5 variations into single parallel batch: (5*B, 2, 1024)
        x_ensemble = torch.cat([x0, x1, x2, x3, x4], dim=0)
        
        # Single parallel GPU forward pass
        logits_all = self.base_model(x_ensemble)  # (5*B, num_classes)
        
        # Reshape to (5, B, num_classes) and average across variations
        logits = logits_all.view(5, B, -1).mean(dim=0)  # (B, num_classes)
        
        return logits


# ====================================================================
# 2. SNR Estimator (M2M4 Higher-Order Moments)
# ====================================================================
def estimate_snr_db(I, Q):
    s_mag2 = I ** 2 + Q ** 2
    m2 = np.mean(s_mag2)
    m4 = np.mean(s_mag2 ** 2)
    disc = 2 * (m2 ** 2) - m4
    if disc > 0:
        s_pow = np.sqrt(disc)
        n_pow = max(m2 - s_pow, 1e-6)
        snr_lin = s_pow / n_pow
        snr_db = 10.0 * np.log10(snr_lin)
    else:
        env_var = np.var(np.sqrt(s_mag2))
        snr_lin = max(1.0 / (env_var + 1e-6) - 1.0, 0.1)
        snr_db = 10.0 * np.log10(snr_lin)
    return float(np.clip(snr_db, -6.0, 30.0))


# ====================================================================
# 3. Build, Export & Run 70-Sample Stress Test
# ====================================================================
def main():
    print("=" * 132)
    print("TEST-TIME AUGMENTATION (TTA) MODEL BUILDER & 70-SAMPLE STRESS TEST")
    print("=" * 132)

    # 1. Device Selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device : {device}")
    if device.type == 'cuda':
        print(f"GPU Model      : {torch.cuda.get_device_name(0)}")

    # 2. Load Base Checkpoint
    base_ckpt_path = get_model_path('resnet_1d_best.pth')
    if not os.path.exists(base_ckpt_path):
        raise FileNotFoundError(f"Base checkpoint not found at {base_ckpt_path}")

    print(f"\n[+] Loading base weights from: {base_ckpt_path}...")
    base_ckpt = torch.load(base_ckpt_path, map_location='cpu', weights_only=False)
    target_classes = base_ckpt.get('target_classes', ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming'])
    base_channels = base_ckpt.get('base_channels', 64)
    se_reduction = base_ckpt.get('se_reduction', 16)
    val_acc = base_ckpt.get('val_acc', 95.98)

    # 3. Instantiate TTAResNet
    tta_model = TTAResNet(
        checkpoint_path=base_ckpt_path,
        base_channels=base_channels,
        se_reduction=se_reduction,
        num_classes=len(target_classes)
    ).to(device)
    tta_model.eval()

    # 4. Export Self-Contained TTA Model
    export_path = get_model_path('final_overwatch_tta.pth')
    torch.save({
        'model_state_dict': tta_model.state_dict(),
        'base_model_state_dict': tta_model.base_model.state_dict(),
        'target_classes': target_classes,
        'base_channels': base_channels,
        'se_reduction': se_reduction,
        'val_acc': val_acc,
        'architecture': 'TTAResNet (DualBranchRFNet + 5-way GPU TTA)',
        'tta_transforms': ['Original', 'Phase +90 deg', 'Phase -90 deg', 'Time shift +4', 'Time shift -4']
    }, export_path)
    print(f"[+] Baked-In TTA Model exported successfully -> {export_path}")

    # 5. Load Dataset Splits for Stress Test
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')

    print(f"\n[+] Loading test split from {DATA_DIR}...")
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else np.full(len(y), 999, dtype=np.int16)

    # Stratified Split to get held-out test frames
    _, _, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)

    # 6. Sample Selection (10 samples per class, operational SNR >= -6 dB)
    np.random.seed(2026)  # Deterministic test seed for direct comparison
    selected_indices = []

    for c_idx, c_name in enumerate(target_classes):
        c_mask = (y[test_idx] == c_idx)
        if np.any(snrs[test_idx[c_mask]] != 999):
            c_op_mask = c_mask & (snrs[test_idx] >= -6)
            c_test_pool = test_idx[c_op_mask]
        else:
            c_test_pool = test_idx[c_mask]

        if len(c_test_pool) < 10:
            raise ValueError(f"Not enough test samples for class {c_name}")

        chosen = np.random.choice(c_test_pool, size=10, replace=False)
        selected_indices.extend(chosen)

    selected_indices = np.array(selected_indices)

    # 7. Prepare Batch & Run TTA Inference
    batch_raw = X[selected_indices]  # (70, 1024, 2)
    batch_tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(batch_raw, (0, 2, 1)))).float().to(device)
    true_labels = y[selected_indices]
    sample_snrs = snrs[selected_indices]

    print("\n[+] Running 5-Way Test-Time Augmentation (TTA) Inference...")
    with torch.no_grad():
        logits = tta_model(batch_tensor)  # (70, 7)
        probs = F.softmax(logits, dim=1)
        confidences, preds = torch.max(probs, dim=1)

    preds = preds.cpu().numpy()
    confidences = confidences.cpu().numpy() * 100.0

    # 8. Print Formatted Console Table
    print("\n" + "=" * 132)
    print(f"{'#':<3} {'True Class':<10} {'Predicted':<10} {'Conf':<8} {'SNR (dB)':<10} {'RMS Pwr':<10} {'Peak Amp':<10} {'I/Q Preview (First 2 Samples)':<40} {'Status':<10}")
    print("=" * 132)

    total_correct = 0
    per_class_results = {c: {'total': 0, 'correct': 0} for c in target_classes}

    for i in range(len(selected_indices)):
        true_cls = target_classes[true_labels[i]]
        pred_cls = target_classes[preds[i]]
        conf = confidences[i]
        
        raw_i = batch_raw[i, :, 0]
        raw_q = batch_raw[i, :, 1]
        
        if sample_snrs[i] != 999:
            snr_val = f"{sample_snrs[i]} dB"
        else:
            est_snr = estimate_snr_db(raw_i, raw_q)
            snr_val = f"~{est_snr:+.1f} dB"

        power = np.mean(raw_i ** 2 + raw_q ** 2)
        rms_power = np.sqrt(power)
        peak_amp = np.max(np.sqrt(raw_i ** 2 + raw_q ** 2))
        
        iq_str = f"I:[{raw_i[0]:+.2f},{raw_i[1]:+.2f}] Q:[{raw_q[0]:+.2f},{raw_q[1]:+.2f}]"
        
        is_correct = (preds[i] == true_labels[i])
        status = "PASS [OK]" if is_correct else "FAIL [X]"
        
        if is_correct:
            total_correct += 1
            per_class_results[true_cls]['correct'] += 1
        per_class_results[true_cls]['total'] += 1

        print(f"{i+1:<3} {true_cls:<10} {pred_cls:<10} {conf:>5.1f}%  {snr_val:<10} {rms_power:<10.4f} {peak_amp:<10.4f} {iq_str:<40} {status}")

    # 9. Summary Table
    overall_acc = (total_correct / len(selected_indices)) * 100.0
    print("=" * 132)
    print("\n" + "=" * 65)
    print("FINAL OVERWATCH TTA INFERENCE VERIFICATION SUMMARY")
    print("=" * 65)
    print(f"{'Class Name':<16} {'Total Tested':<14} {'Correct':<10} {'Accuracy':<12}")
    print("-" * 65)

    for c_name in target_classes:
        t = per_class_results[c_name]['total']
        c = per_class_results[c_name]['correct']
        acc = (c / t * 100.0) if t > 0 else 0.0
        print(f"{c_name:<16} {t:<14} {c:<10} {acc:>6.2f}%")

    print("-" * 65)
    print(f"{'OVERALL':<16} {len(selected_indices):<14} {total_correct:<10} {overall_acc:>6.2f}%")
    print("=" * 65 + "\n")


if __name__ == '__main__':
    main()
