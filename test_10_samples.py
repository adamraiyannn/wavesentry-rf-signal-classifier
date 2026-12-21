#!/usr/bin/env python3
"""
Standalone Inference Verification Script for RF Signal Classifier
==================================================================
Performs randomized inference on 10 samples per class (70 samples total)
using the trained checkpoint `resnet_1d_best.pth`.
Displays detailed physical signal values (RMS Power, Peak Amp, Estimated SNR in dB, I/Q samples).
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path
from train_enhanced_resnet import DualBranchRFNet, stratified_split_indices


def estimate_snr_db(I, Q):
    """
    Estimates Signal-to-Noise Ratio (SNR) in dB using M2M4 Higher-Order Moments.
    """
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


def run_inference_verification(force_cpu=False, detailed=False):
    print("=" * 132)
    print("RF SIGNAL CLASSIFIER - INFERENCE VERIFICATION TEST WITH SNR & SIGNAL VALUES (70 SAMPLES)")
    print("=" * 132)

    # 1. Device Configuration
    if not force_cpu and torch.cuda.is_available():
        device = torch.device('cuda')
        torch.cuda.empty_cache()
    else:
        device = torch.device('cpu')

    print(f"Compute Device : {device}")
    if device.type == 'cuda':
        print(f"GPU Model      : {torch.cuda.get_device_name(0)}")

    # 2. File Paths
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')
    ckpt_file = get_model_path('resnet_1d_best.pth')

    for path, name in [(x_file, "X_train.npy"), (y_file, "y_train.npy"), (ckpt_file, "resnet_1d_best.pth")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required file: {path}")

    # 3. Load Datasets via Memory Map
    print(f"\n[+] Loading dataset memory maps from {DATA_DIR}...")
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else np.full(len(y), 999, dtype=np.int16)

    # 4. Load Trained Model Checkpoint
    print(f"[+] Loading model checkpoint: {os.path.basename(ckpt_file)}...")
    checkpoint = torch.load(ckpt_file, map_location='cpu', weights_only=False)
    target_classes = checkpoint.get('target_classes', ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming'])
    base_channels = checkpoint.get('base_channels', 64)
    se_reduction = checkpoint.get('se_reduction', 16)
    val_acc = checkpoint.get('val_acc', None)
    epoch = checkpoint.get('epoch', None)

    if val_acc is not None:
        print(f"    Checkpoint Info: Best Val Acc = {val_acc:.2f}% (Epoch {epoch})")

    model = DualBranchRFNet(
        in_channels=2,
        num_classes=len(target_classes),
        base_channels=base_channels,
        se_reduction=se_reduction
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    try:
        model = model.to(device)
    except Exception as e:
        print(f"  Warning: Falling back to CPU for inference ({e})")
        device = torch.device('cpu')
        model = model.to(device)

    model.eval()

    # 5. Extract Held-Out Test Split and Select 10 Random Samples per Class
    print("\n[+] Selecting 10 random samples per class from the held-out test set...")
    _, _, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    
    np.random.seed(2026)  # Deterministic test seed for reproducible verification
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

    # 6. Extract Samples & Prepare Tensor Batch
    batch_raw = X[selected_indices]  # (70, 1024, 2)
    batch_tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(batch_raw, (0, 2, 1)))).float().to(device)
    true_labels = y[selected_indices]
    sample_snrs = snrs[selected_indices]

    # 7. Run Inference
    with torch.no_grad():
        logits = model(batch_tensor)
        probs = F.softmax(logits, dim=1)
        confidences, preds = torch.max(probs, dim=1)

    preds = preds.cpu().numpy()
    confidences = confidences.cpu().numpy() * 100.0

    # 8. Format Comprehensive Results Console Table
    print("\n" + "=" * 132)
    print(f"{'#':<3} {'True Class':<10} {'Predicted':<10} {'Conf':<8} {'SNR (dB)':<10} {'RMS Pwr':<10} {'Peak Amp':<10} {'I/Q Preview (First 2 Samples)':<40} {'Status':<10}")
    print("=" * 132)

    total_correct = 0
    per_class_results = {c: {'total': 0, 'correct': 0} for c in target_classes}

    for i in range(len(selected_indices)):
        true_cls = target_classes[true_labels[i]]
        pred_cls = target_classes[preds[i]]
        conf = confidences[i]
        
        raw_i = batch_raw[i, :, 0]  # (1024,)
        raw_q = batch_raw[i, :, 1]  # (1024,)
        
        # Determine SNR: ground-truth label if available, else estimate via M2M4
        if sample_snrs[i] != 999:
            snr_val = f"{sample_snrs[i]} dB"
        else:
            est_snr = estimate_snr_db(raw_i, raw_q)
            snr_val = f"~{est_snr:+.1f} dB"

        # Calculate Physical Signal Values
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

    # 9. Summary Performance Table
    overall_acc = (total_correct / len(selected_indices)) * 100.0
    print("=" * 132)
    print("\n" + "=" * 65)
    print("INFERENCE VERIFICATION SUMMARY")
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


def parse_args():
    parser = argparse.ArgumentParser(description="Run RF Signal Inference Verification Test")
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--detailed', action='store_true', help='Display detailed tensor values')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_inference_verification(force_cpu=args.cpu, detailed=args.detailed)
