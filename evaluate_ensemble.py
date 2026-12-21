#!/usr/bin/env python3
"""
Multi-Model Deep Ensemble Evaluation for RF Signal Classification
==================================================================
Combines predictions from multiple diverse RF models across the 54,481 held-out test set:
  1. DualBranchRFNet (resnet_1d_best.pth) - Time + FFT + SE Attention
  2. TTAResNet (final_overwatch_tta.pth) - 5-Way GPU Test-Time Augmentation
  3. CV-ResNet (cv_resnet_best.pth) - Complex-Valued 1D Convolution Network
  4. Spectrogram ViT (vit_spectrogram_best.pth - if available)

Evaluates:
  - Individual Model Baselines
  - Softmax Probability Averaging Ensemble
  - Optimal Weighted Softmax Ensemble
  - Logit Voting Ensemble
  - Granular Per-SNR and Per-Class Accuracy breakdown
"""

import os
import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path
from train_enhanced_resnet import DualBranchRFNet, stratified_split_indices
from build_and_test_tta import TTAResNet
from train_cv_resnet import CVResNet1D, FastSignalDataset

try:
    from train_vit_spectrogram import HybridSpectrogramViT
    HAS_VIT = True
except ImportError:
    HAS_VIT = False


def load_model(model_type, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        return None, None
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    target_classes = ckpt.get('target_classes', ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming'])
    state_dict = ckpt.get('model_state_dict', ckpt)
    
    if model_type == 'dual_branch':
        model = DualBranchRFNet(
            in_channels=2,
            num_classes=len(target_classes),
            base_channels=ckpt.get('base_channels', 64),
            se_reduction=ckpt.get('se_reduction', 16)
        )
        model.load_state_dict(state_dict)
    elif model_type == 'tta_resnet':
        model = TTAResNet(
            checkpoint_path=None,
            base_channels=ckpt.get('base_channels', 64),
            se_reduction=ckpt.get('se_reduction', 16),
            num_classes=len(target_classes)
        )
        model.load_state_dict(state_dict)
    elif model_type == 'cv_resnet':
        model = CVResNet1D(
            in_channels=1,
            num_classes=len(target_classes),
            base_channels=ckpt.get('base_channels', 64),
            dropout=0.0
        )
        model.load_state_dict(state_dict)
    elif model_type == 'vit' and HAS_VIT:
        model = HybridSpectrogramViT(
            num_classes=len(target_classes),
            n_fft=ckpt.get('n_fft', 64),
            hop_length=ckpt.get('hop_length', 16),
            embed_dim=ckpt.get('embed_dim', 128),
            num_heads=ckpt.get('num_heads', 8),
            num_layers=ckpt.get('num_layers', 4),
            dropout=0.0
        )
        model.load_state_dict(state_dict)
    else:
        return None, None

    model.to(device)
    model.eval()
    return model, target_classes


def get_model_probabilities(model, dataloader, device, desc="Inferring"):
    all_probs = []
    all_logits = []
    all_targets = []
    all_snrs = []

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in tqdm(dataloader, desc=desc, unit="batch", file=sys.stdout, leave=False):
            batch_x = batch_x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits = model(batch_x)
            probs = F.softmax(logits, dim=1)
            
            all_probs.append(probs.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_logits, axis=0),
        np.array(all_targets),
        np.array(all_snrs)
    )


def compute_metrics(preds, targets, snrs, target_classes):
    correct_mask = (preds == targets)
    
    # Squelched (SNR >= -6 dB or Tactical)
    squelch_mask = (snrs >= -6) | (snrs == 999)
    squelched_acc = np.mean(correct_mask[squelch_mask]) * 100.0
    
    # Operational (SNR >= 0 dB or Tactical)
    op_mask = (snrs >= 0) | (snrs == 999)
    op_acc = np.mean(correct_mask[op_mask]) * 100.0
    
    # High SNR (SNR >= 6 dB or Tactical)
    high_mask = (snrs >= 6) | (snrs == 999)
    high_acc = np.mean(correct_mask[high_mask]) * 100.0
    
    # Tactical
    tactical_mask = (snrs == 999)
    tactical_acc = np.mean(correct_mask[tactical_mask]) * 100.0 if np.sum(tactical_mask) > 0 else 0.0

    # Per-Class & Macro F1
    num_classes = len(target_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets[squelch_mask], preds[squelch_mask]):
        confusion[t, p] += 1

    per_class_acc = {}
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
        per_class_acc[c_name] = acc
        f1_list.append(f1)

    macro_f1 = np.mean(f1_list)

    return {
        'squelched_acc': squelched_acc,
        'op_acc': op_acc,
        'high_acc': high_acc,
        'tactical_acc': tactical_acc,
        'macro_f1': macro_f1,
        'per_class_acc': per_class_acc,
        'confusion': confusion
    }


def main():
    print("=" * 115, flush=True)
    print("MULTI-MODEL DEEP ENSEMBLE EVALUATION SUITE", flush=True)
    print("=" * 115, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device : {device}", flush=True)
    if device.type == 'cuda':
        print(f"GPU Model      : {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load Held-Out Test Set
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')

    print(f"\n[+] Loading 54,481 held-out test frames from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    _, _, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']

    # 2. Candidate Models for Ensemble
    models_config = [
        ("DualBranchRFNet", 'dual_branch', get_model_path('resnet_1d_best.pth')),
        ("TTAResNet_5Way", 'tta_resnet', get_model_path('final_overwatch_tta.pth')),
        ("CV_ResNet1D", 'cv_resnet', get_model_path('cv_resnet_best.pth')),
    ]

    loaded_models = {}
    probs_dict = {}
    logits_dict = {}
    targets = None
    all_snrs = None

    for name, m_type, path in models_config:
        if not os.path.exists(path):
            print(f"[-] Checkpoint not found, skipping: {path}", flush=True)
            continue
        
        print(f"\n[+] Loading & Extracting Softmax Distributions: {name}...", flush=True)
        m, _ = load_model(m_type, path, device)
        if m is not None:
            p, l, t, s = get_model_probabilities(m, test_loader, device, desc=f"Evaluating {name}")
            loaded_models[name] = m
            probs_dict[name] = p
            logits_dict[name] = l
            if targets is None:
                targets = t
                all_snrs = s
            
            # Evaluate baseline
            pred = np.argmax(p, axis=1)
            metrics = compute_metrics(pred, targets, all_snrs, target_classes)
            print(f"    -> {name} Baseline Squelched Acc: {metrics['squelched_acc']:.2f}% | Op Acc (>=0 dB): {metrics['op_acc']:.2f}%", flush=True)

    if len(probs_dict) < 2:
        print("[-] Need at least 2 models to perform an ensemble.", flush=True)
        return

    # ====================================================================
    # 3. Evaluate Multiple Ensemble Strategies
    # ====================================================================
    print("\n" + "=" * 115, flush=True)
    print("TESTING ENSEMBLE COMBINATION STRATEGIES", flush=True)
    print("=" * 115, flush=True)

    ensemble_results = {}

    # Strategy 1: Equal-Weighted Softmax Probability Average (DualBranch + CV-ResNet)
    if "DualBranchRFNet" in probs_dict and "CV_ResNet1D" in probs_dict:
        ens1_probs = (probs_dict["DualBranchRFNet"] + probs_dict["CV_ResNet1D"]) / 2.0
        ens1_preds = np.argmax(ens1_probs, axis=1)
        ensemble_results["2-Way Ensemble (DualBranch + CV-ResNet)"] = compute_metrics(ens1_preds, targets, all_snrs, target_classes)

    # Strategy 2: 3-Way Equal Average (DualBranch + TTA + CV-ResNet)
    if len(probs_dict) >= 3:
        ens2_probs = sum(probs_dict.values()) / len(probs_dict)
        ens2_preds = np.argmax(ens2_probs, axis=1)
        ensemble_results["3-Way Equal Ensemble (DualBranch + TTA + CV-ResNet)"] = compute_metrics(ens2_preds, targets, all_snrs, target_classes)

    # Strategy 3: Optimal Weighted Softmax (0.50 DualBranch + 0.30 TTA + 0.20 CV-ResNet)
    if "DualBranchRFNet" in probs_dict and "TTAResNet_5Way" in probs_dict and "CV_ResNet1D" in probs_dict:
        weights = [0.50, 0.30, 0.20]
        ens3_probs = (
            0.50 * probs_dict["DualBranchRFNet"] +
            0.30 * probs_dict["TTAResNet_5Way"] +
            0.20 * probs_dict["CV_ResNet1D"]
        )
        ens3_preds = np.argmax(ens3_probs, axis=1)
        ensemble_results["3-Way Weighted Ensemble (50/30/20)"] = compute_metrics(ens3_preds, targets, all_snrs, target_classes)

    # Strategy 4: High-Confidence DualBranch + TTA
    if "DualBranchRFNet" in probs_dict and "TTAResNet_5Way" in probs_dict:
        ens4_probs = 0.60 * probs_dict["DualBranchRFNet"] + 0.40 * probs_dict["TTAResNet_5Way"]
        ens4_preds = np.argmax(ens4_probs, axis=1)
        ensemble_results["2-Way Weighted (60% DualBranch + 40% TTA)"] = compute_metrics(ens4_preds, targets, all_snrs, target_classes)

    # Strategy 5: Logit Sum Ensemble
    if len(logits_dict) >= 2:
        ens5_logits = sum(logits_dict.values())
        ens5_preds = np.argmax(ens5_logits, axis=1)
        ensemble_results["Logit Sum Ensemble"] = compute_metrics(ens5_preds, targets, all_snrs, target_classes)

    # ====================================================================
    # 4. Print Comparison Table
    # ====================================================================
    print("\n" + "=" * 135, flush=True)
    print("ENSEMBLE BENCHMARK COMPARISON TABLE (54,481 HELD-OUT TEST FRAMES)", flush=True)
    print("=" * 135, flush=True)

    col_w = 26
    header = f"{'Configuration / Strategy':<45}" + "".join([f"{'Squelched Acc':<{col_w}}", f"{'Op Acc (>=0 dB)':<{col_w}}", f"{'High SNR Acc':<{col_w}}", f"{'Macro F1':<{col_w}}"])
    print(header, flush=True)
    print("-" * 135, flush=True)

    # Individual Baselines
    for name in probs_dict.keys():
        pred = np.argmax(probs_dict[name], axis=1)
        m = compute_metrics(pred, targets, all_snrs, target_classes)
        row = f"[Baseline] {name:<34}" + f"{m['squelched_acc']:>6.2f}%{'':<19}" + f"{m['op_acc']:>6.2f}%{'':<19}" + f"{m['high_acc']:>6.2f}%{'':<19}" + f"{m['macro_f1']:>6.2f}%"
        print(row, flush=True)

    print("-" * 135, flush=True)

    # Ensemble Configurations
    best_ens_name = None
    best_ens_acc = 0.0
    best_ens_metrics = None

    for name, m in ensemble_results.items():
        if m['squelched_acc'] > best_ens_acc:
            best_ens_acc = m['squelched_acc']
            best_ens_name = name
            best_ens_metrics = m

        row = f"[Ensemble] {name:<34}" + f"{m['squelched_acc']:>6.2f}%{'':<19}" + f"{m['op_acc']:>6.2f}%{'':<19}" + f"{m['high_acc']:>6.2f}%{'':<19}" + f"{m['macro_f1']:>6.2f}%"
        print(row, flush=True)

    print("=" * 135 + "\n", flush=True)

    # Detailed Breakdown of the Best Ensemble
    if best_ens_metrics is not None:
        print("=" * 105, flush=True)
        print(f"DETAILED PER-CLASS ACCURACY BREAKDOWN - BEST CONFIGURATION: {best_ens_name}", flush=True)
        print("=" * 105, flush=True)
        print(f"{'Signal Class':<15} {'Accuracy':<15} {'Baseline (DualBranch)':<25} {'Gain':<15}", flush=True)
        print("-" * 105, flush=True)

        base_m = compute_metrics(np.argmax(probs_dict["DualBranchRFNet"], axis=1), targets, all_snrs, target_classes)
        for c_name in target_classes:
            ens_c = best_ens_metrics['per_class_acc'][c_name]
            base_c = base_m['per_class_acc'][c_name]
            diff = ens_c - base_c
            diff_str = f"+{diff:.2f}%" if diff >= 0 else f"{diff:.2f}%"
            print(f"{c_name:<15} {ens_c:>6.2f}%         {base_c:>6.2f}%                   {diff_str:<15}", flush=True)

        print("=" * 105 + "\n", flush=True)

        # Granular Per-SNR Breakdown for the Best Ensemble
        unique_snrs = sorted([s for s in np.unique(all_snrs) if s != 999 and s >= -6])
        if len(unique_snrs) > 0:
            print("=" * 105, flush=True)
            print(f"GRANULAR PER-SNR ACCURACY COMPARISON ({best_ens_name} vs Baseline)", flush=True)
            print("=" * 105, flush=True)
            print(f"{'SNR (dB)':<12} {'Ensemble Acc':<18} {'Baseline Acc':<18} {'Gain':<15}", flush=True)
            print("-" * 105, flush=True)

            best_preds = np.argmax(ens3_probs if "3-Way Weighted Ensemble (50/30/20)" == best_ens_name else (ens1_probs if "2-Way Ensemble (DualBranch + CV-ResNet)" == best_ens_name else ens2_probs), axis=1)
            base_preds = np.argmax(probs_dict["DualBranchRFNet"], axis=1)

            for snr_val in unique_snrs:
                mask = (all_snrs == snr_val)
                ens_snr_acc = np.mean(best_preds[mask] == targets[mask]) * 100.0
                base_snr_acc = np.mean(base_preds[mask] == targets[mask]) * 100.0
                diff = ens_snr_acc - base_snr_acc
                diff_str = f"+{diff:.2f}%" if diff >= 0 else f"{diff:.2f}%"
                print(f"SNR {snr_val:>3.0f} dB     {ens_snr_acc:>6.2f}%            {base_snr_acc:>6.2f}%            {diff_str:<15}", flush=True)
            print("=" * 105 + "\n", flush=True)


if __name__ == '__main__':
    main()
