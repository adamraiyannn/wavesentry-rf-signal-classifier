#!/usr/bin/env python3
"""
Comprehensive RF Signal Classifier Benchmark Suite
====================================================
Performs a standardized, side-by-side evaluation of all trained models on the
exact same 54,481 held-out test split:
  1. DualBranchRFNet (resnet_1d_best.pth)
  2. TTAResNet 5-Way Ensemble (final_overwatch_tta.pth)
  3. Complex-Valued ResNet (cv_resnet_best.pth)
  4. Hybrid Spectrogram ViT (vit_spectrogram_best.pth)
"""

import os
import sys
import time
import numpy as np
import torch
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


def load_model_safely(model_type, ckpt_path, device):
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


def evaluate_model(model, dataloader, device, target_classes, model_name):
    all_preds, all_targets, all_snrs = [], [], []
    latencies = []

    # Warmup
    dummy = torch.randn(64, 2, 1024, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    pbar = tqdm(dataloader, desc=f"Evaluating {model_name[:20]}", unit="batch", file=sys.stdout, dynamic_ncols=True)

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in pbar:
            batch_x = batch_x.to(device, non_blocking=True)
            
            t0 = time.perf_counter()
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(batch_x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            
            latencies.append((t1 - t0) / batch_x.size(0))
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    num_classes = len(target_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        confusion[t, p] += 1

    per_class_acc = {}
    f1_scores = []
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
        f1_scores.append(f1)

    correct_mask = (all_preds == all_targets)
    overall_acc = np.mean(correct_mask) * 100.0
    
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_acc = np.mean(correct_mask[squelch_mask]) * 100.0
    
    op_mask = (all_snrs >= 0) | (all_snrs == 999)
    op_acc = np.mean(correct_mask[op_mask]) * 100.0
    
    high_snr_mask = (all_snrs >= 6) | (all_snrs == 999)
    high_snr_acc = np.mean(correct_mask[high_snr_mask]) * 100.0

    tactical_mask = (all_snrs == 999)
    tactical_acc = np.mean(correct_mask[tactical_mask]) * 100.0 if np.sum(tactical_mask) > 0 else 0.0

    avg_latency_ms = np.mean(latencies) * 1000.0
    throughput = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0.0
    param_count = sum(p.numel() for p in model.parameters())

    return {
        'overall_acc': overall_acc,
        'squelched_acc': squelched_acc,
        'op_acc': op_acc,
        'high_snr_acc': high_snr_acc,
        'tactical_acc': tactical_acc,
        'macro_f1': np.mean(f1_scores),
        'per_class_acc': per_class_acc,
        'param_count': param_count,
        'latency_ms': avg_latency_ms,
        'throughput': throughput
    }


def main():
    print("=" * 125, flush=True)
    print("RF SIGNAL CLASSIFICATION - MASTER MODEL BENCHMARK SUITE", flush=True)
    print("=" * 125, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device : {device}", flush=True)
    if device.type == 'cuda':
        print(f"GPU Model      : {torch.cuda.get_device_name(0)}", flush=True)

    # Load dataset test split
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

    models_to_test = [
        ("DualBranchRFNet (Best 1D)", 'dual_branch', get_model_path('resnet_1d_best.pth')),
        ("TTAResNet (5-Way Ensemble)", 'tta_resnet', get_model_path('final_overwatch_tta.pth')),
        ("CV-ResNet (Complex-Valued)", 'cv_resnet', get_model_path('cv_resnet_best.pth')),
        ("Spectrogram ViT (2D ViT)", 'vit', get_model_path('vit_spectrogram_best.pth')),
    ]

    benchmark_results = {}

    for name, m_type, path in models_to_test:
        if not os.path.exists(path):
            print(f"[-] Checkpoint not found, skipping: {path}", flush=True)
            continue
        
        print(f"\n[+] Benchmarking {name}...", flush=True)
        model, target_classes = load_model_safely(m_type, path, device)
        if model is None:
            print(f"    Failed to load {name}", flush=True)
            continue
        
        res = evaluate_model(model, test_loader, device, target_classes, name)
        benchmark_results[name] = res
        print(f"    -> Squelched Acc: {res['squelched_acc']:.2f}% | Latency: {res['latency_ms']*1000:.1f} us/sample | Params: {res['param_count']:,}", flush=True)

    # ====================================================================
    # Print Comprehensive Side-by-Side Benchmark Table
    # ====================================================================
    print("\n" + "=" * 135, flush=True)
    print("MASTER BENCHMARK COMPARISON TABLE (HELD-OUT TEST SET - 54,481 SAMPLES)", flush=True)
    print("=" * 135, flush=True)

    col_width = 25
    header_line = f"{'Metric / Signal Class':<35}" + "".join([f"{k[:col_width]:<{col_width}}" for k in benchmark_results.keys()])
    print(header_line, flush=True)
    print("-" * len(header_line), flush=True)

    row_specs = [
        ("Squelched Test Acc (SNR >= -6 dB)", lambda r: f"{r['squelched_acc']:.2f}%"),
        ("Operational Acc (SNR >= 0 dB)", lambda r: f"{r['op_acc']:.2f}%"),
        ("High-SNR Acc (SNR >= +6 dB)", lambda r: f"{r['high_snr_acc']:.2f}%"),
        ("Tactical Signals (Radar/FHSS/Jam)", lambda r: f"{r['tactical_acc']:.2f}%"),
        ("Macro-Averaged F1-Score", lambda r: f"{r['macro_f1']:.2f}%"),
        ("Total Parameters", lambda r: f"{r['param_count']:,}"),
        ("Inference Speed (Samples/Sec)", lambda r: f"{r['throughput']:,.0f}"),
        ("Latency per Sample (GPU)", lambda r: f"{r['latency_ms']*1000.0:.2f} µs"),
    ]

    for label, fn in row_specs:
        row_str = f"{label:<35}" + "".join([f"{fn(r):<{col_width}}" for r in benchmark_results.values()])
        print(row_str, flush=True)

    print("-" * len(header_line), flush=True)
    print("PER-CLASS ACCURACY BREAKDOWN:", flush=True)
    print("-" * len(header_line), flush=True)

    first_model = list(benchmark_results.values())[0]
    for c_name in first_model['per_class_acc'].keys():
        row_str = f"  {c_name:<33}" + "".join([f"{r['per_class_acc'][c_name]:.2f}%".ljust(col_width) for r in benchmark_results.values()])
        print(row_str, flush=True)

    print("=" * len(header_line) + "\n", flush=True)


if __name__ == '__main__':
    main()
