#!/usr/bin/env python3
"""
Permutation Feature Importance & Ablation Analysis for DualBranchRFNet
======================================================================
Reverse-engineers our champion `resnet_1d_best.pth` model by systematically
permuting individual DSP features and measuring the drop in classification accuracy.

Evaluates:
  1. Temporal 5-Channel Features (I, Q, Amplitude, Phase, Inst. Frequency)
  2. Higher-Order Statistics & Cumulants (C42, C40, C20, Env. Var, Kurtosis, PAPR, M42)
  3. Spectral Features (FFT Log-PSD, FFT Phase Spectrum)
  4. Full Subsystem Ablations (Stream A vs. Stream B vs. Cumulants)
"""

import os
import sys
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
from train_cv_resnet import FastSignalDataset


# ====================================================================
# 1. Custom Ablation-Enabled Wrapper for DualBranchRFNet
# ====================================================================
class AblationDualBranchRFNet(nn.Module):
    """
    Wraps the trained DualBranchRFNet to allow targeted permutation / ablation
    of individual temporal channels, spectral bands, or higher-order cumulant features.
    """
    def __init__(self, base_model):
        super(AblationDualBranchRFNet, self).__init__()
        self.model = base_model

    def forward(
        self,
        raw_iq,
        permute_temporal_channel=None,
        permute_cumulant_idx=None,
        permute_spectral_channel=None,
        zero_stream_a=False,
        zero_stream_b_spectral=False,
        zero_stream_b_cumulants=False
    ):
        B, C, L = raw_iq.shape
        device = raw_iq.device

        # -------------------------------------------------------------
        # 1. Stream A: Temporal 5-Channel Processing
        # -------------------------------------------------------------
        temp_input = self.model.temporal_extractor(raw_iq)  # (B, 5, 1024)
        
        # Apply Temporal Channel Permutation
        if permute_temporal_channel is not None:
            perm_idx = torch.randperm(B, device=device)
            temp_input[:, permute_temporal_channel, :] = temp_input[perm_idx, permute_temporal_channel, :]

        if not zero_stream_a:
            s1 = self.model.stem_b1(temp_input)
            s2 = self.model.stem_b2(temp_input)
            s3 = self.model.stem_b3(temp_input)
            stem = self.model.stem_pool(self.model.stem_act(self.model.stem_bn(torch.cat([s1, s2, s3], dim=1))))
            
            out_t = self.model.stage1(stem)
            out_t = self.model.stage2(out_t)
            out_t = self.model.stage3(out_t)
            out_t = self.model.stage4(out_t)

            t_avg = self.model.avg_pool(out_t)
            t_max = self.model.max_pool(out_t)
            t_feat = torch.flatten(torch.cat([t_avg, t_max], dim=1), 1)  # (B, 1024)
        else:
            t_feat = torch.zeros(B, 1024, device=device)

        # -------------------------------------------------------------
        # 2. Stream B: GPU FFT Spectral PSD & Cumulants
        # -------------------------------------------------------------
        # A. Spectral PSD
        if not zero_stream_b_spectral:
            complex_sig = torch.complex(raw_iq[:, 0, :], raw_iq[:, 1, :])
            fft_res = torch.fft.fft(complex_sig, dim=1)
            fft_res = torch.fft.fftshift(fft_res, dim=1)
            log_psd = torch.log10(torch.clamp(torch.abs(fft_res) ** 2, min=1e-8)) / 5.0
            phase_spec = torch.angle(fft_res) / math.pi
            spectral_input = torch.stack([log_psd, phase_spec], dim=1)  # (B, 2, 1024)

            if permute_spectral_channel is not None:
                perm_idx = torch.randperm(B, device=device)
                spectral_input[:, permute_spectral_channel, :] = spectral_input[perm_idx, permute_spectral_channel, :]

            spec_feat = self.model.spectral_net(spectral_input)  # (B, 128)
        else:
            spec_feat = torch.zeros(B, 128, device=device)

        # B. Cumulants & Higher-Order Moments
        if not zero_stream_b_cumulants:
            cumulant_input = self.model.cumulant_extractor(raw_iq)  # (B, 10)

            if permute_cumulant_idx is not None:
                perm_idx = torch.randperm(B, device=device)
                if isinstance(permute_cumulant_idx, list):
                    for c_i in permute_cumulant_idx:
                        cumulant_input[:, c_i] = cumulant_input[perm_idx, c_i]
                else:
                    cumulant_input[:, permute_cumulant_idx] = cumulant_input[perm_idx, permute_cumulant_idx]

            cum_feat = self.model.cumulant_mlp(cumulant_input)  # (B, 64)
        else:
            cum_feat = torch.zeros(B, 64, device=device)

        # -------------------------------------------------------------
        # 3. Gated Fusion Head
        # -------------------------------------------------------------
        combined_feat = torch.cat([t_feat, spec_feat, cum_feat], dim=1)
        logits = self.model.fusion(combined_feat)
        return logits


# ====================================================================
# 2. Evaluation Helper
# ====================================================================
def evaluate_ablation(ablation_model, dataloader, device, kwargs, desc_name):
    all_preds = []
    all_targets = []
    all_snrs = []

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in dataloader:
            batch_x = batch_x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = ablation_model(batch_x, **kwargs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    correct_mask = (all_preds == all_targets)
    
    # Squelched Accuracy (SNR >= -6 dB)
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_acc = np.mean(correct_mask[squelch_mask]) * 100.0
    
    # Operational Accuracy (SNR >= 0 dB)
    op_mask = (all_snrs >= 0) | (all_snrs == 999)
    op_acc = np.mean(correct_mask[op_mask]) * 100.0
    
    # Raw Global Accuracy
    global_acc = np.mean(correct_mask) * 100.0

    return {
        'squelched_acc': squelched_acc,
        'op_acc': op_acc,
        'global_acc': global_acc
    }


# ====================================================================
# 3. Main Ablation Analysis Runner
# ====================================================================
def main():
    print("=" * 115, flush=True)
    print("PERMUTATION FEATURE IMPORTANCE (PFI) & ABLATION ANALYSIS - DualBranchRFNet", flush=True)
    print("=" * 115, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device : {device}", flush=True)
    if device.type == 'cuda':
        print(f"GPU Model      : {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load Checkpoint
    ckpt_path = get_model_path('resnet_1d_best.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing champion checkpoint: {ckpt_path}")

    print(f"\n[+] Loading Champion Checkpoint from: {ckpt_path}...", flush=True)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    target_classes = ckpt.get('target_classes', ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming'])

    base_model = DualBranchRFNet(
        in_channels=2,
        num_classes=len(target_classes),
        base_channels=ckpt.get('base_channels', 64),
        se_reduction=ckpt.get('se_reduction', 16)
    )
    base_model.load_state_dict(ckpt['model_state_dict'])
    base_model.to(device)
    base_model.eval()

    ablation_model = AblationDualBranchRFNet(base_model).to(device)
    ablation_model.eval()

    # 2. Load Held-Out Test Set
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')

    print(f"[+] Loading 54,481 held-out test frames from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    _, _, test_idx = stratified_split_indices(y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    # 3. Baseline Evaluation (No Ablation)
    print("\n[+] Running Baseline Benchmark (Un-ablated)...", flush=True)
    baseline_res = evaluate_ablation(ablation_model, test_loader, device, {}, "Baseline")
    baseline_acc = baseline_res['squelched_acc']
    print(f"    -> Baseline Squelched Accuracy: {baseline_acc:.2f}% (Op Acc: {baseline_res['op_acc']:.2f}%)\n", flush=True)

    # 4. Feature Ablation Experiment Matrix
    # Format: (Feature Name, Domain/Category, kwargs_dict, Rationale)
    experiments = [
        # --- Temporal 5-Channel Features ---
        ("Instantaneous Frequency (dPhi/dt)", "Temporal (Stream A)", {"permute_temporal_channel": 4}, "Chirp rate and modulation frequency shifts"),
        ("Instantaneous Phase (atan2)", "Temporal (Stream A)", {"permute_temporal_channel": 3}, "Constellation phase angle tracking"),
        ("Instantaneous Amplitude (Envelope)", "Temporal (Stream A)", {"permute_temporal_channel": 2}, "Constellation radius / AM power envelope"),
        ("Quadrature Component (Q)", "Temporal (Stream A)", {"permute_temporal_channel": 1}, "Raw Imaginary time-series component"),
        ("In-Phase Component (I)", "Temporal (Stream A)", {"permute_temporal_channel": 0}, "Raw Real time-series component"),

        # --- Higher-Order Cumulants & Moments ---
        ("C42 Cumulant (4th-Order)", "Cumulants (Stream B)", {"permute_cumulant_idx": 2}, "Primary 16QAM vs 64QAM invariant separator"),
        ("C40 Cumulant (4th-Order)", "Cumulants (Stream B)", {"permute_cumulant_idx": 1}, "4-fold rotational symmetry invariant"),
        ("C20 Cumulant (2nd-Order)", "Cumulants (Stream B)", {"permute_cumulant_idx": 0}, "BPSK vs QAM/QPSK 2-fold symmetry invariant"),
        ("Envelope Variance (Var[|s|])", "Cumulants (Stream B)", {"permute_cumulant_idx": 4}, "Distinguishes constant vs fluctuating envelope"),
        ("Kurtosis (kurt_I & kurt_Q)", "Cumulants (Stream B)", {"permute_cumulant_idx": [6, 7]}, "Gaussianity test against noise & jamming"),
        ("PAPR (Peak-to-Average Ratio)", "Cumulants (Stream B)", {"permute_cumulant_idx": 5}, "Peak power dynamics"),
        ("M42 Moment (E[|s|^4])", "Cumulants (Stream B)", {"permute_cumulant_idx": 3}, "4th-order signal energy distribution"),

        # --- Spectral Features ---
        ("FFT Power Spectral Density (PSD)", "Spectral (Stream B)", {"permute_spectral_channel": 0}, "Frequency occupancy & radar chirp spectrum"),
        ("FFT Phase Spectrum", "Spectral (Stream B)", {"permute_spectral_channel": 1}, "Global spectral phase alignment"),

        # --- Subsystem Level Ablations ---
        ("ALL Higher-Order Cumulants (Zeroed)", "Subsystem", {"zero_stream_b_cumulants": True}, "Complete removal of statistical cumulant branch"),
        ("ALL Spectral FFT Branch (Zeroed)", "Subsystem", {"zero_stream_b_spectral": True}, "Complete removal of FFT ConvNet branch"),
        ("ALL Temporal Stream A (Zeroed)", "Subsystem", {"zero_stream_a": True}, "Complete removal of 1D Time-Domain ResNet")
    ]

    results = []

    print("=" * 115, flush=True)
    print("RUNNING PERMUTATION EXPERIMENTS ACROSS 54,481 TEST SAMPLES", flush=True)
    print("=" * 115, flush=True)

    for name, category, kwargs, description in tqdm(experiments, desc="Ablation Experiments", file=sys.stdout):
        # Set deterministic seed per experiment for consistent permutation
        torch.manual_seed(42)
        res = evaluate_ablation(ablation_model, test_loader, device, kwargs, name)
        ablated_acc = res['squelched_acc']
        acc_drop = baseline_acc - ablated_acc
        results.append({
            'name': name,
            'category': category,
            'ablated_acc': ablated_acc,
            'acc_drop': acc_drop,
            'description': description
        })

    # Sort results by Accuracy Drop (Most Critical -> Least Critical)
    results.sort(key=lambda x: x['acc_drop'], reverse=True)

    # ====================================================================
    # Print Ranked Feature Importance Table
    # ====================================================================
    print("\n" + "=" * 125, flush=True)
    print("FEATURE IMPORTANCE & ABLATION RANKING (RANKED BY IMPACT ON ACCURACY)", flush=True)
    print("=" * 125, flush=True)
    print(f"{'Rank':<5} {'DSP Feature / Subsystem':<36} {'Domain':<22} {'Ablated Acc':<14} {'Accuracy Drop (Impact)':<24} {'Significance'}", flush=True)
    print("-" * 125, flush=True)

    for rank, r in enumerate(results, 1):
        drop = r['acc_drop']
        if drop > 15.0:
            sig = "[CRITICAL]"
        elif drop > 4.0:
            sig = "[HIGH IMPORTANCE]"
        elif drop > 1.0:
            sig = "[MODERATE]"
        elif drop > 0.1:
            sig = "[LOW / SUPPORTING]"
        else:
            sig = "[NEGLIGIBLE]"

        drop_str = f"-{drop:>5.2f}%"
        print(f"#{rank:<4} {r['name']:<36} {r['category']:<22} {r['ablated_acc']:>6.2f}%        {drop_str:<24} {sig}", flush=True)

    print("=" * 125 + "\n", flush=True)

    # Save to Markdown Report
    md_path = os.path.join(BASE_DIR, "ablation_results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# DualBranchRFNet Feature Ablation & Sensitivity Report\n\n")
        f.write(f"- **Baseline Squelched Accuracy (SNR >= -6 dB)**: `{baseline_acc:.2f}%`\n")
        f.write(f"- **Baseline Operational Accuracy (SNR >= 0 dB)**: `{baseline_res['op_acc']:.2f}%`\n")
        f.write(f"- **Evaluation Set**: 54,481 held-out test frames\n\n")
        f.write("| Rank | DSP Feature / Subsystem | Domain | Ablated Acc | Accuracy Drop | Significance |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for rank, r in enumerate(results, 1):
            drop = r['acc_drop']
            if drop > 15.0:
                sig = "**CRITICAL** 🔴"
            elif drop > 4.0:
                sig = "**HIGH IMPORTANCE** 🟠"
            elif drop > 1.0:
                sig = "**MODERATE** 🟡"
            elif drop > 0.1:
                sig = "LOW / SUPPORTING 🟢"
            else:
                sig = "NEGLIGIBLE ⚪"
            f.write(f"| #{rank} | **{r['name']}** | {r['category']} | `{r['ablated_acc']:.2f}%` | `-{drop:.2f}%` | {sig} |\n")

    print(f"[+] Ablation report saved to: {md_path}", flush=True)


if __name__ == '__main__':
    main()
