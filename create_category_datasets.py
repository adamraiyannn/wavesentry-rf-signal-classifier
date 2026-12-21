#!/usr/bin/env python3
"""
CREATE DIVERSE VARIABLE-SNR TEST DATASETS PER CATEGORY
======================================================
Extracts 100 strictly non-training, unseen frames for each of the 7 signal categories:
  - Civilian Modulations (BPSK, QPSK, 16QAM, 64QAM):
      Sampled from the strictly held-out 10% Test Split (seed=42) never touched during training/validation.
      Distributes samples across all 19 available SNR levels [-6 dB to +30 dB] in a non-linear, shuffled sequence.
  - Tactical CEMA Signals (LFM Radar, FHSS, Jamming):
      Sampled from the 28,672 completely unused frames in the raw synthetic datasets (indices 77,824+),
      never included in the master X_train.npy dataset.
      Augmented with calibrated multi-condition SNR noise [-6 dB to +30 dB] in a non-linear sequence.

Output Directory: data/demo_categories/
  - X_<slug>.npy   : shape (100, 1024, 2)
  - y_<slug>.npy   : shape (100, 7) one-hot ground-truth
  - snr_<slug>.npy : shape (100,) with fluctuating, non-linear SNR values [-6 dB to +30 dB]
"""

import os
import sys
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR
from train_enhanced_resnet import stratified_split_indices


def add_calibrated_noise(signal_frames, target_snr_db):
    """
    signal_frames: (N, 1024, 2)
    Adds calibrated AWGN to match target_snr_db.
    """
    sig_power = np.mean(signal_frames ** 2, axis=(1, 2), keepdims=True)
    noise_power = sig_power / (10.0 ** (target_snr_db / 10.0))
    noise = np.random.randn(*signal_frames.shape).astype(np.float32) * np.sqrt(noise_power / 2.0).astype(np.float32)
    return (signal_frames + noise).astype(np.float32)


def main():
    out_dir = os.path.join(DATA_DIR, 'demo_categories')
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("CREATING 100-FRAME NON-TRAINING VARIABLE-SNR TEST DATASETS")
    print(f"Destination Directory: {out_dir}")
    print("=" * 80)

    # 1. Load Master Dataset and Compute Test Split (Seed=42)
    print("\n[1/3] Loading master dataset metadata to isolate held-out test split...")
    x_file = os.path.join(DATA_DIR, 'X_train.npy')
    y_file = os.path.join(DATA_DIR, 'y_train.npy')
    snr_file = os.path.join(DATA_DIR, 'snr_train.npy')

    X_master = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y_master = np.argmax(y_onehot, axis=1)
    snrs_master = np.load(snr_file, mmap_mode='r')

    # Identical seed and ratios used during model training
    train_idx, val_idx, test_idx = stratified_split_indices(y_master, 0.8, 0.1, 0.1, seed=42)
    print(f"  Total Master Samples : {len(y_master):,}")
    print(f"  Training Split (80%) : {len(train_idx):,} [EXCLUDED - USED FOR TRAINING]")
    print(f"  Validation Split (10%): {len(val_idx):,} [EXCLUDED - USED FOR MODEL TUNING]")
    print(f"  Held-Out Test Split  : {len(test_idx):,} [HELD-OUT UNSEEN TEST SAMPLES]")

    # 19 SNR levels present in the dataset
    snr_levels = np.array([-6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    
    # Non-linear SNR sampling plan for 100 frames:
    # 5 samples each for 19 levels = 95 samples + 5 extra across varied conditions = 100 samples
    target_counts = {snr: 5 for snr in snr_levels}
    target_counts[-6] += 1
    target_counts[-2] += 1
    target_counts[4] += 1
    target_counts[12] += 1
    target_counts[24] += 1
    assert sum(target_counts.values()) == 100

    rng = np.random.default_rng(2026)

    classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    slugs = ['bpsk', 'qpsk', '16qam', '64qam', 'lfm_radar', 'fhss', 'jamming']

    # 2. Extract Civilian Classes from Strictly Held-Out Test Split
    print("\n[2/3] Extracting civilian modulations from held-out test split...")
    for c_idx in range(4):
        c_name = classes[c_idx]
        slug = slugs[c_idx]

        test_pool_c = test_idx[y_master[test_idx] == c_idx]
        test_snrs_c = snrs_master[test_pool_c]

        selected_indices = []
        for snr_val, count in target_counts.items():
            matching = test_pool_c[test_snrs_c == snr_val]
            if len(matching) < count:
                chosen = rng.choice(matching, size=count, replace=True)
            else:
                chosen = rng.choice(matching, size=count, replace=False)
            selected_indices.extend(chosen)

        selected_indices = np.array(selected_indices)
        # Shuffle non-linearly so adjacent frames fluctuate in SNR
        perm = rng.permutation(len(selected_indices))
        selected_indices = selected_indices[perm]

        X_sub = np.array(X_master[selected_indices], dtype=np.float32)
        y_sub = np.zeros((100, 7), dtype=np.float32)
        y_sub[:, c_idx] = 1.0
        snr_sub = np.array(snrs_master[selected_indices], dtype=np.int16)

        np.save(os.path.join(out_dir, f"X_{slug}.npy"), X_sub)
        np.save(os.path.join(out_dir, f"y_{slug}.npy"), y_sub)
        np.save(os.path.join(out_dir, f"snr_{slug}.npy"), snr_sub)

        sample_snrs = snr_sub[:6].tolist()
        print(f"  [+] {c_name:10s} -> X_{slug}.npy (100 frames, strictly test_idx, SNRs {np.min(snr_sub)} to +{np.max(snr_sub)} dB, sequence preview: {sample_snrs}...)")

    # 3. Extract Tactical Classes from Completely Unused Raw Synthetic Datasets (Indices 77,824+)
    print("\n[3/3] Extracting tactical signals from untouched raw datasets (77,824 to 106,496)...")
    synthetic_files = {
        'LFM_Radar': ('dataset_radarpulse.npy', 4, 'lfm_radar'),
        'FHSS': ('dataset_fhss.npy', 5, 'fhss'),
        'Jamming': ('dataset_jamming.npy', 6, 'jamming')
    }

    # Desired non-linear SNR sequence matching civilian distribution
    target_snr_list = []
    for snr_val, count in target_counts.items():
        target_snr_list.extend([snr_val] * count)
    target_snr_array = rng.permutation(np.array(target_snr_list, dtype=np.int16))

    for c_name, (synth_file, c_idx, slug) in synthetic_files.items():
        synth_path = os.path.join(DATA_DIR, synth_file)
        # Read from unused partition 77,824 onwards (never in X_train)
        raw_mmap = np.load(synth_path, mmap_mode='r')
        unused_frames = np.array(raw_mmap[77824:77824 + 100], dtype=np.float32)

        # Inject calibrated variable SNR per frame
        X_sub = np.zeros_like(unused_frames)
        for i in range(100):
            snr_val = target_snr_array[i]
            frame_slice = unused_frames[i:i+1]
            X_sub[i] = add_calibrated_noise(frame_slice, snr_val)[0]

        y_sub = np.zeros((100, 7), dtype=np.float32)
        y_sub[:, c_idx] = 1.0
        snr_sub = target_snr_array.copy()

        np.save(os.path.join(out_dir, f"X_{slug}.npy"), X_sub)
        np.save(os.path.join(out_dir, f"y_{slug}.npy"), y_sub)
        np.save(os.path.join(out_dir, f"snr_{slug}.npy"), snr_sub)

        sample_snrs = snr_sub[:6].tolist()
        print(f"  [+] {c_name:10s} -> X_{slug}.npy (100 frames, untouched slice [77824:77924], SNRs {np.min(snr_sub)} to +{np.max(snr_sub)} dB, sequence preview: {sample_snrs}...)")

    print("\n" + "=" * 80)
    print("SUCCESS: Generated 7 variable-SNR, non-training test datasets in data/demo_categories/")
    print("All files contain 100 frames with non-linear fluctuating SNRs from -6 dB to +30 dB.")
    print("=" * 80)


if __name__ == '__main__':
    main()
