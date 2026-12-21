#!/usr/bin/env python3
"""
GENERATE 1,000-FRAME RAW VARIABLE-SNR INTERCEPT DATASET
======================================================
Creates a realistic 1,000-frame RF baseband intercept stream (I/Q)
spanning all 7 signal categories across 19 SNR levels (-6 dB to +30 dB):

Signal Categories (1,000 Frames Total):
  - Civilian Digital Comms:
      * BPSK    : 143 frames
      * QPSK    : 143 frames
      * 16QAM   : 143 frames
      * 64QAM   : 143 frames
      (Sampled strictly from the 10% held-out test split, seed=42, unseen during training)
  - Tactical Military & Electronic Warfare:
      * LFM Radar : 143 frames
      * FHSS      : 143 frames
      * Jamming   : 142 frames
      (Sampled from the pristine unused slice [77,824+] of raw synthetic datasets,
       augmented with calibrated Gaussian noise per target SNR)

SNR Conditions:
  - 19 levels from -6 dB to +30 dB (-6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 dB)
  - Randomly interleaved across frames to simulate an SDR scanning dynamic electromagnetic environments.

Outputs:
  1. data/raw_intercept_stream_1000.npy          : Pure raw unlabeled dataset for GUI ingestion
  2. data/raw_unlabeled/raw_intercept_stream_1000.npy : Secondary mirror in raw_unlabeled directory
  3. data/labeled_test_1000/X_stream_1000.npy    : Paired labeled dataset for ground-truth audit
     data/labeled_test_1000/y_stream_1000.npy    : One-hot labels (1000, 7)
     data/labeled_test_1000/snr_stream_1000.npy  : Exact SNR values (1000,)
  4. data/raw_intercept_stream_1000_manifest.json: JSON audit manifest per frame
"""

import os
import sys
import json
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR
from train_enhanced_resnet import stratified_split_indices
from gui_dashboard_v5 import estimate_blind_snr


def add_calibrated_noise(signal_frames, target_snr_db):
    """
    Adds calibrated AWGN to signal_frames (N, 1024, 2) to achieve target_snr_db.
    """
    sig_power = np.mean(signal_frames ** 2, axis=(1, 2), keepdims=True)
    noise_power = sig_power / (10.0 ** (target_snr_db / 10.0))
    noise = np.random.randn(*signal_frames.shape).astype(np.float32) * np.sqrt(noise_power / 2.0).astype(np.float32)
    return (signal_frames + noise).astype(np.float32)


def build_snr_schedule(num_samples, snr_levels, rng):
    """
    Builds a balanced SNR schedule of length num_samples across snr_levels.
    """
    base_count = num_samples // len(snr_levels)
    remainder = num_samples % len(snr_levels)

    counts = {s: base_count for s in snr_levels}
    # Distribute remainder across varied conditions (both low, mid, and high)
    extra_indices = np.linspace(0, len(snr_levels) - 1, remainder, dtype=int)
    for idx in extra_indices:
        counts[snr_levels[idx]] += 1

    assert sum(counts.values()) == num_samples

    schedule = []
    for s, c in counts.items():
        schedule.extend([s] * c)
    return rng.permutation(np.array(schedule, dtype=np.int16)), counts


def main():
    print("=" * 80)
    print("WAVESENTRY // GENERATING 1,000-FRAME RAW INTERCEPT DATASET")
    print("=" * 80)

    rng = np.random.default_rng(2026)

    classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    class_targets = {
        0: 143,  # BPSK
        1: 143,  # QPSK
        2: 143,  # 16QAM
        3: 143,  # 64QAM
        4: 143,  # LFM_Radar
        5: 143,  # FHSS
        6: 142   # Jamming
    }
    total_target = sum(class_targets.values())
    assert total_target == 1000, f"Expected 1000 frames, got {total_target}"

    snr_levels = np.array([-6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])

    # 1. Load Master Dataset and Compute Test Split (Seed=42)
    print("\n[1/4] Loading master dataset to extract held-out test split (seed=42)...")
    x_file = os.path.join(DATA_DIR, 'X_train.npy')
    y_file = os.path.join(DATA_DIR, 'y_train.npy')
    snr_file = os.path.join(DATA_DIR, 'snr_train.npy')

    X_master = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y_master = np.argmax(y_onehot, axis=1)
    snrs_master = np.load(snr_file, mmap_mode='r')

    train_idx, val_idx, test_idx = stratified_split_indices(y_master, 0.8, 0.1, 0.1, seed=42)
    print(f"  Master Dataset Samples: {len(y_master):,}")
    print(f"  Held-Out Test Split   : {len(test_idx):,} (100% unseen by training)")

    all_frames = []
    all_labels = []
    all_snrs = []

    # 2. Extract Civilian Classes (0 to 3) from strictly held-out test split
    print("\n[2/4] Sampling Civilian Modulations (BPSK, QPSK, 16QAM, 64QAM)...")
    for c_idx in range(4):
        c_name = classes[c_idx]
        target_n = class_targets[c_idx]
        snr_sched, _ = build_snr_schedule(target_n, snr_levels, rng)

        test_pool_c = test_idx[y_master[test_idx] == c_idx]
        test_snrs_c = snrs_master[test_pool_c]

        selected_indices = []
        for snr_val in snr_sched:
            matching = test_pool_c[test_snrs_c == snr_val]
            if len(matching) == 0:
                # Fallback to closest available SNR in pool if needed
                matching = test_pool_c
            chosen = rng.choice(matching)
            selected_indices.append(chosen)

        selected_indices = np.array(selected_indices)
        X_sub = np.array(X_master[selected_indices], dtype=np.float32)
        y_sub = np.zeros((target_n, 7), dtype=np.float32)
        y_sub[:, c_idx] = 1.0
        snr_sub = snr_sched

        all_frames.append(X_sub)
        all_labels.append(y_sub)
        all_snrs.append(snr_sub)

        print(f"  [+] {c_name:10s} : {target_n} frames sampled (SNRs: {np.min(snr_sub)} to +{np.max(snr_sub)} dB)")

    # 3. Extract Tactical Classes (4 to 6) from pristine unused synthetic slices (77,824+)
    print("\n[3/4] Sampling Tactical CEMA Signals (LFM Radar, FHSS, Jamming)...")
    tactical_sources = {
        4: ('LFM_Radar', 'dataset_radarpulse.npy', 77824),
        5: ('FHSS', 'dataset_fhss.npy', 77824 + 500),
        6: ('Jamming', 'dataset_jamming.npy', 77824 + 1000),
    }

    for c_idx, (c_name, filename, start_offset) in tactical_sources.items():
        target_n = class_targets[c_idx]
        snr_sched, _ = build_snr_schedule(target_n, snr_levels, rng)

        file_path = os.path.join(DATA_DIR, filename)
        raw_mmap = np.load(file_path, mmap_mode='r')
        clean_frames = np.array(raw_mmap[start_offset:start_offset + target_n], dtype=np.float32)

        # Apply calibrated variable SNR per frame
        noisy_frames = np.zeros_like(clean_frames)
        for i in range(target_n):
            snr_val = snr_sched[i]
            frame_slice = clean_frames[i:i+1]
            noisy_frames[i] = add_calibrated_noise(frame_slice, snr_val)[0]

        y_sub = np.zeros((target_n, 7), dtype=np.float32)
        y_sub[:, c_idx] = 1.0

        all_frames.append(noisy_frames)
        all_labels.append(y_sub)
        all_snrs.append(snr_sched)

        print(f"  [+] {c_name:10s} : {target_n} frames from untouched slice [{start_offset}:{start_offset + target_n}] (SNRs: {np.min(snr_sched)} to +{np.max(snr_sched)} dB)")

    # 4. Interleave & Shuffle All 1,000 Frames
    print("\n[4/4] Shuffling and packaging 1,000-frame dataset...")
    X_concat = np.concatenate(all_frames, axis=0)
    y_concat = np.concatenate(all_labels, axis=0)
    snr_concat = np.concatenate(all_snrs, axis=0)

    assert len(X_concat) == 1000
    assert len(y_concat) == 1000
    assert len(snr_concat) == 1000

    # Shuffle uniformly
    perm = rng.permutation(1000)
    X_shuffled = X_concat[perm]
    y_shuffled = y_concat[perm]
    snr_shuffled = snr_concat[perm]

    # Save Destinations:
    # 1. Primary Raw Unlabeled File in DATA_DIR
    raw_primary_path = os.path.join(DATA_DIR, 'raw_intercept_stream_1000.npy')
    np.save(raw_primary_path, X_shuffled)
    print(f"\n  [+] Saved Primary Raw Intercept Stream: {raw_primary_path}")
    print(f"      Shape: {X_shuffled.shape}, Dtype: {X_shuffled.dtype}, Size: {os.path.getsize(raw_primary_path) / (1024*1024):.2f} MB")

    # 2. Mirror in data/raw_unlabeled/
    raw_unlabeled_dir = os.path.join(DATA_DIR, 'raw_unlabeled')
    os.makedirs(raw_unlabeled_dir, exist_ok=True)
    raw_mirror_path = os.path.join(raw_unlabeled_dir, 'raw_intercept_stream_1000.npy')
    np.save(raw_mirror_path, X_shuffled)
    print(f"  [+] Saved Mirror in Raw Unlabeled Dir : {raw_mirror_path}")

    # 3. Labeled Verification Set (X, y, snr) in data/labeled_test_1000/
    labeled_dir = os.path.join(DATA_DIR, 'labeled_test_1000')
    os.makedirs(labeled_dir, exist_ok=True)
    np.save(os.path.join(labeled_dir, 'X_stream_1000.npy'), X_shuffled)
    np.save(os.path.join(labeled_dir, 'y_stream_1000.npy'), y_shuffled)
    np.save(os.path.join(labeled_dir, 'snr_stream_1000.npy'), snr_shuffled)
    print(f"  [+] Saved Supervised Companion Set    : {labeled_dir}")
    print(f"      - X_stream_1000.npy   (1000, 1024, 2)")
    print(f"      - y_stream_1000.npy   (1000, 7)")
    print(f"      - snr_stream_1000.npy (1000,)")

    # 4. JSON Manifest with Frame-by-Frame Telemetry
    manifest_records = []
    y_indices = np.argmax(y_shuffled, axis=1)
    for i in range(1000):
        c_id = int(y_indices[i])
        c_name = classes[c_id]
        true_snr = int(snr_shuffled[i])
        frame_i = X_shuffled[i, :, 0]
        frame_q = X_shuffled[i, :, 1]
        blind_snr = estimate_blind_snr(frame_i, frame_q)
        rms = float(np.sqrt(np.mean(frame_i ** 2 + frame_q ** 2)))

        manifest_records.append({
            'frame_index': i,
            'class_id': c_id,
            'class_name': c_name,
            'true_snr_db': true_snr,
            'estimated_snr_db': round(blind_snr, 1),
            'rms_amplitude': round(rms, 4)
        })

    manifest_path = os.path.join(DATA_DIR, 'raw_intercept_stream_1000_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump({
            'total_frames': 1000,
            'class_distribution': {classes[k]: int(np.sum(y_indices == k)) for k in range(7)},
            'snr_range_db': [-6, 30],
            'frames': manifest_records
        }, f, indent=2)
    print(f"  [+] Saved Operator Audit Manifest    : {manifest_path}")

    # Summary Statistics
    print("\n" + "=" * 80)
    print("DATASET GENERATION COMPLETE // STATISTICAL SUMMARY")
    print("=" * 80)
    print("Class Distribution:")
    for k in range(7):
        count = int(np.sum(y_indices == k))
        print(f"  - {classes[k]:10s}: {count:3d} frames ({count / 10.0:.1f}%)")

    print("\nSNR Condition Distribution:")
    unique_snrs, snr_counts = np.unique(snr_shuffled, return_counts=True)
    for s_val, s_cnt in zip(unique_snrs, snr_counts):
        print(f"  - SNR {s_val:+3d} dB : {s_cnt:2d} frames")

    print("\nFirst 10 Intercept Frames Preview:")
    for i in range(10):
        rec = manifest_records[i]
        print(f"  Frame #{rec['frame_index']:03d} | Class: {rec['class_name']:10s} | True SNR: {rec['true_snr_db']:+3d} dB | Est. Blind SNR: {rec['estimated_snr_db']:+4.1f} dB | RMS: {rec['rms_amplitude']:.3f}")

    print("=" * 80)


if __name__ == '__main__':
    main()
