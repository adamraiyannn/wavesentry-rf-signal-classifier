#!/usr/bin/env python3
import os
import sys
import json
import time
import argparse
import h5py
import numpy as np

# Ensure script's parent directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, get_data_path

def build_final_dataset(min_snr=-6, balance_synthetic=True):
    hdf5_path = get_data_path('GOLD_XYZ_OSC.0001_1024.hdf5')
    classes_path = get_data_path('classes-fixed.json')
    
    synthetic_files = {
        'LFM_Radar': get_data_path('dataset_radarpulse.npy'),
        'FHSS': get_data_path('dataset_fhss.npy'),
        'Jamming': get_data_path('dataset_jamming.npy')
    }
    
    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    civilian_classes = ['BPSK', 'QPSK', '16QAM', '64QAM']
    
    print("=" * 80)
    print("DATASET FUSION & SQUELCH FILTER PIPELINE (DIRECT-TO-DISK STREAMING)")
    print(f"Data Directory  : {DATA_DIR}")
    print(f"Target Classes ({len(target_classes)} total): {target_classes}")
    print(f"Operational Minimum SNR Filter : {min_snr} dB")
    print("=" * 80)
    
    # 1. Load class definitions
    with open(classes_path, 'r') as f:
        deepsig_classes = json.load(f)
    print(f"Loaded DeepSig classes ({len(deepsig_classes)} total).")
    
    # Pre-determine sample counts for memory-mapped allocation
    class_sample_counts = {}
    class_indices_dict = {}
    class_snr_dict = {}
    
    # Check civilian classes from HDF5
    print("\nScanning HDF5 for frames satisfying SNR >= {} dB...".format(min_snr))
    with h5py.File(hdf5_path, 'r') as h5_file:
        Y_dataset = h5_file['Y'][:]
        Z_dataset = h5_file['Z'][:].flatten()
        
        for class_name in civilian_classes:
            ds_idx = deepsig_classes.index(class_name)
            y_col = Y_dataset[:, ds_idx]
            valid_mask = (y_col == 1) & (Z_dataset >= min_snr)
            valid_indices = np.where(valid_mask)[0]
            count = len(valid_indices)
            class_sample_counts[class_name] = count
            class_indices_dict[class_name] = valid_indices
            class_snr_dict[class_name] = Z_dataset[valid_indices]
            print(f"  Class '{class_name}': {count:,} frames selected (SNR >= {min_snr} dB).")

    # Determine balanced synthetic frame count
    ref_count = max(class_sample_counts[c] for c in civilian_classes)
    
    # Check tactical classes from .npy files
    for class_name, file_path in synthetic_files.items():
        if os.path.exists(file_path):
            mmap_arr = np.load(file_path, mmap_mode='r')
            avail_count = mmap_arr.shape[0]
            count = min(avail_count, ref_count) if balance_synthetic else avail_count
            class_sample_counts[class_name] = count
            print(f"  Class '{class_name}': {count:,} frames allocated from {os.path.basename(file_path)}.")
        else:
            raise FileNotFoundError(f"Missing synthetic file: {file_path}")

    total_samples = sum(class_sample_counts[c] for c in target_classes)
    num_classes = len(target_classes)

    print(f"\nTotal Master Dataset Plan:")
    print(f"  Total Master Frames : {total_samples:,}")
    print(f"  Feature Array Shape : ({total_samples:,}, 1024, 2) [float32, ~{total_samples * 1024 * 2 * 4 / (1024**3):.2f} GB]")
    print(f"  Label Array Shape   : ({total_samples:,}, {num_classes}) [float32, ~{total_samples * num_classes * 4 / (1024**2):.2f} MB]")
    print(f"  SNR Array Shape     : ({total_samples:,},) [int16]")

    # Master files in data/ directory
    x_out_path = os.path.join(DATA_DIR, 'X_train.npy')
    y_out_path = os.path.join(DATA_DIR, 'y_train.npy')
    snr_out_path = os.path.join(DATA_DIR, 'snr_train.npy')

    # Remove older files if present to allocate clean fresh memory maps
    for p in [x_out_path, y_out_path, snr_out_path]:
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass

    print(f"\nAllocating direct-to-disk memory-mapped master files in {DATA_DIR}...")
    X_train_mmap = np.lib.format.open_memmap(
        x_out_path,
        mode='w+',
        dtype=np.float32,
        shape=(total_samples, 1024, 2)
    )
    y_train_mmap = np.lib.format.open_memmap(
        y_out_path,
        mode='w+',
        dtype=np.float32,
        shape=(total_samples, num_classes)
    )
    snr_train_mmap = np.lib.format.open_memmap(
        snr_out_path,
        mode='w+',
        dtype=np.int16,
        shape=(total_samples,)
    )

    current_idx = 0
    start_time = time.time()

    # 2. Stream civilian modulations directly from HDF5 to disk
    print("\n[+] Streaming civilian modulations directly from HDF5 into X_train.npy...")
    with h5py.File(hdf5_path, 'r') as h5_file:
        X_dataset = h5_file['X']

        for class_idx, class_name in enumerate(target_classes):
            if class_name in civilian_classes:
                indices = class_indices_dict[class_name]
                snrs = class_snr_dict[class_name]
                num_samples = len(indices)
                print(f"  Extracting & writing '{class_name}' (Target Class [{class_idx}], {num_samples:,} frames)...")
                
                batch_size = 5000
                write_start = current_idx
                for b_start in range(0, num_samples, batch_size):
                    b_end = min(b_start + batch_size, num_samples)
                    batch_indices = indices[b_start:b_end]
                    batch_snrs = snrs[b_start:b_end]
                    
                    data_batch = X_dataset[batch_indices]
                    if data_batch.ndim == 3 and data_batch.shape[1:] == (1024, 2):
                        pass
                    elif data_batch.ndim == 3 and data_batch.shape[1:] == (2, 1024):
                        data_batch = np.transpose(data_batch, (0, 2, 1))
                    else:
                        raise ValueError(f"Unexpected shape: {data_batch.shape}")
                    
                    bs = len(batch_indices)
                    dst_start = current_idx
                    dst_end = current_idx + bs
                    
                    X_train_mmap[dst_start:dst_end] = data_batch.astype(np.float32)
                    y_train_mmap[dst_start:dst_end] = 0.0
                    y_train_mmap[dst_start:dst_end, class_idx] = 1.0
                    snr_train_mmap[dst_start:dst_end] = batch_snrs.astype(np.int16)
                    
                    current_idx += bs
                
                X_train_mmap.flush()
                y_train_mmap.flush()
                snr_train_mmap.flush()
                print(f"    Written {num_samples:,} frames for '{class_name}' -> Slice [{write_start:,} : {current_idx:,}]")

    # 3. Stream synthetic tactical datasets directly into master disk files
    print("\n[+] Streaming synthetic tactical datasets into X_train.npy...")
    for class_idx, class_name in enumerate(target_classes):
        if class_name in synthetic_files:
            file_path = synthetic_files[class_name]
            num_samples = class_sample_counts[class_name]
            print(f"  Loading & writing '{class_name}' (Target Class [{class_idx}], {num_samples:,} frames) from {os.path.basename(file_path)}...")
            
            synth_mmap = np.load(file_path, mmap_mode='r')
            
            batch_size = 10000
            write_start = current_idx
            for b_start in range(0, num_samples, batch_size):
                b_end = min(b_start + batch_size, num_samples)
                data_batch = synth_mmap[b_start:b_end]
                
                if data_batch.ndim == 3 and data_batch.shape[1:] == (1024, 2):
                    pass
                elif data_batch.ndim == 3 and data_batch.shape[1:] == (2, 1024):
                    data_batch = np.transpose(data_batch, (0, 2, 1))
                else:
                    raise ValueError(f"Unexpected shape for {class_name}: {data_batch.shape}")
                
                bs = b_end - b_start
                dst_start = current_idx
                dst_end = current_idx + bs
                
                X_train_mmap[dst_start:dst_end] = data_batch.astype(np.float32)
                y_train_mmap[dst_start:dst_end] = 0.0
                y_train_mmap[dst_start:dst_end, class_idx] = 1.0
                snr_train_mmap[dst_start:dst_end] = 999  # Code 999 for synthetic tactical signals
                
                current_idx += bs
            
            X_train_mmap.flush()
            y_train_mmap.flush()
            snr_train_mmap.flush()
            print(f"    Written {num_samples:,} frames for '{class_name}' -> Slice [{write_start:,} : {current_idx:,}]")

    # Final flush
    X_train_mmap.flush()
    y_train_mmap.flush()
    snr_train_mmap.flush()
    del X_train_mmap
    del y_train_mmap
    del snr_train_mmap

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"SUCCESS: Master Dataset Successfully Built & Stored in {DATA_DIR} in {elapsed:.2f}s!")
    print(f"  X_train.npy Path   : {x_out_path} (Shape: ({total_samples:,}, 1024, 2))")
    print(f"  y_train.npy Path   : {y_out_path} (Shape: ({total_samples:,}, {num_classes}))")
    print(f"  snr_train.npy Path : {snr_out_path} (Shape: ({total_samples:,},))")
    print("=" * 80)

    # Verification: Read back shapes and class sums
    print("\nVerifying Master Arrays from disk:")
    X_verify = np.load(x_out_path, mmap_mode='r')
    y_verify = np.load(y_out_path, mmap_mode='r')
    snr_verify = np.load(snr_out_path, mmap_mode='r')
    print(f"  Verified X_train.npy Shape   : {X_verify.shape}")
    print(f"  Verified y_train.npy Shape   : {y_verify.shape}")
    print(f"  Verified snr_train.npy Shape : {snr_verify.shape}")
    print("\n  Class Breakdown:")
    for idx, c_name in enumerate(target_classes):
        class_count = int(np.sum(y_verify[:, idx]))
        print(f"    [{idx}] {c_name:<12}: {class_count:,} frames ({class_count/len(y_verify)*100:.2f}%)")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(description="Build and Fuse Master RF Signal Dataset with Squelch Filtering")
    parser.add_argument('--min-snr', type=int, default=-6, help='Minimum SNR threshold in dB for civilian frames (default: -6)')
    parser.add_argument('--no-balance', action='store_true', help='Do not balance synthetic class sample counts to civilian counts')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    build_final_dataset(min_snr=args.min_snr, balance_synthetic=(not args.no_balance))
