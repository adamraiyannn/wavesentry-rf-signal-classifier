#!/usr/bin/env python3
import os
import sys
import time
import numpy as np

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
for p in [SCRIPT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DATA_DIR
from radarpulse import radarpulse
from fhss import fhss
from jamming import jamming


def generate_dataset_for_generator(generator_cls, target_frames=106496, frame_size=1024, noise_range=(0.001, 1.5), num_levels=115):
    """
    Generates exactly `target_frames` of shape (1024, 2) by sweeping noise amplitudes
    across a broad range (from clean to heavily distorted).
    """
    np.random.seed(42)
    base_amplitudes = np.logspace(np.log10(noise_range[0]), np.log10(noise_range[1]), num=num_levels)
    jitter = np.random.uniform(0.9, 1.1, size=num_levels)
    noise_amplitudes = base_amplitudes * jitter
    np.random.shuffle(noise_amplitudes)

    all_frames = []
    total_frames_collected = 0
    start_time = time.time()

    print(f"  Target Frames: {target_frames:,} | Sweeping {len(noise_amplitudes)} noise levels [{noise_range[0]:.4f} -> {noise_range[1]:.4f}]...")

    for i, amp in enumerate(noise_amplitudes):
        if total_frames_collected >= target_frames:
            break

        tb = generator_cls()
        tb.analog_noise_source_x_0.set_amplitude(float(amp))

        tb.start()
        tb.wait()

        raw_data = np.array(tb.blocks_vector_sink_x_0.data(), dtype=np.complex64)
        num_frames = len(raw_data) // frame_size
        trimmed_data = raw_data[: num_frames * frame_size]
        frames_complex = trimmed_data.reshape((num_frames, frame_size))

        real_channel = np.real(frames_complex).astype(np.float32)
        imag_channel = np.imag(frames_complex).astype(np.float32)
        frames_iq = np.stack([real_channel, imag_channel], axis=-1)

        all_frames.append(frames_iq)
        total_frames_collected += num_frames

        if (i + 1) % 25 == 0 or total_frames_collected >= target_frames:
            print(f"    Progress: Run {i + 1}/{len(noise_amplitudes)} | Collected {total_frames_collected:,}/{target_frames:,} frames ({total_frames_collected/target_frames*100:.1f}%)")

    stacked_dataset = np.concatenate(all_frames, axis=0)
    if len(stacked_dataset) > target_frames:
        stacked_dataset = stacked_dataset[:target_frames]

    elapsed = time.time() - start_time
    print(f"  Finished generation in {elapsed:.2f}s. Final Shape: {stacked_dataset.shape}, Dtype: {stacked_dataset.dtype}")
    return stacked_dataset


def main():
    target_frames_per_class = 106496
    
    generators_config = [
        ("LFM_Radar (radarpulse)", radarpulse, (0.001, 1.5), "dataset_radarpulse.npy"),
        ("FHSS (fhss)", fhss, (0.001, 1.5), "dataset_fhss.npy"),
        ("Jamming (jamming)", jamming, (0.05, 2.0), "dataset_jamming.npy"),
    ]

    print("=" * 75)
    print("MASSIVE TACTICAL SIGNAL DATASET GENERATOR")
    print(f"Target Frames Per Class: {target_frames_per_class:,} (Frame Size: 1024x2)")
    print(f"Output Directory: {DATA_DIR}")
    print("=" * 75)

    for name, cls, noise_range, output_file in generators_config:
        out_path = os.path.join(DATA_DIR, output_file)
        print(f"\n[+] Generating synthetic dataset for '{name}'...")
        dataset = generate_dataset_for_generator(cls, target_frames=target_frames_per_class, noise_range=noise_range, num_levels=120)
        
        print(f"  Saving to {out_path}...")
        np.save(out_path, dataset)
        print(f"  Successfully saved {output_file} (Shape: {dataset.shape}, Size: {os.path.getsize(out_path) / (1024**2):.2f} MB)")

    print("\n" + "=" * 75)
    print("ALL TACTICAL DATASETS GENERATED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == '__main__':
    main()
