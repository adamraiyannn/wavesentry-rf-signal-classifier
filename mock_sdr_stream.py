#!/usr/bin/env python3
"""
WAVESENTRY V8 // LIVE SDR BASEBAND TRANSMITTER (MOCK HARDWARE EMULATOR)
=======================================================================
Simulates an active Software-Defined Radio (SDR) hardware intercept receiver
(such as an Ettus USRP B205mini, HackRF One, or BladeRF xA4) streaming digitized
complex baseband (I/Q) frames over a high-throughput ZeroMQ network socket.

Architecture:
  - ZeroMQ Socket: PUB (Publisher) bound to tcp://127.0.0.1:5555
  - Payload: Raw 1024-sample complex baseband frames (1024, 2) float32 (8,192 bytes/frame)
  - Cadence: 20 FPS (50ms interval) default, configurable via --fps
  - Data Source: Real baseband intercepts from raw_intercept_stream.npy or auto-synthesizer

Usage:
  python mock_sdr_stream.py --fps 20 --endpoint tcp://127.0.0.1:5555
"""

import os
import sys
import time
import argparse
import numpy as np
import zmq

def generate_fallback_baseband(num_frames=80, frame_len=1024):
    """Generates synthetic multi-threat baseband stream if dataset file is absent."""
    print("[*] Generating synthetic multi-threat baseband stream (80 frames)...")
    data = np.zeros((num_frames, frame_len, 2), dtype=np.float32)
    t = np.linspace(0, 1, frame_len, endpoint=False)

    for i in range(num_frames):
        mode = i % 4
        if mode == 0:
            # Synthetic 16-QAM civilian carrier with noise
            symbols = np.random.choice([-3, -1, 1, 3], size=(frame_len, 2))
            sig = symbols + np.random.randn(frame_len, 2) * 0.3
            data[i] = (sig / np.max(np.abs(sig)) * 0.7).astype(np.float32)
        elif mode == 1:
            # Synthetic LFM Radar Chirp
            f0, f1 = 50.0, 450.0
            phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t**2)
            data[i, :, 0] = np.cos(phase).astype(np.float32) * 0.8
            data[i, :, 1] = np.sin(phase).astype(np.float32) * 0.8
        elif mode == 2:
            # Hostile Noise Jamming (High-power gaussian barrage)
            data[i] = (np.random.randn(frame_len, 2) * 0.85).astype(np.float32)
        else:
            # QPSK carrier
            symbols = np.random.choice([-1, 1], size=(frame_len, 2))
            sig = symbols + np.random.randn(frame_len, 2) * 0.2
            data[i] = (sig * 0.6).astype(np.float32)

    return data


def locate_dataset():
    """Locates the raw unlabeled intercept dataset across common project paths."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw_unlabeled", "raw_intercept_stream.npy"),
        r"D:\signals\data\raw_unlabeled\raw_intercept_stream.npy",
        "data/raw_unlabeled/raw_intercept_stream.npy",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_cema_dataset_5000.npy"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description="WaveSentry V8 - Mock SDR Baseband ZeroMQ Transmitter")
    parser.add_argument("--endpoint", type=str, default="tcp://127.0.0.1:5555", help="ZeroMQ PUB bind URI")
    parser.add_argument("--fps", type=float, default=20.0, help="Broadcast rate in frames per second (default: 20)")
    parser.add_argument("--file", type=str, default=None, help="Path to baseband .npy dataset")
    args = parser.parse_args()

    print("=" * 72)
    print("  WAVESENTRY V8 // LIVE SDR BASEBAND TRANSMITTER (ZERO-MQ)")
    print("=" * 72)

    # 1. Load or synthesize dataset
    data_path = args.file if args.file and os.path.exists(args.file) else locate_dataset()

    if data_path:
        print(f"[+] Ingesting Baseband Capture File: {data_path}")
        raw_data = np.load(data_path)
        print(f"  [+] Dataset Shape: {raw_data.shape}, dtype: {raw_data.dtype}")
        if raw_data.shape[1] == 2 and raw_data.shape[2] == 1024:
            # Transpose from (N, 2, 1024) to standard (N, 1024, 2)
            raw_data = np.ascontiguousarray(np.transpose(raw_data, (0, 2, 1)), dtype=np.float32)
        elif raw_data.shape[1] == 1024 and raw_data.shape[2] == 2:
            raw_data = np.ascontiguousarray(raw_data, dtype=np.float32)
        else:
            raw_data = np.ascontiguousarray(raw_data.reshape(-1, 1024, 2), dtype=np.float32)
    else:
        print("[!] No physical .npy capture file found. Engaging synthetic threat generator...")
        raw_data = generate_fallback_baseband()

    num_frames = raw_data.shape[0]
    frame_bytes = 1024 * 2 * 4  # 8,192 bytes
    interval = 1.0 / max(0.1, args.fps)

    # 2. Setup ZeroMQ PUB Socket
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 10)  # Low high-water-mark prevents stale buffer lag

    try:
        sock.bind(args.endpoint)
    except zmq.ZMQError as e:
        print(f"[!] Failed to bind ZeroMQ PUB socket to {args.endpoint}: {e}")
        sys.exit(1)

    print(f"[+] ZeroMQ PUB Socket Bound & Ready: {args.endpoint}")
    print(f"[+] Stream Cadence: {args.fps:.1f} FPS (Interval: {interval * 1000.0:.1f} ms / frame)")
    print(f"[+] Frame Payload: 1024 complex samples ({frame_bytes:,} bytes / message)")
    print("[*] Broadcasting active RF intercepts... Press Ctrl+C to terminate transmitter.")
    print("-" * 72)

    frame_idx = 0
    total_sent = 0
    t_start = time.perf_counter()

    try:
        while True:
            t_frame_start = time.perf_counter()
            frame = raw_data[frame_idx]

            # Broadcast raw (1024, 2) float32 buffer
            sock.send(frame.tobytes())
            total_sent += 1

            # Telemetry
            rms = float(np.sqrt(np.mean(frame[:, 0]**2 + frame[:, 1]**2)))
            elapsed = time.perf_counter() - t_start
            actual_fps = total_sent / elapsed if elapsed > 0 else 0.0

            if total_sent % int(max(1, args.fps)) == 0 or total_sent == 1:
                sys.stdout.write(
                    f"\r[TX BROADCAST] Frame #{frame_idx:04d}/{num_frames:04d} | "
                    f"Sent: {total_sent:,} frames | Rate: {actual_fps:5.1f} FPS | "
                    f"Baseband RMS: {rms:.4f} ({20.0 * np.log10(rms + 1e-9):+5.1f} dBFS)"
                )
                sys.stdout.flush()

            frame_idx = (frame_idx + 1) % num_frames

            # Cadence sleep
            elapsed_frame = time.perf_counter() - t_frame_start
            sleep_time = interval - elapsed_frame
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n\n[*] KeyboardInterrupt detected. Gracefully closing ZeroMQ transmitter...")
    finally:
        sock.close(linger=0)
        ctx.term()
        print("[+] ZeroMQ PUB socket unbound. Mock SDR transmitter cleanly terminated.")

if __name__ == "__main__":
    main()
