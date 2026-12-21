#!/usr/bin/env python3
"""
Hybrid Spectrogram Vision Transformer (ViT) for CEMA RF Signal Classification
================================================================================
Architecture Overview:
  1. GPU-Native Spectrogram Pipeline: Complex STFT (n_fft=64, hop_length=16) -> (B, 1, 64, 65)
  2. Convolutional Patch Embedding Stem: 3-Layer Conv2d (1->32->64->128) -> (B, 272, 128)
  3. Transformer Encoder: Sinusoidal Positional Encoding + 4-Layer 8-Head Multi-Head Self-Attention
  4. Global Average Pooling & Linear Classification Head (7 target classes)
  5. Operational Squelch Filter: Evaluates performance filtering out sub-noise floor frames (SNR < -6 dB)
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path


# ====================================================================
# 1. Sinusoidal Positional Encoding Module
# ====================================================================
class SinusoidalPositionalEncoding(nn.Module):
    """
    Standard Sinusoidal Positional Encoding for tracking the chronological
    and spectral evolution of patch tokens.
    """
    def __init__(self, d_model=128, max_len=512):
        super(SinusoidalPositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (B, Seq_Len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


# ====================================================================
# 2. Hybrid Spectrogram Vision Transformer (ViT) Architecture
# ====================================================================
class HybridSpectrogramViT(nn.Module):
    def __init__(
        self,
        num_classes=7,
        n_fft=64,
        hop_length=16,
        embed_dim=128,
        num_heads=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.2
    ):
        super(HybridSpectrogramViT, self).__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.embed_dim = embed_dim

        # Pre-register Hann window buffer for STFT
        window = torch.hann_window(n_fft)
        self.register_buffer('window', window)

        # 2. Convolutional Patch Embedding (CNN Stem)
        self.stem = nn.Sequential(
            # Layer 1: Conv2d(in=1, out=32, kernel=3, stride=2, padding=1)
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            
            # Layer 2: Conv2d(in=32, out=64, kernel=3, stride=2, padding=1)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            
            # Layer 3: Conv2d(in=64, out=128, kernel=3, stride=1, padding=1)
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU()
        )

        # 3. Positional Encoding & Transformer Encoder
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=embed_dim, max_len=512)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes)
        )

    def forward_spectrogram(self, x):
        # x shape: (B, 2, 1024)
        complex_sig = torch.complex(x[:, 0, :], x[:, 1, :])  # (B, 1024)
        
        # Complex STFT -> (B, n_fft, time_steps)
        stft_res = torch.stft(
            complex_sig,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            return_complex=True,
            center=True
        )
        # Log-magnitude spectrogram: (B, 1, 64, 65)
        spec = torch.log1p(torch.abs(stft_res)).unsqueeze(1)
        return spec

    def forward(self, x, return_stage_shapes=False):
        # 1. Spectrogram Generation
        spec = self.forward_spectrogram(x)  # (B, 1, 64, 65)

        # 2. Convolutional Patch Embedding Stem
        stem_out = self.stem(spec)          # (B, 128, 16, 17)
        B, C, H, W = stem_out.shape
        tokens = stem_out.flatten(2).transpose(1, 2)  # (B, 272, 128)

        # 3. Positional Encoding & Self-Attention
        tokens_pe = self.pos_encoder(tokens)
        trans_out = self.transformer_encoder(tokens_pe)  # (B, 272, 128)
        trans_out = self.norm(trans_out)

        # 4. Global Average Pooling & Classification Head
        pooled = trans_out.mean(dim=1)  # (B, 128)
        logits = self.classifier(pooled)

        if return_stage_shapes:
            return logits, {
                "Input Raw IQ": tuple(x.shape),
                "Spectrogram (STFT)": tuple(spec.shape),
                "CNN Stem Output": tuple(stem_out.shape),
                "Patch Tokens": tuple(tokens.shape),
                "Transformer Output": tuple(trans_out.shape),
                "Global Average Pooled": tuple(pooled.shape),
                "Classification Logits": tuple(logits.shape)
            }
        return logits


# ====================================================================
# 3. Dataset & Stratified Splitting
# ====================================================================
class FastSignalDataset(Dataset):
    def __init__(self, features, labels, snrs, indices):
        self.features = features
        self.labels = labels
        self.snrs = snrs
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        arr = self.features[real_idx]
        x = np.ascontiguousarray(arr.T)  # (2, 1024)
        y = self.labels[real_idx]
        snr = self.snrs[real_idx] if self.snrs is not None else 999
        return torch.from_numpy(x).float(), int(y), int(snr)


def stratified_split_indices(labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    rng = np.random.default_rng(seed)
    train_list = []
    val_list = []
    test_list = []

    labels_arr = np.asarray(labels)
    unique_classes = np.unique(labels_arr)
    
    for c in unique_classes:
        c_indices = np.flatnonzero(labels_arr == c)
        c_indices = rng.permutation(c_indices)
        
        n_total = len(c_indices)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_list.append(c_indices[:n_train])
        val_list.append(c_indices[n_train:n_train + n_val])
        test_list.append(c_indices[n_train + n_val:])

    train_indices = rng.permutation(np.concatenate(train_list))
    val_indices = rng.permutation(np.concatenate(val_list))
    test_indices = rng.permutation(np.concatenate(test_list))

    return train_indices, val_indices, test_indices


def compute_class_weights(train_labels, num_classes=7):
    counts = np.bincount(train_labels, minlength=num_classes)
    total_samples = len(train_labels)
    weights = total_samples / (num_classes * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


# ====================================================================
# 4. Training & Squelch Evaluation Pipeline
# ====================================================================
def train_and_evaluate(args):
    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    
    print("=" * 90, flush=True)
    print("HYBRID SPECTROGRAM VISION TRANSFORMER (ViT) - CEMA RF SIGNAL CLASSIFIER", flush=True)
    print(f"Target Classes ({len(target_classes)} total): {target_classes}", flush=True)
    print("=" * 90, flush=True)

    # Compute Device
    is_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device('cuda' if is_cuda else 'cpu')
    print(f"Using Compute Device: {device}", flush=True)
    if is_cuda:
        print(f"  GPU Name        : {torch.cuda.get_device_name(0)}", flush=True)
        print(f"  Allocated VRAM  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB", flush=True)
        torch.backends.cudnn.benchmark = True

    # Load master datasets via memory map
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    snr_file = get_data_path('snr_train.npy')
    
    if not os.path.exists(x_file) or not os.path.exists(y_file):
        raise FileNotFoundError(f"Missing required dataset files in {DATA_DIR}. Please run build_final_dataset.py first.")

    print(f"\nLoading master datasets from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load(snr_file, mmap_mode='r') if os.path.exists(snr_file) else None

    print(f"  Total Dataset Size : {len(y):,} samples", flush=True)
    print(f"  Feature Shape      : {X.shape}, Label Shape: {y.shape}", flush=True)

    # Stratified split (80% Train, 10% Val, 10% Test)
    train_idx, val_idx, test_idx = stratified_split_indices(y, 0.8, 0.1, 0.1, seed=args.seed)
    print(f"\nSplit Breakdown:", flush=True)
    print(f"  Training Set   : {len(train_idx):,} samples (80.0%)", flush=True)
    print(f"  Validation Set : {len(val_idx):,} samples (10.0%)", flush=True)
    print(f"  Test Set       : {len(test_idx):,} samples (10.0%)", flush=True)

    # Class weights
    train_labels = y[train_idx]
    class_weights = compute_class_weights(train_labels, num_classes=len(target_classes)).to(device)

    # PyTorch DataLoaders
    batch_size = args.batch_size
    train_dataset = FastSignalDataset(X, y, snrs, train_idx)
    val_dataset = FastSignalDataset(X, y, snrs, val_idx)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        persistent_workers=(args.num_workers > 0)
    )

    # Model Initialization
    model = HybridSpectrogramViT(
        num_classes=len(target_classes),
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nHybrid Spectrogram ViT Model Initialized (Total Parameters: {total_params:,})", flush=True)

    # ====================================================================
    # Stage Tensor Shapes Verification
    # ====================================================================
    print("\n" + "=" * 90, flush=True)
    print("VERIFYING PIPELINE STAGE TENSOR SHAPES", flush=True)
    print("=" * 90, flush=True)
    dummy_input = torch.randn(4, 2, 1024, device=device)
    model.eval()
    with torch.no_grad():
        _, stage_shapes = model(dummy_input, return_stage_shapes=True)
    for stage_name, shape_tuple in stage_shapes.items():
        print(f"  {stage_name:<30} -> Tensor Shape: {shape_tuple}", flush=True)
    print("=" * 90 + "\n", flush=True)

    # Loss, Optimizer, Scaler, Scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Cosine Annealing with Warmup
    warmup_epochs = 2
    max_epochs = args.epochs
    
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * 0.99 + 0.01

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    use_amp = is_cuda and not args.no_amp
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f"  Mixed-Precision AMP     : {'ENABLED' if use_amp else 'DISABLED'}", flush=True)

    # Training state
    patience = args.patience
    best_val_loss = float('inf')
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_path = os.path.join(MODELS_DIR, args.checkpoint_name) if not os.path.isabs(args.checkpoint_name) else args.checkpoint_name

    print("=" * 90, flush=True)
    print(f"STARTING {max_epochs}-EPOCH TRAINING LOOP", flush=True)
    print("=" * 90, flush=True)

    start_total_time = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{max_epochs:02d} [Train]",
            unit="batch",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True
        )

        for batch_x, batch_y, _ in train_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            batch_y = batch_y.to(device, non_blocking=is_cuda)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            bs = batch_x.size(0)
            train_loss += loss.item() * bs
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == batch_y).sum().item()
            train_total += bs

            running_loss = train_loss / train_total
            running_acc = (train_correct / train_total) * 100.0
            train_pbar.set_postfix({
                'loss': f"{running_loss:.4f}",
                'acc': f"{running_acc:.2f}%"
            })

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct / train_total) * 100.0

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        val_pbar = tqdm(
            val_loader,
            desc=f"Epoch {epoch:02d}/{max_epochs:02d} [Val]  ",
            unit="batch",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True
        )

        with torch.no_grad():
            for batch_x, batch_y, _ in val_pbar:
                batch_x = batch_x.to(device, non_blocking=is_cuda)
                batch_y = batch_y.to(device, non_blocking=is_cuda)
                
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)

                bs = batch_x.size(0)
                val_loss += loss.item() * bs
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == batch_y).sum().item()
                val_total += bs

                running_val_loss = val_loss / val_total
                running_val_acc = (val_correct / val_total) * 100.0
                val_pbar.set_postfix({
                    'val_loss': f"{running_val_loss:.4f}",
                    'val_acc': f"{running_val_acc:.2f}%"
                })

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = (val_correct / val_total) * 100.0
        epoch_duration = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"--> Epoch [{epoch:02d}/{max_epochs:02d}] Summary: "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}% | "
            f"LR: {current_lr:.1e} | Time: {epoch_duration:.1f}s",
            flush=True
        )

        scheduler.step()

        # Check early stopping & save best checkpoint
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            epochs_no_improve = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_acc': best_val_acc,
                'target_classes': target_classes,
                'n_fft': args.n_fft,
                'hop_length': args.hop_length,
                'embed_dim': args.embed_dim,
                'num_heads': args.num_heads,
                'num_layers': args.num_layers
            }, best_model_path)
            print(f"  [BEST] Checkpoint saved -> {best_model_path} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)\n", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement ({epochs_no_improve}/{patience} epochs). Best Val Loss: {best_val_loss:.4f}\n", flush=True)
            if epochs_no_improve >= patience:
                print(f"[Early Stopping Triggered] Terminating training at epoch {epoch}.\n", flush=True)
                break

    total_training_time = time.time() - start_total_time
    print("=" * 90, flush=True)
    print(f"Training completed in {total_training_time / 60:.2f} minutes.", flush=True)

    # ====================================================================
    # 5. Squelched Evaluation on Held-Out Test Set
    # ====================================================================
    print("\n" + "=" * 90, flush=True)
    print("HELD-OUT TEST SET EVALUATION WITH OPERATIONAL SQUELCH FILTER", flush=True)
    print("=" * 90, flush=True)

    checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    all_preds = []
    all_targets = []
    all_snrs = []

    test_pbar = tqdm(
        test_loader,
        desc="Evaluating Test Set",
        unit="batch",
        file=sys.stdout,
        dynamic_ncols=True
    )

    with torch.no_grad():
        for batch_x, batch_y, batch_snr in test_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            all_snrs.extend(batch_snr.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_snrs = np.array(all_snrs)

    # Operational Squelch Filter Logic (Discard SNR < -6 dB)
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_preds = all_preds[squelch_mask]
    squelched_targets = all_targets[squelch_mask]
    squelched_acc = (np.sum(squelched_preds == squelched_targets) / len(squelched_targets)) * 100.0

    raw_acc = (np.sum(all_preds == all_targets) / len(all_targets)) * 100.0

    print(f"\n=============================================================================", flush=True)
    print(f">>> SQUELCHED OPERATIONAL TEST ACCURACY (SNR >= -6 dB): {squelched_acc:.2f}% <<<", flush=True)
    print(f"    (Raw Test Accuracy across all frames: {raw_acc:.2f}%)", flush=True)
    print(f"=============================================================================\n", flush=True)

    # Detailed Per-Class Metrics on Squelched Test Set
    print(f"{'Class':<12} {'Total':<10} {'Correct':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<10}", flush=True)
    print("-" * 90, flush=True)

    num_classes = len(target_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(squelched_targets, squelched_preds):
        confusion[t, p] += 1

    f1_scores = []
    for i, c_name in enumerate(target_classes):
        tp = confusion[i, i]
        fn = np.sum(confusion[i, :]) - tp
        fp = np.sum(confusion[:, i]) - tp
        total_c = tp + fn
        
        c_acc = (tp / total_c * 100.0) if total_c > 0 else 0.0
        precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
        print(f"{c_name:<12} {total_c:<10} {tp:<10} {c_acc:>6.2f}%     {precision:>6.2f}%     {recall:>6.2f}%     {f1:>6.2f}%", flush=True)

    macro_f1 = np.mean(f1_scores)
    print("-" * 90, flush=True)
    print(f"Macro-Averaged F1-Score: {macro_f1:.2f}%\n", flush=True)

    # Multi-Tier SNR Performance Breakdown
    print("=" * 90, flush=True)
    print("MULTI-TIER SNR ACCURACY BREAKDOWN", flush=True)
    print("=" * 90, flush=True)
    
    synth_mask = (all_snrs == 999)
    civ_mask = (all_snrs != 999)
    correct_mask = (all_preds == all_targets)

    if np.sum(synth_mask) > 0:
        print(f"  Tactical Signals (LFM Radar, FHSS, Jamming) : {np.mean(correct_mask[synth_mask])*100:.2f}% ({np.sum(synth_mask):,} samples)")
    if np.sum(civ_mask) > 0:
        print(f"  Civilian Modulations (Squelched SNR >= -6 dB) : {np.mean(correct_mask[civ_mask & (all_snrs >= -6)])*100:.2f}% ({np.sum(civ_mask & (all_snrs >= -6)):,} samples)")
        print(f"  Civilian Modulations (Standard SNR >=  0 dB)  : {np.mean(correct_mask[civ_mask & (all_snrs >= 0)])*100:.2f}% ({np.sum(civ_mask & (all_snrs >= 0)):,} samples)")
        print(f"  Civilian Modulations (High SNR >= +6 dB)      : {np.mean(correct_mask[civ_mask & (all_snrs >= 6)])*100:.2f}% ({np.sum(civ_mask & (all_snrs >= 6)):,} samples)")
        
        print("\n  Granular Per-SNR Accuracy Table:")
        for s in sorted(np.unique(all_snrs[civ_mask])):
            m = (all_snrs == s)
            acc_s = np.mean(correct_mask[m]) * 100.0
            print(f"    SNR {s:>3} dB: {acc_s:>6.2f}% ({np.sum(m):,} samples)")
    print("=" * 90, flush=True)


# ====================================================================
# 6. CLI Entrypoint
# ====================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train Hybrid Spectrogram Vision Transformer (ViT) on CEMA RF Signals")
    parser.add_argument('--batch-size', type=int, default=512, help='Mini-batch size (default: 512)')
    parser.add_argument('--epochs', type=int, default=30, help='Maximum training epochs (default: 30)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate (default: 1e-3)')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay L2 penalty (default: 1e-4)')
    parser.add_argument('--label-smoothing', type=float, default=0.03, help='Label smoothing factor (default: 0.03)')
    parser.add_argument('--n-fft', type=int, default=64, help='STFT FFT size (default: 64)')
    parser.add_argument('--hop-length', type=int, default=16, help='STFT Hop length (default: 16)')
    parser.add_argument('--embed-dim', type=int, default=128, help='Transformer embedding dimension (default: 128)')
    parser.add_argument('--num-heads', type=int, default=8, help='Transformer attention heads (default: 8)')
    parser.add_argument('--num-layers', type=int, default=4, help='Transformer encoder layers (default: 4)')
    parser.add_argument('--dim-feedforward', type=int, default=512, help='Feedforward network dimension (default: 512)')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout probability (default: 0.2)')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience (default: 7)')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers (default: 0)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision AMP')
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--checkpoint-name', type=str, default='vit_spectrogram_best.pth', help='Output model checkpoint filename')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_and_evaluate(args)
