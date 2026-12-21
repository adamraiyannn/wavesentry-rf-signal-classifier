#!/usr/bin/env python3
"""
Complex-Valued 1D Residual Network (CV-ResNet) for CEMA RF Signal Classification
================================================================================
Architecture Overview:
  1. Complex Neural Building Blocks:
     - ComplexConv1d: W = A + iB, real = A*x_r - B*x_i, imag = A*x_i + B*x_r
     - ComplexBatchNorm1d: Independent batch normalization across real and imag tensors
     - ComplexReLU: Nonlinear activation applied independently to real and imag channels
  2. 4-Stage Complex Residual Backbone (CV-ResNet-1D):
     - Stage 1: 64 Complex Channels (Stride 1)
     - Stage 2: 128 Complex Channels (Stride 2 Downsampling)
     - Stage 3: 256 Complex Channels (Stride 2 Downsampling)
     - Stage 4: 256 Complex Channels (Stride 2 Downsampling)
  3. Complex Magnitude Reduction:
     - Magnitude: sqrt(real^2 + imag^2 + eps)
     - Dual Global Pooling (AvgPool + MaxPool) -> 512 real features
  4. Dense Classification Head & Operational Squelch Evaluation (SNR >= -6 dB)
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
# 1. Complex-Valued Neural Network Building Blocks
# ====================================================================
class ComplexConv1d(nn.Module):
    """
    Complex 1D Convolution with complex weights W = A + iB.
    Real output:      out_r = A * x_r - B * x_i
    Imaginary output: out_i = A * x_i + B * x_r
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super(ComplexConv1d, self).__init__()
        self.conv_r = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.conv_i = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        
        # Complex He initialization
        nn.init.kaiming_normal_(self.conv_r.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv_i.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, r, i):
        out_r = self.conv_r(r) - self.conv_i(i)
        out_i = self.conv_r(i) + self.conv_i(r)
        return out_r, out_i


class ComplexBatchNorm1d(nn.Module):
    """
    Complex Batch Normalization normalizing the real and imaginary sequence variance.
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(ComplexBatchNorm1d, self).__init__()
        self.bn_r = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)
        self.bn_i = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, r, i):
        return self.bn_r(r), self.bn_i(i)


class ComplexReLU(nn.Module):
    """
    Complex ReLU activation function applied independently to real and imaginary channels.
    """
    def __init__(self, inplace=False):
        super(ComplexReLU, self).__init__()
        self.inplace = inplace

    def forward(self, r, i):
        return F.relu(r, inplace=self.inplace), F.relu(i, inplace=self.inplace)


class ComplexResidualBlock1D(nn.Module):
    """
    Complex-Valued 1D Residual Bottleneck Block.
    """
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super(ComplexResidualBlock1D, self).__init__()
        padding = (kernel_size - 1) // 2
        
        self.conv1 = ComplexConv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = ComplexBatchNorm1d(out_channels)
        self.act1 = ComplexReLU(inplace=True)
        
        self.conv2 = ComplexConv1d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = ComplexBatchNorm1d(out_channels)
        self.act2 = ComplexReLU(inplace=True)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                ComplexConv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                ComplexBatchNorm1d(out_channels)
            )
        else:
            self.shortcut = None

    def forward(self, r, i):
        res_r, res_i = r, i
        
        # Main branch
        out_r, out_i = self.conv1(r, i)
        out_r, out_i = self.bn1(out_r, out_i)
        out_r, out_i = self.act1(out_r, out_i)
        
        out_r, out_i = self.conv2(out_r, out_i)
        out_r, out_i = self.bn2(out_r, out_i)
        
        # Shortcut branch
        if self.shortcut is not None:
            conv_s, bn_s = self.shortcut[0], self.shortcut[1]
            res_r, res_i = conv_s(res_r, res_i)
            res_r, res_i = bn_s(res_r, res_i)
            
        out_r = out_r + res_r
        out_i = out_i + res_i
        
        return self.act2(out_r, out_i)


# ====================================================================
# 2. Complex-Valued 1D ResNet Architecture (CV-ResNet)
# ====================================================================
class CVResNet1D(nn.Module):
    def __init__(self, in_channels=1, num_classes=7, base_channels=64, dropout=0.3):
        super(CVResNet1D, self).__init__()
        
        # 1. Complex Input Stem
        self.stem_conv = ComplexConv1d(in_channels, base_channels, kernel_size=7, stride=1, padding=3, bias=False)
        self.stem_bn = ComplexBatchNorm1d(base_channels)
        self.stem_act = ComplexReLU(inplace=True)
        
        # 2. 4 Sequential Complex Residual Stages
        # Stage 1: 64 Channels, Stride 1 (L = 1024)
        self.stage1_b1 = ComplexResidualBlock1D(base_channels, base_channels, kernel_size=5, stride=1)
        self.stage1_b2 = ComplexResidualBlock1D(base_channels, base_channels, kernel_size=5, stride=1)
        
        # Stage 2: 128 Channels, Stride 2 (L = 512)
        self.stage2_b1 = ComplexResidualBlock1D(base_channels, base_channels * 2, kernel_size=5, stride=2)
        self.stage2_b2 = ComplexResidualBlock1D(base_channels * 2, base_channels * 2, kernel_size=5, stride=1)
        
        # Stage 3: 256 Channels, Stride 2 (L = 256)
        self.stage3_b1 = ComplexResidualBlock1D(base_channels * 2, base_channels * 4, kernel_size=5, stride=2)
        self.stage3_b2 = ComplexResidualBlock1D(base_channels * 4, base_channels * 4, kernel_size=5, stride=1)
        
        # Stage 4: 256 Channels, Stride 2 (L = 128)
        self.stage4_b1 = ComplexResidualBlock1D(base_channels * 4, base_channels * 4, kernel_size=5, stride=2)
        self.stage4_b2 = ComplexResidualBlock1D(base_channels * 4, base_channels * 4, kernel_size=5, stride=1)
        
        # 3. Dense Classifier Head (Operates on 512 pooled magnitude features)
        pooled_dim = (base_channels * 4) * 2  # 256 * 2 = 512 (AvgPool + MaxPool)
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x, return_stage_shapes=False):
        # x shape: (B, 2, 1024) -> real = I, imag = Q
        r = x[:, 0:1, :]  # (B, 1, 1024)
        i = x[:, 1:2, :]  # (B, 1, 1024)
        
        # Stem
        r, i = self.stem_conv(r, i)
        r, i = self.stem_bn(r, i)
        r, i = self.stem_act(r, i)
        stem_shape = (r.shape, i.shape)
        
        # Stage 1
        r, i = self.stage1_b1(r, i)
        r, i = self.stage1_b2(r, i)
        stage1_shape = (r.shape, i.shape)
        
        # Stage 2
        r, i = self.stage2_b1(r, i)
        r, i = self.stage2_b2(r, i)
        stage2_shape = (r.shape, i.shape)
        
        # Stage 3
        r, i = self.stage3_b1(r, i)
        r, i = self.stage3_b2(r, i)
        stage3_shape = (r.shape, i.shape)
        
        # Stage 4
        r, i = self.stage4_b1(r, i)
        r, i = self.stage4_b2(r, i)
        stage4_shape = (r.shape, i.shape)
        
        # Complex Magnitude Reduction: sqrt(real^2 + imag^2 + eps)
        mag = torch.sqrt(r ** 2 + i ** 2 + 1e-8)  # (B, 256, 128)
        
        # Dual Global Pooling (AvgPool + MaxPool)
        avg_pool = mag.mean(dim=-1)      # (B, 256)
        max_pool = mag.amax(dim=-1)      # (B, 256)
        pooled = torch.cat([avg_pool, max_pool], dim=-1)  # (B, 512)
        
        # Classifier Logits
        logits = self.classifier(pooled)  # (B, 7)
        
        if return_stage_shapes:
            return logits, {
                "Input Raw (Real, Imag)": (tuple(r.shape), tuple(i.shape)),
                "Complex Stem": stem_shape,
                "Complex Stage 1 (64ch)": stage1_shape,
                "Complex Stage 2 (128ch)": stage2_shape,
                "Complex Stage 3 (256ch)": stage3_shape,
                "Complex Stage 4 (256ch)": stage4_shape,
                "Complex Magnitude Output": tuple(mag.shape),
                "Dual Global Pooled": tuple(pooled.shape),
                "Classification Logits": tuple(logits.shape)
            }
            
        return logits


# ====================================================================
# 3. Fast Memory-Mapped Dataset & Stratified Split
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
    train_list, val_list, test_list = [], [], []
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
    print("COMPLEX-VALUED 1D RESIDUAL NETWORK (CV-ResNet) - CEMA RF SIGNAL CLASSIFIER", flush=True)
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

    # DataLoaders
    batch_size = args.batch_size
    train_dataset = FastSignalDataset(X, y, snrs, train_idx)
    val_dataset = FastSignalDataset(X, y, snrs, val_idx)
    test_dataset = FastSignalDataset(X, y, snrs, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=is_cuda)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=is_cuda)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=is_cuda)

    # Initialize CV-ResNet
    model = CVResNet1D(
        in_channels=1,
        num_classes=len(target_classes),
        base_channels=args.base_channels,
        dropout=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nComplex-Valued 1D ResNet Initialized (Total Parameters: {total_params:,})", flush=True)

    # Stage Verification
    print("\n" + "=" * 90, flush=True)
    print("VERIFYING PIPELINE STAGE TENSOR SHAPES", flush=True)
    print("=" * 90, flush=True)
    dummy_input = torch.randn(4, 2, 1024, device=device)
    model.eval()
    with torch.no_grad():
        _, stage_shapes = model(dummy_input, return_stage_shapes=True)
    for stage_name, shape_val in stage_shapes.items():
        print(f"  {stage_name:<30} -> Shape: {shape_val}", flush=True)
    print("=" * 90 + "\n", flush=True)

    # Optimization Setup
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
        train_loss, train_correct, train_total = 0.0, 0, 0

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
        val_loss, val_correct, val_total = 0.0, 0, 0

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
                'base_channels': args.base_channels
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

    all_preds, all_targets, all_snrs = [], [], []

    test_pbar = tqdm(test_loader, desc="Evaluating Test Set", unit="batch", file=sys.stdout, dynamic_ncols=True)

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

    # Squelch Filter Logic (Discard SNR < -6 dB)
    squelch_mask = (all_snrs >= -6) | (all_snrs == 999)
    squelched_preds = all_preds[squelch_mask]
    squelched_targets = all_targets[squelch_mask]
    squelched_acc = (np.sum(squelched_preds == squelched_targets) / len(squelched_targets)) * 100.0
    raw_acc = (np.sum(all_preds == all_targets) / len(all_targets)) * 100.0

    print(f"\n=============================================================================", flush=True)
    print(f">>> SQUELCHED OPERATIONAL TEST ACCURACY (SNR >= -6 dB): {squelched_acc:.2f}% <<<", flush=True)
    print(f"    (Raw Test Accuracy across all frames: {raw_acc:.2f}%)", flush=True)
    print(f"=============================================================================\n", flush=True)

    # Detailed Per-Class Metrics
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

    # Multi-Tier SNR Breakdown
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
# 5. CLI Entrypoint
# ====================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train Complex-Valued 1D ResNet (CV-ResNet) on CEMA RF Signals")
    parser.add_argument('--batch-size', type=int, default=512, help='Mini-batch size (default: 512)')
    parser.add_argument('--epochs', type=int, default=30, help='Maximum training epochs (default: 30)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate (default: 1e-3)')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay L2 penalty (default: 1e-4)')
    parser.add_argument('--label-smoothing', type=float, default=0.03, help='Label smoothing factor (default: 0.03)')
    parser.add_argument('--base-channels', type=int, default=64, help='Base complex channels (default: 64)')
    parser.add_argument('--dropout', type=float, default=0.3, help='Classifier dropout probability (default: 0.3)')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience (default: 7)')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers (default: 0)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision AMP')
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--checkpoint-name', type=str, default='cv_resnet_best.pth', help='Output model checkpoint filename')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_and_evaluate(args)
