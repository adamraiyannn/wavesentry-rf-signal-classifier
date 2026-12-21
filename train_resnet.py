#!/usr/bin/env python3
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Ensure script directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import DATA_DIR, MODELS_DIR, get_data_path, get_model_path


# ====================================================================
# 1. Custom Memory-Efficient Dataset
# ====================================================================
class SignalDataset(Dataset):
    """
    Wraps pre-split numpy arrays/memory maps.
    Permutes input from (N, Length=1024, Channels=2) to (N, Channels=2, Length=1024).
    """
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Permute (1024, 2) -> (2, 1024)
        x = self.features[idx].T  # shape (2, 1024)
        y = self.labels[idx]
        return torch.from_numpy(x).float(), torch.tensor(y, dtype=torch.long)


# ====================================================================
# 2. 1D ResNet Architecture
# ====================================================================
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class ResNet1D(nn.Module):
    def __init__(self, in_channels=2, num_classes=7, base_channels=64):
        super(ResNet1D, self).__init__()
        
        # Initial stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        
        # Residual Stages
        self.layer1 = self._make_layer(base_channels, base_channels, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(base_channels, base_channels * 2, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(base_channels * 2, base_channels * 4, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(base_channels * 4, base_channels * 8, num_blocks=2, stride=2)
        
        # Global Pooling and Classification Head
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(base_channels * 8, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [ResidualBlock1D(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        out = self.fc(out)
        return out


# ====================================================================
# 3. Stratified Splitting & Weight Computation Helpers
# ====================================================================
def stratified_split_indices(labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    np.random.seed(seed)
    train_indices = []
    val_indices = []
    test_indices = []

    unique_classes = np.unique(labels)
    for c in unique_classes:
        c_indices = np.where(labels == c)[0]
        np.random.shuffle(c_indices)
        
        n_total = len(c_indices)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_indices.extend(c_indices[:n_train])
        val_indices.extend(c_indices[n_train:n_train + n_val])
        test_indices.extend(c_indices[n_train + n_val:])

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    test_indices = np.array(test_indices)

    np.random.shuffle(train_indices)
    np.random.shuffle(val_indices)
    np.random.shuffle(test_indices)

    return train_indices, val_indices, test_indices


def compute_class_weights(train_labels, num_classes=7):
    counts = np.bincount(train_labels, minlength=num_classes)
    total_samples = len(train_labels)
    weights = total_samples / (num_classes * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


# ====================================================================
# 4. Training & Evaluation Pipeline
# ====================================================================
def train_and_evaluate():
    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    
    print("=" * 75, flush=True)
    print("1D RESNET RF SIGNAL CLASSIFIER - TRAINING PIPELINE", flush=True)
    print(f"Target Classes: {target_classes}", flush=True)
    print("=" * 75, flush=True)

    # Check compute device
    is_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if is_cuda else 'cpu')
    print(f"Using Device: {device}", flush=True)
    if is_cuda:
        print(f"GPU Name: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"Allocated VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB", flush=True)

    # Load master datasets via memory map
    x_file = get_data_path('X_train.npy')
    y_file = get_data_path('y_train.npy')
    
    print(f"\nLoading datasets from {DATA_DIR}...", flush=True)
    X = np.load(x_file, mmap_mode='r')
    y_onehot = np.load(y_file, mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)

    print(f"Total Dataset Size: {len(y):,} samples", flush=True)
    print(f"Feature Shape: {X.shape}, Label Shape: {y.shape}", flush=True)

    # Perform stratified split (80% Train, 10% Val, 10% Test)
    train_idx, val_idx, test_idx = stratified_split_indices(y, 0.8, 0.1, 0.1, seed=42)
    print(f"\nSplit Distribution:", flush=True)
    print(f"  Training Set   : {len(train_idx):,} samples (80%)", flush=True)
    print(f"  Validation Set : {len(val_idx):,} samples (10%)", flush=True)
    print(f"  Test Set       : {len(test_idx):,} samples (10%)", flush=True)

    # Calculate dynamic class weights
    train_labels = y[train_idx]
    class_weights = compute_class_weights(train_labels, num_classes=len(target_classes)).to(device)
    print("\nCalculated Dynamic Class Weights:", flush=True)
    for i, c_name in enumerate(target_classes):
        print(f"  [{i}] {c_name:<10}: {class_weights[i].item():.4f} (Train Count: {np.sum(train_labels == i):,})", flush=True)

    # PyTorch DataLoaders
    batch_size = 512
    train_dataset = SignalDataset(X[train_idx], y[train_idx])
    val_dataset = SignalDataset(X[val_idx], y[val_idx])
    test_dataset = SignalDataset(X[test_idx], y[test_idx])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=is_cuda)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=is_cuda)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=is_cuda)

    # Model, Loss, Optimizer, Scheduler
    model = ResNet1D(in_channels=2, num_classes=len(target_classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # Training loop with Early Stopping
    max_epochs = 30
    patience = 5
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_path = get_model_path('resnet_1d_best.pth')

    print("\n" + "=" * 75, flush=True)
    print("STARTING TRAINING WITH LIVE PROGRESS", flush=True)
    print("=" * 75, flush=True)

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

        for batch_x, batch_y in train_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            batch_y = batch_y.to(device, non_blocking=is_cuda)
            
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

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
            for batch_x, batch_y in val_pbar:
                batch_x = batch_x.to(device, non_blocking=is_cuda)
                batch_y = batch_y.to(device, non_blocking=is_cuda)
                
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

        scheduler.step(epoch_val_loss)

        # Check early stopping & save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_acc': epoch_val_acc,
                'target_classes': target_classes
            }, best_model_path)
            print(f"  [BEST] Model checkpoint saved to: {best_model_path}\n", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement ({epochs_no_improve}/{patience} epochs). Best Val Loss: {best_val_loss:.4f}\n", flush=True)
            if epochs_no_improve >= patience:
                print(f"[Early Stopping Triggered] Terminating training at epoch {epoch}.\n", flush=True)
                break

    total_training_time = time.time() - start_total_time
    print("=" * 75, flush=True)
    print(f"Training completed in {total_training_time / 60:.2f} minutes.", flush=True)

    # ====================================================================
    # 5. Final Evaluation on Held-Out Test Set
    # ====================================================================
    print("\n" + "=" * 75, flush=True)
    print("TEST SET EVALUATION (Best Model Checkpoint)", flush=True)
    print("=" * 75, flush=True)

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_preds = []
    all_targets = []

    test_pbar = tqdm(
        test_loader,
        desc="Evaluating Test Set",
        unit="batch",
        file=sys.stdout,
        dynamic_ncols=True
    )

    with torch.no_grad():
        for batch_x, batch_y in test_pbar:
            batch_x = batch_x.to(device, non_blocking=is_cuda)
            outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    test_acc = (np.sum(all_preds == all_targets) / len(all_targets)) * 100.0
    print(f"\nOverall Test Accuracy: {test_acc:.2f}%\n", flush=True)
    print(f"{'Class':<12} {'Total Samples':<15} {'Correct':<12} {'Class Accuracy (%)':<18}", flush=True)
    print("-" * 60, flush=True)
    for i, c_name in enumerate(target_classes):
        mask = (all_targets == i)
        c_total = np.sum(mask)
        c_correct = np.sum(all_preds[mask] == i)
        c_acc = (c_correct / c_total * 100.0) if c_total > 0 else 0.0
        print(f"{c_name:<12} {c_total:<15} {c_correct:<12} {c_acc:.2f}%", flush=True)
    print("=" * 75, flush=True)


if __name__ == '__main__':
    train_and_evaluate()
