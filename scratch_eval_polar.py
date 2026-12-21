import os
import torch
import numpy as np
from train_polar_cv_rfnet import PolarRFNet, FastSignalDataset, evaluate, stratified_split_indices

def main():
    ckpt_path = 'd:/signals/models/polar_cv_rfnet_best.pth'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    print(f"Checkpoint Epoch: {ckpt.get('epoch')}")
    print(f"Checkpoint Squelched Acc (Val Split): {ckpt.get('best_squelched_acc'):.2f}%")
    
    # Load test split (54,481 samples)
    X = np.load('data/X_train.npy', mmap_mode='r')
    y_onehot = np.load('data/y_train.npy', mmap_mode='r')
    y = np.argmax(y_onehot, axis=1)
    snrs = np.load('data/snr_train.npy', mmap_mode='r')
    
    _, _, test_idx = stratified_split_indices(y, 0.8, 0.1, 0.1, seed=42)
    ds = FastSignalDataset(X, y, snrs, test_idx)
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)
    
    target_classes = ['BPSK', 'QPSK', '16QAM', '64QAM', 'LFM_Radar', 'FHSS', 'Jamming']
    model = PolarRFNet(num_classes=7, base_channels=ckpt.get('base_channels', 64))
    model.load_state_dict(ckpt['model_state_dict'])
    model.cuda()
    
    criterion = torch.nn.CrossEntropyLoss()
    test_res = evaluate(model, loader, criterion, torch.device('cuda'), target_classes)
    
    print("\n" + "=" * 80)
    print("POLAR-RFNET HELD-OUT TEST EVALUATION (54,481 SAMPLES)")
    print("=" * 80)
    print(f"  Test Squelched Acc (SNR >= -6 dB) : {test_res['squelched_acc']:.2f}%")
    print(f"  Test Operational Acc (SNR >= 0 dB) : {test_res['op_acc']:.2f}%")
    print(f"  Test Overall Acc                  : {test_res['overall_acc']:.2f}%")
    print("\n  Per-Class Accuracy Breakdown:")
    for k, v in test_res['per_class_acc'].items():
        print(f"    - {k:12s} : {v:.2f}%")
    print("=" * 80)

if __name__ == '__main__':
    main()
