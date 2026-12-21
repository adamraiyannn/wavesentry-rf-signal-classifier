# DualBranchRFNet Feature Ablation & Sensitivity Report

- **Baseline Squelched Accuracy (SNR >= -6 dB)**: `96.43%`
- **Baseline Operational Accuracy (SNR >= 0 dB)**: `99.61%`
- **Evaluation Set**: 54,481 held-out test frames

| Rank | DSP Feature / Subsystem | Domain | Ablated Acc | Accuracy Drop | Significance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| #1 | **ALL Temporal Stream A (Zeroed)** | Subsystem | `14.29%` | `-82.14%` | **CRITICAL** 🔴 |
| #2 | **Quadrature Component (Q)** | Temporal (Stream A) | `28.32%` | `-68.11%` | **CRITICAL** 🔴 |
| #3 | **In-Phase Component (I)** | Temporal (Stream A) | `29.41%` | `-67.01%` | **CRITICAL** 🔴 |
| #4 | **Instantaneous Amplitude (Envelope)** | Temporal (Stream A) | `89.65%` | `-6.78%` | **HIGH IMPORTANCE** 🟠 |
| #5 | **Instantaneous Frequency (dPhi/dt)** | Temporal (Stream A) | `95.14%` | `-1.29%` | **MODERATE** 🟡 |
| #6 | **FFT Power Spectral Density (PSD)** | Spectral (Stream B) | `95.34%` | `-1.09%` | **MODERATE** 🟡 |
| #7 | **C40 Cumulant (4th-Order)** | Cumulants (Stream B) | `96.28%` | `-0.15%` | LOW / SUPPORTING 🟢 |
| #8 | **ALL Spectral FFT Branch (Zeroed)** | Subsystem | `96.32%` | `-0.10%` | LOW / SUPPORTING 🟢 |
| #9 | **ALL Higher-Order Cumulants (Zeroed)** | Subsystem | `96.34%` | `-0.09%` | NEGLIGIBLE ⚪ |
| #10 | **Kurtosis (kurt_I & kurt_Q)** | Cumulants (Stream B) | `96.38%` | `-0.05%` | NEGLIGIBLE ⚪ |
| #11 | **Instantaneous Phase (atan2)** | Temporal (Stream A) | `96.39%` | `-0.04%` | NEGLIGIBLE ⚪ |
| #12 | **M42 Moment (E[|s|^4])** | Cumulants (Stream B) | `96.42%` | `-0.01%` | NEGLIGIBLE ⚪ |
| #13 | **Envelope Variance (Var[|s|])** | Cumulants (Stream B) | `96.42%` | `-0.01%` | NEGLIGIBLE ⚪ |
| #14 | **FFT Phase Spectrum** | Spectral (Stream B) | `96.42%` | `-0.00%` | NEGLIGIBLE ⚪ |
| #15 | **PAPR (Peak-to-Average Ratio)** | Cumulants (Stream B) | `96.44%` | `--0.01%` | NEGLIGIBLE ⚪ |
| #16 | **C20 Cumulant (2nd-Order)** | Cumulants (Stream B) | `96.44%` | `--0.02%` | NEGLIGIBLE ⚪ |
| #17 | **C42 Cumulant (4th-Order)** | Cumulants (Stream B) | `96.45%` | `--0.03%` | NEGLIGIBLE ⚪ |
