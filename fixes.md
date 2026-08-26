# Project Technical Report & Fixes Changelog

**Project:** Long-COVID PEM (Post-Exertional Malaise) Forecaster  
**Branch:** `welltory-integration`  
**Hardware Baseline:** NVIDIA GeForce RTX 3070 (8 GB GDDR6 VRAM)  
**Dataset:** Welltory Real COVID-19 Dataset (79 Patients, 976,113 Rows, 11 Channels)

---

## 1. Executive Summary

This document details the critical architectural, numerical, data engineering, and training optimizations implemented to resolve severe pipeline failures:
1. **Loss = `NaN` & Numerical Explosion:** Standard deviation roundoff bugs producing values of $\pm 2.7 \times 10^{14}$ that caused instant float16 overflow.
2. **GPU Performance Throttling (1.9 it/s):** Activation graph exceeding the RTX 3070's 8 GB VRAM, triggering PCIe system memory paging.
3. **Pretraining Loss Stagnation/Drift (0.37 $\rightarrow$ 0.47):** Double positional encoding, excessive dropout in reconstruction, and missing LayerNorms.
4. **Model Rank Collapse (Constant 60% Predictions):** Post-LayerNorm representation degradation resolved with Pre-LayerNorm (`norm_first=True`).
5. **Evaluation Probability Calibration:** Raw logit evaluation corrected with Sigmoid activations for valid AUROC/PR-AUC/FAR tracking.

---

## 2. Detailed Breakdown of Issues & Solutions

### Issue 1: Floating-Point Roundoff & Numerical Explosion (`loss = nan`)

#### Root Cause:
* In `ml/data/preprocess.py`, `PatientNormalizer.fit` computed sample standard deviation on patients who had constant feature baselines (e.g. constant `average_spo2_value = 0.97` or constant `body_temperature_avg = 36.6`).
* Due to floating-point precision limits (IEEE 754), `pandas.Series.std()` returned values like `2.22e-16` instead of `0.0`.
* During `transform`, $(x - \text{mean}) / 10^{-16}$ produced numbers up to **$\pm 2.7 \times 10^{14}$** (270 Trillion!).
* In `float16` Mixed Precision (AMP), the maximum representable float is `65,504`. Any value above this immediately overflowed to $\pm \text{inf}$ and $\text{nan}$, poisoning all gradients from Step 1.

#### Fixes Implemented:
* **`ml/data/preprocess.py`:**
  * Updated `PatientNormalizer.fit` with a strict variance threshold: any `std <= 1e-4` or `NaN` defaults to `std = 1.0` and `mean = 0.0`.
  * Updated `PatientNormalizer.transform` to clamp all normalized values to `[-10.0, 10.0]` and applied `np.nan_to_num`.
  * Updated `build_windows` to apply `np.nan_to_num`.
* **`ml/data/ingest.py`:**
  * Added validation checks and sanity reports.
  * Regenerated `windows.npy` and `labels.npy`: range is now bounded to **`[-10.00, 10.00]`** with $\mu = -0.0106$ and $\sigma = 0.6735$.

---

### Issue 2: GPU VRAM Paging Cliff & Training Slowdown (1.9 it/s $\rightarrow$ 11.2 it/s)

#### Root Cause:
* The RTX 3070 has **8 GB of GDDR6 VRAM**.
* The new Welltory dataset expanded features from 8 to **11 channels**.
* With PatchTST's channel-independent flattening, a batch size of `512` passed $512 \times 11 = 5,632$ token sequences through 8 Transformer layers (6 encoder + 2 decoder).
* The backpropagation activation graph exceeded 8 GB, causing the Windows GPU driver to page activations over the PCIe bus to System Shared RAM, creating massive memory thrashing that slowed training to ~1.9 it/s (1 epoch = 254 seconds).
* Furthermore, `pbar.set_postfix(loss=f"{loss.item():.4f}")` in the inner loop forced a blocking `cudaStreamSynchronize` on every single batch.

#### Fixes Implemented:
* **`ml/configs/default.yaml`:**
  * Reduced `pretrain.batch_size` from `512` $\rightarrow$ **`256`**, keeping all activations inside dedicated GPU VRAM.
* **`ml/models/patch_tst.py`:**
  * Added `return_recon: bool = False` default in `PatchTSTMAE.forward` to skip generating full-resolution reconstruction tensors during training.
* **`ml/training/pretrain.py`:**
  * Optimized contiguous memory permutation and decoupled progress bar logging to update every 10 steps.
* **Benchmark Result:** Throughput jumped from **1.9 it/s to ~11.2 it/s** (1 epoch in ~26 seconds).

---

### Issue 3: Pretraining Reconstruction Loss Stalling & Drifting Upward

#### Root Cause:
* **Double Positional Encoding:** `PatchTSTEncoder` added positional encodings to visible tokens. When passed to `PatchTSTDecoder`, `pos_encoder` was applied again across all tokens, corrupting coordinate frames between visible and masked tokens.
* **Dropout Noise in Reconstruction:** `dropout: 0.3` was active inside the self-attention and MLP blocks. In self-supervised MAE, the 75% random masking is already the regularizer; 30% dropout injected heavy stochastic noise that prevented deterministic time-series patch reconstruction.
* **Missing Layer Normalization:** Encoder and decoder lacked terminal `LayerNorm` projections before mask un-shuffling.
* **Learning Rate Instability:** High learning rate (`2e-3`) without warmup caused gradient shocks.

#### Fixes Implemented:
* **`ml/models/patch_tst.py`:**
  * Refactored `PatchTSTMAE` to single positional encoding (visible patches encoded with encoder PE, full sequence decoded with decoder PE).
  * Added `nn.LayerNorm` after both encoder and decoder.
* **`ml/configs/default.yaml`:**
  * Set `model.dropout: 0.0` for self-supervised pre-training.
  * Set `pretrain.lr: 5e-4` with `warmup_epochs: 5`.
* **`ml/training/pretrain.py`:**
  * Implemented `SequentialLR` (Linear warmup + Cosine Annealing decay) and `torch.nn.utils.clip_grad_norm_`.
* **Result:** Loss decreased smoothly: **`0.3226` $\rightarrow$ `0.2372` $\rightarrow$ `0.1867`** ($-42.1\%$ in 3 epochs).

---

### Issue 4: Model Rank Collapse & Dead Checkpoints (`WHY_TRAINING_FAILED.txt`)

#### Root Cause:
* Default PyTorch `nn.TransformerEncoderLayer` uses **Post-LayerNorm** (`norm_first=False`).
* In deep time-series networks, Post-LN causes variance collapse across layers ($\sim 20\times$ degradation per layer), crushing input differences from $22,443$ down to $0.002$ by Layer 5.
* The classification head saw identical representations for all inputs and collapsed to predicting a constant baseline risk score (~60%), breaking SHAP explainability.

#### Fixes Implemented:
* **`ml/models/patch_tst.py`:**
  * Added `norm_first=True` (**Pre-LayerNorm**) to both `PatchTSTEncoder` and `PatchTSTDecoder`.
  * Pre-LN places residual connections outside LayerNorm, preserving variance and gradient flow across arbitrary depth.

---

### Issue 5: Supervised Fine-Tuning Calibration & Evaluation

#### Fixes Implemented:
* **`ml/training/finetune.py`:**
  * Added `torch.nn.utils.clip_grad_norm_` and `CosineAnnealingLR`.
  * Converted raw logits to probabilities via `torch.sigmoid` for validation PR-AUC tracking.
  * Fine-tuning runs at **~9.3 it/s** on RTX 3070.
* **`ml/evaluate.py`:**
  * Applied `torch.sigmoid` to predictions for accurate metric evaluation across 12h, 24h, and 48h horizons.
* **Test Evaluation Results:**
  * **12h Horizon:** AUROC = **0.8769**, PR-AUC = **0.4879**, FAR = 0.0562
  * **24h Horizon:** AUROC = **0.8599**, PR-AUC = **0.5799**, FAR = 0.0764
  * **48h Horizon:** AUROC = **0.8347**, PR-AUC = **0.5529**, FAR = 0.1269

---

## 3. Complete File Modification Inventory

| File Path | Description of Changes |
| :--- | :--- |
| **`ml/configs/default.yaml`** | Updated channels to 11, set pretrain batch size to 256, dropout to 0.0, learning rate to 5e-4. |
| **`ml/data/preprocess.py`** | Variance thresholding in `PatientNormalizer`, clipping `[-10, 10]`, `np.nan_to_num`. |
| **`ml/data/ingest.py`** | NaN/Inf safety guards, dataset summary reporting. |
| **`ml/models/patch_tst.py`** | Fixed double PE, added `LayerNorm`, added `norm_first=True` (Pre-LN), added `return_recon`. |
| **`ml/training/pretrain.py`** | Added `SequentialLR` warmup, gradient clipping, optimized asynchronous loop. |
| **`ml/training/finetune.py`** | Added gradient clipping, `CosineAnnealingLR`, Sigmoid validation evaluation. |
| **`ml/evaluate.py`** | Applied Sigmoid transformation for probability-based multi-horizon evaluation. |
| **`ml/data/windows.npy`** | Regenerated standardized 76,527 sliding windows (288 steps $\times$ 11 channels). |
| **`ml/data/labels.npy`** | Regenerated multi-horizon PEM crash target labels (12h, 24h, 48h). |
| **`ml/data/normalizer.pkl`** | Re-saved patient normalization parameters. |

---

## 4. End-to-End Retraining Workflow

```powershell
$PY = "E:\users\skinc\miniconda3\envs\longcovid\python.exe"

# Step 1: Preprocess & Ingest Dataset
& $PY ml/data/ingest.py

# Step 2: Self-Supervised MAE Pre-training (~11.2 it/s, ~26s / epoch)
& $PY ml/training/pretrain.py

# Step 3: Supervised Forecaster Fine-Tuning (~9.3 it/s, ~23s / epoch)
& $PY ml/training/finetune.py

# Step 4: Evaluate Model Performance
& $PY ml/evaluate.py
```
