# RA-STGNN

This repository is the open-source implementation of the paper:
**A Reconstructive and Attention-Enhanced Spatio-Temporal Graph Neural Network for Multi-Target Water Quality Prediction**.

## Overview

RA-STGNN in this codebase is implemented as:

1. A spatio-temporal forecasting backbone (`MTGNN`) for multi-step prediction.
2. An optional window autoencoder (`AE`) for joint training regularization.

The model is designed for multivariate, multi-site water quality forecasting with dynamic graph learning.

## Project Structure

- `train.py`: main training/validation/testing entry.
- `data_loader.py`: local dataset loading and mini-batch iteration.
- `GNN/model.py`: MTGNN architecture (temporal convolution + graph propagation + output head).
- `GNN/trainer.py`: training loop, losses, optimizer, optional AE coupling.
- `GNN/ae.py`: window autoencoder used in joint training mode.
- `attention_matrix.py`: attention-based adjacency learning modules.
- `tools.py`: CLI argument parsing, metrics, plotting, utilities.
- `commands.sh`: training command examples.

## Data Format

Expected input files under `data_path`:

- `train.npz`
- `val.npz`
- `test.npz`
- optional `scaler.pkl`

Each `.npz` contains:

- `x`: shape `[num_samples, window_size, num_nodes, num_features]`
- `y`: shape `[num_samples, horizon_size, num_nodes, num_features]`

Example:

- `x: [625, 96, 18, 2]`
- `y: [625, 12, 18, 2]`

Meaning:

- `window_size=96`: historical context length.
- `horizon_size=12`: future prediction length.
- `num_nodes=18`: monitoring stations.
- `num_features=2`: first channel is prediction target, others are auxiliary features.

## Tensor Flow in Training

In `train.py`, mini-batches are transformed as:

- Raw batch `x`: `[B, W, N, C]` -> model input: `[B, C, N, W]`
- Raw batch `y`: `[B, H, N, C]` -> supervision uses target channel only (`channel 0`)

### Forecasting Path (GNN)

- Input: historical window `[B, C, N, W]`
- Output: future prediction `[B, 1, N, H]`

### Joint AE Path (optional)

When `--use_ae=T`:

- Use target channel history `hist = input_x[:, 0:1, :, :]`
- Real window: `concat(hist, y_true)`
- Generated window: `concat(hist, y_pred)`
- AE reconstructs both windows and adds reconstruction losses to the total objective.

## Loss Design

- Forecast loss: masked MAE on prediction target.
- Joint mode (`use_ae=True`):
  - `L_total = L_pred + ae_beta * (L_rec_real + ae_lambda * L_rec_gen)`

Where:

- `L_rec_real`: reconstruction loss of real window.
- `L_rec_gen`: reconstruction loss of generated window.

## Installation

Create and activate your Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Training

### 1) GNN only

```bash
python train.py --model='MTGNN' --data_path="E:\DataForCode\6_LiRui\STGNNInput/[96_12_True_True]_['Holiday']/" --epoch_num=100 --repeat_exp_num=1 --cl=F --save_pred_result=T --save='E:\DataForCode\6_LiRui\STGNNOutput'
```

### 2) GNN + AE joint training

```bash
python train.py --model='MTGNN' --data_path="E:\DataForCode\6_LiRui\STGNNInput/[96_12_True_True]_['Holiday']/" --epoch_num=100 --repeat_exp_num=1 --cl=F --save_pred_result=T --use_ae=T --ae_beta=0.2 --ae_lambda=0.5 --ae_channels=32 --save='E:\DataForCode\6_LiRui\STGNNOutput'
```

## Outputs

Each run creates a timestamped folder under `--save` containing:

- `model.pth`: best checkpoint by validation loss.
- `Result.pkl`: horizon-wise MAE/MAPE/RMSE/R^2.
- `TrainLoss.pkl`, `ValidLoss.pkl`
- `ValidError.pkl`, `TestError.pkl`
- optional `y_true.npy`, `y_pred.npy` when `--save_pred_result=T`
- optional adjacency snapshots when `--save_adj=T`

## Notes

- Current implementation supports `--model=MTGNN` only.
- `scaler.pkl` is automatically loaded if present in `data_path`.
- Forecasting uses all features as input, while target supervision and AE reconstruction are performed on channel 0.
# RA-STGNN: Multi-Target Water Quality Prediction

> **This repository is the public algorithm implementation of the paper _A Reconstructive and Attention-Enhanced Spatio-Temporal Graph Neural Network for Multi-Target Water Quality Prediction_.**

This project is implemented in PyTorch and provides an end-to-end pipeline for multi-target water quality forecasting, including data loading, dynamic graph construction, spatio-temporal graph learning, training, and result export.

## 1. Task Overview

Given historical multivariate water-quality time series, the model performs multi-step forecasting on sliding windows and predicts future target values for multiple monitoring points (graph nodes).

- Input tensor: `[batch_size, window_size, node_num, feature_num]`
- Output tensor: `[batch_size, horizon_size, node_num, 1]` (main training loss is applied on the target channel)

Main training entry: `train.py`

## 2. Model Implementation Principles

The core model is implemented in `GNN/model.py`, and the training logic is in `GNN/trainer.py`.
The overall design can be summarized as:

1. Dynamic graph construction
2. Temporal convolution modeling
3. Spatial propagation on graphs
4. Reconstructive-enhanced joint optimization

### 2.1 Dynamic Graph Construction

The project supports three adjacency construction modes (`adj_method`):

- `embedding`: adaptive adjacency learned from node embeddings (`GraphConstructor`)
- `attention`: latent correlation matrix learned via GRU + self-attention (`GetAttMatrix`)
- `attention_v2`: enhanced attention-based graph learning (`GetAttMatrixV2`) with temperature scaling, Top-K sparsification, normalization, EMA smoothing, etc.

For embedding-based construction, the core form is:

\[
A = \text{ReLU}(\tanh(\alpha(M_1M_2^T - M_2M_1^T)))
\]

Optionally, Top-K filtering keeps the strongest neighbors in each row to suppress noisy edges.

### 2.2 Temporal Modeling (Dilated Inception + Gating)

Each spatio-temporal block applies multi-scale dilated temporal kernels (2, 3, 6, 7) and a gating mechanism:

\[
X_t = \tanh(W_f * X) \odot \sigma(W_g * X)
\]

Residual and multi-level skip connections improve optimization stability and long-range dependency modeling.

### 2.3 Spatial Modeling (Mix-Hop Propagation)

The spatial module uses Mix-Hop graph propagation with normalized adjacency, while preserving root information to reduce over-smoothing:

\[
H^{(k+1)} = \alpha X + (1-\alpha)\hat{A}H^{(k)}
\]

Multi-hop features are concatenated and projected to output channels in `MixHopLayer`.

### 2.4 Reconstructive Enhancement

When `use_ae=True`, training jointly optimizes a window autoencoder (`GNN/ae.py`) as a reconstruction regularizer:

- Reconstruct true windows to stabilize representation learning
- Reconstruct concatenated history + prediction windows to regularize generated trajectories

Joint objective:

\[
\mathcal{L} = \mathcal{L}_{pred} + \beta\left(\mathcal{L}_{rec\_true} + \lambda\mathcal{L}_{rec\_pred}\right)
\]

Where:
- \(\mathcal{L}_{pred}\) is masked MAE by default
- \(\beta\) and \(\lambda\) correspond to `ae_beta` and `ae_lambda`

### 2.5 Curriculum Learning

The trainer supports progressive horizon learning (`cl=True`), controlled by `cl_update_num`, so the model learns short-term forecasting first and then gradually extends to longer horizons.

## 3. Core Code Structure

- `train.py`: training loop, validation/testing, and artifact saving
- `GNN/model.py`: RA-STGNN network (dynamic graph + temporal convolution + spatial propagation)
- `GNN/trainer.py`: optimization, loss composition, and curriculum learning
- `GNN/ae.py`: window autoencoder for reconstructive enhancement
- `attention_matrix.py`: attention-based graph construction modules
- `data_loader.py`: dataset loading, batch iterator, scaler loading
- `tools.py`: CLI arguments, metrics, plotting, utility helpers

## 4. Data Format

Two input modes are supported:

1. Directory input (recommended)
   - `train.npz`, `val.npz`, `test.npz`
   - each file should at least contain `x` and `y`
2. Single-file input
   - automatically windowed into train/val/test sets via `data_maker.py`

Typical shapes:

- `x`: `[sample_num, window_size, node_num, feature_num]`
- `y`: `[sample_num, horizon_size, node_num, feature_num]`

If `scaler.pkl` exists in the dataset directory, it is automatically loaded for inverse scaling during evaluation.

## 5. Quick Start

### 5.1 Install Dependencies

```bash
pip install -r requirements.txt
```

### 5.2 Training Example

```bash
python train.py \
  --model MTGNN \
  --data_path ./Data/YourDataset \
  --epoch_num 100 \
  --batch_size 64 \
  --window_size 12 \
  --horizon_size 3 \
  --adj_method attention_v2 \
  --top_k 20 \
  --cl True \
  --use_ae True \
  --ae_beta 0.2 \
  --ae_lambda 0.5 \
  --save ./Save
```

You can also refer to `commands.sh`.

## 6. Important Hyperparameters

- `adj_method`: `embedding` / `attention` / `attention_v2`
- `top_k`: neighbors retained per row in sparse graph (`0` for dense)
- `mix_hop_depth`: graph propagation depth
- `layer_num`: number of spatio-temporal blocks
- `window_size`: historical input length
- `horizon_size`: forecasting horizon
- `cl`: enable curriculum learning
- `use_ae`: enable reconstructive enhancement

## 7. Output Artifacts

Each run creates a timestamped subfolder under the configured `save` directory. Common artifacts include:

- `model.pth`: trained model parameters
- `Parameters.json`: full run configuration snapshot
- `y_true.npy`, `y_pred.npy` (if `save_pred_result=True`)
- `AdjMatrix_*.pt/.npy` (if `save_adj=True`)

## 8. Citation

If you use this implementation in your research, please cite the target paper:

**A Reconstructive and Attention-Enhanced Spatio-Temporal Graph Neural Network for Multi-Target Water Quality Prediction**

---

For better reproducibility, you may further add:

- detailed dataset source and field descriptions
- recommended training presets for different scenarios
- unified benchmark scripts against baseline models
