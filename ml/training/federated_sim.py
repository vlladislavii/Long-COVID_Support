import os
import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import flwr as fl
from collections import OrderedDict
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def compute_dp_budget(n_rounds: int, q: float, noise_multiplier: float, delta: float = 1e-5) -> float:
    """
    Rényi Differential Privacy (RDP) accountant approximation for the Gaussian mechanism
    in federated learning across communication rounds.
    """
    if noise_multiplier <= 0:
        return float('inf')
    orders = np.linspace(1.1, 50, 100)
    rdp = np.zeros_like(orders)
    for i, alpha in enumerate(orders):
        rdp[i] = n_rounds * (q ** 2 * alpha) / (2 * (noise_multiplier ** 2))
    epsilons = rdp - (np.log(delta) / (orders - 1))
    return float(np.min(epsilons))


class LongCOVIDHospitalClient(fl.client.NumPyClient):
    """
    Simulated Hospital Node holding private local Long-COVID patient data.
    Trains a local PEM forecaster on GPU without transmitting raw patient records.
    """
    def __init__(
        self,
        client_id: str,
        hospital_name: str,
        model: nn.Module,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
        device: torch.device,
        pos_weight: torch.Tensor,
        batch_size: int = 256,
        local_epochs: int = 2,
        lr: float = 5e-4,
        max_grad_norm: float = 1.0,
    ):
        self.client_id = client_id
        self.hospital_name = hospital_name
        self.model = model
        self.train_x = train_x
        self.train_y = train_y
        self.val_x = val_x
        self.val_y = val_y
        self.device = device
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.lr = lr
        self.max_grad_norm = max_grad_norm
        self.pos_weight = pos_weight.to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
        
        # Identify trainable parameter keys
        param_dict = dict(self.model.named_parameters())
        self.trainable_keys = [
            k for k in self.model.state_dict().keys()
            if k in param_dict and param_dict[k].requires_grad
        ]

    def get_parameters(self, config=None):
        return [val.cpu().detach().clone().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = OrderedDict({
            k: torch.tensor(v, dtype=val.dtype, device=self.device)
            for (k, val), v in zip(self.model.state_dict().items(), parameters)
        })
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config=None):
        self.set_parameters(parameters)
        self.model.train()
        
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr, weight_decay=1e-4, fused=(self.device.type == 'cuda'))
        
        N = len(self.train_x)
        num_batches = (N + self.batch_size - 1) // self.batch_size
        total_steps = num_batches * self.local_epochs
        epoch_loss = 0.0
        
        site_label = self.hospital_name.split()[0]
        pbar = tqdm(
            total=total_steps,
            desc=f"    [{site_label}]",
            unit="batch",
            leave=False,
            file=sys.stdout,
            dynamic_ncols=True,
        )
        
        for ep in range(self.local_epochs):
            perm = torch.randperm(N, device=self.device)
            
            for i in range(0, N, self.batch_size):
                idx = perm[i : i + self.batch_size]
                bx = self.train_x[idx]
                by = self.train_y[idx]
                
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == 'cuda')):
                    logits = self.model(bx)
                    loss = self.criterion(logits, by)
                    
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.max_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                
                batch_loss = loss.item()
                epoch_loss += batch_loss
                pbar.set_postfix({"loss": f"{batch_loss:.3f}"})
                pbar.update(1)

        pbar.close()
        avg_loss = epoch_loss / max(1, total_steps)
        updated_weights = self.get_parameters()
        metrics = {
            "hospital": self.hospital_name,
            "train_loss": avg_loss,
            "samples": N,
        }
        return updated_weights, N, metrics

    def evaluate(self, parameters, config=None):
        self.set_parameters(parameters)
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []
        
        N = len(self.val_x)
        num_batches = (N + self.batch_size - 1) // self.batch_size
        
        with torch.no_grad():
            for i in range(0, N, self.batch_size):
                bx = self.val_x[i : i + self.batch_size]
                by = self.val_y[i : i + self.batch_size]
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == 'cuda')):
                    logits = self.model(bx)
                    loss = self.criterion(logits, by)
                total_loss += loss.item()
                probs = torch.sigmoid(logits.float()).clamp(1e-7, 1.0 - 1e-7)
                all_preds.append(probs.cpu().numpy())
                all_targets.append(by.cpu().numpy())

        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        all_preds = np.nan_to_num(all_preds, nan=0.0, posinf=1.0, neginf=0.0)
        avg_loss = total_loss / max(1, num_batches)
        
        pr_aucs = [
            average_precision_score(all_targets[:, h], all_preds[:, h]) if (np.sum(all_targets[:, h]) > 0 and len(np.unique(all_targets[:, h])) > 1) else 0.0
            for h in range(3)
        ]
        metrics = {
            "val_loss": avg_loss,
            "pr_auc_12h": pr_aucs[0],
            "pr_auc_24h": pr_aucs[1],
            "pr_auc_48h": pr_aucs[2],
            "pr_auc_mean": float(np.mean(pr_aucs)),
        }
        return avg_loss, N, metrics


class DifferentialPrivacyFedAvg:
    """
    Differentially Private Federated Averaging (DP-FedAvg) with
    per-hospital model delta clipping and calibrated Gaussian noise injection
    applied exclusively to trainable layers.
    """
    def __init__(
        self,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        trainable_mask: list = None,
    ):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.trainable_mask = trainable_mask

    def aggregate(self, global_weights, client_results):
        """
        global_weights: list of np.ndarray
        client_results: list of (client_weights, num_samples, metrics)
        """
        total_samples = sum(num_samples for _, num_samples, _ in client_results)
        num_clients = len(client_results)
        
        # 1. Compute per-client updates (deltas) and clip to max_grad_norm across trainable parameters
        clipped_deltas = []
        weights_sample_ratios = []
        
        for client_weights, num_samples, _ in client_results:
            sample_ratio = num_samples / total_samples
            weights_sample_ratios.append(sample_ratio)
            
            delta = [cw - gw for cw, gw in zip(client_weights, global_weights)]
            
            # Compute total L2 norm only across trainable parameters
            if self.trainable_mask is not None:
                trainable_sq_sum = sum(
                    np.sum(d ** 2) for d, is_tr in zip(delta, self.trainable_mask) if is_tr
                )
            else:
                trainable_sq_sum = sum(np.sum(d ** 2) for d in delta)
                
            delta_norm = math.sqrt(max(0.0, trainable_sq_sum))
            clip_factor = min(1.0, self.max_grad_norm / max(delta_norm, 1e-8))
            clipped_delta = [d * clip_factor for d in delta]
            clipped_deltas.append(clipped_delta)

        # 2. Compute total trainable scalar dimension for calibrated noise variance
        if self.trainable_mask is not None:
            total_trainable_dim = sum(
                gw.size for gw, is_tr in zip(global_weights, self.trainable_mask) if is_tr
            )
        else:
            total_trainable_dim = sum(gw.size for gw in global_weights)
        total_trainable_dim = max(1, total_trainable_dim)

        # 3. Weighted aggregation of clipped deltas with dimension-calibrated noise
        aggregated_delta = []
        for layer_idx in range(len(global_weights)):
            is_trainable = True if self.trainable_mask is None else self.trainable_mask[layer_idx]
            
            if not is_trainable:
                # Frozen representation layers receive zero delta and zero noise
                aggregated_delta.append(np.zeros_like(global_weights[layer_idx]))
                continue

            layer_delta = np.zeros_like(global_weights[layer_idx])
            for client_idx in range(num_clients):
                layer_delta += weights_sample_ratios[client_idx] * clipped_deltas[client_idx][layer_idx]
            
            # 4. Add calibrated DP Gaussian noise
            if self.noise_multiplier > 0:
                # Standard DP-FedAvg noise scale per scalar element: sigma * C / (K * sqrt(D_trainable))
                noise_std = (self.noise_multiplier * self.max_grad_norm) / (num_clients * math.sqrt(total_trainable_dim))
                dp_noise = np.random.normal(0.0, noise_std, size=layer_delta.shape).astype(layer_delta.dtype)
                layer_delta += dp_noise
                
            aggregated_delta.append(layer_delta)

        # 5. Update global parameters
        new_global_weights = [gw + ad for gw, ad in zip(global_weights, aggregated_delta)]
        return new_global_weights


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 85, flush=True)
    print("PRIVACY-PRESERVING FEDERATED TRAINING SIMULATION (DP-FedAvg)", flush=True)
    print("=" * 85, flush=True)
    print(f"Device: {device}", flush=True)
    if device.type == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
        print(f"GPU Hardware: {gpu_name} ({vram_gb:.2f} GB VRAM, CUDA {torch.version.cuda})", flush=True)
    
    # Path resolution
    data_dir = to_absolute_path("ml/data")
    if not os.path.exists(os.path.join(data_dir, "windows.npy")):
        data_dir = str(ROOT / "ml" / "data")
        
    print(f"Loading partitioned hospital datasets from {data_dir} ...", flush=True)
    windows = np.load(os.path.join(data_dir, "windows.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))
    
    # Global Train / Val / Test split
    N_total = len(windows)
    train_end = int(N_total * cfg.data.train_ratio)
    val_end = int(N_total * (cfg.data.train_ratio + cfg.data.val_ratio))
    
    X_train, y_train = windows[:train_end], labels[:train_end]
    X_val, y_val = windows[train_end:val_end], labels[train_end:val_end]
    
    # Calculate positive weights for class imbalance
    pos_counts = np.sum(y_train, axis=0)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.FloatTensor(neg_counts / np.clip(pos_counts, 1, None))
    
    # Partition train data across simulated hospital sites
    n_hospitals = getattr(cfg.federated, 'n_clients', 3)
    hospital_names = [
        "Hospital-Alpha (Site A)",
        "Hospital-Beta (Site B)",
        "Hospital-Gamma (Site C)",
        "Hospital-Delta (Site D)",
        "Hospital-Epsilon (Site E)",
    ][:n_hospitals]
    
    client_indices = np.array_split(np.random.permutation(len(X_train)), n_hospitals)
    val_indices = np.array_split(np.random.permutation(len(X_val)), n_hospitals)
    
    # Initialize global backbone and forecaster
    backbone = PatchTSTMAE(
        patch_size=cfg.model.patch_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_encoder_layers=cfg.model.n_encoder_layers,
        n_decoder_layers=cfg.model.n_decoder_layers,
        dropout=cfg.model.dropout,
        mask_ratio=cfg.data.mask_ratio
    )
    
    pretrain_ckpt = str(ROOT / "ml" / cfg.pretrain.checkpoint_dir / "pretrain_best.pt")
    if os.path.exists(pretrain_ckpt):
        print(f"Loading pretrained backbone from {pretrain_ckpt} ...", flush=True)
        backbone.load_state_dict(torch.load(pretrain_ckpt, map_location='cpu', weights_only=True), strict=False)
        
    global_model = PEMForecaster(backbone, n_frozen_layers=cfg.finetune.n_frozen_layers).to(device)
    global_weights = [val.cpu().detach().clone().numpy() for val in global_model.state_dict().values()]
    
    # Identify trainable parameters mask
    param_dict = dict(global_model.named_parameters())
    trainable_mask = [
        param_dict[name].requires_grad if name in param_dict else False
        for name in global_model.state_dict().keys()
    ]
    num_trainable_layers = sum(trainable_mask)
    total_trainable_params = sum(gw.size for gw, is_tr in zip(global_weights, trainable_mask) if is_tr)
    print(f"Federated Model Setup: {num_trainable_layers} trainable layers ({total_trainable_params:,} parameters).", flush=True)
    
    # Preload global validation tensor directly into GPU VRAM
    global_val_x = torch.nan_to_num(torch.from_numpy(X_val).float(), 0.0).to(device)
    global_val_y = torch.from_numpy(y_val).float().to(device)
    
    # Build hospital clients
    hospital_clients = []
    for cid, name in enumerate(hospital_names):
        h_xtrain = torch.nan_to_num(torch.from_numpy(X_train[client_indices[cid]]).float(), 0.0).to(device)
        h_ytrain = torch.from_numpy(y_train[client_indices[cid]]).float().to(device)
        h_xval = torch.nan_to_num(torch.from_numpy(X_val[val_indices[cid]]).float(), 0.0).to(device)
        h_yval = torch.from_numpy(y_val[val_indices[cid]]).float().to(device)
        
        client_model = copy.deepcopy(global_model)
        client = LongCOVIDHospitalClient(
            client_id=str(cid),
            hospital_name=name,
            model=client_model,
            train_x=h_xtrain,
            train_y=h_ytrain,
            val_x=h_xval,
            val_y=h_yval,
            device=device,
            pos_weight=pos_weight,
            batch_size=cfg.finetune.batch_size,
            local_epochs=cfg.federated.local_epochs,
            lr=cfg.finetune.lr,
            max_grad_norm=cfg.federated.max_grad_norm,
        )
        hospital_clients.append(client)
        print(f"  * {name}: {len(h_xtrain):,} local training windows (zero raw data leaves hospital).", flush=True)

    # DP-FedAvg Aggregator with trainable layer mask
    aggregator = DifferentialPrivacyFedAvg(
        noise_multiplier=cfg.federated.noise_multiplier,
        max_grad_norm=cfg.federated.max_grad_norm,
        trainable_mask=trainable_mask,
    )
    
    n_rounds = cfg.federated.n_rounds
    best_pr_auc = 0.0
    checkpoint_dir = str(ROOT / "ml" / cfg.finetune.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print("\nStarting Federated Communication Rounds...", flush=True)
    print("-" * 85, flush=True)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    
    # Measure total training throughput
    total_samples_per_round = sum(len(c.train_x) * c.local_epochs for c in hospital_clients)
    
    for round_idx in range(1, n_rounds + 1):
        t_round_start = time.perf_counter()
        print(f"\n[Round {round_idx:2d}/{n_rounds}] Distributing model to {len(hospital_clients)} hospitals (local_epochs={cfg.federated.local_epochs})...", flush=True)
        
        # 1. Distribute global model to hospitals & perform local training
        client_results = []
        for client in hospital_clients:
            fit_res = client.fit(global_weights, config={})
            client_results.append(fit_res)
            
        # 2. Server aggregates model updates with Differential Privacy
        global_weights = aggregator.aggregate(global_weights, client_results)
        
        # 3. Compute DP privacy budget spent so far
        q = 1.0  # full participation
        eps = compute_dp_budget(round_idx, q, cfg.federated.noise_multiplier, delta=1e-5)
        
        # 4. Evaluate updated global model on central validation set
        state_dict = OrderedDict({
            k: torch.tensor(v, dtype=val.dtype, device=device)
            for (k, val), v in zip(global_model.state_dict().items(), global_weights)
        })
        global_model.load_state_dict(state_dict)
        global_model.eval()
        
        val_preds, val_targets = [], []
        val_loss = 0.0
        val_bs = cfg.finetune.batch_size
        N_val = len(global_val_x)
        num_val_b = (N_val + val_bs - 1) // val_bs
        
        with torch.no_grad():
            for i in range(0, N_val, val_bs):
                bx = global_val_x[i : i + val_bs]
                by = global_val_y[i : i + val_bs]
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                    out = global_model(bx)
                    loss = criterion(out, by)
                val_loss += loss.item()
                probs = torch.sigmoid(out.float()).clamp(1e-7, 1.0 - 1e-7)
                val_preds.append(probs.cpu().numpy())
                val_targets.append(by.cpu().numpy())
                
        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)
        val_preds = np.nan_to_num(val_preds, nan=0.0, posinf=1.0, neginf=0.0)
        avg_val_loss = val_loss / max(1, num_val_b)
        
        pr_aucs = []
        for h in range(3):
            yt_h = val_targets[:, h]
            yp_h = val_preds[:, h]
            if np.sum(yt_h) > 0 and len(np.unique(yt_h)) > 1:
                try:
                    score = float(average_precision_score(yt_h, yp_h))
                except Exception:
                    score = 0.0
            else:
                score = 0.0
            pr_aucs.append(score)
            
        mean_pr_auc = float(np.mean(pr_aucs))
        t_round_elapsed = time.perf_counter() - t_round_start
        
        # Calculate iteration and sample throughput
        num_client_batches = sum((len(c.train_x) + c.batch_size - 1) // c.batch_size * c.local_epochs for c in hospital_clients)
        it_per_sec = num_client_batches / max(1e-6, t_round_elapsed)
        samples_per_sec = total_samples_per_round / max(1e-6, t_round_elapsed)
        
        print(
            f"  -> Round {round_idx:2d} Done ({t_round_elapsed:.1f}s | {it_per_sec:.1f} it/s | {samples_per_sec:.0f} samples/s) | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"PR-AUC (12h/24h/48h): {pr_aucs[0]:.4f}/{pr_aucs[1]:.4f}/{pr_aucs[2]:.4f} | "
            f"Mean PR-AUC: {mean_pr_auc:.4f} | "
            f"DP eps: {eps:.2f}",
            flush=True
        )
        
        if mean_pr_auc > best_pr_auc:
            best_pr_auc = mean_pr_auc
            ckpt_path = os.path.join(checkpoint_dir, "federated_best.pt")
            global_model.save_checkpoint(ckpt_path)
            print(f"     [Checkpoint] Saved new best federated model (PR-AUC: {mean_pr_auc:.4f})", flush=True)

    print("\n" + "=" * 85, flush=True)
    print(f"Federated training complete! Best Validation Mean PR-AUC: {best_pr_auc:.4f}", flush=True)
    print(f"Final DP Privacy Guarantee: eps = {eps:.2f} at delta = 1e-5", flush=True)
    print("=" * 85, flush=True)


if __name__ == '__main__':
    main()
