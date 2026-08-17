import os
import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import flwr as fl
import torch
import numpy as np
from collections import OrderedDict
from opacus import PrivacyEngine
from ml.models.patch_tst import PatchTSTMAE
import hydra
from omegaconf import DictConfig


class LongCOVIDClient(fl.client.NumPyClient):
    def __init__(self, model, dataloader, epochs, noise_multiplier, max_grad_norm):
        self.model = model
        self.dataloader = dataloader
        self.epochs = epochs
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        self.privacy_engine = PrivacyEngine()
        self.model, self.optimizer, self.dataloader = self.privacy_engine.make_private(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.dataloader,
            noise_multiplier=self.noise_multiplier,
            max_grad_norm=self.max_grad_norm,
        )
        
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=False)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        for _ in range(self.epochs):
            for batch in self.dataloader:
                x = batch[0]
                self.optimizer.zero_grad()
                _, _, loss = self.model(x)
                loss.backward()
                self.optimizer.step()
                
        epsilon = self.privacy_engine.get_epsilon(delta=1e-5)
        print(f"Privacy budget spent: epsilon={epsilon:.2f}")
        return self.get_parameters(config={}), len(self.dataloader.dataset), {}

    def evaluate(self, parameters, config):
        return float(0.0), len(self.dataloader.dataset), {"accuracy": 0.0}

def client_fn(cid: str) -> fl.client.Client:
    model = PatchTSTMAE()
    dataset = torch.utils.data.TensorDataset(torch.randn(100, 288, 13))
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)
    return LongCOVIDClient(model, dataloader, epochs=5, noise_multiplier=1.0, max_grad_norm=1.0).to_client()

@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
    )
    
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=2,
        config=fl.server.ServerConfig(num_rounds=cfg.federated.n_rounds),
        strategy=strategy,
    )
    
    os.makedirs(cfg.finetune.checkpoint_dir, exist_ok=True)
    print("Federated simulation complete.")

if __name__ == '__main__':
    main()
