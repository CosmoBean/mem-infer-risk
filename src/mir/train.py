"""Target / shadow model: a small MLP, trained normally or with DP-SGD (Opacus)."""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_EPOCHS = 40
DP_EPOCHS = 20
DP_DELTA = 1e-5  # well below 1/n for n = 5,000 training records


class MLP(nn.Module):
    def __init__(self, d: int, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X: np.ndarray, y: np.ndarray, seed: int, *, epochs: int | None = None, weight_decay: float = 0.0,
              epsilon: float | None = None, lr: float = 1e-3, batch_size: int = 128) -> nn.Module:
    torch.manual_seed(seed)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    model = MLP(X.shape[1])
    if epsilon is None:
        epochs = epochs or DEFAULT_EPOCHS
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
    else:
        from opacus import PrivacyEngine
        epochs = epochs or DP_EPOCHS
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        loader = DataLoader(TensorDataset(Xt, yt), batch_size=256, shuffle=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            engine = PrivacyEngine(accountant="rdp")
            model, opt, loader = engine.make_private_with_epsilon(
                module=model, optimizer=opt, data_loader=loader, target_epsilon=epsilon,
                target_delta=DP_DELTA, epochs=epochs, max_grad_norm=1.0)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) == 0:  # Poisson sampling can yield empty batches
                continue
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def logits(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(X)).numpy().astype(np.float64)
