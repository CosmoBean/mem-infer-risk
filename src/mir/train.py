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
              epsilon: float | None = None, lr: float = 1e-3, batch_size: int = 128,
              flags: np.ndarray | None = None, clip_norm: float | None = None,
              smooth: float = 0.0) -> nn.Module:
    """`flags` marks training records that get record-targeted protection:
    `clip_norm` caps each flagged record's gradient norm (no noise), and `smooth` moves a
    flagged record's target from y to y(1 - smooth) + smooth/2."""
    torch.manual_seed(seed)
    yf = y.astype(np.float32)
    if flags is not None and smooth > 0:
        yf = np.where(flags, yf * (1 - smooth) + smooth / 2, yf).astype(np.float32)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(yf)
    model = MLP(X.shape[1])
    if flags is not None and clip_norm is not None and epsilon is None:
        return _train_clipped(model, Xt, yt, torch.from_numpy(flags.astype(bool)), seed, epochs or DEFAULT_EPOCHS,
                              weight_decay, lr, batch_size, clip_norm)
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


def _train_clipped(model, Xt, yt, ft, seed, epochs, weight_decay, lr, batch_size, clip_norm):
    """Adam on the mean loss, except that each flagged record's gradient is computed per
    sample and rescaled to norm <= clip_norm before it joins the batch gradient."""
    from torch.func import functional_call, grad, vmap

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(Xt, yt, ft), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    names = [n for n, _ in model.named_parameters()]

    def one(p, x, t):
        return bce(functional_call(model, p, (x[None],)), t[None])

    per_sample = vmap(grad(one), in_dims=(None, 0, 0))
    model.train()
    for _ in range(epochs):
        for xb, yb, fb in loader:
            B = len(xb)
            opt.zero_grad()
            if (~fb).any():
                (bce(model(xb[~fb]), yb[~fb]) / B).backward()
            if fb.any():
                p = {n: t.detach() for n, t in model.named_parameters()}
                g = per_sample(p, xb[fb], yb[fb])
                norm = torch.sqrt(sum(g[n].flatten(1).pow(2).sum(1) for n in names))
                scale = torch.clamp(clip_norm / (norm + 1e-12), max=1.0)
                for n, t in model.named_parameters():
                    contrib = (g[n] * scale.view(-1, *[1] * (g[n].dim() - 1))).sum(0) / B
                    t.grad = contrib if t.grad is None else t.grad + contrib
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def logits(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(X)).numpy().astype(np.float64)
