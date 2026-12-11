"""Small multilayer perceptron as the neural-network PD benchmark (PyTorch, CPU).

The network sees the same inputs as the linear model: winsorised, median-imputed and
standardised numerics with missing-value indicators, and one-hot categoricals. It is
trained on the training split and stopped on the validation split's log loss.

A network's result depends on its random start, so the benchmark is the average
probability of several networks that differ only in their seed; the spread between the
seeds is reported next to it.

PyTorch is an optional dependency (``pip install -e ".[nn]"``). Nothing else in the
package imports this module.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn

from creditiq.features.build_features import FeatureSpec, make_preprocessor

# Fixed thread count: the same machine then reproduces the same weights for a seed.
TORCH_THREADS = 4


def build_network(n_inputs: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_inputs
    for h in hidden:
        layers += [nn.Linear(width, int(h)), nn.ReLU(), nn.Dropout(float(dropout))]
        width = int(h)
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def _train_one(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    mcfg: Mapping[str, Any],
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    net = build_network(X_tr.shape[1], mcfg["hidden"], mcfg["dropout"])
    base_rate = float(y_tr.mean())
    with torch.no_grad():  # start at the portfolio default rate instead of 50%
        net[-1].bias.fill_(float(np.log(base_rate / (1.0 - base_rate))))
    optimiser = torch.optim.Adam(
        net.parameters(), lr=float(mcfg["learning_rate"]), weight_decay=float(mcfg["weight_decay"])
    )
    loss_fn = nn.BCEWithLogitsLoss()
    batch = int(mcfg["batch_size"])
    best_loss, best_epoch, best_state = float("inf"), 0, None
    epochs_run = 0
    for epoch in range(1, int(mcfg["max_epochs"]) + 1):
        epochs_run = epoch
        net.train()
        order = torch.randperm(X_tr.shape[0], generator=shuffle)
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            optimiser.zero_grad()
            loss = loss_fn(net(X_tr[idx]).squeeze(1), y_tr[idx])
            loss.backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(X_va).squeeze(1), y_va))
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= int(mcfg["patience"]):
            break
    assert best_state is not None
    return best_state, {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "val_log_loss": best_loss,
    }


@dataclass
class MLPEnsemble:
    """Average of networks that differ only in their random seed."""

    preprocessor: Pipeline
    states: list[dict[str, torch.Tensor]]
    hidden: tuple[int, ...]
    dropout: float
    n_inputs: int
    history: pd.DataFrame
    fit_seconds: float = 0.0

    def _tensor(self, df: pd.DataFrame) -> torch.Tensor:
        X = self.preprocessor.transform(df).to_numpy(dtype="float32")
        return torch.from_numpy(np.ascontiguousarray(X))

    def predict_each(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of default from every network, one column per seed."""
        torch.set_num_threads(TORCH_THREADS)
        X = self._tensor(df)
        out = np.empty((X.shape[0], len(self.states)), dtype="float64")
        for j, state in enumerate(self.states):
            net = build_network(self.n_inputs, self.hidden, self.dropout)
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                out[:, j] = torch.sigmoid(net(X).squeeze(1)).double().numpy()
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of default (mean over the seeds)."""
        return self.predict_each(df).mean(axis=1)


def fit_mlp(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    target: str,
    spec: FeatureSpec,
    mcfg: Mapping[str, Any],
    seed: int,
    clip_quantiles: Sequence[float] = (0.005, 0.995),
) -> MLPEnsemble:
    """Fit ``n_seeds`` networks on the training split, each stopped on validation."""
    t0 = time.perf_counter()
    torch.set_num_threads(TORCH_THREADS)
    pre = make_preprocessor("linear", spec, {"clip_quantiles": list(clip_quantiles)})
    X_tr = torch.from_numpy(np.ascontiguousarray(pre.fit_transform(train).to_numpy("float32")))
    X_va = torch.from_numpy(np.ascontiguousarray(pre.transform(valid).to_numpy("float32")))
    y_tr = torch.from_numpy(train[target].to_numpy(dtype="float32"))
    y_va = torch.from_numpy(valid[target].to_numpy(dtype="float32"))
    states, rows = [], []
    for i in range(int(mcfg["n_seeds"])):
        state, info = _train_one(X_tr, y_tr, X_va, y_va, mcfg, seed + i)
        states.append(state)
        rows.append(info)
    return MLPEnsemble(
        preprocessor=pre,
        states=states,
        hidden=tuple(int(h) for h in mcfg["hidden"]),
        dropout=float(mcfg["dropout"]),
        n_inputs=int(X_tr.shape[1]),
        history=pd.DataFrame(rows),
        fit_seconds=time.perf_counter() - t0,
    )


__all__ = ["TORCH_THREADS", "MLPEnsemble", "build_network", "fit_mlp"]
