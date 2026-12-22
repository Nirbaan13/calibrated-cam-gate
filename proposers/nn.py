"""Supervised Neural Network CAM proposer (P1: MLP with optional self-risk head for H4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from proposers.base import ScenarioFeatures, extract_scenario_features
from sim.scenarios import ConjunctionScenario


class CAMMLP(nn.Module):
    """Compact 3-layer MLP mapping 22D frame-invariant features -> (dv_rtn [3], pred_log10_pc [1])."""

    def __init__(self, in_dim: int = 22, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
        )
        self.dv_head = nn.Linear(64, 3)
        self.risk_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.dv_head(h), self.risk_head(h).squeeze(-1)


@dataclass
class SupervisedMLPProposer:
    """Runtime wrapper for P1 supervised MLP proposer."""

    model: CAMMLP
    x_mean: np.ndarray
    x_std: np.ndarray
    name: str = "P1_supervised_mlp"

    def propose_with_self_risk(
        self, scenario: ConjunctionScenario, feats: ScenarioFeatures | None = None
    ) -> tuple[np.ndarray, float]:
        """Return (dv_eci, nn_self_predicted_log10_pc)."""
        if feats is None:
            feats = extract_scenario_features(scenario)
        x_norm = (feats.x - self.x_mean) / self.x_std
        with torch.no_grad():
            xt = torch.from_numpy(x_norm.astype(np.float32)).unsqueeze(0)
            dv_rtn_t, pred_lp_t = self.model(xt)
            dv_rtn = dv_rtn_t.squeeze(0).numpy().astype(np.float64)
            pred_lp = float(pred_lp_t.item())
        dv_eci = feats.Q0_eci_to_rtn.T @ dv_rtn
        norm = float(np.linalg.norm(dv_eci))
        if norm > scenario.dv_max:
            dv_eci = dv_eci * (scenario.dv_max / norm)
        return dv_eci, pred_lp

    def propose(self, scenario: ConjunctionScenario, feats: ScenarioFeatures | None = None) -> np.ndarray:
        dv, _ = self.propose_with_self_risk(scenario, feats=feats)
        return dv

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "x_mean": self.x_mean,
                "x_std": self.x_std,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "SupervisedMLPProposer":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = CAMMLP(in_dim=len(ckpt["x_mean"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(model=model, x_mean=ckpt["x_mean"], x_std=ckpt["x_std"])


def train_supervised_mlp(
    X_train: np.ndarray,
    Y_dv_rtn: np.ndarray,
    Y_log_pc: np.ndarray,
    X_val: np.ndarray,
    Y_val_dv_rtn: np.ndarray,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[SupervisedMLPProposer, dict[str, float]]:
    """Train P1 supervised MLP on P3-labeled RTN delta-v and post-maneuver log10 Pc."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_mean = X_train.mean(axis=0).astype(np.float32)
    x_std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)

    Xn_tr = torch.from_numpy(((X_train - x_mean) / x_std).astype(np.float32))
    Yd_tr = torch.from_numpy(Y_dv_rtn.astype(np.float32))
    Yp_tr = torch.from_numpy(Y_log_pc.astype(np.float32))

    Xn_va = torch.from_numpy(((X_val - x_mean) / x_std).astype(np.float32))
    Yd_va = torch.from_numpy(Y_val_dv_rtn.astype(np.float32))

    model = CAMMLP(in_dim=X_train.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.02)

    n = len(Xn_tr)
    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            pred_dv, pred_lp = model(Xn_tr[idx])
            loss = loss_fn(pred_dv, Yd_tr[idx]) + 0.05 * loss_fn(pred_lp, Yp_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_dv, _ = model(Xn_va)
            va_loss = float(loss_fn(va_dv, Yd_va).item())
            if va_loss < best_val:
                best_val = va_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        va_dv, _ = model(Xn_va)
        mae_m_s = float(torch.mean(torch.norm(va_dv - Yd_va, dim=1)).item())

    return (
        SupervisedMLPProposer(model=model, x_mean=x_mean, x_std=x_std),
        {"best_val_huber": best_val, "val_dv_mae_m_s": mae_m_s},
    )
