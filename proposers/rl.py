"""Reinforcement Learning CAM proposer (P2: PPO / CMDP Lagrangian policy)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from evaluators.encounter_plane import pc_2d_fast, safe_log10_pc
from proposers.base import ScenarioFeatures, extract_scenario_features
from sim.scenarios import ConjunctionScenario


class PPOPolicyNet(nn.Module):
    """Continuous-action Gaussian policy + value head for single-burn impulsive CAM CMDP."""

    def __init__(self, in_dim: int = 22, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, 3)
        self.log_std = nn.Parameter(torch.full((3,), -2.0))
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        # Scale mean to reasonable CAM range via tanh
        mean = 0.5 * torch.tanh(self.mean_head(h))
        std = torch.exp(torch.clamp(self.log_std, -4.0, 0.0)).expand_as(mean)
        val = self.value_head(h).squeeze(-1)
        return mean, std, val


@dataclass
class PPOProposer:
    """Runtime wrapper for P2 PPO / CMDP proposer."""

    net: PPOPolicyNet
    x_mean: np.ndarray
    x_std: np.ndarray
    name: str = "P2_ppo_cmdp"

    def propose(self, scenario: ConjunctionScenario, feats: ScenarioFeatures | None = None) -> np.ndarray:
        if feats is None:
            feats = extract_scenario_features(scenario)
        x_norm = (feats.x - self.x_mean) / self.x_std
        with torch.no_grad():
            xt = torch.from_numpy(x_norm.astype(np.float32)).unsqueeze(0)
            mean, _, _ = self.net(xt)
            dv_rtn = mean.squeeze(0).numpy().astype(np.float64)
        dv_eci = feats.Q0_eci_to_rtn.T @ dv_rtn
        norm = float(np.linalg.norm(dv_eci))
        if norm > scenario.dv_max:
            dv_eci = dv_eci * (scenario.dv_max / norm)
        return dv_eci

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": self.net.state_dict(), "x_mean": self.x_mean, "x_std": self.x_std},
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "PPOProposer":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = PPOPolicyNet(in_dim=len(ckpt["x_mean"]))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return cls(net=net, x_mean=ckpt["x_mean"], x_std=ckpt["x_std"])


def train_ppo_cmdp(
    X_train: np.ndarray,
    b0_arr: np.ndarray,
    cov_arr: np.ndarray,
    B_sens_arr: np.ndarray,
    hbr_arr: np.ndarray,
    target_log10_pc: float = -4.5,
    updates: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    risk_penalty: float = 2.0,
    seed: int = 42,
) -> tuple[PPOProposer, dict[str, float]]:
    """Train P2 PPO/CMDP proposer directly on linearized B-plane 2D Pc rewards."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_mean = X_train.mean(axis=0).astype(np.float32)
    x_std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)
    Xn = ((X_train - x_mean) / x_std).astype(np.float32)

    net = PPOPolicyNet(in_dim=X_train.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    n = len(Xn)
    last_mean_reward = 0.0
    last_safe_rate = 0.0

    for _ in range(updates):
        idx = rng.integers(0, n, size=batch_size)
        xb = torch.from_numpy(Xn[idx])

        with torch.no_grad():
            mean, std, val = net(xb)
            dist = torch.distributions.Normal(mean, std)
            act = dist.sample()
            logp_old = dist.log_prob(act).sum(dim=-1)

        act_np = act.numpy().astype(np.float64)
        rewards = np.empty(batch_size, dtype=np.float32)
        safe_hits = 0
        for j, si in enumerate(idx):
            dv_rtn = act_np[j]
            mu_new = b0_arr[si] + B_sens_arr[si] @ dv_rtn
            lp = safe_log10_pc(pc_2d_fast(mu_new, cov_arr[si], float(hbr_arr[si])))
            excess = max(0.0, lp - target_log10_pc)
            if excess == 0.0:
                safe_hits += 1
            dv_mag = float(np.linalg.norm(dv_rtn))
            # CMDP Lagrangian reward: minimize fuel + penalize Pc violation
            rewards[j] = -(dv_mag * 2.0) - risk_penalty * excess

        last_mean_reward = float(np.mean(rewards))
        last_safe_rate = safe_hits / batch_size

        rew_t = torch.from_numpy(rewards)
        adv = rew_t - val
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        # 3 PPO epochs per batch
        for _ in range(3):
            mean_n, std_n, val_n = net(xb)
            dist_n = torch.distributions.Normal(mean_n, std_n)
            logp_n = dist_n.log_prob(act).sum(dim=-1)
            ratio = torch.exp(logp_n - logp_old)
            clip_obj = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
            v_loss = 0.5 * torch.mean((val_n - rew_t) ** 2)
            ent = dist_n.entropy().sum(dim=-1).mean()
            loss = -clip_obj.mean() + 0.5 * v_loss - 0.005 * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    net.eval()
    return (
        PPOProposer(net=net, x_mean=x_mean, x_std=x_std),
        {"final_mean_reward": last_mean_reward, "final_surrogate_safe_rate": last_safe_rate},
    )
