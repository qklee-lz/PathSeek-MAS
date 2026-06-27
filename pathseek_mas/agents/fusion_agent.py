from __future__ import annotations
import torch
import torch.nn as nn
from torch import Tensor
from ..constants import BAG_REP_DIM
from ..config import FusionAgentConfig

class CrossModalGatedFusion(nn.Module):

    def __init__(self, dim: int=BAG_REP_DIM, dropout: float=0.25) -> None:
        super().__init__()
        self.gg = nn.Linear(dim, dim)
        self.gu = nn.Linear(dim, dim)
        self.net = nn.Sequential(nn.Linear(dim * 4 + 2, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 64), nn.GELU(), nn.Dropout(dropout / 2), nn.Linear(64, 1))

    def interaction(self, z_g: Tensor, z_u: Tensor, p_g: Tensor, p_u: Tensor) -> Tensor:
        zg_g = z_g * torch.sigmoid(self.gg(z_u))
        zu_g = z_u * torch.sigmoid(self.gu(z_g))
        return torch.cat([zg_g, zu_g, z_g - z_u, z_g * z_u, p_g, p_u], dim=-1)

    def forward(self, z_g: Tensor, z_u: Tensor, p_g: Tensor, p_u: Tensor) -> Tensor:
        return self.net(self.interaction(z_g, z_u, p_g, p_u)).squeeze(-1)

    @torch.no_grad()
    def gate_strengths(self, z_g: Tensor, z_u: Tensor) -> tuple[float, float]:
        sg = torch.sigmoid(self.gg(z_u)).mean().item()
        su = torch.sigmoid(self.gu(z_g)).mean().item()
        return (sg, su)

class FusionAgent(nn.Module):

    def __init__(self, dim: int=BAG_REP_DIM, dropout: float=0.25, modality_dropout: float=0.4, cfg: FusionAgentConfig | None=None) -> None:
        super().__init__()
        self.cfg = cfg or FusionAgentConfig(dim=dim, dropout=dropout, modality_dropout=modality_dropout)
        self.fusion = CrossModalGatedFusion(self.cfg.dim, self.cfg.dropout)
        self.modality_dropout = self.cfg.modality_dropout

    def _maybe_drop(self, z_g: Tensor, p_g: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and self.modality_dropout > 0 and (torch.rand(()) < self.modality_dropout):
            return (torch.zeros_like(z_g), torch.full_like(p_g, 0.5))
        return (z_g, p_g)

    def forward(self, z_g: Tensor, z_u: Tensor, p_g: Tensor, p_u: Tensor) -> Tensor:
        (z_g, p_g) = self._maybe_drop(z_g, p_g)
        return self.fusion(z_g, z_u, p_g, p_u)

    @torch.no_grad()
    def predict_proba(self, z_g: Tensor, z_u: Tensor, p_g: Tensor, p_u: Tensor) -> float:
        return torch.sigmoid(self.fusion(z_g, z_u, p_g, p_u)).item()

    @torch.no_grad()
    def modality_balance(self, z_g: Tensor, z_u: Tensor) -> dict[str, float]:
        (sg, su) = self.fusion.gate_strengths(z_g, z_u)
        total = sg + su + 1e-08
        return {'protein_gate': sg, 'morphology_gate': su, 'protein_share': sg / total, 'morphology_share': su / total}

    @torch.no_grad()
    def ablate_modality(self, which: str, z_g: Tensor, z_u: Tensor, p_g: Tensor, p_u: Tensor) -> float:
        if which == 'protein':
            (z_g, p_g) = (torch.zeros_like(z_g), torch.full_like(p_g, 0.5))
        elif which == 'morphology':
            (z_u, p_u) = (torch.zeros_like(z_u), torch.full_like(p_u, 0.5))
        return torch.sigmoid(self.fusion(z_g, z_u, p_g, p_u)).item()

    def freeze(self) -> 'FusionAgent':
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

class TemperatureScaler(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logit: Tensor) -> Tensor:
        return logit / torch.exp(self.log_t).clamp(0.05, 20.0)

    @torch.no_grad()
    def fit(self, logits: Tensor, labels: Tensor, steps: int=200, lr: float=0.02) -> 'TemperatureScaler':
        opt = torch.optim.LBFGS([self.log_t], lr=lr, max_iter=steps)
        bce = nn.BCEWithLogitsLoss()

        def closure():
            opt.zero_grad()
            loss = bce(self(logits), labels)
            loss.backward()
            return loss
        with torch.enable_grad():
            opt.step(closure)
        return self
