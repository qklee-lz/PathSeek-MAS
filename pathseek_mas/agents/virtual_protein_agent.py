from __future__ import annotations
from typing import Iterable, Sequence
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from ..constants import N_PROTEIN_CHANNELS, BAG_REP_DIM, COHORT_PREP, GIGATIME_CHANNELS, MARKER_GROUPS, INTERPRETABLE_MARKERS
from ..config import VirtualProteinAgentConfig, TestTimeAugConfig
from ..modules import GatedAttentionMIL, MLPHead, TestTimeAugmentation, bag_size_feature

def preprocess_virtual_protein(x: np.ndarray, cohort: str) -> np.ndarray:
    mode = COHORT_PREP[cohort]
    if mode == 'logit':
        a = np.clip(x, 0.001, 1 - 0.001)
        x = np.log(a / (1 - a))
    else:
        x = np.log1p(np.maximum(x, 0.0))
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-06)
    return (x - mu) / sd

def _build_encoder(in_dim: int, enc_dims: Sequence[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for d in enc_dims:
        layers += [nn.Linear(prev, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout)]
        prev = d
    return nn.Sequential(*layers)

class VirtualProteinStream(nn.Module):

    def __init__(self, cfg: VirtualProteinAgentConfig | None=None, dropout: float | None=None) -> None:
        super().__init__()
        if cfg is None:
            cfg = VirtualProteinAgentConfig(dropout=dropout if dropout is not None else 0.25)
        self.cfg = cfg
        self.encoder = _build_encoder(cfg.in_dim, cfg.enc_dims, cfg.dropout)
        self.pool = GatedAttentionMIL(cfg.enc_dims[-1], cfg.attention.attn_dim, cfg.attention.num_heads, cfg.attention.temperature)
        self._cached_attention: Tensor | None = None

    def encode_patches(self, patches: Tensor) -> Tensor:
        return self.encoder(patches)

    def bag_representation(self, patches: Tensor, return_attention: bool=False):
        h = self.encode_patches(patches)
        (z, a) = self.pool(h, return_attention=True)
        self._cached_attention = a.detach()
        return (z, a) if return_attention else z

    @property
    def last_attention(self) -> Tensor | None:
        return self._cached_attention

    def forward(self, patches: Tensor) -> Tensor:
        return self.bag_representation(patches)

class VirtualProteinAgent(nn.Module):

    def __init__(self, dropout: float=0.25, cfg: VirtualProteinAgentConfig | None=None, tta: TestTimeAugConfig | None=None) -> None:
        super().__init__()
        self.cfg = cfg or VirtualProteinAgentConfig(dropout=dropout)
        self.stream = VirtualProteinStream(self.cfg)
        rep_dim = self.cfg.enc_dims[-1]
        self.head = MLPHead(rep_dim + 1, hidden=(64,), dropout=self.cfg.dropout)
        self._tta = tta

    def _augment(self, patches: Tensor) -> Tensor:
        n = patches.shape[0]
        return torch.cat([self.stream.bag_representation(patches), torch.tensor([bag_size_feature(n)], device=patches.device)])

    def forward(self, patches: Tensor) -> Tensor:
        return self.head(self._augment(patches))

    @torch.no_grad()
    def slide_representation(self, patches: Tensor, with_attention: bool=False):
        if self._tta is not None and self._tta.enabled and (not with_attention):
            aug = TestTimeAugmentation(self._tta.repeats, self._tta.ratio, self._tta.min_patches)
            return aug(lambda b: self.stream.bag_representation(b), patches)
        return self.stream.bag_representation(patches, return_attention=with_attention)

    @torch.no_grad()
    def predict_proba(self, patches: Tensor) -> float:
        if self._tta is not None and self._tta.enabled:
            aug = TestTimeAugmentation(self._tta.repeats, self._tta.ratio, self._tta.min_patches)
            return torch.sigmoid(aug(lambda b: self.forward(b).reshape(1), patches)).item()
        return torch.sigmoid(self.forward(patches)).item()

    def freeze(self) -> 'VirtualProteinAgent':
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

    def unfreeze(self) -> 'VirtualProteinAgent':
        for p in self.parameters():
            p.requires_grad_(True)
        return self.train()

    @staticmethod
    def marker_index(marker: str) -> int:
        return GIGATIME_CHANNELS.index(marker)

    @torch.no_grad()
    def marker_group_activation(self, patches: Tensor) -> dict[str, float]:
        x = patches.detach()
        out: dict[str, float] = {}
        for (group, members) in MARKER_GROUPS.items():
            idx = [GIGATIME_CHANNELS.index(m) for m in members]
            out[group] = x[:, idx].mean().item()
        return out

    @torch.no_grad()
    def marker_panel_profile(self, patches: Tensor) -> dict[str, float]:
        x = patches.detach().mean(0)
        return {m: float(x[GIGATIME_CHANNELS.index(m)]) for m in INTERPRETABLE_MARKERS}

    @torch.no_grad()
    def embedding_statistics(self, bags: Iterable[Tensor]) -> dict[str, float]:
        reps = torch.stack([self.stream.bag_representation(b) for b in bags])
        return {'mean_norm': reps.norm(dim=1).mean().item(), 'std_norm': reps.norm(dim=1).std().item(), 'active_units': (reps.abs().mean(0) > 0.001).float().mean().item()}

class VirtualProteinEnsemble(nn.Module):

    def __init__(self, agents: Sequence[VirtualProteinAgent]) -> None:
        super().__init__()
        self.members = nn.ModuleList(agents)

    @torch.no_grad()
    def predict_proba(self, patches: Tensor) -> float:
        return float(torch.tensor([m.predict_proba(patches) for m in self.members]).mean())

    @torch.no_grad()
    def slide_representation(self, patches: Tensor) -> Tensor:
        return torch.stack([m.stream.bag_representation(patches) for m in self.members]).mean(0)
