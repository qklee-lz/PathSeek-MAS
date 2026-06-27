from __future__ import annotations
from typing import Iterable, Sequence
import torch
import torch.nn as nn
from torch import Tensor
from ..config import MorphologyAgentConfig, TestTimeAugConfig
from ..modules import GatedAttentionMIL, MLPHead, bag_size_feature

def _build_bottleneck(in_dim: int, proj_dims: Sequence[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for d in proj_dims:
        layers += [nn.Linear(prev, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout)]
        prev = d
    return nn.Sequential(*layers)

class MorphologyStream(nn.Module):

    def __init__(self, cfg: MorphologyAgentConfig | None=None, dropout: float | None=None) -> None:
        super().__init__()
        if cfg is None:
            cfg = MorphologyAgentConfig(dropout=dropout if dropout is not None else 0.25)
        self.cfg = cfg
        self.proj = _build_bottleneck(cfg.in_dim, cfg.proj_dims, cfg.dropout)
        self.pool = GatedAttentionMIL(cfg.proj_dims[-1], cfg.attention.attn_dim, cfg.attention.num_heads, cfg.attention.temperature)
        self._cached_attention: Tensor | None = None

    def encode_patches(self, patches: Tensor) -> Tensor:
        return self.proj(patches)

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

class MorphologyAgent(nn.Module):

    def __init__(self, dropout: float=0.25, cfg: MorphologyAgentConfig | None=None, tta: TestTimeAugConfig | None=None) -> None:
        super().__init__()
        self.cfg = cfg or MorphologyAgentConfig(dropout=dropout)
        self.stream = MorphologyStream(self.cfg)
        rep_dim = self.cfg.proj_dims[-1]
        self.head = MLPHead(rep_dim + 1, hidden=(64,), dropout=self.cfg.dropout)
        self._tta = tta

    def _augment(self, patches: Tensor) -> Tensor:
        n = patches.shape[0]
        z = torch.cat([self.stream.bag_representation(patches), torch.tensor([bag_size_feature(n)], device=patches.device)])
        return z

    def forward(self, patches: Tensor) -> Tensor:
        return self.head(self._augment(patches))

    @torch.no_grad()
    def slide_representation(self, patches: Tensor, with_attention: bool=False):
        return self.stream.bag_representation(patches, return_attention=with_attention)

    @torch.no_grad()
    def predict_proba(self, patches: Tensor) -> float:
        if self._tta is not None and self._tta.enabled:
            from ..modules import TestTimeAugmentation
            aug = TestTimeAugmentation(self._tta.repeats, self._tta.ratio, self._tta.min_patches)
            logit = aug(lambda b: self.forward(b).reshape(1), patches)
            return torch.sigmoid(logit).item()
        return torch.sigmoid(self.forward(patches)).item()

    def freeze(self) -> 'MorphologyAgent':
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

    def unfreeze(self) -> 'MorphologyAgent':
        for p in self.parameters():
            p.requires_grad_(True)
        return self.train()

    @torch.no_grad()
    def embedding_statistics(self, bags: Iterable[Tensor]) -> dict[str, float]:
        reps = torch.stack([self.stream.bag_representation(b) for b in bags])
        return {'mean_norm': reps.norm(dim=1).mean().item(), 'std_norm': reps.norm(dim=1).std().item(), 'active_units': (reps.abs().mean(0) > 0.001).float().mean().item()}

class MorphologyEnsemble(nn.Module):

    def __init__(self, agents: Sequence[MorphologyAgent]) -> None:
        super().__init__()
        self.members = nn.ModuleList(agents)

    @torch.no_grad()
    def predict_proba(self, patches: Tensor) -> float:
        return float(torch.tensor([m.predict_proba(patches) for m in self.members]).mean())

    @torch.no_grad()
    def slide_representation(self, patches: Tensor) -> Tensor:
        return torch.stack([m.stream.bag_representation(patches) for m in self.members]).mean(0)
