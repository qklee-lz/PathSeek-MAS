from __future__ import annotations
import math
import torch
import torch.nn as nn
from torch import Tensor

class GatedAttentionMIL(nn.Module):

    def __init__(self, dim: int=256, attn_dim: int=128, num_heads: int=1, temperature: float=1.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.temperature = temperature
        self.V = nn.Linear(dim, attn_dim)
        self.U = nn.Linear(dim, attn_dim)
        self.w = nn.Linear(attn_dim, num_heads, bias=False)

    def attention(self, h: Tensor) -> Tensor:
        gate = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))
        logits = self.w(gate).mean(dim=-1, keepdim=True)
        return torch.softmax(logits / max(self.temperature, 1e-06), dim=0)

    def forward(self, h: Tensor, return_attention: bool=False):
        a = self.attention(h)
        z = (a * h).sum(dim=0)
        return (z, a.squeeze(-1)) if return_attention else z

class ResidualMLPBlock(nn.Module):

    def __init__(self, dim: int, expansion: int=2, dropout: float=0.25) -> None:
        super().__init__()
        hidden = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(self.norm(x))

class MLPHead(nn.Module):

    def __init__(self, in_dim: int, hidden: tuple[int, ...]=(64,), dropout: float=0.25) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)

class TestTimeAugmentation:

    def __init__(self, repeats: int=8, ratio: float=0.8, min_patches: int=64) -> None:
        self.repeats = repeats
        self.ratio = ratio
        self.min_patches = min_patches

    @torch.no_grad()
    def __call__(self, fn, bag: Tensor) -> Tensor:
        n = bag.shape[0]
        k = max(self.min_patches, int(n * self.ratio))
        outs = [fn(bag)]
        if n > k:
            for _ in range(self.repeats):
                idx = torch.randperm(n, device=bag.device)[:k]
                outs.append(fn(bag[idx]))
        return torch.stack(outs).mean(dim=0)

def bag_size_feature(num_patches: int, max_patches: int=100000) -> float:
    return math.log1p(num_patches) / math.log1p(max_patches)
