from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
from .constants import N_PROTEIN_CHANNELS, UNI_EMBED_DIM, BAG_REP_DIM

@dataclass(frozen=True)
class AttentionConfig:
    dim: int = BAG_REP_DIM
    attn_dim: int = 128
    num_heads: int = 1
    temperature: float = 1.0

@dataclass(frozen=True)
class MorphologyAgentConfig:
    in_dim: int = UNI_EMBED_DIM
    proj_dims: tuple[int, ...] = (512, BAG_REP_DIM)
    dropout: float = 0.25
    attention: AttentionConfig = field(default_factory=AttentionConfig)

@dataclass(frozen=True)
class VirtualProteinAgentConfig:
    in_dim: int = N_PROTEIN_CHANNELS
    enc_dims: tuple[int, ...] = (BAG_REP_DIM, BAG_REP_DIM)
    dropout: float = 0.25
    attention: AttentionConfig = field(default_factory=AttentionConfig)

@dataclass(frozen=True)
class FusionAgentConfig:
    dim: int = BAG_REP_DIM
    mlp_dims: tuple[int, ...] = (512, 256, 64)
    dropout: float = 0.25
    modality_dropout: float = 0.4

@dataclass(frozen=True)
class TestTimeAugConfig:
    enabled: bool = True
    repeats: int = 8
    ratio: float = 0.8
    min_patches: int = 64

@dataclass(frozen=True)
class PhaseSchedule:
    epochs: int
    lr: float
    weight_decay: float
    patience: int

@dataclass(frozen=True)
class TrainConfig:
    # Matches the manuscript (Methods, Implementation Details): AdamW + cosine annealing,
    # stream LR 5e-4, head LR 1e-3, weight decay 1e-3, up to 100 (streams) / 150 (head) epochs.
    single_modality: PhaseSchedule = PhaseSchedule(100, 0.0005, 0.001, 30)
    fusion: PhaseSchedule = PhaseSchedule(150, 0.001, 0.001, 30)
    grad_clip: float = 1.0
    seed: int = 42

@dataclass(frozen=True)
class SystemConfig:
    morphology: MorphologyAgentConfig = field(default_factory=MorphologyAgentConfig)
    virtual_protein: VirtualProteinAgentConfig = field(default_factory=VirtualProteinAgentConfig)
    fusion: FusionAgentConfig = field(default_factory=FusionAgentConfig)
    tta: TestTimeAugConfig = field(default_factory=TestTimeAugConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> 'SystemConfig':
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'SystemConfig':

        def _attn(x):
            return AttentionConfig(**x)
        morph = MorphologyAgentConfig(**{**d['morphology'], 'attention': _attn(d['morphology']['attention'])})
        prot = VirtualProteinAgentConfig(**{**d['virtual_protein'], 'attention': _attn(d['virtual_protein']['attention'])})
        fus = FusionAgentConfig(**d['fusion'])
        tta = TestTimeAugConfig(**d['tta'])
        tr = TrainConfig(single_modality=PhaseSchedule(**d['train']['single_modality']), fusion=PhaseSchedule(**d['train']['fusion']), grad_clip=d['train']['grad_clip'], seed=d['train']['seed'])
        return cls(morphology=morph, virtual_protein=prot, fusion=fus, tta=tta, train=tr)
DEFAULT_CONFIG = SystemConfig()
