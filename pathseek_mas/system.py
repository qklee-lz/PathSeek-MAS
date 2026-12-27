from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
from .agents.morphology_agent import MorphologyAgent
from .agents.virtual_protein_agent import VirtualProteinAgent
from .agents.fusion_agent import FusionAgent
from .agents.explainability_agent import ExplainabilityAgent, Explanation

@dataclass
class SlideBag:
    protein: Tensor
    morphology: Tensor

@dataclass
class Prediction:
    score: float
    label: str
    explanation: Explanation | None = None

class PathSeekMAS(torch.nn.Module):

    def __init__(self, dropout: float=0.25, modality_dropout: float=0.4) -> None:
        super().__init__()
        self.morphology_agent = MorphologyAgent(dropout)
        self.virtual_protein_agent = VirtualProteinAgent(dropout)
        self.fusion_agent = FusionAgent(dropout=dropout, modality_dropout=modality_dropout)

    def forward(self, bag: SlideBag) -> Tensor:
        (z_g, _) = self.virtual_protein_agent.stream.bag_representation(bag.protein, return_attention=True)
        z_u = self.morphology_agent.stream.bag_representation(bag.morphology)
        p_g = torch.sigmoid(self.virtual_protein_agent(bag.protein)).reshape(1)
        p_u = torch.sigmoid(self.morphology_agent(bag.morphology)).reshape(1)
        return self.fusion_agent(z_g, z_u, p_g, p_u)

    def predict(self, bag: SlideBag, explain: bool=False, threshold: float=0.5) -> Prediction:
        with torch.no_grad():
            score = torch.sigmoid(self.forward(bag)).item()
        label = 'Sensitive' if score >= threshold else 'Resistant'
        exp = None
        if explain:
            with torch.enable_grad():
                agent = ExplainabilityAgent(self.morphology_agent, self.virtual_protein_agent, self.fusion_agent)
                exp = agent.explain(bag.protein, bag.morphology)
        return Prediction(score=score, label=label, explanation=exp)

    @staticmethod
    def _remap(state: dict, rules: tuple[tuple[str, str], ...]) -> dict:
        out: dict = {}
        for (k, v) in state.items():
            nk = k
            for (old, new) in rules:
                if nk.startswith(old):
                    nk = new + nk[len(old):]
                    break
            out[nk] = v
        return out

    def load_release_checkpoint(self, path: str, map_location: str='cpu') -> 'PathSeekMAS':
        ck = torch.load(path, map_location=map_location)
        gt = self._remap(ck['gt_stream'], (('stream.', ''), ('feat.', 'encoder.'), ('V.', 'pool.V.'), ('U.', 'pool.U.'), ('w.', 'pool.w.')))
        uni = self._remap(ck['uni_stream'], (('stream.', ''), ('V.', 'pool.V.'), ('U.', 'pool.U.'), ('w.', 'pool.w.')))
        head = self._remap(ck['head'], (('fusion.', ''),))
        self.virtual_protein_agent.stream.load_state_dict(gt, strict=False)
        self.morphology_agent.stream.load_state_dict(uni, strict=False)
        self.fusion_agent.fusion.load_state_dict(head, strict=False)
        return self.eval()
