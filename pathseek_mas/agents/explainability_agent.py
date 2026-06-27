from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import torch
from torch import Tensor
from ..constants import GIGATIME_CHANNELS, INTERPRETABLE_MARKERS
from ..agents.morphology_agent import MorphologyAgent
from ..agents.virtual_protein_agent import VirtualProteinAgent
from ..agents.fusion_agent import FusionAgent

@dataclass
class Explanation:
    morphology_attention: np.ndarray
    virtual_protein_attention: np.ndarray
    marker_contribution: dict[str, float]
    score: float

class ExplainabilityAgent:

    def __init__(self, morphology: MorphologyAgent, virtual_protein: VirtualProteinAgent, fusion: FusionAgent) -> None:
        self.morphology = morphology.eval()
        self.virtual_protein = virtual_protein.eval()
        self.fusion = fusion.eval()

    @torch.no_grad()
    def spatial_attention(self, protein_bag: Tensor, morph_bag: Tensor) -> tuple[np.ndarray, np.ndarray]:
        (_, a_g) = self.virtual_protein.stream.bag_representation(protein_bag, return_attention=True)
        (_, a_u) = self.morphology.stream.bag_representation(morph_bag, return_attention=True)
        return (a_g.cpu().numpy(), a_u.cpu().numpy())

    def marker_contribution(self, protein_bag: Tensor, morph_bag: Tensor) -> dict[str, float]:
        protein_bag = protein_bag.clone().requires_grad_(True)
        (z_g, _) = self.virtual_protein.stream.bag_representation(protein_bag, return_attention=True)
        z_u = self.morphology.stream.bag_representation(morph_bag)
        p_g = torch.sigmoid(self.virtual_protein(protein_bag.detach())).reshape(1)
        p_u = torch.sigmoid(self.morphology(morph_bag)).reshape(1)
        logit = self.fusion.fusion(z_g, z_u, p_g, p_u)
        (grad,) = torch.autograd.grad(logit, protein_bag)
        saliency = (grad * protein_bag).detach().mean(dim=0).cpu().numpy()
        chan = {c: float(saliency[i]) for (i, c) in enumerate(GIGATIME_CHANNELS)}
        return {m: chan[m] for m in INTERPRETABLE_MARKERS}

    @staticmethod
    def virtual_mif_map(protein_bag: Tensor, coords: np.ndarray, marker: str) -> np.ndarray:
        idx = GIGATIME_CHANNELS.index(marker)
        values = protein_bag[:, idx].detach().cpu().numpy()
        return np.column_stack([coords, values])

    def explain(self, protein_bag: Tensor, morph_bag: Tensor) -> Explanation:
        (a_g, a_u) = self.spatial_attention(protein_bag, morph_bag)
        contrib = self.marker_contribution(protein_bag, morph_bag)
        with torch.no_grad():
            z_g = self.virtual_protein.stream.bag_representation(protein_bag)
            z_u = self.morphology.stream.bag_representation(morph_bag)
            p_g = torch.sigmoid(self.virtual_protein(protein_bag)).reshape(1)
            p_u = torch.sigmoid(self.morphology(morph_bag)).reshape(1)
            score = self.fusion.predict_proba(z_g, z_u, p_g, p_u)
        return Explanation(a_u, a_g, contrib, score)
