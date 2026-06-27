from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import numpy as np
import torch
from torch import Tensor
from .constants import GIGATIME_CHANNELS, COHORT_PREP

@dataclass
class Patch:
    image: np.ndarray
    row: int
    col: int

def _otsu_tissue_mask(thumbnail: np.ndarray) -> np.ndarray:
    gray = thumbnail.mean(axis=2)
    inv = 255.0 - gray
    (hist, _) = np.histogram(inv, bins=256, range=(0, 255))
    total = inv.size
    sum_all = np.dot(np.arange(256), hist)
    w_b = s_b = 0.0
    (best_t, best_var) = (0, -1.0)
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        s_b += t * hist[t]
        m_b = s_b / w_b
        m_f = (sum_all - s_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            (best_var, best_t) = (var, t)
    return inv > best_t

def iter_tissue_patches(slide_path: str | Path, patch_size: int=256, tissue_threshold: float=0.25, level: int=0) -> list[Patch]:
    try:
        import openslide
    except ImportError as exc:
        raise ImportError('openslide-python is required for WSI tiling') from exc
    slide = openslide.OpenSlide(str(slide_path))
    (w, h) = slide.level_dimensions[level]
    thumb = np.asarray(slide.get_thumbnail((w // patch_size, h // patch_size)).convert('RGB'))
    mask = _otsu_tissue_mask(thumb)
    patches: list[Patch] = []
    for r in range(h // patch_size):
        for c in range(w // patch_size):
            (mr, mc) = (min(r, mask.shape[0] - 1), min(c, mask.shape[1] - 1))
            if not mask[mr, mc]:
                continue
            tile = slide.read_region((c * patch_size, r * patch_size), level, (patch_size, patch_size)).convert('RGB')
            arr = np.asarray(tile)
            if (arr < 220).mean() < tissue_threshold:
                continue
            patches.append(Patch(arr, r, c))
    slide.close()
    return patches

class UNIEncoder:

    def __init__(self, weights_path: str | Path, device: str='cpu') -> None:
        import timm
        from torchvision import transforms
        self.device = torch.device(device)
        self.model = timm.create_model('vit_large_patch16_224', img_size=224, patch_size=16, init_values=1e-05, num_classes=0, dynamic_img_size=True)
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu'), strict=True)
        self.model.eval().to(self.device)
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Resize(224, antialias=True), transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    @torch.no_grad()
    def encode(self, patches: list[Patch], batch_size: int=256) -> Tensor:
        feats = []
        for i in range(0, len(patches), batch_size):
            batch = torch.stack([self.tf(p.image) for p in patches[i:i + batch_size]]).to(self.device)
            feats.append(self.model(batch).cpu())
        return torch.cat(feats) if feats else torch.empty(0, 1024)

class GigaTIMEGenerator:

    def __init__(self, generator_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.generator_fn = generator_fn

    def vectorize(self, patches: list[Patch]) -> np.ndarray:
        out = np.stack([self.generator_fn(p.image) for p in patches]) if patches else np.empty((0, len(GIGATIME_CHANNELS)))
        return out.astype(np.float32)

def extract_slide_bags(slide_path: str | Path, cohort: str, uni: UNIEncoder, gigatime: GigaTIMEGenerator, patch_size: int=256):
    from .agents.virtual_protein_agent import preprocess_virtual_protein
    patches = iter_tissue_patches(slide_path, patch_size=patch_size)
    coords = np.array([[p.row, p.col] for p in patches], dtype=np.int32)
    morph = uni.encode(patches)
    protein_raw = gigatime.vectorize(patches)
    protein = torch.from_numpy(preprocess_virtual_protein(protein_raw, cohort)).float()
    return (protein, morph, coords)
