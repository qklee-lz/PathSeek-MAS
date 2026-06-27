from __future__ import annotations
import logging
import os
import random
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Iterable, Iterator
import numpy as np
import torch
import torch.nn as nn

def seed_everything(seed: int=42, deterministic: bool=True) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def resolve_device(prefer: str | None=None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_logger(name: str='pathseek_mas', level: int=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('[%(asctime)s | %(name)s | %(levelname)s] %(message)s', datefmt='%H:%M:%S'))
        logger.addHandler(h)
        logger.setLevel(level)
    return logger

def binary_auc(labels: Iterable[int], scores: Iterable[float]) -> float:
    from sklearn.metrics import roc_auc_score
    y = list(labels)
    return float(roc_auc_score(y, list(scores))) if len(set(y)) > 1 else 0.5

def bootstrap_ci(labels, scores, n_boot: int=1000, alpha: float=0.05, seed: int=0):
    rng = np.random.default_rng(seed)
    (y, s) = (np.asarray(labels), np.asarray(scores))
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) > 1:
            stats.append(binary_auc(y[idx], s[idx]))
    (lo, hi) = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(np.mean(stats)), float(lo), float(hi))

class ModelEMA:

    def __init__(self, model: nn.Module, decay: float=0.999) -> None:
        self.decay = decay
        self.shadow = deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for (s, p) in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.shadow.state_dict()

def save_release_checkpoint(path: str | Path, virtual_protein, morphology, fusion, meta: dict | None=None) -> None:
    torch.save({'gt_stream': virtual_protein.state_dict(), 'uni_stream': morphology.state_dict(), 'head': fusion.fusion.state_dict(), 'meta': meta or {}}, path)

@contextmanager
def evaluating(*modules: nn.Module) -> Iterator[None]:
    was = [m.training for m in modules]
    try:
        for m in modules:
            m.eval()
        yield
    finally:
        for (m, t) in zip(modules, was):
            m.train(t)
