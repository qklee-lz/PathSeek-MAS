from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from pathseek_mas import PathSeekMAS
from pathseek_mas.constants import GIGATIME_CHANNELS
from pathseek_mas.config import DEFAULT_CONFIG
from pathseek_mas.agents.virtual_protein_agent import preprocess_virtual_protein

def load_protein_bag(features: Path, cohort: str, sid: str, device) -> torch.Tensor:
    f = next((features / cohort / 'gigatime_csv').glob(f'{sid}*.csv'))
    df = pd.read_csv(f)
    cols = [c for c in GIGATIME_CHANNELS if c in df.columns]
    x = preprocess_virtual_protein(df[cols].values.astype(np.float32), cohort)
    return torch.from_numpy(x).float().to(device)

def load_morphology_bag(features: Path, cohort: str, sid: str, device) -> torch.Tensor:
    f = next((features / cohort / 'uni_pt').glob(f'{sid}*.pt'))
    d = torch.load(f, map_location='cpu')
    x = (d['features'] if isinstance(d, dict) else d).float()
    return x.to(device)

def train_agent(agent, loader, train_ids, val_ids, labels, device, epochs=100, lr=0.0005, wd=0.001, patience=30, tag='agent'):
    pos = sum((labels[s] == 1 for s in train_ids))
    pos_weight = torch.tensor([(len(train_ids) - pos) / max(pos, 1)], device=device)
    opt = torch.optim.AdamW(agent.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    (best_auc, best_state, waited) = (0.0, None, 0)
    for ep in range(1, epochs + 1):
        agent.train()
        for sid in np.random.permutation(train_ids):
            x = loader(sid, device)
            y = torch.tensor([float(labels[sid])], device=device)
            loss = crit(agent(x).reshape(1), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
        sch.step()
        auc = _eval_agent(agent, loader, val_ids, labels, device)
        if auc > best_auc + 1e-06:
            (best_auc, best_state, waited) = (auc, {k: v.cpu().clone() for (k, v) in agent.state_dict().items()}, 0)
        elif (waited := (waited + 1)) >= patience:
            break
        if ep % 20 == 0:
            print(f'  [{tag}] ep{ep:03d} val_auc={auc:.4f} best={best_auc:.4f}', flush=True)
    if best_state:
        agent.load_state_dict(best_state)
    print(f'  [{tag}] best val AUC = {best_auc:.4f}')
    return agent

@torch.no_grad()
def _eval_agent(agent, loader, ids, labels, device) -> float:
    agent.eval()
    p = [agent.predict_proba(loader(s, device)) for s in ids]
    y = [labels[s] for s in ids]
    return roc_auc_score(y, p) if len(set(y)) > 1 else 0.0

def assemble_fusion_features(model: PathSeekMAS, ids, prot_loader, morph_loader, labels, device):
    model.eval()
    (Z, Y) = ([], [])
    with torch.no_grad():
        for sid in ids:
            (pg_bag, ug_bag) = (prot_loader(sid, device), morph_loader(sid, device))
            z_g = model.virtual_protein_agent.stream.bag_representation(pg_bag)
            z_u = model.morphology_agent.stream.bag_representation(ug_bag)
            p_g = torch.sigmoid(model.virtual_protein_agent(pg_bag)).reshape(1)
            p_u = torch.sigmoid(model.morphology_agent(ug_bag)).reshape(1)
            Z.append((z_g, z_u, p_g, p_u))
            Y.append(float(labels[sid]))
    return (Z, Y)

def train_fusion(model: PathSeekMAS, train_ids, val_ids, prot_loader, morph_loader, labels, device, epochs=150, lr=0.001, wd=0.001, patience=30):
    for p in model.virtual_protein_agent.parameters():
        p.requires_grad_(False)
    for p in model.morphology_agent.parameters():
        p.requires_grad_(False)
    (Ztr, Ytr) = assemble_fusion_features(model, train_ids, prot_loader, morph_loader, labels, device)
    (Zva, Yva) = assemble_fusion_features(model, val_ids, prot_loader, morph_loader, labels, device)
    pos = sum((y == 1 for y in Ytr))
    pos_weight = torch.tensor([(len(Ytr) - pos) / max(pos, 1)], device=device)
    opt = torch.optim.AdamW(model.fusion_agent.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    (best_auc, best_state, waited) = (0.0, None, 0)
    for ep in range(1, epochs + 1):
        model.fusion_agent.train()
        for i in torch.randperm(len(Ytr)):
            (z_g, z_u, p_g, p_u) = Ztr[i]
            loss = crit(model.fusion_agent(z_g, z_u, p_g, p_u).reshape(1), torch.tensor([Ytr[i]], device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.fusion_agent.parameters(), 1.0)
            opt.step()
        sch.step()
        model.fusion_agent.eval()
        with torch.no_grad():
            p = [model.fusion_agent.predict_proba(*Zva[i]) for i in range(len(Yva))]
        auc = roc_auc_score(Yva, p) if len(set(Yva)) > 1 else 0.0
        if auc > best_auc + 1e-06:
            (best_auc, best_state, waited) = (auc, {k: v.cpu().clone() for (k, v) in model.fusion_agent.state_dict().items()}, 0)
        elif (waited := (waited + 1)) >= patience:
            break
        if ep % 30 == 0:
            print(f'  [Fusion] ep{ep:03d} val_auc={auc:.4f} best={best_auc:.4f}', flush=True)
    if best_state:
        model.fusion_agent.load_state_dict(best_state)
    print(f'  [Fusion] best val AUC = {best_auc:.4f}')
    return model

def main() -> None:
    ap = argparse.ArgumentParser(description='Train PathSeek-MAS (three-phase).')
    ap.add_argument('--features', type=Path, required=True, help='root with <cohort>/{gigatime_csv,uni_pt,labels.csv}')
    ap.add_argument('--cohort', default='TCGA', choices=['TCGA', 'PTRC'])
    ap.add_argument('--train_ids', type=Path, required=True, help='txt: one slide_id per line')
    ap.add_argument('--val_ids', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('pathseek_mas.pt'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    labels = pd.read_csv(args.features / args.cohort / 'labels.csv').set_index('slide_id')['label'].to_dict()
    train_ids = [s.strip() for s in args.train_ids.read_text().splitlines() if s.strip()]
    val_ids = [s.strip() for s in args.val_ids.read_text().splitlines() if s.strip()]
    prot = lambda s, d: load_protein_bag(args.features, args.cohort, s, d)
    morph = lambda s, d: load_morphology_bag(args.features, args.cohort, s, d)
    model = PathSeekMAS().to(args.device)
    print('Phase 1/3 — Virtual Protein Agent')
    sm, fu = DEFAULT_CONFIG.train.single_modality, DEFAULT_CONFIG.train.fusion
    train_agent(model.virtual_protein_agent, prot, train_ids, val_ids, labels, args.device, epochs=sm.epochs, lr=sm.lr, wd=sm.weight_decay, patience=sm.patience, tag='protein')
    print('Phase 2/3 — Morphology Agent')
    train_agent(model.morphology_agent, morph, train_ids, val_ids, labels, args.device, epochs=sm.epochs, lr=sm.lr, wd=sm.weight_decay, patience=sm.patience, tag='morphology')
    print('Phase 3/3 — Fusion Agent (cross-modal gating + modality dropout)')
    train_fusion(model, train_ids, val_ids, prot, morph, labels, args.device, epochs=fu.epochs, lr=fu.lr, wd=fu.weight_decay, patience=fu.patience)
    torch.save({'gt_stream': model.virtual_protein_agent.state_dict(), 'uni_stream': model.morphology_agent.state_dict(), 'head': model.fusion_agent.fusion.state_dict()}, args.out)
    print(f'Saved -> {args.out}')
if __name__ == '__main__':
    main()
