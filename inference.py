from __future__ import annotations
import argparse
from pathlib import Path
import torch
from pathseek_mas import PathSeekMAS, SlideBag
from train import load_protein_bag, load_morphology_bag

def main() -> None:
    ap = argparse.ArgumentParser(description='Run PathSeek-MAS on one slide.')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--features', type=Path, required=True)
    ap.add_argument('--cohort', default='TCGA', choices=['TCGA', 'PTRC'])
    ap.add_argument('--slide_id', required=True)
    ap.add_argument('--explain', action='store_true', help='also produce Explainability Agent outputs')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    model = PathSeekMAS().to(args.device).load_release_checkpoint(str(args.checkpoint), args.device)
    bag = SlideBag(protein=load_protein_bag(args.features, args.cohort, args.slide_id, args.device), morphology=load_morphology_bag(args.features, args.cohort, args.slide_id, args.device))
    pred = model.predict(bag, explain=args.explain)
    print(f'slide={args.slide_id}  P(Sensitive)={pred.score:.4f}  ->  {pred.label}')
    if pred.explanation is not None:
        top = sorted(pred.explanation.marker_contribution.items(), key=lambda kv: -abs(kv[1]))[:5]
        print('top marker contributions:', ', '.join((f'{m}:{v:+.3f}' for (m, v) in top)))
if __name__ == '__main__':
    main()
