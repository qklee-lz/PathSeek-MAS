<div align="center">

# PathSeek-MAS

**A multi-agent system fusing H&E morphology and virtual tumor microenvironment to predict platinum resistance in HGSOC**

[![python](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![pytorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)]()
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![data](https://img.shields.io/badge/🤗%20data-PathSeek--MAS-yellow.svg)](https://huggingface.co/datasets/qklee/PathSeek-MAS)

</div>

PathSeek-MAS is a **next-generation, H&E-only multi-agent system** that predicts platinum
chemotherapy response in high-grade serous ovarian carcinoma (HGSOC) while producing
interpretable molecular and spatial evidence. From a single routine H&E whole-slide image
(WSI), it coordinates four specialized agents to deliver a calibrated platinum-response
score **and** virtual multiplex-immunofluorescence (mIF), spatial-attention, and
marker-contribution explanations — in **~12 s per slide**.

<div align="center">
<img src="assets/figure_1.png" width="92%"/>
<br><em>Overview of the PathSeek-MAS framework (paper Fig. 1).</em>
</div>

---

## The four agents

PathSeek-MAS decomposes the problem into four coordinated agents (`pathseek_mas/agents/`):

| Agent | Role | Module |
|---|---|---|
| 🧬 **Morphology Agent** | Tiles the WSI and encodes each patch with a UNI (ViT-L/16) foundation model, then aggregates a slide-level histomorphology representation via gated AB-MIL. | `morphology_agent.py` |
| 🔬 **Virtual Protein Agent** | Reconstructs **virtual mIF** from H&E with the GigaTIME generator and converts it into per-patch features over **21 interpretable TME markers** (the model input is the full 23-channel GigaTIME vector; the two non-marker channels TRITC and Cy5 are kept as inputs but excluded from interpretation) (immune / checkpoint / stromal / tumor / vascular / nuclear / apoptosis), aggregated via gated AB-MIL. | `virtual_protein_agent.py` |
| 🔗 **Fusion Agent** | Adaptively integrates the two modalities through **attention-based MIL, cross-modal gating, and explicit interaction modelling** (`diff`, Hadamard product), trained with **modality dropout** for graceful degradation. | `fusion_agent.py` |
| 🔎 **Explainability Agent** | Produces three views of the decision: **spatial attention** maps (per branch), **protein-marker contribution** (gradient saliency, resistant vs. sensitive), and **virtual mIF activation** maps. | `explainability_agent.py` |


---

## Results

Platinum-resistance prediction across 503 WSIs (TCGA-OV, PTRC-HGSOC) under patient-level
repeated cross-validation (mean AUC):

| Method | TCGA | PTRC |
|---|---|---|
| Protein-only | 72.3 | 60.6 |
| Morphology-only | 65.1 | 70.3 |
| **PathSeek-MAS** | **77.4** | **76.1** |

PathSeek-MAS risk scores further stratified overall and progression-free survival,
including in the *BRCA* wild-type subgroup.

---

## Installation

```bash
git clone https://github.com/qklee-lz/PathSeek-MAS.git
cd PathSeek-MAS
pip install -r requirements.txt
```

## Quick start

PathSeek-MAS operates on **pre-extracted per-slide feature bags** (virtual-protein CSVs and
UNI embeddings). These derived features and labels are released at
🤗 [`qklee/PathSeek-MAS`](https://huggingface.co/datasets/qklee/PathSeek-MAS).

```python
import torch
from pathseek_mas import PathSeekMAS, SlideBag

model = PathSeekMAS().load_release_checkpoint("pathseek_mas.pt")

bag = SlideBag(
    protein=torch.load("slide_protein.pt"),     # (N, 23) virtual-protein per-patch vectors
    morphology=torch.load("slide_uni.pt"),       # (N, 1024) UNI per-patch embeddings
)
pred = model.predict(bag, explain=True)
print(pred.score, pred.label)                    # platinum-response score, predicted class
print(pred.explanation.marker_contribution)      # 21-marker signed contributions
```

### Train (three-phase decoupled protocol)

```bash
python train.py --features /path/to/features --cohort TCGA \
    --train_ids splits/train.txt --val_ids splits/val.txt --out pathseek_mas.pt
```

Phase 1 trains the Virtual Protein Agent, Phase 2 the Morphology Agent; both are then
frozen and Phase 3 trains the Fusion Agent (cross-modal gating + modality dropout).

### Inference on one slide

```bash
python inference.py --checkpoint pathseek_mas.pt --features /path/to/features \
    --cohort TCGA --slide_id <slide_id> --explain
```

---

## Data & weights

- **Derived features + labels** (virtual-protein CSVs, UNI embeddings): 🤗 [`qklee/PathSeek-MAS`](https://huggingface.co/datasets/qklee/PathSeek-MAS).
- **Whole-slide images**: TCGA-OV from the NCI GDC; PTRC-HGSOC from the original study.
- **Foundation encoders** (third-party, not redistributed here): the **UNI** ViT-L/16
  morphology encoder and the **GigaTIME** virtual-multiplex generator — obtain from their
  official sources.
- **Trained PathSeek-MAS checkpoints**: available to qualified researchers on request.

> PathSeek-MAS outputs a per-slide platinum-response probability from H&E alone; the
> reported metric is the platinum-resistance prediction AUC (77.4% TCGA, 76.1% PTRC).

## Repository layout

```
pathseek_mas/
  agents/
    morphology_agent.py        # Agent 1
    virtual_protein_agent.py   # Agent 2
    fusion_agent.py            # Agent 3
    explainability_agent.py    # Agent 4
  modules.py                   # gated AB-MIL + shared blocks
  system.py                    # PathSeekMAS orchestration
  constants.py                 # 21-marker panel, dims, conventions
train.py                       # three-phase training
inference.py                   # end-to-end single-slide inference
```
