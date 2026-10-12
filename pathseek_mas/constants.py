from __future__ import annotations
GIGATIME_CHANNELS: tuple[str, ...] = ('DAPI', 'TRITC', 'Cy5', 'PD-1', 'CD14', 'CD4', 'T-bet', 'CD34', 'CD68', 'CD16', 'CD11c', 'CD138', 'CD20', 'CD3', 'CD8', 'PD-L1', 'CK', 'Ki67', 'Tryptase', 'Actin-D', 'Caspase3-D', 'PHH3-B', 'Transgelin')
MARKER_GROUPS: dict[str, tuple[str, ...]] = {'immune': ('CD14', 'CD4', 'CD68', 'CD16', 'CD11c', 'CD138', 'CD20', 'CD3', 'CD8', 'Tryptase'), 'checkpoint': ('PD-1', 'T-bet', 'PD-L1'), 'stromal': ('Actin-D', 'Transgelin'), 'tumor': ('CK',), 'vascular': ('CD34',), 'nuclear': ('DAPI', 'Ki67', 'PHH3-B'), 'apoptosis': ('Caspase3-D',)}
INTERPRETABLE_MARKERS: tuple[str, ...] = tuple((m for g in MARKER_GROUPS.values() for m in g))
# The model input is the full 23-channel GigaTIME vector: the 21 interpretable markers below
# plus two non-marker imaging channels (TRITC, Cy5). TRITC/Cy5 are kept as inputs but are
# excluded from all marker-level analyses and explanations (INTERPRETABLE_MARKERS).
NON_MARKER_CHANNELS: tuple[str, ...] = ('TRITC', 'Cy5')
N_PROTEIN_CHANNELS = len(GIGATIME_CHANNELS)
UNI_EMBED_DIM = 1024
BAG_REP_DIM = 256
COHORT_PREP = {'TCGA': 'log1p', 'PTRC': 'logit'}
LABEL_SENSITIVE = 1
LABEL_RESISTANT = 0
