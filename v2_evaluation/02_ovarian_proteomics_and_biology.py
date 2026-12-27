import os, numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
from scipy import stats

W = '/mnt/qklee_ssd/qklee/pathseek_agent'
OUT = f'{W}/runs/nc_push'

truth = pd.read_csv('/mnt/hdd1/qklee/vmif_ov/cache/truth_PTRC-HGSOC.csv')
meta = pd.read_csv(f'{W}/cache/PTRC-HGSOC_meta.csv')
CH23 = ['DAPI','TRITC','Cy5','PD-1','CD14','CD4','T-bet','CD34','CD68','CD16','CD11c','CD138','CD20','CD3','CD8','PD-L1','CK','Ki67','Tryptase','Actin-D','Caspase3-D','PHH3-B','Transgelin']

pat_gt = {}
for sid, pat in zip(meta['slide_id'], meta['patient'].astype(str)):
    z = np.load(f'{W}/cache/PTRC-HGSOC/{sid}.npz')
    g = np.clip(z['gt'].astype(np.float32), 1e-3, 1 - 1e-3)
    lg = np.log(g / (1 - g)).mean(axis=0)
    pat_gt.setdefault(pat, []).append(lg)
gt_df = pd.DataFrame({p: np.mean(v, axis=0) for p, v in pat_gt.items()}, index=CH23).T
gt_df.index.name = 'patient'
gt_df = gt_df.reset_index()

truth['patient'] = truth['patient'].astype(str)
m = truth.merge(gt_df, on='patient', how='inner')
print(f'=== 1. PTRC-HGSOC REAL MASS-SPEC PROTEOMICS VALIDATION (n={len(m)} patients) ===')

def resid(y, x):
    A = np.c_[np.ones_like(x), x]
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]

prot_rows = []
for ch in CH23:
    pcol = f'prot_{ch}'
    if pcol in m.columns:
        sub = m[[ch, pcol, 'DAPI']].dropna()
        if len(sub) < 20: continue
        r_raw, p_raw = spearmanr(sub[ch], sub[pcol])
        r_adj, p_adj = spearmanr(resid(sub[ch].values, sub['DAPI'].values),
                                 resid(sub[pcol].values, sub['DAPI'].values))
        prot_rows.append(dict(channel=ch, n_pat=len(sub), r_ms_raw=r_raw, p_raw=p_raw,
                              r_ms_adj=r_adj, p_adj=p_adj, density_drop=r_raw - r_adj))

df_prot = pd.DataFrame(prot_rows).sort_values('r_ms_adj', ascending=False)
df_prot.to_csv(f'{OUT}/table_nc1_ptrc_massspec_validation.csv', index=False)
print(df_prot.round(4).to_string(index=False))

orion = pd.read_csv(f'{W}/runs/v2_rescue/table4_orion_39_channels.csv')
ov_or = df_prot.merge(orion[['channel', 'r_median', 'r_adj_median']], on='channel', how='inner')
rho_cross_raw, p_cross_raw = spearmanr(ov_or['r_median'], ov_or['r_ms_raw'])
rho_cross_adj, p_cross_adj = spearmanr(ov_or['r_adj_median'], ov_or['r_ms_adj'])
print(f'\nCross-platform (ORION CRC mIF vs PTRC HGSOC Mass-Spec, k={len(ov_or)} shared markers):')
print(f'  Raw r concordance: rho={rho_cross_raw:.4f}, p={p_cross_raw:.4f}')
print(f'  Density-adjusted r_adj concordance: rho={rho_cross_adj:.4f}, p={p_cross_adj:.4f}')

print('\n=== 2. EXTERNAL n=25 CLINICAL COHORT EXACT 95% CIs ===')

def wilson_ci(k, n, z=1.95996):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    half = z * np.sqrt((p*(1-p) + z**2/(4*n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)

for name, k, n in [('Accuracy', 18, 25), ('Sensitivity (Resistant)', 8, 8),
                   ('Specificity (Sensitive)', 10, 17), ('PPV (Resistant)', 8, 15), ('NPV (Sensitive)', 10, 10)]:
    p, lo, hi = wilson_ci(k, n)
    print(f'  {name:24s}: {k:2d}/{n:2d} = {p:.3f} (95% Wilson CI: [{lo:.3f}, {hi:.3f}])')

print('\n=== 3. NON-OVERLAPPING COHORT-SPECIFIC TOST (NO OVX SUBSET DUPLICATION) ===')
rs = pd.read_csv(f'{W}/runs/region/summary.csv')
ovf = rs[rs['env'].str.startswith('TCGA-OVF/')].copy()
ptrc = rs[rs['env'].str.startswith('PTRC-HGSOC/')].copy()
for name, sub in [('TCGA-OVF only (n=588, 16 tasks)', ovf), ('PTRC-HGSOC only (n=158, 5 tasks)', ptrc),
                  ('Independent Non-Overlapping OV (21 tasks)', pd.concat([ovf, ptrc]))]:
    for col, lbl in [('all', 'Unfiltered-21ch'), ('audit', 'Audit-Gated')]:
        diff = (sub[col] - sub['morph']).values
        n = len(diff); mn = diff.mean(); se = diff.std(ddof=1)/np.sqrt(n); df_t = n - 1
        ci90 = stats.t.interval(0.90, df_t, loc=mn, scale=se)
        p015 = max(1 - stats.t.cdf((mn + 0.015)/se, df_t), stats.t.cdf((mn - 0.015)/se, df_t))
        p020 = max(1 - stats.t.cdf((mn + 0.020)/se, df_t), stats.t.cdf((mn - 0.020)/se, df_t))
        print(f'  {name:42s} | {lbl:15s}: d={mn:+.4f}, 90% CI [{ci90[0]:+.4f}, {ci90[1]:+.4f}], p_TOST(0.015)={p015:.4f}, p_TOST(0.020)={p020:.4f}')
