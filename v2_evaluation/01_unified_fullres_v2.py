import sys, os, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy.stats import spearmanr, mannwhitneyu
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test

sys.path.insert(0, '/mnt/qklee_ssd/qklee/pathseek_agent/code/p2')
from engine import outer_splits, loco_splits, inner_val, slide_idx, set_seed, MARKER_IDX, W

OUT = f'{W}/runs/nc_push'
os.makedirs(OUT, exist_ok=True)
DEV = torch.device('cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0')
VAL3 = [14, 15, 3]
K = 8

CEN_OV = torch.from_numpy(np.load(f'{W}/runs/region/centers_ov.npy').astype(np.float32))
TMAP_OV = np.load(f'{W}/runs/region/trustmap_TCGA-OVX_all_none.npz')
RHO_OV = np.nan_to_num(TMAP_OV['rho'].astype(np.float32), nan=0.0)

W_CTX_21 = 1.0 / (1.0 + np.exp(-5.0 * (RHO_OV - 0.05)))
W_CTX_3  = W_CTX_21[:, VAL3]

class FullResCohort:
    def __init__(self, coh):
        self.meta = pd.read_csv(f'{W}/cache/{coh}_meta.csv')
        self.patients = self.meta.patient.astype(str).values
        self.sites = self.meta.site.astype(str).values
        self.y = torch.tensor(self.meta.label.values, dtype=torch.float32)
        self.uni, self.gt, self.ctx = [], [], []
        for sid in self.meta.slide_id:
            z = np.load(f'{W}/cache/{coh}/{sid}.npz')
            u = torch.from_numpy(z['uni'].astype(np.float32))
            g_raw = np.clip(z['gt'].astype(np.float32), 1e-3, 1 - 1e-3)
            g = torch.from_numpy(np.log(g_raw / (1 - g_raw)))
            if g.shape[1] == 23:
                g = g[:, MARKER_IDX]

            key = lambda rc: rc[:, 0].astype(np.int64) * 100000 + rc[:, 1]
            gk = key(z['gt_rc']); uk = key(z['uni_xy'] // 2)
            pos = {k: i for i, k in enumerate(gk)}
            idx = np.array([pos.get(k, -1) for k in uk])
            ok = idx >= 0
            if ok.sum() < 8:

                u_keep = u
                g_keep = g.mean(0, keepdim=True).repeat(len(u), 1)
            else:
                u_keep = u[ok]
                g_keep = g[idx[ok]]

            k_ids = torch.cdist(u_keep, CEN_OV).argmin(dim=1).long()
            self.uni.append(u_keep)
            self.gt.append(g_keep)
            self.ctx.append(k_ids)
    def patient_table(self):
        return self.meta.drop_duplicates('patient')[['patient', 'label', 'site']].reset_index(drop=True)

class FullResPathSeekV2(nn.Module):
    def __init__(self, mode='v2_ctx_val3', d_in=1024, d_h=256):
        super().__init__()
        self.mode = mode
        self.mp = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Dropout(0.25))
        self.V = nn.Linear(d_h, 128)
        self.U = nn.Linear(d_h, 128)
        self.w = nn.Linear(128, 1)
        self.head = nn.Linear(d_h, 1)

        if mode == 'v1_fullres_21ch':
            self.gp = nn.Sequential(nn.Linear(21, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.25))
            self.fuse = nn.Sequential(nn.Linear(d_h + 64, d_h), nn.ReLU(), nn.Dropout(0.25))
        elif mode in ('v2_ctx_all21', 'v2_ctx_val3'):
            c_dim = 21 if mode == 'v2_ctx_all21' else 3
            self.cols = list(range(21)) if mode == 'v2_ctx_all21' else VAL3
            w_init = W_CTX_21 if mode == 'v2_ctx_all21' else W_CTX_3
            self.register_buffer('w_ctx', torch.from_numpy(w_init.astype(np.float32)))
            self.gp = nn.Sequential(nn.Linear(c_dim, 32), nn.LayerNorm(32), nn.ReLU(), nn.Dropout(0.3))
            self.res_proj = nn.Linear(32, d_h)
            nn.init.zeros_(self.res_proj.weight)
            nn.init.zeros_(self.res_proj.bias)

            self.ctx_gate = nn.Parameter(torch.full((K, 1), -1.2))

    def forward(self, u, g, k_ids):
        hm = self.mp(u)
        if self.mode == 'v1_fullres_21ch':
            gn = (g - g.mean(0, keepdim=True)) / (g.std(0, keepdim=True) + 1e-4)
            h = self.fuse(torch.cat([hm, self.gp(gn)], dim=-1))
        elif self.mode in ('v2_ctx_all21', 'v2_ctx_val3'):
            gs = g[:, self.cols]
            gn = (gs - gs.mean(0, keepdim=True)) / (gs.std(0, keepdim=True) + 1e-4)

            rel_w = self.w_ctx[k_ids]
            alpha_k = 0.35 * torch.sigmoid(self.ctx_gate[k_ids])
            hg = self.gp(gn * rel_w)
            h = hm + alpha_k * self.res_proj(hg)
        else:
            h = hm
        a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))), dim=0)
        z = (a * h).sum(0, keepdim=True)
        return self.head(z).squeeze()

def fit_predict(mode, C, tr_i, va_i, te_i, seed=0, epochs=25, lr=2e-4, extra_C=None):
    set_seed(seed)
    model = FullResPathSeekV2(mode=mode).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    pos = C.y[tr_i].sum().item(); neg = len(tr_i) - pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=DEV))
    best_auc, best_state, wait = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for i in np.random.permutation(tr_i):
            opt.zero_grad()
            u, g, k = C.uni[i].to(DEV), C.gt[i].to(DEV), C.ctx[i].to(DEV)
            if len(u) > 1024:
                sel = torch.randperm(len(u), device=DEV)[:1024]
                u, g, k = u[sel], g[sel], k[sel]
            loss = crit(model(u, g, k).view(1), C.y[i].view(1).to(DEV))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_lg = [model(C.uni[i].to(DEV), C.gt[i].to(DEV), C.ctx[i].to(DEV)).item() for i in va_i]
        va_y = C.y[va_i].numpy()
        v_auc = roc_auc_score(va_y, va_lg) if len(np.unique(va_y)) > 1 else 0.5
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {kk: vv.cpu().clone() for kk, vv in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 6: break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_lg = np.array([model(C.uni[i].to(DEV), C.gt[i].to(DEV), C.ctx[i].to(DEV)).item() for i in va_i])
        te_lg = np.array([model(C.uni[i].to(DEV), C.gt[i].to(DEV), C.ctx[i].to(DEV)).item() for i in te_i])

        va_y = C.y[va_i].numpy().astype(int)
        if len(np.unique(va_y)) > 1:
            platt = LogisticRegression(C=1.0).fit(va_lg[:, None], va_y)
            te_prob = platt.predict_proba(te_lg[:, None])[:, 1]
        else:
            te_prob = 1.0 / (1.0 + np.exp(-te_lg))
        ext_lg = None
        if extra_C is not None:
            ext_lg = np.array([model(extra_C.uni[i].to(DEV), extra_C.gt[i].to(DEV), extra_C.ctx[i].to(DEV)).item() for i in range(len(extra_C.meta))])
    return te_lg, te_prob, ext_lg

def boot_auc(y, s, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed); y = np.asarray(y); s = np.asarray(s)
    pt = roc_auc_score(y, s); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return pt, np.percentile(vals, 2.5), np.percentile(vals, 97.5)

def paired_boot(y, s1, s2, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed); y = np.asarray(y); s1 = np.asarray(s1); s2 = np.asarray(s2)
    pt = roc_auc_score(y, s1) - roc_auc_score(y, s2); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        vals.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    vals = np.asarray(vals)
    p = 2 * min(np.mean(vals <= 0), np.mean(vals >= 0))
    return pt, np.percentile(vals, 2.5), np.percentile(vals, 97.5), p

t0 = time.time()
print(f'Using device: {DEV}', flush=True)
C_tcga = FullResCohort('TCGA-OV')
C_ptrc = FullResCohort('PTRC-HGSOC')
print(f'[{time.time()-t0:.0f}s] Loaded Full-Res TCGA-OV ({len(C_tcga.meta)}) & PTRC-HGSOC ({len(C_ptrc.meta)})', flush=True)

modes = ['morph_fullres', 'v1_fullres_21ch', 'v2_ctx_all21', 'v2_ctx_val3']
rows = []
oof_cache = {}

for cname, C, C_ext, ext_name in [('PTRC-HGSOC', C_ptrc, C_tcga, 'PTRC->TCGA'),
                                   ('TCGA-OV', C_tcga, C_ptrc, 'TCGA->PTRC')]:
    cv_splits = list(outer_splits(C, seeds=(0, 1, 2, 3, 42), k=3))
    lc_splits = list(loco_splits(C, min_pat=8))
    for mode in modes:
        recs_cv = []
        ext_preds = np.zeros(len(C_ext.meta), dtype=np.float64)
        for sp in cv_splits:
            p, f = sp['part'], sp['fold']
            tr_p_in, va_p = inner_val(C, sp['train_pat'], seed=p*10+f)
            tr_i, va_i, te_i = slide_idx(C, tr_p_in), slide_idx(C, va_p), slide_idx(C, sp['test_pat'])
            te_lg, te_pr, ex_lg = fit_predict(mode, C, tr_i, va_i, te_i, seed=p*100+f, extra_C=C_ext)
            ext_preds += ex_lg / len(cv_splits)
            for idx_s, lg, pr in zip(te_i, te_lg, te_pr):
                recs_cv.append(dict(part=p, fold=f, patient=C.patients[idx_s], y=int(C.y[idx_s].item()), logit=lg, prob=pr))
        df_cv = pd.DataFrame(recs_cv)
        df_cv.to_csv(f'{OUT}/fullres_{cname}_{mode}_cv.csv', index=False)
        part_aucs = [roc_auc_score(g.groupby('patient')['y'].first(), g.groupby('patient')['logit'].mean()) for _, g in df_cv.groupby('part')]
        pat_cv = df_cv.groupby('patient').agg(y=('y','first'), logit=('logit','mean'), prob=('prob','mean'))
        oof_cache[(cname, mode)] = pat_cv
        auc_cv, lo_cv, hi_cv = boot_auc(pat_cv['y'], pat_cv['logit'])
        brier_cal = brier_score_loss(pat_cv['y'], pat_cv['prob'])
        null_brier = pat_cv['y'].mean() * (1 - pat_cv['y'].mean())
        rows.append(dict(cohort=cname, eval='cv', mode=mode, mean_part=np.mean(part_aucs),
                         oof_auc=auc_cv, ci_lo=lo_cv, ci_hi=hi_cv, brier_cal=brier_cal, brier_null=null_brier))

        df_ex = pd.DataFrame(dict(patient=C_ext.patients, y=C_ext.y.numpy().astype(int), logit=ext_preds))
        pat_ex = df_ex.groupby('patient').agg(y=('y','first'), logit=('logit','mean'))
        auc_ex, lo_ex, hi_ex = boot_auc(pat_ex['y'], pat_ex['logit'])
        rows.append(dict(cohort=ext_name, eval='transfer', mode=mode, mean_part=auc_ex,
                         oof_auc=auc_ex, ci_lo=lo_ex, ci_hi=hi_ex, brier_cal=np.nan, brier_null=np.nan))

        recs_lc = []
        for idx_l, sp in enumerate(lc_splits):
            tr_p_in, va_p = inner_val(C, sp['train_pat'], seed=700+idx_l)
            tr_i, va_i, te_i = slide_idx(C, tr_p_in), slide_idx(C, va_p), slide_idx(C, sp['test_pat'])
            te_lg, te_pr, _ = fit_predict(mode, C, tr_i, va_i, te_i, seed=800+idx_l)
            for idx_s, lg, pr in zip(te_i, te_lg, te_pr):
                recs_lc.append(dict(site=sp['fold'], patient=C.patients[idx_s], y=int(C.y[idx_s].item()), logit=lg, prob=pr))
        df_lc = pd.DataFrame(recs_lc)
        pat_lc = df_lc.groupby('patient').agg(y=('y','first'), logit=('logit','mean'))
        auc_lc, lo_lc, hi_lc = boot_auc(pat_lc['y'], pat_lc['logit'])
        rows.append(dict(cohort=cname, eval='loco', mode=mode, mean_part=auc_lc,
                         oof_auc=auc_lc, ci_lo=lo_lc, ci_hi=hi_lc, brier_cal=np.nan, brier_null=np.nan))
        print(f'[{time.time()-t0:.0f}s] {cname:10s} {mode:16s} | CV={auc_cv:.4f} (part={np.mean(part_aucs):.4f}, Brier={brier_cal:.4f} vs null {null_brier:.4f}) | LOCO={auc_lc:.4f} | {ext_name}={auc_ex:.4f}', flush=True)

df_res = pd.DataFrame(rows)
df_res.to_csv(f'{OUT}/table_nc2_fullres_unified.csv', index=False)

print('\n=== PAIRED BOOTSTRAP (v2 vs morph_fullres) ===')
for cname in ['PTRC-HGSOC', 'TCGA-OV']:
    pm = oof_cache[(cname, 'morph_fullres')]
    for mk in ['v1_fullres_21ch', 'v2_ctx_all21', 'v2_ctx_val3']:
        pv = oof_cache[(cname, mk)].loc[pm.index]
        d, lo, hi, p = paired_boot(pm['y'], pv['logit'], pm['logit'])
        print(f'  {cname:10s} {mk:16s} - morph_fullres: delta={d:+.4f} [{lo:+.4f}, {hi:+.4f}], p={p:.4f}')

print('\n=== UNIFIED v2 SURVIVAL (TCGA-OV n=121 + BRCA-WT SUBGROUP) ===')
clin = pd.read_csv(f'{W}/runs/surv/TCGA-OVF_clin.csv')
clin['pat12'] = clin['patient'].astype(str).str[:12]
clin = clin.drop_duplicates('pat12').set_index('pat12')
tasks = pd.read_csv(f'{W}/data/labels/tcga_ov_tasks.csv')
tasks['pat12'] = tasks['patient'].astype(str).str[:12]
tasks = tasks.drop_duplicates('pat12').set_index('pat12')

surv_rows = []
for mk in ['morph_fullres', 'v2_ctx_all21', 'v2_ctx_val3']:
    p_df = oof_cache[('TCGA-OV', mk)].copy()
    p_df['pat12'] = p_df.index.astype(str).str[:12]
    m = p_df.join(clin, on='pat12', how='inner').join(tasks[['brca_alt', 'hrd_high', 'ccne1_amp', 'sub_immu', 'sub_mese', 'sub_prol', 'sub_diff', 'purity_high']], on='pat12', how='left')
    m['score_z'] = (m['logit'] - m['logit'].mean()) / m['logit'].std()
    for grp_name, sub_m in [('All TCGA-OV', m), ('BRCA Wild-Type', m[m['brca_alt'] == 0])]:
        for ep, tcol, ecol in [('OS', 'os_t', 'os_e'), ('PFS', 'pfs_t', 'pfs_e')]:
            sub = sub_m[[tcol, ecol, 'score_z', 'age', 'grade3']].dropna()
            sub = sub[sub[tcol] > 0]
            if len(sub) < 25: continue
            cph_m = CoxPHFitter(penalizer=0.05).fit(sub[[tcol, ecol, 'score_z', 'age', 'grade3']], duration_col=tcol, event_col=ecol)
            hr = np.exp(cph_m.params_['score_z']); ci = np.exp(cph_m.confidence_intervals_.loc['score_z'].values); pmv = cph_m.summary.loc['score_z', 'p']
            hi = sub['score_z'] >= sub['score_z'].median()
            lr_p = logrank_test(sub.loc[hi, tcol], sub.loc[~hi, tcol], sub.loc[hi, ecol], sub.loc[~hi, ecol]).p_value
            surv_rows.append(dict(model=mk, group=grp_name, endpoint=ep, n=len(sub), events=int(sub[ecol].sum()),
                                  mv_HR=hr, mv_lo=ci[0], mv_hi=ci[1], mv_p=pmv, km_p=lr_p))
df_sv = pd.DataFrame(surv_rows)
df_sv.to_csv(f'{OUT}/table_nc3_unified_v2_survival.csv', index=False)
print(df_sv.round(4).to_string(index=False))

print('\n=== v2_ctx_val3 MOLECULAR & SUBTYPE ASSOCIATIONS (TCGA-OV n=125) ===')
p_v2 = oof_cache[('TCGA-OV', 'v2_ctx_val3')].copy()
p_v2['pat12'] = p_v2.index.astype(str).str[:12]
mv2 = p_v2.join(tasks[['brca_alt', 'hrd_high', 'ccne1_amp', 'sub_immu', 'sub_mese', 'sub_prol', 'sub_diff', 'purity_high']], on='pat12', how='left')
mol_rows = []
for col in ['brca_alt', 'hrd_high', 'ccne1_amp', 'sub_immu', 'sub_mese', 'sub_prol', 'sub_diff', 'purity_high']:
    sub = mv2[['logit', col]].dropna()
    g1 = sub[sub[col]==1]['logit']; g0 = sub[sub[col]==0]['logit']
    if len(g1) >= 5 and len(g0) >= 5:
        auc_m = roc_auc_score(sub[col], sub['logit'])
        p_mw = mannwhitneyu(g1, g0).pvalue
        mol_rows.append(dict(feature=col, n1=len(g1), n0=len(g0), mean1=g1.mean(), mean0=g0.mean(), auroc=auc_m, mw_p=p_mw))
df_mol = pd.DataFrame(mol_rows)
df_mol.to_csv(f'{OUT}/table_nc4_v2_molecular_assoc.csv', index=False)
print(df_mol.round(4).to_string(index=False))
print('\n=== ALL DONE ===')
