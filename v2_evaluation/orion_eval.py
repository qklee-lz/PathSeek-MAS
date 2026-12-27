import glob, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, mannwhitneyu
W = "/mnt/qklee_ssd/qklee/pathseek_agent"; K = 8
CH = ["DAPI","TRITC","Cy5","PD-1","CD14","CD4","T-bet","CD34","CD68","CD16","CD11c","CD138","CD20","CD3","CD8","PD-L1","CK","Ki67","Tryptase","Actin-D","Caspase3-D","PHH3-B","Transgelin"]
MK = [c for c in CH if c not in ("TRITC", "Cy5")]
MAP = {"DAPI": "Hoechst", "PD-1": "PD-1", "CD4": "CD4", "CD34": "CD31", "CD68": "CD68", "CD20": "CD20", "CD3": "CD3e", "CD8": "CD8a", "PD-L1": "PD-L1", "CK": "Pan-CK", "Ki67": "Ki67", "Actin-D": "SMA"}
secs = sorted(glob.glob(f"{W}/runs/orion/*.npz")); print("sections", len(secs))
lg = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))
def resid(y, x):
    A = np.c_[np.ones_like(x), x]; return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
for can in ["ov", "brca"]:
    cen = torch.from_numpy(np.load(f"{W}/runs/region/centers_{can}.npy"))
    rec = []
    for f in secs:
        z = np.load(f); mk = list(z["markers"]); ok = z["ncell"] >= 5
        g = lg(z["gt"][ok]); m = z["meas"][ok]; n = np.log(z["ncell"][ok].astype(float))
        k = torch.cdist(torch.from_numpy(z["uni"][ok].astype(np.float32)), cen).argmin(1).numpy()
        for c, o in MAP.items():
            gi, mi = CH.index(c), mk.index(o)
            for kk in list(range(K)) + [-1]:
                s = (k == kk) if kk >= 0 else np.ones(len(k), bool)
                if s.sum() < 30: continue
                r = spearmanr(g[s, gi], m[s, mi])[0]; ra = spearmanr(resid(g[s, gi], n[s]), resid(m[s, mi], n[s]))[0]
                rec.append(dict(sec=f.split("/")[-1], k=kk, ch=c, r=r, r_adj=ra, n=int(s.sum())))
    D = pd.DataFrame(rec); Q = D.groupby(["k", "ch"])[["r", "r_adj"]].median().reset_index()
    print(f"\n=== contexts from {can.upper()} centres ===")
    print("channel-level (all regions), median over sections:"); print(Q[Q.k == -1].set_index("ch")[["r", "r_adj"]].round(2).T.to_string())
    T = np.load(f"{W}/runs/region/trustmap_{'TCGA-BRCA' if can == 'brca' else 'TCGA-OVX'}_all_none.npz")
    Qk = Q[Q.k >= 0].copy(); Qk["rho_anchor"] = [T["rho"][r.k, MK.index(r.ch)] for r in Qk.itertuples()]; Qk["trusted"] = [bool(T["M"][r.k, MK.index(r.ch)]) for r in Qk.itertuples()]
    Qk = Qk[Qk.ch != "DAPI"]
    for col in ["r", "r_adj"]:
        s = spearmanr(Qk.rho_anchor, Qk[col]); tr, un = Qk[Qk.trusted][col], Qk[~Qk.trusted][col]
        mw = mannwhitneyu(tr, un, alternative="greater").pvalue if len(tr) > 1 else np.nan
        print(f"[{col}] anchor-rho vs ORION agreement across {len(Qk)} (context,channel) cells: rho={s[0]:.3f} p={s[1]:.4f} | trusted n={len(tr)} median {tr.median():.3f} vs untrusted {un.median():.3f} (MW p={mw:.4f})")
    D.to_csv(f"{W}/runs/orion/agreement_{can}.csv", index=False); Qk.to_csv(f"{W}/runs/orion/concordance_{can}.csv", index=False)
