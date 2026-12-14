"""clinical_model_table.py — the clinical Cox model of the cross-validated comparison (Table 2), fitted on each whole
cohort (lifelines, penalizer 0.01, training-median imputation), with HR (95% CI) per covariate, and the range of the HR
over the 50 training-fold fits of the 10 x 5-fold cross-validation (same folds as clinical_crossfit.py).
Output: results/clinical_crossfit/clinical_model_coefficients.csv"""
import warnings
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
import posthoc_benchmark as B
from clinical_crossfit import TRIALS, SEED, OUT
warnings.filterwarnings("ignore")
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for trial, cfgT in TRIALS.items():
    cfg, _ = B.load_cfg(cfgT["dataset"]); df = B.load_df(cfg)
    cln = [f"cln_{c}" for c in cfg["model"]["clinical"]]
    strata = df.OS_event.astype(int).astype(str)
    if "cln_Bev_CP" in df:
        strata = strata + "_" + np.where(df.cln_Bev_CP == 1, "BCP", np.where(df.cln_Atezo_CP == 1, "ACP", "ABCP"))
    def fit(d, med):
        X = d[cln].fillna(med)
        return CoxPHFitter(penalizer=0.01).fit(pd.concat([X, d[["OS_rebaseline", "OS_event"]]], axis=1),
                                               "OS_rebaseline", "OS_event")
    full = fit(df, df[cln].median())
    folds = []
    for r in range(10):
        for _, te_i in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(df, strata):
            tr = df.drop(index=df.index[te_i]); folds.append(np.exp(fit(tr, tr[cln].median()).params_))
    F = pd.DataFrame(folds)
    s = full.summary
    for c in cln:
        rows.append({"trial": trial, "covariate": c[4:], "n": len(df), "deaths": int(df.OS_event.sum()),
                     "missing": int(df[c].isna().sum()), "sd": df[c].std(),
                     "HR": s.loc[c, "exp(coef)"], "lo": s.loc[c, "exp(coef) lower 95%"], "hi": s.loc[c, "exp(coef) upper 95%"],
                     "p": s.loc[c, "p"], "HR_folds_min": F[c].min(), "HR_folds_max": F[c].max()})
res = pd.DataFrame(rows); res.to_csv(OUT / "clinical_model_coefficients.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string())
