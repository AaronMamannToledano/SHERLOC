"""
eval_metrics.py — evaluation metrics shared by all methods: Uno C-index, iAUC, IBS, calibration error at the
clinical time point, and spread of predicted survival.
"""
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv

import train_sherloc_pada1 as T


def metrics(d_trv, d_test, risk, surv, ep_name, win):
    t_min, t_max, ct = win
    tcol, ecol = f"{ep_name}_t", f"{ep_name}_e"
    y_train = Surv.from_arrays(event=d_trv[ecol].astype(bool), time=d_trv[tcol])
    y_test = Surv.from_arrays(event=d_test[ecol].astype(bool), time=d_test[tcol])
    t_hi = min(t_max, d_test[tcol].max() - 1e-3, d_trv[tcol].max() - 1e-3)
    c = concordance_index_ipcw(y_train, y_test, risk, tau=t_max)[0]
    first = d_test.loc[d_test[ecol] == 1, tcol].min()
    _, iauc = cumulative_dynamic_auc(y_train, y_test, risk, np.arange(max(t_min, np.ceil(first)), t_hi, 1.0))
    t_lo = max(t_min, d_test[tcol].min())
    s = surv[(surv.index >= t_lo) & (surv.index < t_hi)]
    ibs = integrated_brier_score(y_train, y_test, s.to_numpy().T, s.index.to_numpy())
    dd = pd.DataFrame({"OS_rebaseline": d_test[tcol].to_numpy(), "OS_event": d_test[ecol].to_numpy()})
    cal = T.calibration_error(s, dd, risk, ct)
    rng = float(np.ptp(s.iloc[(np.abs(s.index - ct)).argmin()]))
    return {"C_index_Uno": c, "iAUC": iauc, "IBS": ibs, "calib_err": cal, "pred_S_range": rng}
