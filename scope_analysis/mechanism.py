"""EXPLORATORY (not pre-registered). Is the Gamma-PFI drop mu_f driven by how much permuting feature f
changes the L1 distances (a label-free property of its Jenks codes) rather than by class relevance?

For every main dataset and outer fold: refit the fold preprocessing and Jenks discretization on the training
part (as in the stored runs), and per feature compute
  spread_f = E|c_if - c_jf| over object pairs  (expected change of the L1 distance when f is permuted)
  F_f      = ANOVA F of the raw training feature (a label-based relevance proxy)
and correlate both with the stored mu_f of that fold (Spearman, within fold, then median over folds).
Note: Jenks k-means codes are reproduced exactly on 8 of 9 datasets (Diabetes 6/10 folds), see requirements.txt.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import f_classif

CODE = r"C:\Users\LENOVO\Desktop\Casper Revision1\experiments\codes\CASPER-t-Feature-Selection-main\code"
sys.path.insert(0, CODE)
os.chdir(CODE)
from exp_common import MAIN9, PRETTY, Discretizer, FoldPreprocessor, folds, load  # noqa: E402

RES = os.path.join(CODE, "..", "results", "main")


def spread(c):
    c = np.sort(c.astype(float)); n = len(c)
    # E|c_i - c_j| over ordered pairs i != j, via sorted values
    w = 2 * np.arange(1, n + 1) - n - 1
    return 2 * float((w * c).sum()) / (n * (n - 1))


def main():
    rows = []
    for ds in MAIN9:
        X, y = load(ds)
        sel = pd.read_csv(os.path.join(RES, f"{ds}_selection.csv"))
        sel = sel[sel.Method == "CASPER-t"].set_index("Fold")
        for f_i, (tr, _) in enumerate(folds(X, y), start=1):
            Xtr = X.iloc[tr]
            pre = FoldPreprocessor().fit(Xtr); Xp = pre.transform(Xtr)
            codes = Discretizer().fit(Xp).transform(Xp)
            mu = np.array(json.loads(sel.loc[f_i, "mu"]))
            if len(mu) != codes.shape[1] or len(mu) < 4:
                continue
            sp = np.array([spread(codes.iloc[:, j].values) for j in range(codes.shape[1])])
            F = np.nan_to_num(f_classif(Xp.values, y[tr])[0])
            rows.append(dict(Dataset=PRETTY[ds], fold=f_i, p=len(mu),
                             rho_mu_spread=spearmanr(mu, sp)[0], rho_mu_F=spearmanr(mu, F)[0],
                             rho_spread_F=spearmanr(sp, F)[0]))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mechanism_folds.csv"), index=False)
    print(R.groupby("Dataset", sort=False)[["p", "rho_mu_spread", "rho_mu_F", "rho_spread_F"]].median().round(2))


if __name__ == "__main__":
    main()
