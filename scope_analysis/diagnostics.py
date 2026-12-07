"""Scope analysis for CASPER-t (Revision 1, step 1).

Per dataset: label-free / training-only diagnostics taken from the stored
CASPER-t fits, and test-fold outcomes. Question: do the diagnostics, which can
be computed before any test result is seen, predict where CASPER-t works?

Reads only the stored result CSVs of the repository; writes CSVs next to this file.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = r"C:\Users\LENOVO\Desktop\Casper Revision1\experiments\codes\CASPER-t-Feature-Selection-main\results"
OUT = os.path.dirname(os.path.abspath(__file__))

MAIN = ["cyron", "diabet", "kanser", "parkinson", "sonar", "banknote", "phoneme", "htru2", "magic"]
HIGH = ["ozone", "hillvalley", "mfeat", "usps", "madeline", "philippine", "madelon"]
NICE = dict(cyron="Cryotherapy", diabet="Diabetes", kanser="Breast Cancer", parkinson="Parkinson's",
            sonar="Sonar", banknote="Banknote", phoneme="Phoneme", htru2="HTRU2", magic="MAGIC",
            ozone="Ozone", hillvalley="Hill-Valley", mfeat="MFeat", usps="USPS", madeline="Madeline",
            philippine="Philippine", madelon="Madelon")
# classical rankings truncated at CASPER-t's K (no rough-set / granular-ball, no Random-K)
CLASSICAL = ["ANOVA", "MI", "LASSO", "RF", "GB", "RFE", "SHAP", "ReliefF", "StdPFI", "mrmr", "boruta"]
KAPPA = 1.5


def nogueira(sel_sets, universe):
    """Nogueira et al. (2018) stability over folds."""
    M = len(sel_sets)
    idx = {f: i for i, f in enumerate(universe)}
    Z = np.zeros((M, len(universe)))
    for m, s in enumerate(sel_sets):
        for f in s:
            Z[m, idx[f]] = 1
    p = len(universe)
    kbar = Z.sum(1).mean()
    pf = Z.mean(0)
    s2 = M / (M - 1) * pf * (1 - pf)
    denom = (kbar / p) * (1 - kbar / p)
    return float(1 - s2.mean() / denom) if denom > 0 else np.nan


def fold_diagnostics(row):
    mu = np.array(json.loads(row["mu"]))
    se = np.array(json.loads(row["se"]))
    p = len(mu)
    q1, med, q3 = np.percentile(mu, [25, 50, 75])
    t = (mu - q1) / np.where(se > 0, se, np.nan)
    return dict(
        p=p,
        gamma_base=row["gamma_base"],
        eps_rel=row["eps"] / p,                     # threshold per feature (codes are 0..6)
        n_top=row["n_top"],
        pos_mu=float(np.mean(mu > 0)),              # share of features whose permutation lowers gamma
        mean_mu=float(np.mean(mu)),
        # spread of the scores relative to Monte Carlo noise: can the score separate features at all?
        spread_snr=float((q3 - q1) / np.median(se)) if np.median(se) > 0 else np.nan,
        resolved=float(np.mean(np.abs(mu - med) > 2 * se)),   # share of features resolved from the median
        K=int(row["K"]),
        Kp=row["K"] / p,
    )


def acc_table(metrics):
    """classifier-averaged accuracy per (fold, method), matched + own CASPER-t + ALL."""
    m = metrics[metrics.Classifier != "HYBRID"]          # paper averages the seven base classifiers
    m = m[(m.Kind.isin(["all", "matched"])) | (m.Method == "CASPER-t")]
    return m.groupby(["Fold", "Method"]).ACCU.mean().unstack() * 100


def analyse(ds, folder):
    sel = pd.read_csv(os.path.join(REPO, folder, f"{ds}_selection.csv"))
    met = pd.read_csv(os.path.join(REPO, folder, f"{ds}_metrics.csv"))
    c = sel[sel.Method == "CASPER-t"].sort_values("Fold")
    diag = pd.DataFrame([fold_diagnostics(r) for _, r in c.iterrows()], index=c.Fold.values)

    acc = acc_table(met)
    classical = [m for m in CLASSICAL if m in acc.columns]
    per_fold = pd.DataFrame({
        "d_all": acc["CASPER-t"] - acc["ALL"],
        "d_rand": acc["CASPER-t"] - acc["Random-K"],
        "d_med_classical": acc["CASPER-t"] - acc[classical].median(axis=1),
        "d_best_classical": acc["CASPER-t"] - acc[classical].max(axis=1),
    })
    # dataset-level: best classical chosen on the mean over folds (as in the paper's tables)
    means = acc.mean()
    best_name = means[classical].idxmax()

    sets = [json.loads(f) for f in c.Features]
    universe = sorted(set().union(*[set(json.loads(f)) for f in sel.Features.dropna()]))
    fold_level = diag.join(per_fold).assign(Dataset=ds)

    summary = dict(
        Dataset=NICE[ds], key=ds, group="main" if ds in MAIN else "high",
        p=float(np.median(diag.p)), n_top=float(np.median(diag.n_top)),
        gamma_base=diag.gamma_base.mean(), gamma_base_min=diag.gamma_base.min(),
        gamma_base_max=diag.gamma_base.max(),
        eps_rel=diag.eps_rel.mean(), pos_mu=diag.pos_mu.mean(), spread_snr=diag.spread_snr.median(),
        resolved=diag.resolved.mean(), Kp=diag.Kp.mean(),
        acc_all=means["ALL"], acc_casper=means["CASPER-t"], acc_rand=means["Random-K"],
        best_classical=best_name, acc_best=means[best_name],
        d_all=means["CASPER-t"] - means["ALL"],
        d_rand=means["CASPER-t"] - means["Random-K"],
        d_med_classical=per_fold.d_med_classical.mean(),
        d_best=means["CASPER-t"] - means[best_name],
        rank_casper=float(acc[classical + ["CASPER-t", "Random-K"]].rank(axis=1, ascending=False)["CASPER-t"].mean()),
        n_methods=len(classical) + 2,
        nogueira=nogueira(sets, universe),
    )
    return summary, fold_level


def main():
    rows, folds = [], []
    for ds in MAIN:
        s, f = analyse(ds, "main"); rows.append(s); folds.append(f)
    for ds in HIGH:
        s, f = analyse(ds, "highdim_full"); rows.append(s); folds.append(f)
    S = pd.DataFrame(rows)
    ov = pd.read_csv(os.path.join(REPO, "labelnull_overlap", "summary.csv"))
    ov["excess_null_jaccard"] = ov.J_null - ov.J_random
    S = S.merge(ov[["Dataset", "excess_null_jaccard"]].rename(columns={"Dataset": "key"}), on="key", how="left")
    F = pd.concat(folds)
    S.to_csv(os.path.join(OUT, "dataset_diagnostics.csv"), index=False)
    F.to_csv(os.path.join(OUT, "fold_diagnostics.csv"), index_label="Fold")

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
    cols = ["Dataset", "p", "n_top", "gamma_base", "eps_rel", "pos_mu", "spread_snr", "resolved", "Kp",
            "excess_null_jaccard", "nogueira", "d_all", "d_rand", "d_med_classical", "d_best", "best_classical",
            "rank_casper"]
    print(S[cols].to_string(index=False))

    diags = ["p", "n_top", "gamma_base", "eps_rel", "pos_mu", "spread_snr", "resolved", "nogueira"]
    outs = ["d_rand", "d_med_classical", "d_best", "d_all"]
    for label, sub in [("all 16", S), ("main 9", S[S.group == "main"])]:
        print(f"\nSpearman (datasets, {label})")
        tab = pd.DataFrame({o: [spearmanr(sub[d], sub[o], nan_policy="omit")[0] for d in diags] for o in outs},
                           index=diags)
        print(tab.round(2).to_string())
    print("\nSpearman (folds, main 9, pooled; folds are not independent)")
    Fm = F[F.Dataset.isin(MAIN)]
    fd = [d for d in diags if d in Fm]
    fo = ["d_rand", "d_med_classical", "d_best_classical", "d_all"]
    tab = pd.DataFrame({o: [spearmanr(Fm[d], Fm[o], nan_policy="omit")[0] for d in fd] for o in fo}, index=fd)
    print(tab.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
