"""Run CASPER-t and the comparison selectors on the HiGKT simulation families.

Usage:  python run_synth_families.py --seeds 0 1 2 3 4 --jobs 4 --out results.csv
        python run_synth_families.py --seeds 99 --tasks 0 9 --out debug.csv   (debug seed, not analysed)

Per task (selection on a stratified 70% part, as in HiGKT):
  * CASPER-t (paper defaults) on Jenks codes; its own subset, its ranking (mu), the scope diagnostics
    p and `resolved` (share of features whose mean drop differs from the median drop by more than 2 SE).
  * Boruta at its own stopping point (an empty selection is allowed).
  * Rankings truncated at CASPER-t's K: ANOVA, MI, LASSO, RF, ReliefF, mRMR, NRS (Hu), Random-K (200 draws).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r"C:\Users\LENOVO\Desktop\Casper Revision1\experiments\codes\CASPER-t-Feature-Selection-main\code"
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from synth_families import make_task  # noqa: E402

RANKERS = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR", "NRS"]


def set_metrics(S, kind, group):
    S = np.asarray(sorted(set(int(i) for i in S)), int)
    rel = group >= 0
    gids = np.unique(group[rel])
    k = len(S)
    out = dict(K=k, FWER=float(k > 0), FSR=k / len(kind))
    if len(gids) == 0:
        return out
    hit_groups = np.unique(group[S][group[S] >= 0]) if k else np.array([])
    crec = len(hit_groups) / len(gids)
    gprec = rel[S].mean() if k else 0.0
    out.update(cRec=crec, gPrec=gprec, cF1=0.0 if crec + gprec == 0 else 2 * crec * gprec / (crec + gprec),
               power=rel[S].sum() / rel.sum() if k else 0.0,
               FDP=(~rel[S]).mean() if k else 0.0,
               FDP_ind=(kind[S] == "noise").mean() if k else 0.0)
    return out


def rank_auc(order, group):
    rel = (group >= 0).astype(int)
    if rel.min() == rel.max():
        return np.nan
    score = np.empty(len(order)); score[np.asarray(order)] = np.arange(len(order), 0, -1)
    return roc_auc_score(rel, score)


def boruta_own(X, y):
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_jobs=1, class_weight="balanced", max_depth=5, random_state=42)
    b = BorutaPy(rf, n_estimators="auto", random_state=42, max_iter=50, verbose=0).fit(X, y)
    return np.where(b.support_)[0]


def run_task(seed, idx, threads=1):
    from exp_common import Discretizer, set_threads
    from casper_core import CasperSelector
    import baselines as B
    set_threads(threads)
    t = make_task(seed, idx)
    X, y, kind, group = t["X"], t["y"], t["kind"], t["group"]
    n, p = X.shape
    tr, _ = train_test_split(np.arange(n), train_size=0.7, stratify=y, random_state=1000 * seed + idx)
    Xtr = pd.DataFrame(X[tr], columns=[f"f{j}" for j in range(p)]); ytr = y[tr]
    base = dict(family=t["family"], seed=seed, idx=idx, p=p, n=n, n_train=len(tr),
                n_classes=len(np.unique(y)), n_rel=int((group >= 0).sum()),
                n_groups=len(np.unique(group[group >= 0])))
    rows = []

    t0 = time.time()
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    cs = CasperSelector().fit(Xd, ytr)
    sec = time.time() - t0
    mu, se = cs.mu_, cs.se_
    resolved = float(np.mean(np.abs(mu - np.median(mu)) > 2 * se))
    K = len(cs.support_idx_)
    diag = dict(gamma_base=cs.gamma_base_, eps_rel=cs.eps_star_ / p, resolved=resolved,
                pos_mu=float(np.mean(mu > 0)), K_casper=K, casper_seconds=sec,
                in_scope=bool(p <= 30 and resolved >= 0.55))
    order = list(np.argsort(-mu, kind="stable"))
    rows.append(dict(base, **diag, method="CASPER-t", mode="own", seconds=sec, rank_AUC=rank_auc(order, group),
                     **set_metrics(cs.support_idx_, kind, group)))

    # Boruta, own stopping point
    t0 = time.time()
    try:
        S = boruta_own(Xtr.values, ytr)
        rows.append(dict(base, **diag, method="Boruta", mode="own", seconds=time.time() - t0,
                         **set_metrics(S, kind, group)))
    except Exception as e:  # noqa: BLE001
        print("boruta failed", seed, idx, e, flush=True)

    # rankings at CASPER-t's K
    ranks = {}
    for nm, (r, _, s) in B.fast_classical(Xtr, ytr).items():
        ranks[nm] = (r, s)
    r, _, s = B.mrmr(Xtr, ytr); ranks["mRMR"] = (r, s)
    r, _, s = B.nrs_hu(Xtr, ytr); ranks["NRS"] = (r, s)
    for nm in RANKERS:
        r, s = ranks[nm]
        rows.append(dict(base, **diag, method=nm, mode="matched", seconds=s, rank_AUC=rank_auc(r, group),
                         **set_metrics(r[:K], kind, group)))
    rows.append(dict(base, **diag, method="CASPER-t", mode="matched", seconds=sec, rank_AUC=rank_auc(order, group),
                     **set_metrics(order[:K], kind, group)))
    draws = pd.DataFrame([set_metrics(d, kind, group) for d in B.random_k(p, K, 200, 1000 * seed + idx)]).mean()
    rows.append(dict(base, **diag, method="Random-K", mode="matched", seconds=0.0, rank_AUC=0.5, **draws.to_dict()))
    print(f"seed {seed} task {idx:2d} {t['family']:<18} p={p:3d} K={K:3d} resolved={resolved:.2f} "
          f"casper {sec:6.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [(s, i) for s in a.seeds for i in (a.tasks if a.tasks else range(35))]
    res = Parallel(n_jobs=a.jobs, verbose=0)(delayed(run_task)(s, i) for s, i in tasks)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(os.path.join(HERE, a.out), index=False)
    print("wrote", len(df), "rows")


if __name__ == "__main__":
    main()
