"""EXPLORATORY (development seeds 0-4): alternative scores under the unchanged CASPER-t cut.

Every score s(D, y) is computed on the Jenks codes with the L1 distance; its permutation drop
  mu_f = s(base) - mean_r s(feature f permuted, replicate r)
uses the SAME permutations for all scores (common random numbers), N = 30. The cut is the paper's
rule t_f = (mu_f - Q1) / SE_f > 1.5.

Scores
  op       binary dependency on minimal neighbourhoods N(x) at eps*  (current CASPER-t, official selector)
  memT     graded rough membership |T(x) & [x]| / |T(x)| at eps*      (casper_core.gamma_mem)
  memT_ms  memT averaged over up to 8 thresholds of the eps grid at or below the median pairwise distance
  memN     graded rough membership on minimal neighbourhoods N(x) at eps*  (casper_core.gamma_memN)
  knn10    share of same-class objects among the 10 nearest neighbours (fixed neighbourhood size)

Selection criterion, fixed before this run: the score with the highest mean ranking AUC over the
135 signal tasks of seeds 0-4. It is confirmed afterwards on unseen seeds 5-9 under a new pre-registration.

Usage: python run_scores.py --seeds 0 1 2 3 4 --jobs 4 --out scores_dev.csv
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r"C:\Users\LENOVO\Desktop\Casper Revision1\experiments\codes\CASPER-t-Feature-Selection-main\code"
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from synth_families import make_task  # noqa: E402
from run_synth_families import set_metrics, rank_auc  # noqa: E402

SCORES = ["op", "memT", "memT_ms", "memN", "knn10"]
CLASSICAL5 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF"]
N_REP, KAPPA = 30, 1.5


def _closure(A):
    Af = A.astype(np.float32)
    return ~((Af @ (~A).astype(np.float32)) > 0.5)


def make_scorers(eps_star, eps_ms, same):
    def memT(D, e=eps_star):
        A = D <= e + 1e-12
        return float(((A & same).sum(1) / A.sum(1)).mean())

    def memT_ms(D):
        return float(np.mean([memT(D, e) for e in eps_ms]))

    def memN(D):
        N = _closure(D <= eps_star + 1e-12)
        return float(((N & same).sum(1) / N.sum(1)).mean())

    def knn10(D):
        Dk = D + np.diag(np.full(len(D), np.inf))
        # ties are broken by a fixed tiny jitter so that the neighbourhood size is exactly 10
        idx = np.argpartition(Dk + knn10.jit, 10, axis=1)[:, :10]
        return float(np.take_along_axis(same, idx, axis=1).mean())

    return dict(memT=memT, memT_ms=memT_ms, memN=memN, knn10=knn10)


def run_task(seed, idx):
    from exp_common import Discretizer, set_threads
    from casper_core import CasperSelector, tstat_rule, eps_grid
    import baselines as B
    set_threads(1)
    t = make_task(seed, idx)
    X, y, kind, group = t["X"], t["y"], t["kind"], t["group"]
    n, p = X.shape
    tr, _ = train_test_split(np.arange(n), train_size=0.7, stratify=y, random_state=1000 * seed + idx)
    Xtr = pd.DataFrame(X[tr], columns=[f"f{j}" for j in range(p)]); ytr = y[tr]
    C = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    base = dict(family=t["family"], seed=seed, idx=idx, p=p, n_train=len(tr))

    cs = CasperSelector().fit(C, ytr)
    eps_star = cs.eps_star_
    D0 = cdist(C, C, "cityblock")
    grid = np.array(eps_grid(D0))
    med = np.median(D0[np.triu_indices(len(D0), 1)])
    fine = grid[grid <= med]
    eps_ms = fine[np.unique(np.linspace(0, len(fine) - 1, min(8, len(fine))).round().astype(int))] if len(fine) else [eps_star]
    same = ytr[:, None] == ytr[None, :]
    sc = make_scorers(eps_star, eps_ms, same)
    sc["knn10"].jit = np.random.RandomState(7).rand(len(ytr), len(ytr)) * 1e-6

    rng = np.random.RandomState(1000 * seed + idx + 17)
    base_val = {k: f(D0) for k, f in sc.items()}
    drops = {k: np.empty((p, N_REP)) for k in sc}
    secs = {k: 0.0 for k in sc}
    for f in range(p):
        col = np.abs(C[:, f][:, None] - C[:, f][None, :])
        Dm = D0 - col
        for r in range(N_REP):
            cp = rng.permutation(C[:, f])
            Dp = Dm + np.abs(cp[:, None] - cp[None, :])
            for k, fn in sc.items():
                t0 = time.time(); drops[k][f, r] = base_val[k] - fn(Dp); secs[k] += time.time() - t0

    stats = {"op": (cs.mu_, cs.se_)}
    for k in sc:
        stats[k] = (drops[k].mean(1), drops[k].std(1) / np.sqrt(N_REP))

    ranks = {nm: r for nm, (r, _, s) in B.fast_classical(Xtr, ytr).items()}
    rows = []
    for k in SCORES:
        mu, se = stats[k]
        sel, _, _ = tstat_rule(mu, se, KAPPA)
        order = list(np.argsort(-mu, kind="stable"))
        K = len(sel)
        resolved = float(np.mean(np.abs(mu - np.median(mu)) > 2 * se))
        row = dict(base, score=k, K=K, resolved=resolved, in_scope=bool(p <= 30 and resolved >= 0.55),
                   rank_AUC=rank_auc(order, group), seconds=secs.get(k, np.nan),
                   **{f"own_{m}": v for m, v in set_metrics(sel, kind, group).items()},
                   cRec_matched=set_metrics(order[:K], kind, group).get("cRec", np.nan))
        for nm in CLASSICAL5:
            row[f"cRec_{nm}"] = set_metrics(ranks[nm][:K], kind, group).get("cRec", np.nan)
        rk = [set_metrics(d, kind, group).get("cRec", np.nan) for d in B.random_k(p, K, 200, 1000 * seed + idx)]
        row["cRec_Random"] = float(np.nanmean(rk)) if len(rk) else np.nan
        rows.append(row)
    print(f"seed {seed} task {idx:2d} {t['family']:<18} p={p:3d} " +
          " ".join(f"{r['score']}={r['rank_AUC']:.2f}" for r in rows if r['rank_AUC'] == r['rank_AUC']), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [(s, i) for s in a.seeds for i in (a.tasks if a.tasks else range(35))]
    # largest tasks first, so that the pool does not end on one long job
    tasks.sort(key=lambda si: -make_task(*si)["X"].shape[1])
    res = Parallel(n_jobs=a.jobs)(delayed(run_task)(s, i) for s, i in tasks)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(os.path.join(HERE, a.out), index=False)
    print("done")


if __name__ == "__main__":
    main()
