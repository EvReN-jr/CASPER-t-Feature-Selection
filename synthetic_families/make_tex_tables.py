"""LaTeX tables for the manuscript from the stored simulation outputs (no new runs)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C6 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR"]
C5 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF"]
ORDER = ["Linear", "Three-class", "Many-class", "Heteroscale", "Redundant", "Block signal", "Correlated blocks",
         "Complementary", "Proxy", "XOR", "Dense multi-factor", "Many-weak", "Sonar-like"]


def fam_table():
    d = pd.read_csv(os.path.join(HERE, "results_seeds0-4.csv"))
    sig = d[~d.family.isin(["Null", "Parity"])]
    M = sig[sig["mode"] == "matched"]
    crec = M.pivot_table(index=["seed", "idx"], columns="method", values="cRec")
    auc = M.pivot_table(index=["seed", "idx"], columns="method", values="rank_AUC")
    fam = M.drop_duplicates(["seed", "idx"]).set_index(["seed", "idx"]).family
    crec["med6"] = crec[C6].median(axis=1)
    lines = []
    for f in ORDER:
        i = fam[fam == f].index
        a, c = auc.loc[i].mean(), crec.loc[i].mean()
        lines.append(f"{f} ({len(i)}) & {a['CASPER-t']:.2f} & {a['ANOVA']:.2f} & {a['RF']:.2f} & {a['ReliefF']:.2f} & "
                     f"{c['CASPER-t']:.2f} & {c['Random-K']:.2f} & {c['med6']:.2f} \\\\")
    a, c = auc.mean(), crec.mean()
    lines.append("\\midrule")
    lines.append(f"All signal tasks (135) & {a['CASPER-t']:.2f} & {a['ANOVA']:.2f} & {a['RF']:.2f} & {a['ReliefF']:.2f} & "
                 f"{c['CASPER-t']:.2f} & {c['Random-K']:.2f} & {c['med6']:.2f} \\\\")
    print("\n".join(lines))
    own = d[(d["mode"] == "own")]
    s = own[~own.family.isin(["Null", "Parity"])].groupby("method")[["K", "cRec", "cF1", "power", "FDP"]].mean()
    n = own[own.family == "Null"].groupby("method")[["FWER", "FSR"]].mean()
    print(s.round(3), "\n", n.round(3))
    kp = (own[own.method == "CASPER-t"].K / own[own.method == "CASPER-t"].p)
    print("CASPER-t K/p signal+null", kp.mean().round(3))


def score_table(path):
    d = pd.read_csv(os.path.join(HERE, path))
    sig = d[~d.family.isin(["Null", "Parity"])].copy()
    sig["med5"] = sig[[f"cRec_{m}" for m in C5]].median(axis=1)
    sig["d_rand"] = sig.cRec_matched - sig.cRec_Random
    sig["d_class"] = sig.cRec_matched - sig.med5
    names = {"op": "$\\gamma$ on $N(x)$, binary (\\CASPERt{})", "memN": "membership on $N(x)$, graded",
             "memT": "membership on $T(x)$, graded", "memT_ms": "membership on $T(x)$, graded, multi-scale",
             "knn10": "10 nearest neighbours, graded"}
    for k in ["op", "memN", "memT", "memT_ms", "knn10"]:
        g = sig[sig.score == k]
        fa = g.groupby("family").rank_AUC.mean()
        nul = d[(d.family == "Null") & (d.score == k)].own_FSR.mean()
        print(f"{names[k]} & {g.rank_AUC.mean():.2f} & {fa['Proxy']:.2f} & {fa['Redundant']:.2f} & {fa['XOR']:.2f} & "
              f"{g.d_rand.mean():+.2f} & {g.d_class.mean():+.2f} & {nul:.2f} \\\\")


if __name__ == "__main__":
    fam_table() if (len(sys.argv) < 2) else score_table(sys.argv[1])
