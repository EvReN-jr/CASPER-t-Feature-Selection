"""Pre-registered analysis of results_seeds0-4.csv (PREREG.md), then exploratory summaries."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSICAL6 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR"]


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def boot_ci(x, level=0.90, B=10000, seed=0):
    rng = np.random.RandomState(seed); x = np.asarray(x)
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    a = (1 - level) / 2
    return np.quantile(m, a), np.quantile(m, 1 - a)


def main(path):
    d = pd.read_csv(os.path.join(HERE, path))
    key = ["seed", "idx"]
    M = d[d["mode"] == "matched"].pivot_table(index=key, columns="method", values="cRec")
    T = d[(d.method == "CASPER-t") & (d["mode"] == "own")].set_index(key)
    sig = T[~T.family.isin(["Null", "Parity"])]
    M = M.loc[sig.index]
    diff_rand = M["CASPER-t"] - M["Random-K"]
    diff_med = M["CASPER-t"] - M[CLASSICAL6].median(axis=1)
    ins = sig.in_scope

    print(f"signal tasks: {len(sig)}, in scope: {int(ins.sum())}, out of scope: {int((~ins).sum())}")
    print("in-scope tasks by family:\n", sig[ins].family.value_counts().to_string(), "\n")

    xor = sig.family == "XOR"
    p1 = mannwhitneyu(diff_rand[ins], diff_rand[~ins], alternative="greater").pvalue
    p2 = wilcoxon(diff_rand[ins], alternative="greater").pvalue
    d4 = M["CASPER-t"][xor] - M["ANOVA"][xor]
    p4 = wilcoxon(d4, alternative="greater").pvalue if (d4 != 0).any() else 1.0
    adj = holm([p1, p2, p4])
    lo, hi = boot_ci(diff_med[ins])
    print("PRE-REGISTERED")
    print(f"H1 diff vs Random-K, in {diff_rand[ins].mean():+.3f} vs out {diff_rand[~ins].mean():+.3f}: "
          f"p={p1:.4f}, Holm {adj[0]:.4f} -> {'holds' if adj[0] < .05 else 'not supported'}")
    print(f"H2 in-scope diff vs Random-K {diff_rand[ins].mean():+.3f}: p={p2:.4f}, Holm {adj[1]:.4f} -> "
          f"{'holds' if adj[1] < .05 else 'not supported'}")
    print(f"H3 in-scope diff vs median classical {diff_med[ins].mean():+.3f}, 90% CI [{lo:+.3f}, {hi:+.3f}] -> "
          f"{'equivalent (within +-0.05)' if lo > -.05 and hi < .05 else 'not shown equivalent'}")
    print(f"H4 XOR CASPER-t minus ANOVA cRec {d4.mean():+.3f}: p={p4:.4f}, Holm {adj[2]:.4f} -> "
          f"{'holds' if adj[2] < .05 else 'not supported'}")

    print("\nEXPLORATORY")
    pd.set_option("display.width", 250, "display.precision", 3)
    fam = pd.DataFrame({"tasks": sig.groupby("family").size(), "in_scope": sig.groupby("family").in_scope.mean(),
                        "resolved": sig.groupby("family").resolved.mean(),
                        "K/p": (sig.K / sig.p).groupby(sig.family).mean()})
    for m in ["CASPER-t", "Random-K"] + CLASSICAL6 + ["NRS"]:
        fam[m] = M[m].groupby(sig.family).mean()
    print("matched-K cRec by family\n", fam.round(2).to_string(), "\n")

    A = d[(d["mode"] == "matched") & ~d.family.isin(["Null", "Parity"])].pivot_table(
        index="family", columns="method", values="rank_AUC")
    print("ranking AUC by family\n", A[["CASPER-t"] + CLASSICAL6 + ["NRS"]].round(2).to_string(), "\n")

    own = d[(d["mode"] == "own") & ~d.family.isin(["Null", "Parity"])].groupby(["method"])[
        ["K", "cRec", "cF1", "power", "FDP", "FDP_ind"]].mean()
    print("own stopping point, signal tasks\n", own.round(3).to_string(), "\n")
    nul = d[(d["mode"] == "own") & (d.family == "Null")].groupby("method")[["FWER", "FSR"]].mean()
    print("null tasks\n", nul.round(3).to_string(), "\n")
    tm = d[d.method == "CASPER-t"].drop_duplicates(key).groupby("p").casper_seconds.agg(["median", "max"])
    print("CASPER-t seconds by p\n", tm.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_seeds0-4.csv")
