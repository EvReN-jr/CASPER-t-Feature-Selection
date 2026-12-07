"""Pre-registered confirmation analysis (PREREG_confirm.md) of scores_confirm.csv (seeds 5-9)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import holm, boot_ci  # noqa: E402

CLASSICAL5 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF"]


def main(path):
    d = pd.read_csv(os.path.join(HERE, path))
    sig = d[~d.family.isin(["Null", "Parity"])]
    W = sig[sig.score == "memT_ms"].set_index(["seed", "idx"])
    O = sig[sig.score == "op"].set_index(["seed", "idx"]).loc[W.index]
    med = W[[f"cRec_{m}" for m in CLASSICAL5]].median(axis=1)
    xor = W.family == "XOR"
    d1 = W.rank_AUC - O.rank_AUC
    d2 = W.cRec_matched - med
    d3 = W.cRec_matched - W.cRec_Random
    d4 = d2[xor]
    p = [wilcoxon(x, alternative="greater").pvalue if (x != 0).any() else 1.0 for x in (d1, d3, d4)]
    adj = holm(p)
    lo, hi = boot_ci(d2)
    print(f"signal tasks: {len(W)}")
    print(f"C1 rank AUC memT_ms {W.rank_AUC.mean():.3f} vs op {O.rank_AUC.mean():.3f}: p={p[0]:.2g}, Holm {adj[0]:.2g}"
          f" -> {'holds' if adj[0] < .05 else 'not supported'}")
    print(f"C2 matched cRec minus median classical {d2.mean():+.3f}, 90% CI [{lo:+.3f}, {hi:+.3f}] -> "
          f"{'equivalent (within +-0.05)' if lo > -.05 and hi < .05 else 'not shown equivalent'}")
    print(f"C3 matched cRec minus Random-K {d3.mean():+.3f}: p={p[1]:.2g}, Holm {adj[1]:.2g}"
          f" -> {'holds' if adj[1] < .05 else 'not supported'}")
    print(f"C4 XOR matched cRec minus median classical {d4.mean():+.3f}: p={p[2]:.2g}, Holm {adj[2]:.2g}"
          f" -> {'holds' if adj[2] < .05 else 'not supported'}")
    nul = d[(d.family == "Null")].groupby("score")[["own_FWER", "own_FSR"]].mean()
    own = sig.groupby("score")[["own_cF1", "own_power", "own_FDP"]].mean()
    print("\nDESCRIPTIVE\nnull tasks\n", nul.round(3).to_string(), "\nown stopping point\n", own.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scores_confirm.csv")
