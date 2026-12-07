"""Summary of run_scores.py output (development or confirmation seeds)."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSICAL5 = ["ANOVA", "MI", "LASSO", "RF", "ReliefF"]


def main(path):
    d = pd.read_csv(os.path.join(HERE, path))
    pd.set_option("display.width", 250, "display.precision", 3)
    sig = d[~d.family.isin(["Null", "Parity"])].copy()
    sig["med_classical"] = sig[[f"cRec_{m}" for m in CLASSICAL5]].median(axis=1)
    sig["d_rand"] = sig.cRec_matched - sig.cRec_Random
    sig["d_class"] = sig.cRec_matched - sig.med_classical
    print("SELECTION CRITERION: mean ranking AUC over signal tasks")
    print(sig.groupby("score").rank_AUC.mean().sort_values(ascending=False).round(3).to_string(), "\n")
    s = sig.groupby("score")[["K", "rank_AUC", "cRec_matched", "cRec_Random", "med_classical", "d_rand", "d_class",
                             "own_cF1", "own_power", "own_FDP", "seconds"]].mean()
    s["K/p"] = (sig.K / sig.p).groupby(sig.score).mean()
    print("signal tasks, means\n", s.round(3).to_string(), "\n")
    print("ranking AUC by family\n", sig.pivot_table(index="family", columns="score", values="rank_AUC").round(2).to_string(), "\n")
    print("matched-K cRec minus median classical, by family\n",
          sig.pivot_table(index="family", columns="score", values="d_class").round(2).to_string(), "\n")
    nul = d[d.family == "Null"].groupby("score")[["own_FWER", "own_FSR"]].mean()
    print("null tasks\n", nul.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scores_dev.csv")
