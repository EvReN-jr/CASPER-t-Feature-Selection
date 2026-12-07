# Pre-registered simulation and score diagnosis (Sections 4.13 and 4.14 of the article)

This folder holds the simulation over fifteen structural families and the comparison of five scores
under the CASPER-t elimination rule. All files are kept exactly as they were run. The SHA-256 values in
`prereg_log.txt` were recorded **before** the corresponding runs and match the files in this folder.

## Pre-registration

`PREREG.md` (first study) and `PREREG_confirm.md` (confirmation) are the binding documents. They were
written in Turkish and cannot be edited without breaking their hashes. English summary:

**First study (`PREREG.md`, seeds 0-4, 175 tasks).**
- Scope rule, derived from the real datasets: `p <= 30` and `resolved >= 0.55`. Here `resolved` is the
  share of features whose mean drop differs from the median drop by more than two Monte Carlo standard errors.
- Hypotheses on the 135 signal tasks, all tested at the matched cardinality K:
  - H1: the gain in group recall over Random-K is larger inside the scope than outside it (Mann-Whitney).
  - H2: the gain is positive inside the scope (Wilcoxon).
  - H3: inside the scope, CASPER-t is practically equivalent to the median of six classical rankings
    (90% bootstrap interval within +-0.05).
  - H4: on the XOR family, CASPER-t is better than ANOVA (Wilcoxon).
- H1, H2 and H4 were tested one-sided with Holm adjustment. H3 is an equivalence criterion.
- **Result:** none of the four hypotheses is supported (`analyze.py`).

**Score development (`run_scores.py`, seeds 0-4).** Five scores were compared under the same elimination
rule and the same permutations. The selection criterion was fixed in the docstring before the run: the
highest mean ranking AUC over the signal tasks. The selected score is `memT_ms`: graded rough membership
on tolerance classes, averaged over several thresholds.

**Confirmation (`PREREG_confirm.md`, unseen seeds 5-9).** Hypotheses for `memT_ms`:
- C1: its ranking AUC is higher than that of the CASPER-t score.
- C2: it is equivalent to the median of five classical rankings in group recall (+-0.05).
- C3: it is better than Random-K in group recall.
- C4: on XOR, it is better than the median of the five classical rankings.

C1, C3 and C4 are one-sided Wilcoxon tests with Holm adjustment; C2 is an equivalence criterion. See
`analyze_confirm.py`.
- **Result:** all four hold on the 135 unseen signal tasks (AUC 0.956 vs 0.490; difference to the
  classical median +0.032, 90% CI [+0.017, +0.049]; +0.270 over Random-K; XOR +0.133, Holm p = 0.023).

## Files

| File | Content |
|---|---|
| `synth_families.py` | generators of the fifteen families (re-implemented from a textual description; parameters not given there are fixed in the code) |
| `run_synth_families.py` | CASPER-t, Boruta and seven rankings on every task |
| `analyze.py` | pre-registered analysis of the first study, then exploratory summaries |
| `run_scores.py`, `analyze_scores.py` | the five-score comparison |
| `analyze_confirm.py` | pre-registered analysis of the confirmation |
| `make_tex_tables.py` | the rows of Tables 19 and 20 of the article |
| `results_seeds0-4.csv`, `scores_dev.csv`, `scores_confirm.csv` | outputs |
| `debug_*.csv` | debug runs on seed 99, seen before the pre-registration and excluded from every analysis |
| `*.log` | console logs of the runs |

The folder `../scope_analysis/` derives the scope rule from the stored results of the real datasets
(`diagnostics.py`). `mechanism.py` is an exploratory check that was not supported.

## Running

The scripts were frozen with an absolute path to `../code` in the constant `CODE`. To run them on
another machine, change that one line, or the `REPO` / `CODE` constants in `../scope_analysis/*.py`.
Doing so changes the file hashes, so keep the frozen copies for verification.

Extra packages used here (pinned in `../requirements.txt`): `Boruta==0.4.3`, `mrmr_selection==0.2.8`.

```
python run_synth_families.py --seeds 0 1 2 3 4 --jobs 4 --out results_seeds0-4.csv
python analyze.py results_seeds0-4.csv
python run_scores.py --seeds 0 1 2 3 4 --jobs 4 --out scores_dev.csv
python run_scores.py --seeds 5 6 7 8 9 --jobs 4 --out scores_confirm.csv
python analyze_confirm.py scores_confirm.csv
python make_tex_tables.py                   # Table 19
python make_tex_tables.py scores_dev.csv      # Table 20, development block
python make_tex_tables.py scores_confirm.csv  # Table 20, confirmation block
```
