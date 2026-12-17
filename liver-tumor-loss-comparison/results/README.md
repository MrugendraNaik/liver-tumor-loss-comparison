# Results

Per-case results of the cross-validation runs reported in the paper.

- `eval/per_case_<loss>_fold<k>.csv`: one row per validation volume, variant (raw / lcc) and class
  (liver, liver_union, tumor), with DSC, IoU, precision, recall, HD95 and ASSD (mm).
- `eval/stats_summary.csv`, `eval/stats_pairwise.csv`: output of `stats_tests.py`
  (fold means ± SD, bootstrap CIs, Wilcoxon signed-rank tests with Holm correction).
- `history/<loss>_fold<k>.json`: training loss per epoch and validation DSC every 10 epochs (Figure 3).

Re-create the statistics with:

    python stats_tests.py --eval results/eval
