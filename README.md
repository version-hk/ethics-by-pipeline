# Ethics-by-Pipeline: experiment artifacts

Code, raw results and figures for the paper *Ethics-by-Pipeline: Operationalizing Generative AI
Ethics Through Ethical Lineage Contracts, Data-Ethics SLOs, and Synthetic Recursion Budgets*
(H. S. Suresh Chandra Kumar and A. F. Mohammad).

## Layout

| Path | Contents | Paper |
|---|---|---|
| `experiments/exp_lineage.py` | Contract propagation, revocation, overhead (3 seeds) | RQ1-RQ3, Table III, Fig. 2 |
| `experiments/exp_srb.py` | Synthetic Recursion Budget study (10 seeds) | RQ4, Table IV, Fig. 3 |
| `experiments/make_figures.py` | Aggregation, Welch t-tests, figures | Figs. 1-3 |
| `experiments/stats_spearman.py` | Rank correlations | RQ4 |
| `experiments/results_*.json`, `summary.json`, `log_*.txt` | Results reported in the paper | |
| `figures/` | Figures used in the paper | |

## Run

```bash
pip install -r requirements.txt
cd experiments
python exp_lineage.py results_lineage.json
python exp_srb.py results_srb.json
python make_figures.py    # writes summary.json and ../figures
python stats_spearman.py
```

Running these overwrites the committed results and figures.

## Reproducibility notes

Seeds are fixed. A rerun on Linux with Python 3.13, NumPy 2.5.3, scikit-learn 1.9.1 and
Matplotlib 3.11.2 gave:

- **RQ1-RQ2:** detection and discovery rates identical to the committed results.
- **RQ3:** timings depend on hardware.
- **RQ4:** some values differ from Table IV (mean NLL by up to about 0.01, mean rare-mode
  error by up to about 0.05), plausibly from library or platform differences compounding over
  20 recursive generations. The qualitative findings were unchanged.
