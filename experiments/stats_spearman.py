"""RQ4: Spearman rank correlation of SRE and raw synthetic share with final NLL.

Uses the runs with a non-zero synthetic share in results_srb.json.
"""
import json
import os

from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results_srb.json")) as f:
    runs = [r for r in json.load(f)["runs"] if r["share"] > 0]
nll = [r["final_nll"] for r in runs]
for key, label in (("final_sre", "SRE"), ("share", "synthetic share")):
    rho = spearmanr([r[key] for r in runs], nll)[0]
    print(f"{label:16s} rho = {rho:.3f}  (n = {len(runs)})")
