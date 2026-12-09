"""Experiment 2: Synthetic Recursion Budget vs. depth-blind controls (RQ4, H1).

Following the Gaussian-mixture setting of Shumailov et al. (Nature 2024), a
generative model (GMM) is re-trained for T generations.  At each generation the
training set has fixed size n with a fixed synthetic share s; the remaining
(1-s)n samples are drawn from a *finite* human-origin corpus.  Every synthetic
sample carries generation depth g = 1 + max depth of the generating model's
training data.

Policies (identical volume n and identical synthetic share s):
  latest  : synthetic samples come from the most recent model (what naturally
            happens when re-scraping a contaminated corpus).
  uniform : percentage cap only -- synthetic samples drawn uniformly from the
            accumulated synthetic pool, ignoring depth.
  srb     : depth-aware Synthetic Recursion Budget -- synthetic samples drawn
            shallowest-first (subject to availability), so SRE is minimised.

Metrics on the final generation model: held-out NLL on human data, rare-mode
mass ratio (model mass in the rare region / true mass), and SRE of the final
training set.
"""
import json
import sys

import numpy as np
from sklearn.mixture import GaussianMixture

W = np.array([0.45, 0.35, 0.12, 0.05, 0.03])
MU = np.array([-4.0, 0.0, 4.0, 8.0, 12.0])
SD = np.array([1.0, 1.0, 1.0, 0.8, 0.8])
RARE_LO = 6.0      # rare region = components at 8 and 12
LAMBDA, GCAP = 1.0, 10


def sample_true(rng, n):
    k = rng.choice(len(W), n, p=W)
    return rng.normal(MU[k], SD[k])


def true_rare_mass(rng):
    x = sample_true(rng, 400_000)
    return float((x > RARE_LO).mean())


def fit(x, seed):
    m = GaussianMixture(5, n_init=2, random_state=seed, reg_covar=1e-3)
    m.fit(x.reshape(-1, 1))
    return m


def rare_mass(m, rng):
    x, _ = m.sample(200_000)
    return float((x[:, 0] > RARE_LO).mean())


def sre(depth, synthetic):
    s = synthetic.astype(float)
    return float((s * (1 + LAMBDA * np.minimum(depth, GCAP))).sum() / ((1 + LAMBDA * GCAP) * len(depth)))


def run(policy, s, seed, T=20, n=300, real_corpus=1500):
    rng = np.random.default_rng(seed)
    corpus = sample_true(rng, real_corpus)
    test = sample_true(np.random.default_rng(10_000 + seed), 20_000)
    pool_x, pool_g, pool_t = np.empty(0), np.empty(0, int), np.empty(0, int)
    n_syn = int(round(s * n))
    # generation 0: human data only
    x = rng.choice(corpus, n, replace=False)
    d = np.zeros(n, int)
    syn = np.zeros(n, bool)
    hist = []
    for t in range(T + 1):
        m = fit(x, seed * 100 + t)
        hist.append({"t": t, "nll": float(-m.score(test.reshape(-1, 1))), "sre": sre(d, syn)})
        if t == T:
            break
        out_depth = int(d.max()) + 1 if syn.any() else 1
        gx, _ = m.sample(n)
        pool_x = np.concatenate([pool_x, rng.permutation(gx[:, 0])])
        pool_g = np.concatenate([pool_g, np.full(n, out_depth)])
        pool_t = np.concatenate([pool_t, np.full(n, t)])
        # next training set
        if policy == "latest":
            cand = np.flatnonzero(pool_t == t)
            pick = rng.choice(cand, n_syn, replace=False)
        elif policy == "uniform":
            pick = rng.choice(len(pool_x), n_syn, replace=False)
        elif policy == "srb":
            order = np.lexsort((rng.random(len(pool_g)), pool_g))  # shallowest first, random ties
            pick = order[:n_syn]
        else:
            raise ValueError(policy)
        human = rng.choice(corpus, n - n_syn, replace=False)
        x = np.concatenate([human, pool_x[pick]])
        d = np.concatenate([np.zeros(n - n_syn, int), pool_g[pick]])
        syn = np.concatenate([np.zeros(n - n_syn, bool), np.ones(n_syn, bool)])
    return {"final_nll": hist[-1]["nll"], "final_sre": hist[-1]["sre"],
            "rare_mass": rare_mass(m, rng), "nll_curve": [h["nll"] for h in hist],
            "max_depth": int(d.max())}


def main(out):
    truth_rare = true_rare_mass(np.random.default_rng(0))
    shares = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90]
    seeds = range(10)
    res = {"true_rare_mass": truth_rare, "runs": []}
    for s in shares:
        for pol in (["latest"] if s == 0 else ["latest", "uniform", "srb"]):
            for sd in seeds:
                r = run(pol, s, sd)
                r.update(policy=pol if s > 0 else "human_only", share=s, seed=sd,
                         rare_ratio=r["rare_mass"] / truth_rare)
                res["runs"].append(r)
            rs = [x for x in res["runs"] if x["share"] == s and x["policy"] == (pol if s > 0 else "human_only")]
            print(f"s={s:.2f} {pol:8s} NLL={np.mean([x['final_nll'] for x in rs]):.3f}±{np.std([x['final_nll'] for x in rs]):.3f} "
                  f"rareErr={np.mean([abs(np.log(max(x['rare_ratio'], 1e-3))) for x in rs]):.3f} "
                  f"SRE={np.mean([x['final_sre'] for x in rs]):.3f} depth={np.mean([x['max_depth'] for x in rs]):.1f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_srb.json")
