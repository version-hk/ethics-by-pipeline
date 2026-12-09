"""Aggregate experiment results, compute statistics, and render IEEE-sized figures."""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a"}
INK, INK2, GRID = "#222222", "#555555", "#dddddd"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
})
SINGLE = 3.5  # IEEE column width (in)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    # two-sided p via Student-t survival (regularized incomplete beta)
    x = df / (df + t * t)
    p = betainc(df / 2, 0.5, x)
    return float(t), float(df), float(p)


def betainc(a, b, x, n=200):
    # continued fraction (Numerical Recipes) for regularized incomplete beta
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x > (a + 1) / (a + b + 2):
        return 1 - betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(n * 2):
        m = i // 2
        if i == 0: num = 1.0
        elif i % 2 == 0: num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else: num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d; d = 1 / d if abs(d) > 1e-30 else 1e30
        c = 1 + num / c if abs(c) > 1e-30 else 1e30
        f *= c * d
        if abs(1 - c * d) < 1e-12: break
    return front * (f - 1) / a


# ---------------------------------------------------------------- lineage
L = json.load(open(os.path.join(HERE, "results_lineage.json")))
EPS = list(L[0]["detection"].keys())
SYS = [("B1_doc_only", "B1 Documentation-only", C["orange"], "s", "--"),
       ("B2_primary_lineage", "B2 Primary lineage", C["aqua"], "^", "-."),
       ("ELC", "ELC (proposed)", C["blue"], "o", "-")]
summary = {"lineage": {}, "srb": {}}
for key, *_ in SYS:
    rec = np.array([[r["detection"][e][key]["recall"] for e in EPS] for r in L])
    prec = np.array([[r["detection"][e][key]["precision"] for e in EPS] for r in L])
    bytype = {}
    for t in L[0]["detection"]["0.0"][key]["recall_by_type"]:
        vals = [r["detection"]["0.0"][key]["recall_by_type"][t] for r in L]
        bytype[t] = float(np.mean(vals))
    summary["lineage"][key] = {"recall_mean": rec.mean(0).tolist(), "recall_sd": rec.std(0, ddof=1).tolist(),
                               "precision_min": float(prec.min()), "recall_by_type_eps0": bytype}
rev = np.array([[r["revocation"][e]["lineage_aware_discovery_rate"] for e in EPS] for r in L])
revv = np.array([[r["revocation"][e]["lineage_aware_vector_entry_rate"] for e in EPS] for r in L])
summary["lineage"]["revocation"] = {"discovery_mean": rev.mean(0).tolist(), "vector_mean": revv.mean(0).tolist(),
                                    "true_desc": [r["revocation"]["0.0"]["true_descendants"] for r in L],
                                    "query_ms_mean": float(np.mean([r["revocation"][e]["lineage_aware_query_ms"] for r in L for e in EPS]))}
ov = [r["overhead"] for r in L]
summary["lineage"]["overhead"] = {k: float(np.mean([o[k] for o in ov])) for k in ov[0]}
summary["lineage"]["scale"] = {k: L[0][k] for k in ("n_sources", "n_chunks", "n_gen", "n_training_candidates")}
summary["lineage"]["truth_violation_rate"] = float(np.mean([r["truth_violation_rate"] for r in L]))
summary["lineage"]["truth_by_type"] = L[0]["truth_by_type"]

x = list(range(len(EPS)))
fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.75), sharey=True)
ax = axes[0]
for key, lab, col, mk, ls in SYS:
    m = np.array(summary["lineage"][key]["recall_mean"])
    ax.plot(x, m, color=col, marker=mk, ls=ls, label=lab)
ax.set_xlabel("Lineage-edge loss rate (%)")
ax.set_ylabel("Recall / discovery rate")
ax.set_title("(a) Violation detection", loc="left")
ax.set_ylim(0.4, 1.03)
ax.set_xticks(x); ax.set_xticklabels(["0", "0.1", "1", "5"])
ax = axes[1]
ax.plot(x, rev.mean(0), color=C["blue"], marker="o", label="All descendants")
ax.plot(x, revv.mean(0), color=C["blue"], marker="D", ls=":", label="Vector-index entries")
ax.plot(x, [0] * len(x), color=C["orange"], marker="s", ls="--", label="Source-only deletion")
ax.set_xticks(x); ax.set_xticklabels(["0", "0.1", "1", "5"])
ax.set_xlabel("Lineage-edge loss rate (%)")
ax.set_title("(b) Revocation discovery", loc="left")
ax.set_ylim(-0.03, 1.03)
h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[1].get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.24), handlelength=2.4, columnspacing=1.0, fontsize=6.3)
fig.tight_layout(w_pad=0.6)
save(fig, "fig2_lineage")

# ---------------------------------------------------------------- SRB
S = json.load(open(os.path.join(HERE, "results_srb.json")))
runs = S["runs"]
shares = sorted({r["share"] for r in runs if r["share"] > 0})
POL = [("latest", "Unrestricted (latest)", C["orange"], "s", "--"),
       ("uniform", "Percentage cap (depth-blind)", C["aqua"], "^", "-."),
       ("srb", "SRB (depth-aware)", C["blue"], "o", "-")]
human = [r for r in runs if r["policy"] == "human_only"]
h_nll = np.array([r["final_nll"] for r in human])
h_rare = np.array([abs(math.log(max(r["rare_ratio"], 1e-3))) for r in human])
summary["srb"]["human_only"] = {"nll": float(h_nll.mean()), "nll_sd": float(h_nll.std(ddof=1)),
                                "rare_err": float(h_rare.mean()), "rare_err_sd": float(h_rare.std(ddof=1))}
summary["srb"]["true_rare_mass"] = S["true_rare_mass"]
tab = {}
for p, *_ in POL:
    tab[p] = {}
    for s in shares:
        rs = [r for r in runs if r["policy"] == p and r["share"] == s]
        nll = np.array([r["final_nll"] for r in rs]); re = np.array([abs(math.log(max(r["rare_ratio"], 1e-3))) for r in rs])
        sre = np.array([r["final_sre"] for r in rs]); dep = np.array([r["max_depth"] for r in rs])
        tab[p][str(s)] = {"nll": float(nll.mean()), "nll_sd": float(nll.std(ddof=1)), "rare_err": float(re.mean()),
                          "rare_err_sd": float(re.std(ddof=1)), "sre": float(sre.mean()), "depth": float(dep.mean()),
                          "nll_all": nll.tolist(), "rare_all": re.tolist(), "n": len(rs)}
summary["srb"]["table"] = tab
tests = {}
for s in shares:
    k = str(s)
    tests[k] = {
        "srb_vs_latest_nll": welch(tab["srb"][k]["nll_all"], tab["latest"][k]["nll_all"]),
        "srb_vs_uniform_nll": welch(tab["srb"][k]["nll_all"], tab["uniform"][k]["nll_all"]),
        "srb_vs_latest_rare": welch(tab["srb"][k]["rare_all"], tab["latest"][k]["rare_all"]),
        "srb_vs_uniform_rare": welch(tab["srb"][k]["rare_all"], tab["uniform"][k]["rare_all"]),
    }
summary["srb"]["welch_t_df_p"] = tests

fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.75))
xs = np.array(shares) * 100
off = {"latest": -1.2, "uniform": 0.0, "srb": 1.2}
for ax, metric, ylab, title in ((axes[0], "nll", "Held-out NLL (nats)", "(a) Fit to human data"),
                                (axes[1], "rare_err", r"|log rare-mass ratio|", "(b) Rare-mode error")):
    hm = summary["srb"]["human_only"][metric]
    ax.axhline(hm, color=INK2, lw=0.8, ls=(0, (1, 1.5)))
    for p, lab, col, mk, ls in POL:
        m = np.array([tab[p][str(s)][metric] for s in shares])
        sd = np.array([tab[p][str(s)][metric + "_sd"] for s in shares])
        se = sd / np.sqrt(tab[p][str(shares[0])]["n"])
        ax.errorbar(xs + off[p] * 1.5, m, yerr=se, color=col, marker=mk, ls=ls, capsize=1.5, elinewidth=0.7, label=lab)
    ax.set_xlabel("Synthetic share (%)")
    ax.set_ylabel(ylab); ax.set_title(title, loc="left")
    ax.set_xticks(xs); ax.set_xticklabels([f"{int(v)}" for v in xs])
axes[0].plot([], [], color=INK2, lw=0.8, ls=(0, (1, 1.5)), label="Human-only reference")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.24), handlelength=2.2, columnspacing=0.8, fontsize=6.3)
fig.tight_layout(w_pad=0.8)
save(fig, "fig3_srb")

json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1)

# ---------------------------------------------------------------- architecture
fig, ax = plt.subplots(figsize=(SINGLE, 3.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 112); ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec=INK2, lw=0.8, fs=6.6, bold=False, style="round,pad=0.4,rounding_size=1.2"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(x1, y1, x2, y2, ls="-", col=INK2, txt=None, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=col, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7, connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((x1 + x2) / 2 + 1, (y1 + y2) / 2, txt, fontsize=5.6, color=INK2, ha="left", va="center")


# planes
ax.set_ylim(0, 116)
ax.add_patch(FancyBboxPatch((1, 1), 59, 113, boxstyle="round,pad=0,rounding_size=2", fc="#f4f7fb", ec="#b8c7da", lw=0.6))
ax.add_patch(FancyBboxPatch((63, 1), 36, 113, boxstyle="round,pad=0,rounding_size=2", fc="#fbf4f0", ec="#e2c2b2", lw=0.6))
ax.text(30.5, 109.5, "DATA PLANE", ha="center", fontsize=6.6, fontweight="bold", color="#1c5cab")
ax.text(81, 109.5, "ETHICS CONTROL PLANE", ha="center", fontsize=5.2, fontweight="bold", color="#a3451c")

X, Wd, H = 12, 44, 8.5
ys = [95, 83, 71, 59, 47, 35, 23, 11]
labels = ["External sources\n(web, enterprise, user data)",
          "Ingestion and\nethical-metadata tagging",
          "Policy gate\n(allow / quarantine / block)",
          "Lake / warehouse",
          "Transform: filter, dedup,\njoin, chunk, embed",
          "Training / RAG dataset\n(DE-SLO publication gate)",
          "Generative model\n(→ model registry)",
          "Generated content\n(depth g + 1)"]
for y, t in zip(ys, labels):
    box(X, y, Wd, H, t, fs=6.0)
for a, b in zip(ys[:-1], ys[1:]):
    arrow(X + Wd / 2, a - 0.5, X + Wd / 2, b + H + 0.5)
cy = [y + H / 2 for y in ys]
# feedback loop (left side)
ax.plot([X - 0.5, 5, 5, X - 0.5], [cy[7], cy[7], cy[4], cy[4]], color=C["orange"], lw=0.8, ls="--")
arrow(5, cy[4], X - 0.5, cy[4], col=C["orange"])
ax.text(8.3, (cy[7] + cy[4]) / 2, "feedback / future training", fontsize=5.2, color="#a3451c",
        rotation=90, ha="center", va="center")

# control plane components (aligned so links are horizontal)
CX, CW = 66, 30
EC = "#a3451c"
box(CX, cy[1] - 7, CW, 14, "ELC registry\n(contracts +\nlineage graph)", ec=EC, fs=5.8)
box(CX, cy[4] - 3, CW, cy[2] - cy[4] + 6, "Policy engine\n(Φ propagation,\nethics-as-code)", ec=EC, fs=5.8)
box(CX, 21, CW, 25, "DE-SLO monitor\n\u2022 provenance coverage\n\u2022 policy compatibility\n\u2022 revocation latency\n"
    "\u2022 representation drift\n\u2022 recursion exposure\n\u2022 benchmark separation", ec=EC, fs=5.3)
box(CX, cy[7] - 8, CW, 12, "Synthetic-origin\nregistry (depth g)", ec=EC, fs=5.8)
DL = (0, (2, 1.5))
for i in (1, 2, 4, 5, 7):
    arrow(X + Wd + 0.6, cy[i], CX - 0.6, cy[i], ls=DL, col=EC)
save(fig, "fig1_architecture")
print(json.dumps({k: v for k, v in summary["srb"].items() if k == "welch_t_df_p"}, indent=1))
