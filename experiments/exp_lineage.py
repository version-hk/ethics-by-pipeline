"""Experiment 1: Ethical Lineage Contract propagation, overhead, and revocation.

Addresses RQ1 (constraint preservation), RQ2 (revocation), RQ3 (overhead).

A record-level lineage DAG is built over a synthetic multi-stage GenAI data
pipeline (filter -> dedup -> enrichment join -> chunk -> embed -> generate ->
summarize).  Ground-truth contracts are propagated over the *true* graph; each
governance system sees the *observed* graph, in which a fraction eps of lineage
edges is lost (untracked exports, ad-hoc notebooks, etc.).

Systems compared
  B1 Documentation-only : dataset-level declared contract of the root dataset
                          reached through the primary-parent chain.
  B2 Primary lineage    : record-level contract of the root record reached via
                          the primary-parent chain (single-parent technical
                          lineage); no generation depth.
  ELC (proposed)        : contract propagated over all observed parents with
                          the lattice meet operator Phi, incl. generation depth.
"""
import hashlib
import json
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

TRAIN, RAG, COMM = 1, 2, 4
TODAY = 1000          # policy evaluation day
G_MAX = 2             # max permitted generation depth for training
CONF_MIN = 0.95       # min provenance confidence


# --------------------------------------------------------------------------
# Contract store: struct-of-arrays, one row per asset
# --------------------------------------------------------------------------
FIELDS = ("perm", "pii", "expiry", "bench", "depth", "conf")


def empty(n):
    return {
        "perm": np.zeros(n, np.uint8), "pii": np.zeros(n, bool),
        "expiry": np.zeros(n, np.int32), "bench": np.zeros(n, bool),
        "depth": np.zeros(n, np.int16), "conf": np.zeros(n, np.float32),
    }


def phi(src, parents_csr, generative):
    """Contract propagation Phi: lattice meet over all parents.

    parents_csr = (indptr, idx). Child i has parents idx[indptr[i]:indptr[i+1]].
    Children with zero observed parents receive the *most permissive* element
    (the lattice top), i.e., a lost edge silently drops constraints -- this is
    the failure mode we want to measure.
    """
    indptr, idx = parents_csr
    n = len(indptr) - 1
    out = empty(n)
    has = np.diff(indptr) > 0
    starts = indptr[:-1][has]
    if len(idx):
        out["perm"][has] = np.bitwise_and.reduceat(src["perm"][idx], starts)
        out["pii"][has] = np.logical_or.reduceat(src["pii"][idx], starts)
        out["expiry"][has] = np.minimum.reduceat(src["expiry"][idx], starts)
        out["bench"][has] = np.logical_or.reduceat(src["bench"][idx], starts)
        out["depth"][has] = np.maximum.reduceat(src["depth"][idx], starts)
        out["conf"][has] = np.minimum.reduceat(src["conf"][idx], starts)
    # lattice top for orphaned children
    out["perm"][~has] = TRAIN | RAG | COMM
    out["expiry"][~has] = np.iinfo(np.int32).max
    out["conf"][~has] = 1.0
    if generative:
        out["depth"] += 1
    return out


def violations(c):
    """Policy: eligible for *commercial training*.  Returns dict of masks."""
    need = TRAIN | COMM
    return {
        "license": (c["perm"] & need) != need,
        "pii": c["pii"],
        "retention": c["expiry"] < TODAY,
        "benchmark": c["bench"],
        "recursion": c["depth"] > G_MAX,
        "provenance": c["conf"] < CONF_MIN,
    }


def any_violation(v):
    m = np.zeros_like(next(iter(v.values())))
    for x in v.values():
        m |= x
    return m


# --------------------------------------------------------------------------
# Pipeline generation
# --------------------------------------------------------------------------
def csr_from_lists(lists):
    lens = np.fromiter((len(l) for l in lists), np.int64, len(lists))
    indptr = np.zeros(len(lists) + 1, np.int64)
    np.cumsum(lens, out=indptr[1:])
    idx = np.fromiter((p for l in lists for p in l), np.int64, int(indptr[-1]))
    return indptr, idx


def drop_edges(csr, eps, rng):
    """Observed graph: each non-primary edge lost w.p. eps; primary edge lost w.p. eps."""
    indptr, idx = csr
    keep = rng.random(len(idx)) >= eps
    lens = np.add.reduceat(keep.astype(np.int64), indptr[:-1]) if len(idx) else np.zeros(len(indptr) - 1, np.int64)
    lens[np.diff(indptr) == 0] = 0
    new_ptr = np.zeros_like(indptr)
    np.cumsum(lens, out=new_ptr[1:])
    return new_ptr, idx[keep]


def primary(csr):
    """Primary-parent-only view (first parent of each child)."""
    indptr, idx = csr
    has = np.diff(indptr) > 0
    new_idx = idx[indptr[:-1][has]]
    lens = has.astype(np.int64)
    new_ptr = np.zeros_like(indptr)
    np.cumsum(lens, out=new_ptr[1:])
    return new_ptr, new_idx


def build_sources(rng, n_ds=40, per_ds=2500):
    n = n_ds * per_ds
    ds = np.repeat(np.arange(n_ds), per_ds)
    c = empty(n)
    # declared (documented) dataset-level contract
    decl = empty(n_ds)
    decl_perm_choices = np.array([TRAIN | RAG | COMM] * 8 + [TRAIN | RAG, RAG])
    decl["perm"] = rng.choice(decl_perm_choices, n_ds)
    decl["expiry"] = rng.integers(1500, 4000, n_ds)
    decl["conf"][:] = 1.0
    bench_ds = rng.choice(n_ds, 2, replace=False)
    decl["bench"][bench_ds] = True
    # record-level truth = declared + heterogeneity
    c["perm"] = decl["perm"][ds]
    c["expiry"] = decl["expiry"][ds]
    c["bench"] = decl["bench"][ds]
    c["conf"] = rng.uniform(0.95, 1.0, n).astype(np.float32)
    het = rng.random(n) < 0.08                       # record-level license exceptions
    c["perm"][het] &= ~np.uint8(COMM)
    c["pii"] = rng.random(n) < 0.02                  # PII survived screening
    exp = rng.random(n) < 0.03                       # record-level retention expired
    c["expiry"][exp] = rng.integers(100, TODAY, exp.sum())
    leak = rng.random(n) < 0.003                     # benchmark items leaked into corpora
    c["bench"] |= leak
    lowconf = rng.random(n) < 0.02                   # weak provenance (e.g., scraped mirrors)
    c["conf"][lowconf] = rng.uniform(0.5, 0.95, lowconf.sum())
    return c, ds, decl


def make_text(rng, n, vocab=5000, words=150):
    toks = rng.integers(0, vocab, (n, words))
    return [" ".join(f"w{t}" for t in row) for row in toks]


def build_pipeline(rng, n_src):
    """Return list of stages: (name, csr_parents, generative, n_out)."""
    stages = []
    # S1 filter: keep 95% (1:1 copy)
    keep = np.flatnonzero(rng.random(n_src) >= 0.05)
    stages.append(("filter", csr_from_lists([[i] for i in keep]), False))
    n1 = len(keep)
    # S2 dedup: 3% of records merged with a near-duplicate partner
    lists = [[i] for i in range(n1)]
    for i in np.flatnonzero(rng.random(n1) < 0.03):
        lists[i].append(int(rng.integers(n1)))
    stages.append(("dedup", csr_from_lists(lists), False))
    # S3 enrichment join: 30% joined with a record from another source
    lists = [[i] for i in range(n1)]
    for i in np.flatnonzero(rng.random(n1) < 0.30):
        lists[i].append(int(rng.integers(n1)))
    stages.append(("join", csr_from_lists(lists), False))
    # S4 chunk: 1..3 chunks per record
    k = rng.integers(1, 4, n1)
    lists = [[i] for i in np.repeat(np.arange(n1), k)]
    stages.append(("chunk", csr_from_lists(lists), False))
    return stages


def run_stage_chain(src, stages):
    c = src
    for _, csr, gen in stages:
        c = phi(c, csr, gen)
    return c


def compose(csr_a, csr_b):
    """Compose parent maps: child of b -> parents in a's parent space (flattened)."""
    pa_ptr, pa_idx = csr_a
    pb_ptr, pb_idx = csr_b
    lists = []
    for i in range(len(pb_ptr) - 1):
        ps = []
        for j in pb_idx[pb_ptr[i]:pb_ptr[i + 1]]:
            ps.extend(pa_idx[pa_ptr[j]:pa_ptr[j + 1]].tolist())
        lists.append(ps)
    return csr_from_lists(lists)


def generative_layer(rng, n_chunks):
    """Synthetic generations + summaries over chunks. Returns list of
    (csr over a combined index space, generative) and bookkeeping.
    Combined index space: [chunks | gen1 | gen2 | gen3 | summaries]."""
    # gen1: 15% of chunks, 30% of those use 2 extra context chunks
    g1_src = np.flatnonzero(rng.random(n_chunks) < 0.15)
    g1 = []
    for i in g1_src:
        ps = [int(i)]
        if rng.random() < 0.30:
            ps += rng.integers(n_chunks, size=2).tolist()
        g1.append(ps)
    off1 = n_chunks
    n1 = len(g1)
    g2 = [[off1 + int(i)] for i in np.flatnonzero(rng.random(n1) < 0.30)]
    off2 = off1 + n1
    n2 = len(g2)
    g3 = [[off2 + int(i)] for i in np.flatnonzero(rng.random(n2) < 0.30)]
    off3 = off2 + n2
    n3 = len(g3)
    n_sum = int(0.01 * n_chunks)
    sums = [rng.integers(n_chunks, size=8).tolist() for _ in range(n_sum)]
    return [g1, g2, g3, sums], (off1, off2, off3, off3 + n3)


def concat(a, b):
    return {f: np.concatenate([a[f], b[f]]) for f in FIELDS}


def propagate_all(src_c, stages, gen_lists, eps, rng, mode):
    """mode in {'true','elc','primary'}; returns contracts for chunks+generated."""
    c = src_c
    for _, csr, gen in stages:
        if mode == "elc":
            csr = drop_edges(csr, eps, rng)
        elif mode == "primary":
            csr = primary(drop_edges(csr, eps, rng))
        c = phi(c, csr, gen)
    space = c  # chunk contracts
    for lists in gen_lists:
        csr = csr_from_lists(lists)
        if mode == "elc":
            csr = drop_edges(csr, eps, rng)
        elif mode == "primary":
            csr = primary(drop_edges(csr, eps, rng))
        child = phi(space, csr, generative=True)
        if mode == "primary":
            child["depth"][:] = 0          # no generation-depth tracking
        space = concat(space, child)
    return space


def root_dataset(stages, gen_lists, ds, n_chunks, eps, rng):
    """Dataset of the root reached via primary parents (for doc-only)."""
    # follow primary parent through stages
    root = np.arange(len(ds))
    cur = None
    for _, csr, _ in stages:
        p_ptr, p_idx = primary(drop_edges(csr, eps, rng))
        has = np.diff(p_ptr) > 0
        prev = root if cur is None else cur
        nxt = np.full(len(p_ptr) - 1, -1, np.int64)
        nxt[has] = prev[p_idx]
        nxt[~has] = -1
        prev_valid = nxt >= 0
        cur = np.where(prev_valid, nxt, -1)
        # propagate -1 sentinel
        if cur is not None:
            pass
    space = cur  # source index per chunk
    for lists in gen_lists:
        p_ptr, p_idx = primary(drop_edges(csr_from_lists(lists), eps, rng))
        has = np.diff(p_ptr) > 0
        child = np.full(len(p_ptr) - 1, -1, np.int64)
        child[has] = space[p_idx]
        space = np.concatenate([space, child])
    out = np.full(len(space), -1, np.int64)
    ok = space >= 0
    out[ok] = ds[space[ok]]
    return out


def doc_only_contracts(root_ds, decl):
    n = len(root_ds)
    c = empty(n)
    ok = root_ds >= 0
    for f in FIELDS:
        c[f][ok] = decl[f][root_ds[ok]]
    c["perm"][~ok] = TRAIN | RAG | COMM
    c["expiry"][~ok] = np.iinfo(np.int32).max
    c["conf"][:] = 1.0              # documentation asserts provenance
    c["depth"][:] = 0
    return c


def prf(pred, truth):
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(precision=p, recall=r, f1=f1, fnr=1 - r, tp=tp, fp=fp, fn=fn)


# --------------------------------------------------------------------------
# Reverse lineage (revocation)
# --------------------------------------------------------------------------
def all_edges(stages, gen_lists, eps, rng, n_src, n_chunks):
    """Flatten into a global edge list (parent_gid, child_gid) over a global id space.
    Global space: [sources | stage1 | stage2 | stage3 | chunks(=stage4) | gen... ]."""
    edges_p, edges_c = [], []
    offset_prev, offset = 0, n_src
    for _, csr, _ in stages:
        ptr, idx = drop_edges(csr, eps, rng) if eps > 0 else csr
        n = len(ptr) - 1
        child = np.repeat(np.arange(n), np.diff(ptr))
        edges_p.append(offset_prev + idx); edges_c.append(offset + child)
        offset_prev, offset = offset, offset + n
    chunk_off = offset_prev
    for lists in gen_lists:
        ptr, idx = csr_from_lists(lists)
        if eps > 0:
            ptr, idx = drop_edges((ptr, idx), eps, rng)
        n = len(ptr) - 1
        child = np.repeat(np.arange(n), np.diff(ptr))
        edges_p.append(chunk_off + idx); edges_c.append(offset + child)
        offset += n
    # embeddings: 1:1 for chunks (vector-index entries)
    emb = np.arange(n_chunks)
    keep = (rng.random(n_chunks) >= eps) if eps > 0 else np.ones(n_chunks, bool)
    edges_p.append(chunk_off + emb[keep]); edges_c.append(offset + emb[keep])
    emb_off = offset
    offset += n_chunks
    return np.concatenate(edges_p), np.concatenate(edges_c), offset, chunk_off, emb_off


def descendants(seeds, ep, ec, n_nodes):
    order = np.argsort(ep, kind="stable")
    sp, sc = ep[order], ec[order]
    ptr = np.searchsorted(sp, np.arange(n_nodes + 1))
    seen = np.zeros(n_nodes, bool)
    frontier = np.asarray(seeds)
    seen[frontier] = True
    while len(frontier):
        nxt = np.concatenate([sc[ptr[f]:ptr[f + 1]] for f in frontier]) if len(frontier) else np.array([], int)
        nxt = np.unique(nxt)
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    seen[np.asarray(seeds)] = False
    return seen


# --------------------------------------------------------------------------
def main(seed=0, eps_list=(0.0, 0.001, 0.01, 0.05)):
    rng = np.random.default_rng(seed)
    src, ds, decl = build_sources(rng)
    n_src = len(ds)
    stages = build_pipeline(rng, n_src)
    n_chunks = len(stages[-1][1][0]) - 1
    gen_lists, offs = generative_layer(rng, n_chunks)

    truth = propagate_all(src, stages, gen_lists, 0.0, np.random.default_rng(1), "true")
    tv = violations(truth)
    t_any = any_violation(tv)
    n_assets = len(t_any)
    results = {"n_sources": n_src, "n_chunks": n_chunks,
               "n_gen": [len(l) for l in gen_lists], "n_training_candidates": n_assets,
               "truth_violation_rate": float(t_any.mean()),
               "truth_by_type": {k: int(v.sum()) for k, v in tv.items()},
               "detection": {}, "revocation": {}}

    for eps in eps_list:
        r = {}
        e_rng = np.random.default_rng(100 + int(eps * 1e4))
        elc = propagate_all(src, stages, gen_lists, eps, e_rng, "elc")
        pri = propagate_all(src, stages, gen_lists, eps, np.random.default_rng(200 + int(eps * 1e4)), "primary")
        rd = root_dataset(stages, gen_lists, ds, n_chunks, eps, np.random.default_rng(300 + int(eps * 1e4)))
        doc = doc_only_contracts(rd, decl)
        for name, c in (("B1_doc_only", doc), ("B2_primary_lineage", pri), ("ELC", elc)):
            v = violations(c)
            r[name] = prf(any_violation(v), t_any)
            r[name]["recall_by_type"] = {k: (float((v[k] & tv[k]).sum() / tv[k].sum()) if tv[k].sum() else None) for k in tv}
        results["detection"][str(eps)] = r

    # ---------------- revocation (RQ2) ----------------
    rev_rng = np.random.default_rng(7)
    seeds = rev_rng.choice(n_src, 200, replace=False)
    ep, ec, n_nodes, chunk_off, emb_off = all_edges(stages, gen_lists, 0.0, rng, n_src, n_chunks)
    true_desc = descendants(seeds, ep, ec, n_nodes)
    n_true = int(true_desc.sum())
    emb_mask = np.zeros(n_nodes, bool); emb_mask[emb_off:emb_off + n_chunks] = True
    for eps in eps_list:
        # same structural edge loss model applied to the observed graph
        keep = np.random.default_rng(400 + int(eps * 1e4)).random(len(ep)) >= eps
        t0 = time.perf_counter()
        obs = descendants(seeds, ep[keep], ec[keep], n_nodes)
        dt = time.perf_counter() - t0
        found = obs & true_desc
        results["revocation"][str(eps)] = {
            "true_descendants": n_true,
            "lineage_aware_discovery_rate": float(found.sum() / n_true),
            "lineage_aware_vector_entry_rate": float((found & emb_mask).sum() / (true_desc & emb_mask).sum()),
            "lineage_aware_query_ms": dt * 1e3,
            "source_only_discovery_rate": 0.0,
        }

    # ---------------- overhead (RQ3) ----------------
    results["overhead"] = overhead(seed)
    return results


def overhead(seed, n=100_000):
    """Baseline text pipeline vs. the same pipeline + ELC propagation."""
    rng = np.random.default_rng(seed)
    src, ds, decl = build_sources(rng, n_ds=40, per_ds=n // 40)
    texts = make_text(rng, n)
    stages = build_pipeline(rng, n)
    vec = HashingVectorizer(n_features=2 ** 12, alternate_sign=False)

    def baseline():
        s = [texts[i] for i in stages[0][1][1]]                      # filter
        h = [hashlib.md5(t.encode()).hexdigest() for t in s]          # dedup fingerprint
        ptr, idx = stages[2][1]                                       # join
        joined = [s[idx[ptr[i]]] + (" | " + s[idx[ptr[i] + 1]][:200] if ptr[i + 1] - ptr[i] > 1 else "") for i in range(len(ptr) - 1)]
        ptr, idx = stages[3][1]                                       # chunk
        chunks = [joined[j][:300] for j in idx]
        X = vec.transform(chunks)                                     # embed
        return X.shape, len(h)

    def with_elc():
        out = baseline()
        run_stage_chain(src, stages)
        return out

    for _ in range(1):
        baseline(); with_elc()
    tb = min(timeit(baseline) for _ in range(3))
    te = min(timeit(with_elc) for _ in range(3))
    t_phi = min(timeit(lambda: run_stage_chain(src, stages)) for _ in range(3))
    bytes_per_contract = sum(np.dtype(empty(1)[f].dtype).itemsize for f in FIELDS)
    avg_chunk_bytes = 300 * 1 + 4096 * 4  # text chunk + dense float32 embedding equiv.
    n_assets = len(stages[-1][1][0]) - 1
    return {"n_sources": n, "n_chunks": n_assets, "baseline_s": tb, "with_elc_s": te,
            "phi_only_s": t_phi, "runtime_overhead": t_phi / tb,
            "contract_bytes_per_asset": bytes_per_contract,
            "lineage_bytes_per_edge": 16,
            "storage_overhead_vs_chunk_plus_embedding": (bytes_per_contract + 16 * 1.3) / avg_chunk_bytes}


def timeit(f):
    t0 = time.perf_counter(); f(); return time.perf_counter() - t0


if __name__ == "__main__":
    seeds = [0, 1, 2]
    allr = [main(s) for s in seeds]
    json.dump(allr, open(sys.argv[1] if len(sys.argv) > 1 else "results_lineage.json", "w"), indent=2)
    r = allr[0]
    print(json.dumps({k: r[k] for k in ("n_sources", "n_chunks", "n_gen", "n_training_candidates", "truth_violation_rate", "truth_by_type")}, indent=1))
    for eps, d in r["detection"].items():
        print("eps", eps, {k: (round(v["precision"], 4), round(v["recall"], 4)) for k, v in d.items()})
    print(json.dumps(r["revocation"], indent=1))
    print(json.dumps(r["overhead"], indent=1))
