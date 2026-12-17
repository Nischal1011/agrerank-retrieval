"""Reproduce the TREC results of the conference paper that have no saved per-configuration runs:
  (1) Figure 3, scaling with retrieval depth k in {200, 500, 1000} (RRF, RRF+CE, AgreRank);
  (2) Figure 5, sensitivity to the expansion weight alpha and the reranking depth M (DL'22, k=500);
  (3) Table 6(a), sensitivity to the consensus threshold tau and the drift floor beta (DL'22, k=500);
  (4) Table 5, the ablation on DL'22 at k=500.

All systems follow the released implementation (src/reranker_eval/agre_rank_with_baselines.py),
re-implemented in rerun_ce_depth.py: in-pool BM25 (rank_bm25, pool-local statistics), RRF with k=60,
seeds = top-15 of z(RRF + 0.5*1[consensus]), alpha-interpolated mean of seeds, stage-3 score
Phi(cos(v_q', v_d)) * (beta + (1-beta) max(0, cos(v_q, v_d))), cross-encoder on the top 2M stage-3
candidates blended 50/50 after min-max rescaling; CE baselines rerank the top M by their own score.

Pools. k=500 and k=1000 use the cached pools that produced the official runs. k=200 has no cache, so it
is the first 200 candidates of the k=1000 pool (the pool is the Pyserini BM25 ranking, so this is
exactly the BM25 top-200) with BM25 re-scored inside the truncated pool; the k=1000 cache was embedded in
a separate API call (cosine >= 0.993 to the k=500 cache), so we also report k=500 built by truncation as
a check on that approximation. Cross-encoder scores are cached per (query, passage) in out/ce_scores_*.pkl.
"""
import re
import sys
import json
import numpy as np
import pandas as pd
import pytrec_eval
from rank_bm25 import BM25Okapi
from common import OUT, load_qrels, load_query_cache, code_percentile, code_stage1, code_standard_normalize
from rerun_ce_depth import CE, ce_blend, ce_override, l2n

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*")
STOP = set("the a an and or for to of in on at by from with as is are was were be be be being this that these those which who whose where when".split())


def tok(text):
    t = [w.lower() for w in _TOKEN_RE.findall(text or "")]
    return [w for w in t if w not in STOP and len(w) > 1]


def pools(year, k, source=None):
    """Yield (qid, pool) for depth k. The pool comes from the cache for `source` (default: the cache for k
    if one exists, otherwise k=1000); when k < source it is truncated and BM25 is re-scored in the pool."""
    source = source or (k if k in (500, 1000) else 1000)
    for qid, pc in load_query_cache(year, source):
        if k < source:
            pc = dict(pc)
            pc["cand_ids"] = pc["cand_ids"][:k]
            pc["doc_vecs"] = pc["doc_vecs"][:k]
            docs = [pc["docs"].get(c, "") for c in pc["cand_ids"]]
            pc["sparse"] = BM25Okapi([tok(t) for t in docs]).get_scores(tok(pc["text"]))
        yield qid, pc


def scores(pc, tau=0.8, alpha=0.65, beta=0.5, n_seeds=15, boost=True, gate=True):
    q = pc["query_vec"]
    d = pc["doc_vecs"] @ q
    s = pc["sparse"]
    dr = np.argsort(np.argsort(d)[::-1]); sr = np.argsort(np.argsort(s)[::-1])
    rrf = 1 / (60 + dr + 1) + 1 / (60 + sr + 1)
    init, cons = code_stage1(d, s, rrf, tau=tau, bonus=0.5 if boost else 0.0)
    seeds = np.argsort(init)[::-1][:n_seeds]
    vq2 = l2n(alpha * q + (1 - alpha) * pc["doc_vecs"][seeds].mean(0))
    expanded = code_percentile(pc["doc_vecs"] @ vq2).astype(float)
    st3 = expanded * (beta + (1 - beta) * np.maximum(d, 0.0)) if gate else expanded
    return dict(d=d, rrf=rrf, init=init, cons=cons, expanded=expanded, st3=st3)


def evaluate(runs, qrels):
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    return {name: float(np.mean([m["ndcg_cut_10"] for m in ev.evaluate(run).values()])) for name, run in runs.items()}


def to_run(pc, sc):
    return {pc["cand_ids"][j]: float(sc[j]) for j in range(len(sc))}


def scaling(year, ce):
    qrels = load_qrels(year)
    rows = []
    for k, source, label in [(200, 1000, "k=200 (truncated from k=1000)"), (500, 500, "k=500 (cached pool)"),
                             (500, 1000, "k=500 (truncated from k=1000)"), (1000, 1000, "k=1000 (cached pool)")]:
        runs = {"RRF": {}, "RRF+CE": {}, "AgreRank": {}}
        for qid, pc in pools(year, k, source):
            if qid not in qrels:
                continue
            sc = scores(pc)
            ctx = (pc["cand_ids"], pc["docs"], qid, pc["text"])
            runs["RRF"][qid] = to_run(pc, sc["rrf"])
            runs["RRF+CE"][qid] = to_run(pc, ce_override(*ctx, sc["rrf"], min(200, k), ce))
            runs["AgreRank"][qid] = to_run(pc, ce_blend(*ctx, sc["st3"].copy(), min(400, k), ce))
        ce.save()
        rows.append(dict(year=year, pool=label, **evaluate(runs, qrels)))
        print(rows[-1], flush=True)
    return rows


def sensitivity_and_ablation(ce):
    year = "2022"
    qrels = load_qrels(year)
    P = [(qid, pc) for qid, pc in pools(year, 500) if qid in qrels]
    runs = {}

    def add(name, qid, pc, sc):
        runs.setdefault(name, {})[qid] = to_run(pc, sc)

    for qid, pc in P:
        ctx = (pc["cand_ids"], pc["docs"], qid, pc["text"])
        base = scores(pc)
        # Figure 5 (left): alpha with the full pipeline
        for a in [0.5, 0.65, 0.8, 1.0]:
            add(f"alpha={a}", qid, pc, ce_blend(*ctx, scores(pc, alpha=a)["st3"].copy(), 400, ce))
        # Figure 5 (right): reranking depth M (AgreRank reranks 2M, as in the released code)
        for M in [50, 100, 200]:
            add(f"M={M}", qid, pc, ce_blend(*ctx, base["st3"].copy(), 2 * M, ce))
        # Table 6(a): tau and beta, with and without the cross-encoder
        for t in [0.7, 0.8, 0.9]:
            sc = scores(pc, tau=t)
            add(f"tau={t} (no CE)", qid, pc, sc["st3"]); add(f"tau={t} (CE)", qid, pc, ce_blend(*ctx, sc["st3"].copy(), 400, ce))
        for b in [0.4, 0.5, 0.6]:
            sc = scores(pc, beta=b)
            add(f"beta={b} (no CE)", qid, pc, sc["st3"]); add(f"beta={b} (CE)", qid, pc, ce_blend(*ctx, sc["st3"].copy(), 400, ce))
        # Table 5: ablation (stepwise, then leave-one-out with the cross-encoder)
        add("RRF", qid, pc, base["rrf"])
        add("consensus seeding: rank by RRF + consensus bonus", qid, pc, base["init"])
        add("consensus seeding: consensus candidates only, by RRF", qid, pc, np.where(base["cons"], base["rrf"], -1.0))
        add("anchor expansion (no gate)", qid, pc, base["expanded"])
        add("geometric gating (stage 3)", qid, pc, base["st3"])
        add("neural refinement (full AgreRank)", qid, pc, ce_blend(*ctx, base["st3"].copy(), 400, ce))
        add("LOO: RRF seeds (no consensus bonus)", qid, pc, ce_blend(*ctx, scores(pc, boost=False)["st3"].copy(), 400, ce))
        add("LOO: no geometric gating", qid, pc, ce_blend(*ctx, scores(pc, gate=False)["st3"].copy(), 400, ce))
    ce.save()
    res = evaluate(runs, qrels)
    for k, v in res.items():
        print(f"{k:55s} {v:.3f}")
    return res


def main():
    out = {}
    ce = CE("2022")
    out["scaling_2022"] = scaling("2022", ce)
    out["dl22_k500"] = sensitivity_and_ablation(ce)
    ce21 = CE("2021")
    out["scaling_2021"] = scaling("2021", ce21)
    json.dump(out, open(OUT / "reproduce_trec.json", "w"), indent=2)


if __name__ == "__main__":
    main()
