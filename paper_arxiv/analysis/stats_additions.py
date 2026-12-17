"""Statistical additions for the arXiv version.
  (1) Significance markers for Table 2: paired randomization tests of AgreRank against Dense+CE and RRF+CE
      for nDCG@10, MAP and MRR, Holm-adjusted within each metric over the four comparisons (2 years x 2 baselines);
  (2) sign tests on per-query wins and losses against the CE baselines (Section 5.5);
  (3) the stage-1 ablation row under random tie-breaking: expected nDCG@10 when tied candidates are ordered
      uniformly at random (DL'22, k=500), with the spread over tie orders;
  (4) paired comparison of AgreRank and RRF+CE on the diagnostic corpus (single-chunk MRR@10, both conditions).
Output: out/stats_additions.json."""
import json
import numpy as np
import pandas as pd
import pytrec_eval
from scipy import stats
from common import OUT, load_qrels

rng = np.random.default_rng(2026)


def perm_p(x, B=100000):
    x = np.asarray(x, float)
    s = rng.choice([-1.0, 1.0], size=(B, len(x)))
    return float((1 + (np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).sum()) / (B + 1))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj.tolist()


def boot_ci(x, B=20000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def table2_tests():
    d = pd.read_csv(OUT / "per_query_table2.csv")
    out = {}
    for met in ["ndcg10", "map", "mrr"]:
        keys, ps = [], []
        for y in [2021, 2022]:
            p = d[d.year == y].pivot(index="qid", columns="system")[met]
            for b in ["DenseCE", "RRFCE"]:
                x = (p["AgreRank"] - p[b]).values
                keys.append((y, b, x)); ps.append(perm_p(x))
        adj = holm(ps)
        for (y, b, x), pr, pa in zip(keys, ps, adj):
            w, l = int((x > 1e-9).sum()), int((x < -1e-9).sum())
            out[f"{met}|{y}|{b}"] = dict(delta=float(x.mean()), ci=boot_ci(x), p_perm=pr, p_holm=pa,
                                         p_t=float(stats.ttest_rel(x, np.zeros_like(x)).pvalue),
                                         wins=w, ties=len(x) - w - l, losses=l,
                                         p_sign=float(stats.binomtest(w, w + l).pvalue))
    return out


def tie_breaking(draws=500):
    import reproduce_trec as RT
    year = "2022"; qrels = load_qrels(year)
    P = [(qid, pc) for qid, pc in RT.pools(year, 500) if qid in qrels]
    base = {qid: RT.scores(pc) for qid, pc in P}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    vals = []
    for _ in range(draws):
        run = {}
        for qid, pc in P:
            init = base[qid]["init"]
            ranks = np.lexsort((rng.random(len(init)), -init))  # random order within ties
            n = len(init)
            run[qid] = {pc["cand_ids"][j]: float(n - r) for r, j in enumerate(ranks)}
        vals.append(np.mean([m["ndcg_cut_10"] for m in ev.evaluate(run).values()]))
    cons_by_rrf = {}
    for qid, pc in P:
        b = base[qid]; cons_by_rrf[qid] = RT.to_run(pc, np.where(b["cons"], b["rrf"], -1.0))
    v_rrf = np.mean([m["ndcg_cut_10"] for m in ev.evaluate(cons_by_rrf).values()])
    tied = [int((base[q]["init"] == base[q]["init"].max()).sum()) for q, _ in P]
    return dict(mean=float(np.mean(vals)), q025=float(np.quantile(vals, 0.025)), q975=float(np.quantile(vals, 0.975)),
                min=float(np.min(vals)), max=float(np.max(vals)), consensus_by_rrf=float(v_rrf),
                median_tied_block=float(np.median(tied)))


def diagnostic_paired():
    from reproduce_diagnostic import EA, Diagnostic, CECache, DATA
    qset = EA.load_qset(DATA / "qqset.json")
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in np.load(DATA / "qset_embeddings/openai-large/qset_ids.npy", allow_pickle=True)]
    Q = np.load(DATA / "qset_embeddings/openai-large/qset_embeddings.npy").astype(np.float32)
    byid = {i: EA.l2n(v) for i, v in zip(ids, Q)}
    qvecs = {q["query_text"]: byid[q["query_id"]] for q in qset}
    single = [q for q in qset if "single" in q.get("query_type", "single_chunk") and q["relevant_chunks"]]
    ce = CECache(); out = {}
    for corpus in ["clean", "noisy"]:
        sysm = Diagnostic(corpus, qvecs, ce)

        def rr(fn):
            v = []
            for q in single:
                top = [c for c, _ in fn(q["query_text"])][:10]
                hit = [i + 1 for i, c in enumerate(top) if c in set(q["relevant_chunks"])]
                v.append(1.0 / hit[0] if hit else 0.0)
            return np.array(v)
        a, b = rr(sysm.search_agrerank), rr(sysm.search_rrf_ce)
        x = a - b; w, l = int((x > 0).sum()), int((x < 0).sum())
        out[corpus] = dict(n=len(x), agrerank=float(a.mean()), rrf_ce=float(b.mean()), delta=float(x.mean()),
                           ci=boot_ci(x), p_perm=perm_p(x), wins=w, ties=len(x) - w - l, losses=l)
    return out


if __name__ == "__main__":
    res = dict(table2=table2_tests())
    res["tie_breaking_dl22_k500"] = tie_breaking()
    res["diagnostic_agrerank_vs_rrfce"] = diagnostic_paired()
    json.dump(res, open(OUT / "stats_additions.json", "w"), indent=1)
    for k, v in res["table2"].items():
        print(f"{k:22s} d={v['delta']:+.3f} CI=[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] p={v['p_perm']:.4f} holm={v['p_holm']:.4f} "
              f"W/T/L={v['wins']}/{v['ties']}/{v['losses']} sign={v['p_sign']:.3f}")
    print(json.dumps({k: res[k] for k in ["tie_breaking_dl22_k500", "diagnostic_agrerank_vs_rrfce"]}, indent=1))


def expected_ndcg_ties(k=10):
    """Closed form for E[nDCG@k] under uniformly random order within tied scores (McSherry and Najork, 2008):
    the gain expected at a position inside a tie block is the mean gain of the block, so
    E[DCG@k] = sum_{i<=k} disc(i) * mean gain of the block containing position i. Gains and the ideal DCG follow
    trec_eval (linear gains, ideal ranking over all judged passages)."""
    import reproduce_trec as RT
    year = "2022"; qrels = load_qrels(year)
    vals = []
    for qid, pc in RT.pools(year, 500):
        if qid not in qrels:
            continue
        init = RT.scores(pc)["init"]
        g = np.array([qrels[qid].get(c, 0) for c in pc["cand_ids"]], float)
        order = np.argsort(-init, kind="stable"); s = init[order]; g = g[order]
        disc = 1 / np.log2(np.arange(2, k + 2))
        dcg, i = 0.0, 0
        while i < k and i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]:
                j += 1
            m = g[i:j].mean()
            dcg += m * disc[i:min(j, k)].sum(); i = j
        ideal = np.sort(np.array(list(qrels[qid].values()), float))[::-1][:k]
        idcg = (ideal * disc[:len(ideal)]).sum()
        vals.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(vals))
