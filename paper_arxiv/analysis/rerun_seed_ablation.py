"""Seed-rule ablation with the cross-encoder in the loop (all at the published CE depth 400, 50/50 blend).
Varies only which 15 documents seed the expansion, plus a no-gating variant."""
import sys
import numpy as np, pandas as pd, pytrec_eval
from common import OUT, load_qrels, load_query_cache, percentile_normalize, code_percentile, code_stage1
from rerun_ce_depth import CE, base_scores, ce_blend, l2n

def stage3(pc, d, seeds, alpha=0.65, beta=0.5, gate=True):
    vq2 = l2n(alpha * pc["query_vec"] + (1 - alpha) * pc["doc_vecs"][seeds].mean(0))
    exp = code_percentile(pc["doc_vecs"] @ vq2).astype(float)
    return exp * (beta + (1 - beta) * np.maximum(d, 0.0)) if gate else exp

def seeds_for(rule, d, s, rrf, n=15, tau=0.8):
    U, V = percentile_normalize(s), percentile_normalize(d)
    cons = (U > tau) & (V > tau)
    if rule == "consensus_boost": return np.argsort(code_stage1(d, s, rrf)[0])[::-1][:n]  # released code
    if rule == "consensus_eq23":
        idx = np.where(cons)[0]; idx = idx[np.argsort((U * V)[idx])[::-1][:n]]
        return idx if len(idx) >= 5 else np.argsort(rrf)[::-1][:10]            # paper's fallback
    if rule == "dense": return np.argsort(d)[::-1][:n]
    if rule == "rrf": return np.argsort(rrf)[::-1][:n]
    if rule == "bm25": return np.argsort(s)[::-1][:n]

def main(year):
    qrels = load_qrels(year); ce = CE(year)
    cfg = {"AgreRank (released)": ("consensus_boost", True), "Seeds: paper Eq.2-3": ("consensus_eq23", True),
           "Seeds: dense top-15": ("dense", True), "Seeds: RRF top-15": ("rrf", True), "Seeds: BM25 top-15": ("bm25", True),
           "AgreRank, no gating": ("consensus_boost", False), "No expansion (alpha=1)": (None, True)}
    runs = {k: {} for k in cfg}
    for i, (qid, pc) in enumerate(load_query_cache(year)):
        if qid not in qrels: continue
        print(f"\r{year} q{i+1}", end="", flush=True)
        d, s, rrf = base_scores(pc)
        ctx = (pc["cand_ids"], pc["docs"], qid, pc["text"])
        for name, (rule, gate) in cfg.items():
            if rule is None:
                st = (code_percentile(d) * (0.5 + 0.5 * np.maximum(d, 0))).astype(float)
            else:
                st = stage3(pc, d, seeds_for(rule, d, s, rrf), gate=gate)
            sc = ce_blend(*ctx, st.copy(), 400, ce)
            runs[name][qid] = {pc["cand_ids"][j]: float(sc[j]) for j in range(len(sc))}
        if i % 10 == 0: ce.save()
    ce.save()
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "map", "recip_rank"})
    rows = [dict(year=year, config=n, qid=q, ndcg10=m["ndcg_cut_10"], map=m["map"], mrr=m["recip_rank"])
            for n, r in runs.items() for q, m in ev.evaluate(r).items()]
    df = pd.DataFrame(rows); df.to_csv(OUT / f"seed_ablation_{year}.csv", index=False)
    print("\n", df.groupby("config")[["ndcg10", "map", "mrr"]].mean().round(4))

if __name__ == "__main__":
    for y in sys.argv[1:] or ["2022", "2021"]: main(y)
