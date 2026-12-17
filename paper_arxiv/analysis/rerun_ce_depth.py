"""Re-run AgreRank and CE baselines from the cached candidate pools, faithfully
re-implementing src/reranker_eval/agre_rank_with_baselines.py, and vary the
cross-encoder depth to test the depth confound (AgreRank reranks 2*M, baselines M).

Cross-encoder scores are cached per (qid, docid) in out/ce_scores_<year>.pkl.
"""
import pickle
import sys
import numpy as np
import pandas as pd
import pytrec_eval
from sentence_transformers import CrossEncoder
from common import OUT, load_qrels, load_query_cache, code_percentile, code_stage1

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"


def l2n(v):
    return v / max(np.linalg.norm(v), 1e-12)


def zstd(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x - x.mean()


def base_scores(pc):
    d = pc["doc_vecs"] @ pc["query_vec"]
    s = pc["sparse"]
    dr = np.argsort(np.argsort(d)[::-1]); sr = np.argsort(np.argsort(s)[::-1])
    rrf = 1 / (60 + dr + 1) + 1 / (60 + sr + 1)
    return d, s, rrf


def agrerank_stage3(pc, d, s, rrf, tau=0.8, alpha=0.65, n_seeds=15, beta=0.5):
    """Stages 1-3 exactly as in the released code (clipped z-score stage 1, rank/n percentiles)."""
    init, _ = code_stage1(d, s, rrf, tau=tau)
    order = np.argsort(init)[::-1]
    q = pc["query_vec"]
    vq2 = l2n(alpha * q + (1 - alpha) * pc["doc_vecs"][order[:n_seeds]].mean(0))
    exp = code_percentile(pc["doc_vecs"] @ vq2)
    return exp * (beta + (1 - beta) * np.maximum(d, 0.0)), order[:n_seeds]


class CE:
    def __init__(self, year):
        self.path = OUT / f"ce_scores_{year}.pkl"
        self.cache = pickle.load(open(self.path, "rb")) if self.path.exists() else {}
        self.model = None

    def score(self, qid, qtext, pairs):
        need = [(did, txt) for did, txt in pairs if (qid, did) not in self.cache]
        if need:
            if self.model is None:
                self.model = CrossEncoder(CE_MODEL)
            out = self.model.predict([[qtext, t] for _, t in need], batch_size=16, show_progress_bar=False)
            for (did, _), v in zip(need, out):
                self.cache[(qid, did)] = float(v)
        return np.array([self.cache[(qid, did)] for did, _ in pairs])

    def save(self):
        pickle.dump(self.cache, open(self.path, "wb"))


def ce_override(ids, docs, qid, qtext, scores, M, ce):
    """Baseline rule from the code: top-M by `scores` get CE score placed above everything else."""
    top = np.argsort(scores)[-M:]
    v = ce.score(qid, qtext, [(ids[i], docs.get(ids[i], "")) for i in top])
    out = scores.astype(float).copy()
    out[top] = scores.max() + 1.0 + (v - v.min())
    return out


def ce_blend(ids, docs, qid, qtext, scores, M, ce, gamma=0.5):
    """AgreRank rule from the code: CE min-max rescaled to the stage-3 range, 50/50 blend."""
    top = np.argsort(scores)[-M:]
    v = ce.score(qid, qtext, [(ids[i], docs.get(ids[i], "")) for i in top])
    v = (v - v.min()) / max(v.max() - v.min(), 1e-9) * (scores.max() - scores.min()) + scores.min()
    out = scores.astype(float).copy()
    out[top] = gamma * v + (1 - gamma) * out[top]
    return out


def main(year):
    qrels = load_qrels(year)
    ce = CE(year)
    configs = {
        # (name): function(pc, d, s, rrf, stage3) -> scores
        "DenseCE@200": lambda a: ce_override(*a["ctx"], a["d"], 200, ce),
        "RRFCE@200": lambda a: ce_override(*a["ctx"], a["rrf"], 200, ce),
        "DenseCE@400": lambda a: ce_override(*a["ctx"], a["d"], 400, ce),
        "RRFCE@400": lambda a: ce_override(*a["ctx"], a["rrf"], 400, ce),
        "AgreRank@400 (as published)": lambda a: ce_blend(*a["ctx"], a["st3"].copy(), 400, ce),
        "AgreRank@200 (matched)": lambda a: ce_blend(*a["ctx"], a["st3"].copy(), 200, ce),
        # Isolate the scoring rule: same blend, but applied to dense / RRF pools.
        "DenseBlend@400": lambda a: ce_blend(*a["ctx"], code_percentile(a["d"]).astype(float), 400, ce),
        "RRFBlend@400": lambda a: ce_blend(*a["ctx"], code_percentile(a["rrf"]).astype(float), 400, ce),
        "AgreRank-noCE": lambda a: a["st3"],
    }
    runs = {k: {} for k in configs}
    for i, (qid, pc) in enumerate(load_query_cache(year)):
        if qid not in qrels:
            continue
        print(f"\r{year} q{i+1}", end="", flush=True)
        d, s, rrf = base_scores(pc)
        st3, _ = agrerank_stage3(pc, d, s, rrf)
        a = dict(ctx=(pc["cand_ids"], pc["docs"], qid, pc["text"]), d=d, rrf=rrf, st3=st3)
        for name, f in configs.items():
            sc = f(a)
            runs[name][qid] = {pc["cand_ids"][j]: float(sc[j]) for j in range(len(sc))}
        if i % 10 == 0:
            ce.save()
    ce.save()
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "map", "recip_rank"})
    rows = []
    for name, run in runs.items():
        for qid, m in ev.evaluate(run).items():
            rows.append(dict(year=year, config=name, qid=qid, ndcg10=m["ndcg_cut_10"], map=m["map"], mrr=m["recip_rank"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"ce_depth_{year}.csv", index=False)
    print("\n", df.groupby("config")[["ndcg10", "map", "mrr"]].mean().round(4))


if __name__ == "__main__":
    for y in sys.argv[1:] or ["2022", "2021"]:
        main(y)
