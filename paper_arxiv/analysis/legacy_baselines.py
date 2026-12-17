"""Re-run the two older diagnostic baseline configurations whose saved outputs appear in the conference Table 4:
  RRF (eval_rrf.py): fused lists of 100 candidates per retriever, missing rank = 200, k = 60;
  BM25+CE (eval_neural_baseline_rerank.py): BM25 top-200 reranked by the cross-encoder.
Same 100-query set, cached query embeddings and CE cache as reproduce_diagnostic.py."""
import json
import numpy as np
from common import OUT
import reproduce_diagnostic as RD
from reproduce_diagnostic import EA, Diagnostic, CECache, DATA


def rrf100(sysm, text, cand=100, k=60.0):
    d_idx, _ = sysm.dense_top(sysm.qvec(text))
    d = [sysm.id2chunk[i] for i in d_idx[:cand]]
    s = sysm.bm25.get_scores(EA.toks(text))
    top = np.argsort(s)[::-1][:cand]
    sp = [sysm.chunk_ids[i] for i in top if s[i] > 0]
    dr = {c: r + 1 for r, c in enumerate(d)}; sr = {c: r + 1 for r, c in enumerate(sp)}
    out = [(c, 1 / (k + dr.get(c, 2 * cand)) + 1 / (k + sr.get(c, 2 * cand))) for c in set(d) | set(sp)]
    return sorted(out, key=lambda x: x[1], reverse=True)


def bm25_ce(sysm, text, cand=200, depth=200):
    s = sysm.bm25.get_scores(EA.toks(text))
    top = [i for i in np.argsort(s)[::-1][:cand] if s[i] > 0]
    cids = [sysm.chunk_ids[i] for i in top]; base = np.array([s[i] for i in top], float)
    items = [(c, EA.safe_text(sysm.chunk_text.get(c, ""))) for c in cids[:depth]]
    keep = [(j, it) for j, it in enumerate(items) if it[1]]
    v = sysm.ce.score(EA.safe_text(text), [it for _, it in keep])
    v = (v - v.min()) / (v.max() - v.min() + 1e-9)
    for (j, _), x in zip(keep, v):
        base[j] = 1000.0 + x
    return sorted(zip(cids, base.tolist()), key=lambda x: x[1], reverse=True)


def main():
    qset = EA.load_qset(DATA / "qqset.json")
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in np.load(DATA / "qset_embeddings/openai-large/qset_ids.npy", allow_pickle=True)]
    Q = np.load(DATA / "qset_embeddings/openai-large/qset_embeddings.npy").astype(np.float32)
    byid = {i: EA.l2n(v) for i, v in zip(ids, Q)}
    qvecs = {q["query_text"]: byid[q["query_id"]] for q in qset}
    ce = CECache(); res = {}
    for corpus in ["clean", "noisy"]:
        sysm = Diagnostic(corpus, qvecs, ce)
        for name, fn in {"RRF(100)": lambda t: rrf100(sysm, t), "BM25+CE": lambda t: bm25_ce(sysm, t)}.items():
            m = EA.eval_system(fn, qset, top_k=10)
            res[f"{corpus}|{name}"] = m
            print(f"{corpus:5s} {name:10s} MRR@10={m['single_MRR@10']:.3f} R@10={m['single_R@10']:.2f}", flush=True)
            ce.save()
    json.dump(res, open(OUT / "legacy_baselines.json", "w"), indent=2)


if __name__ == "__main__":
    main()
