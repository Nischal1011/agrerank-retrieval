"""Reproduce the diagnostic-corpus results of the conference paper offline:
  (1) Table 4, noise resilience: BM25, Dense, RRF, RRF+CE and AgreRank on the clean corpus (1,249
      passages) and on the corpus with 10,000 injected distractors (11,249 passages);
  (2) Table 6(b), the expansion weight alpha versus query type.

The search functions follow the original scripts line by line:
  baselines -> src/reranker_eval/eval_baseline_noisy.py (BaselinesModel)
  AgreRank  -> src/reranker_eval/eval_agrerank.py (AgrerankModel.search; the noisy script is identical)
and the metrics are computed by the original eval_system() imported from eval_agrerank.py.
The only substitution is the query encoder: the original scripts call the OpenAI API at query time;
here the 100 query embeddings cached in data/qset_embeddings/openai-large (same model,
text-embedding-3-large) are used. Exact inner-product search replaces faiss.IndexFlatIP (identical
results up to ties). Cross-encoder scores are cached in out/ce_diag.pkl.
The query set is data/qqset.json (100 queries: 50 single-chunk, 50 multi-chunk). The noisy-corpus files
saved in the repository were produced on an older 41-query set (data/qset.json), whose queries are mostly
not covered by the cached embeddings, so they cannot be re-run offline.
"""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from scipy import stats
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from common import REPO, OUT

sys.path.insert(0, str(REPO / "src" / "reranker_eval"))
import eval_agrerank as EA  # noqa: E402  (original tokenizer, percentile_normalize, eval_system)

DATA = REPO / "data"
CORPORA = {
    "clean": (DATA / "master_in_embedding_order.jsonl", DATA / "embeddings/fixed250/corpus_emb.npy"),
    "noisy": (DATA / "noisy_corpus_10k.jsonl", DATA / "noisy_embeddings_10k.npy"),
}
CANDIDATES, M, TAU, BETA, GAMMA, MIN_SEEDS, MAX_SEEDS = 500, 200, 0.8, 0.5, 0.5, 5, 15


class CECache:
    def __init__(self):
        self.path = OUT / "ce_diag.pkl"
        self.cache = pickle.load(open(self.path, "rb")) if self.path.exists() else {}
        self.model = None

    def score(self, qtext, items):
        need = [(cid, t) for cid, t in items if (qtext, cid) not in self.cache]
        if need:
            if self.model is None:
                self.model = CrossEncoder(EA.MODEL_CROSS_ENCODER, device="cpu")
            out = self.model.predict([[qtext, t] for _, t in need], batch_size=16, show_progress_bar=False)
            for (cid, _), v in zip(need, out):
                self.cache[(qtext, cid)] = float(v)
        return np.array([self.cache[(qtext, cid)] for cid, _ in items])

    def save(self):
        pickle.dump(self.cache, open(self.path, "wb"))


class Diagnostic:
    def __init__(self, corpus, qvecs, ce):
        chunks, emb = CORPORA[corpus]
        self.chunk_ids, self.chunk_text = EA.load_master(chunks)
        E = np.load(emb).astype(np.float32)
        if not np.allclose(np.linalg.norm(E, axis=1).mean(), 1.0, atol=1e-2):
            E = EA.l2n(E)
        self.E = E
        self.id2chunk = {i: c for i, c in enumerate(self.chunk_ids)}
        self.chunk2id = {c: i for i, c in enumerate(self.chunk_ids)}
        self.bm25 = BM25Okapi([EA.toks(t) for t in self.chunk_text.values()])
        self.qvecs, self.ce = qvecs, ce

    def qvec(self, text):
        return self.qvecs[text]

    def dense_top(self, q):
        s = self.E @ q
        idx = np.argsort(-s)[:CANDIDATES]
        return idx, s[idx]

    # ----- baselines (eval_baseline_noisy.py) -----
    def search_dense(self, text):
        idx, sc = self.dense_top(self.qvec(text))
        return [(self.id2chunk[i], float(v)) for i, v in zip(idx, sc)]

    def search_bm25(self, text):
        s = self.bm25.get_scores(EA.toks(text))
        top = np.argsort(s)[::-1][:CANDIDATES]
        return [(self.chunk_ids[i], float(s[i])) for i in top if s[i] > 0]

    def _rrf(self, text):
        d_idx, _ = self.dense_top(self.qvec(text))
        d_c = {self.id2chunk[i]: r for r, i in enumerate(d_idx)}
        s = self.bm25.get_scores(EA.toks(text))
        s_top = np.argsort(s)[::-1][:CANDIDATES]
        s_c = {self.chunk_ids[i]: r for r, i in enumerate(s_top) if s[i] > 0}
        cids = sorted(set(d_c) | set(s_c))
        sc = np.array([1 / (60 + d_c.get(c, 1000) + 1) + 1 / (60 + s_c.get(c, 1000) + 1) for c in cids])
        return cids, sc

    def search_rrf(self, text):
        cids, sc = self._rrf(text)
        return sorted(zip(cids, sc.tolist()), key=lambda x: x[1], reverse=True)

    def search_rrf_ce(self, text):
        cids, sc = self._rrf(text)
        top = np.argsort(sc)[-min(len(cids), M):]
        items = [(cids[i], EA.safe_text(self.chunk_text.get(cids[i], ""))) for i in top]
        keep = [(i, it) for i, it in zip(top, items) if it[1]]
        v = self.ce.score(EA.safe_text(text), [it for _, it in keep])
        v = (v - v.min()) / (v.max() - v.min()) if v.max() - v.min() > 1e-9 else np.zeros_like(v)
        final = sc.copy()
        for (i, _), x in zip(keep, v):
            final[i] = 1000.0 + x
        return sorted(zip(cids, final.tolist()), key=lambda x: x[1], reverse=True)

    # ----- AgreRank (eval_agrerank.py, AgrerankModel.search) -----
    def search_agrerank(self, text, alpha=0.65, use_ce=True):
        q = self.qvec(text)
        d_idx, _ = self.dense_top(q)
        d_c = {self.id2chunk[i] for i in d_idx}
        s_all = self.bm25.get_scores(EA.toks(text))
        s_idx = np.argsort(s_all)[::-1][:CANDIDATES]
        s_c = {self.chunk_ids[i] for i in s_idx if s_all[i] > 0}
        cands = sorted(d_c | s_c)
        ci = np.array([self.chunk2id[c] for c in cands])
        V = self.E[ci]
        d_raw = q @ V.T
        s_raw = s_all[ci]
        d_n, s_n = EA.percentile_normalize(d_raw), EA.percentile_normalize(s_raw)
        cons = np.where((d_n > TAU) & (s_n > TAU))[0]
        if len(cons) < MIN_SEEDS:
            dr = stats.rankdata(-d_raw, method="ordinal"); sr = stats.rankdata(-s_raw, method="ordinal")
            rrf = 1 / (60 + dr) + 1 / (60 + sr)
            cons = np.argsort(rrf)[-10:]
            w = np.ones(len(cons))
        else:
            if len(cons) > MAX_SEEDS:
                cons = cons[np.argsort(d_n[cons] * s_n[cons])[-MAX_SEEDS:]]
            w = d_n[cons] * s_n[cons]
        w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
        centroid = (V[cons] * w[:, None]).sum(0)
        q2 = EA.l2n((alpha * q + (1 - alpha) * centroid).reshape(1, -1))[0]
        st3 = (q2 @ V.T) * (BETA + (1 - BETA) * np.maximum(0, q @ V.T))
        st3n = EA.percentile_normalize(st3)
        final = np.copy(st3n).astype(float)
        if use_ce:
            top = np.argsort(st3)[-min(M, len(cands)):]
            items = [(cands[i], EA.safe_text(self.chunk_text.get(cands[i], ""))) for i in top]
            keep = [(i, it) for i, it in zip(top, items) if it[1]]
            v = self.ce.score(EA.safe_text(text), [it for _, it in keep])
            v = (v - v.min()) / (v.max() - v.min()) if v.max() - v.min() > 1e-9 else np.zeros_like(v)
            for (i, _), x in zip(keep, v):
                final[i] = GAMMA * x + (1 - GAMMA) * st3n[i]
        return sorted(zip(cands, final.tolist()), key=lambda x: x[1], reverse=True)


def main():
    qset = EA.load_qset(DATA / "qqset.json")
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in np.load(DATA / "qset_embeddings/openai-large/qset_ids.npy", allow_pickle=True)]
    Q = np.load(DATA / "qset_embeddings/openai-large/qset_embeddings.npy").astype(np.float32)
    byid = {i: EA.l2n(v) for i, v in zip(ids, Q)}
    qvecs = {q["query_text"]: byid[q["query_id"]] for q in qset}
    ce = CECache()
    res = {}
    for corpus in ["clean", "noisy"]:
        sysm = Diagnostic(corpus, qvecs, ce)
        systems = {"BM25": sysm.search_bm25, "Dense": sysm.search_dense, "RRF": sysm.search_rrf,
                   "RRF+CE": sysm.search_rrf_ce, "AgreRank": sysm.search_agrerank}
        for a in [0.5, 0.8, 1.0]:
            systems[f"AgreRank alpha={a}"] = (lambda t, a=a: sysm.search_agrerank(t, alpha=a))
        for name, fn in systems.items():
            m = EA.eval_system(fn, qset, top_k=10)
            res[f"{corpus}|{name}"] = m
            print(f"{corpus:5s} {name:20s} single MRR@10={m['single_MRR@10']:.3f} single R@10={m['single_R@10']:.2f} "
                  f"multi MaxR@10={m['multi_MaxR@10']:.2f} multi Cov@10={m['multi_Cov@10']:.3f}", flush=True)
            ce.save()
    json.dump(res, open(OUT / "reproduce_diagnostic.json", "w"), indent=2)


if __name__ == "__main__":
    main()
