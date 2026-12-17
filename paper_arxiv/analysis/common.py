"""Shared helpers for the arXiv statistical analyses (read-only use of existing caches)."""
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

QRELS = {
    "2021": Path.home() / ".ir_datasets/msmarco-passage-v2/trec-dl-2021/qrels",
    "2022": Path.home() / ".ir_datasets/msmarco-passage-v2/trec-dl-2022/qrels.withDupes.txt",
}
DS = {"2021": "msmarco-passage-v2_trec-dl-2021_judged", "2022": "msmarco-passage-v2_trec-dl-2022_judged"}


def load_qrels(year):
    q = {}
    with open(QRELS[year]) as f:
        for line in f:
            qid, _, did, rel = line.split()
            q.setdefault(qid, {})[did] = int(rel)
    return q


def load_run(path):
    run = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            run.setdefault(p[0], {})[p[2]] = float(p[4])
    return run


def percentile_normalize(x):
    """Eq. (1) of the paper: (rank-1)/(n-1), ascending ranks (ties broken by order, as in the code)."""
    x = np.asarray(x)
    r = np.argsort(np.argsort(x))
    return r / max(len(x) - 1, 1)


def load_query_cache(year, k=1000):
    d = CACHE / f"{DS[year]}_k{k}"
    for f in sorted(d.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        yield f.stem, {
            "cand_ids": list(z["cand_ids"]),
            "query_vec": z["query_vec"].reshape(-1),
            "doc_vecs": z["doc_vecs"],
            "sparse": z["sparse_scores"],
            "docs": z["candidate_docs"].item(),
            "text": str(z["query_text"]),
        }


# ---------------------------------------------------------------------------------------------
# Exact copies of the normalizations in the released implementation
# (src/reranker_eval/agre_rank_with_baselines.py). Use these, not percentile_normalize above, when
# re-implementing the pipeline. The z-score is clipped at +/-3: because the consensus bonus (0.5) is
# large relative to RRF scores (< 0.033), every consensus candidate is clipped to exactly 3 and all
# consensus candidates tie. Seeds are then the first 15 of np.argsort's order among the tied block.
# ---------------------------------------------------------------------------------------------
from scipy import stats as _stats


def code_percentile(scores):
    if len(scores) < 2:
        return np.zeros_like(scores, dtype=float)
    return _stats.rankdata(scores, method="average") / len(scores)


def code_standard_normalize(scores):
    if len(scores) < 2:
        return np.zeros_like(scores, dtype=float)
    mean, std = np.mean(scores), np.std(scores)
    if std == 0:
        return np.zeros_like(scores)
    return np.clip((scores - mean) / std, -3, 3)


def code_stage1(d, s, rrf, tau=0.8, bonus=0.5):
    """Stage-1 score of the released code: clipped z-score of RRF plus the consensus bonus."""
    cons = (code_percentile(d) > tau) & (code_percentile(s) > tau)
    return code_standard_normalize(rrf + cons.astype(float) * bonus), cons
