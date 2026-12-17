"""Empirical check of Theorem 1 (selection attenuates within-pool discrimination).

The TREC candidate pool is the Pyserini BM25 top-k (cand_ids are in BM25 rank order). For
k in K we truncate the cached top-1000 pool to its first k candidates, recompute within-pool
percentiles, and estimate LR_U, LR_V, rho_1/rho_0 and the odds multiplier LR_U*rho_1/rho_0 of
Proposition 1 at tau = 0.8. Smaller k = more selective pool = larger truncation point c.

Two sparse scores:
  U_py : percentile of the Pyserini BM25 rank (global IDF; the selection variable itself)
  U_rb : percentile of rank_bm25 BM25Okapi re-scored inside the pool (pool-local IDF; what
         the released AgreRank code uses)
Two labelling conventions bracket the missing judgments (Appendix D):
  judged : unjudged candidates dropped (missing at random within region)
  unj0   : unjudged candidates counted non-relevant (the nDCG/MAP convention)
Theorem 1 also implies kappa_bar = log LR_U / (-log(1-tau)) in [0, 1] under the hazard-rate
order; we report it as the "relative hazard gap" retained by the pool.

Uncertainty: query cluster bootstrap on summed counts (B = 2000).
"""
import json
import numpy as np
import pandas as pd
from common import OUT, load_qrels, load_query_cache, percentile_normalize

TAU = 0.8
KS = [50, 100, 200, 300, 500, 750, 1000]
B = 2000
RNG = np.random.default_rng(11)
STATS = ["nU", "nV", "nA", "n"]  # counts of U>t, V>t, both, total, per class


def per_query_counts(year):
    qrels = load_qrels(year)
    rows = []
    for qid, pc in load_query_cache(year):
        if qid not in qrels:
            continue
        d = pc["doc_vecs"] @ pc["query_vec"]
        g = np.array([qrels[qid].get(c, -1) for c in pc["cand_ids"]])
        for k in KS:
            V = percentile_normalize(d[:k]) > TAU
            Us = {"py": (1 - np.arange(k) / (k - 1)) > TAU, "rb": percentile_normalize(pc["sparse"][:k]) > TAU}
            gk = g[:k]
            for conv in ["judged", "unj0"]:
                keep = gk >= 0 if conv == "judged" else np.ones(k, bool)
                rel = gk >= 2
                for uname, U in Us.items():
                    row = dict(year=year, qid=qid, k=k, conv=conv, U=uname)
                    for cls, m in [("1", keep & rel), ("0", keep & ~rel)]:
                        row["nU" + cls] = int((U & m).sum()); row["nV" + cls] = int((V & m).sum())
                        row["nA" + cls] = int((U & V & m).sum()); row["n" + cls] = int(m.sum())
                    rows.append(row)
    return pd.DataFrame(rows)


def comps(s):
    p = {f"{x}{c}": s[f"{x}{c}"] / s[f"n{c}"] for x in ["nU", "nV", "nA"] for c in "01"}
    out = dict(LR_U=p["nU1"] / p["nU0"], LR_V=p["nV1"] / p["nV0"],
               rho1=p["nA1"] / (p["nU1"] * p["nV1"]), rho0=p["nA0"] / (p["nU0"] * p["nV0"]))
    out["rho_ratio"] = out["rho1"] / out["rho0"]
    out["gain_over_dense_rule"] = out["LR_U"] * out["rho_ratio"]
    out["kappa_U"] = np.log(out["LR_U"]) / -np.log(1 - TAU)
    out["kappa_V"] = np.log(out["LR_V"]) / -np.log(1 - TAU)
    return out


def main():
    df = pd.concat([per_query_counts(y) for y in ["2021", "2022"]], ignore_index=True)
    cols = [c + s for c in STATS for s in "01"]
    res = []
    for (year, k, conv, U), g in df.groupby(["year", "k", "conv", "U"]):
        X = g[cols].to_numpy(float)
        pt = comps(dict(zip(cols, X.sum(0))))
        idx = RNG.integers(0, len(X), size=(B, len(X)))
        bs = [comps(dict(zip(cols, X[i].sum(0)))) for i in idx]
        row = dict(year=year, k=k, conv=conv, U=U, **pt)
        for key in pt:
            v = np.array([b[key] for b in bs])
            row[key + "_lo"], row[key + "_hi"] = np.nanquantile(v, [0.025, 0.975])
        res.append(row)
    out = pd.DataFrame(res).sort_values(["year", "conv", "U", "k"])
    out.to_csv(OUT / "selection_depth.csv", index=False)
    show = ["year", "conv", "U", "k", "LR_U", "LR_U_lo", "LR_U_hi", "LR_V", "rho_ratio", "gain_over_dense_rule", "kappa_U"]
    print(out[show].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
