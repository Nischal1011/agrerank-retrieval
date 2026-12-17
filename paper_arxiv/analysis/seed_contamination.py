"""Seed sets as contaminated samples (framing 2).

Model: seeds x_1..x_n ~ (1-eps) P_1 + eps P_0 with means mu_1 (relevant), mu_0 (non-relevant).
The seed centroid c satisfies E[c] - mu_1 = eps (mu_0 - mu_1) and
E||c - mu_1||^2 = eps^2 ||mu_0 - mu_1||^2 + tr(Sigma_mix)/n,
so filtering for consensus trades contamination (bias) against seed count (variance).

For each query we compare seed rules and measure, among judged seeds:
  eps_hat  = fraction non-relevant (grade < 2)
  align    = cos(seed centroid, mu_1_hat), mu_1_hat = centroid of all judged-relevant pool passages
and the alignment of the expanded query v_q' = l2n(alpha v_q + (1-alpha) c) with mu_1_hat.
Leave-seed-out is not needed for alignment because mu_1_hat uses all relevant passages (in-sample);
we also report a version where mu_1_hat excludes the seeds.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import OUT, load_qrels, load_query_cache, percentile_normalize, code_stage1


def l2n(v):
    return v / max(np.linalg.norm(v), 1e-12)


def cos(a, b):
    return float(l2n(a) @ l2n(b))


def seed_rules(d, s, n=15, tau=0.8):
    U, V = percentile_normalize(s), percentile_normalize(d)
    dr = np.argsort(np.argsort(d)[::-1]); sr = np.argsort(np.argsort(s)[::-1])
    rrf = 1 / (61 + dr) + 1 / (61 + sr)
    boost = ((U > tau) & (V > tau)) * 0.5
    cons = np.where((U > tau) & (V > tau))[0]
    w = U * V
    return {
        "Dense top-15 (vector PRF)": np.argsort(d)[::-1][:n],
        "RRF top-15": np.argsort(rrf)[::-1][:n],
        "AgreRank code (RRF+consensus boost, top-15)": np.argsort(code_stage1(d, s, 1 / (61 + dr) + 1 / (61 + sr))[0])[::-1][:n],
        "Consensus, top-15 by U*V (paper Eq. 2-3)": cons[np.argsort(w[cons])[::-1][:n]],
        "Consensus, all": cons,
    }


def main(alpha=0.65):
    rows = []
    for year in ["2021", "2022"]:
        qrels = load_qrels(year)
        for qid, pc in load_query_cache(year):
            if qid not in qrels:
                continue
            X = pc["doc_vecs"]; q = pc["query_vec"]
            d = X @ q
            g = np.array([qrels[qid].get(c, -1) for c in pc["cand_ids"]])
            rel = np.where(g >= 2)[0]
            if len(rel) < 2:
                continue
            mu1 = X[rel].mean(0)
            rules = seed_rules(d, pc["sparse"])
            union = np.unique(np.concatenate([v for k, v in rules.items() if k != "Consensus, all"]))
            nonrel = np.where((g >= 0) & (g < 2))[0]
            sep = cos(X[nonrel].mean(0) - mu1, mu1) if len(nonrel) else np.nan
            gap = float(np.linalg.norm(X[nonrel].mean(0) - mu1)) if len(nonrel) else np.nan
            spread = float(np.sqrt(np.trace(np.cov(X[rel].T)))) if len(rel) > 2 else np.nan
            for rule, idx in rules.items():
                if len(idx) == 0:
                    rows.append(dict(year=year, qid=qid, rule=rule, n=0)); continue
                gj = g[idx]; judged = gj >= 0
                c = X[idx].mean(0)
                held = np.setdiff1d(rel, union)
                mu1_out = X[held].mean(0) if len(held) else np.full_like(mu1, np.nan)
                vq2 = l2n(alpha * q + (1 - alpha) * c)
                rows.append(dict(
                    year=year, qid=qid, rule=rule, n=len(idx), n_judged=int(judged.sum()),
                    eps=float((gj[judged] < 2).mean()) if judged.any() else np.nan,
                    eps_unjudged_as_nonrel=float((gj < 2).mean()),
                    align_centroid=cos(c, mu1), align_centroid_heldout=cos(c, mu1_out) if len(held) else np.nan,
                    align_query=cos(q, mu1), align_expanded=cos(vq2, mu1),
                    align_expanded_heldout=cos(vq2, mu1_out) if len(held) else np.nan,
                    align_query_heldout=cos(q, mu1_out) if len(held) else np.nan,
                    mu_gap=gap, rel_spread=spread, seed_spread=float(np.sqrt(np.trace(np.cov(X[idx].T)))) if len(idx) > 2 else np.nan,
                ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seed_contamination.csv", index=False)
    agg = df.groupby(["year", "rule"]).agg(
        queries=("qid", "nunique"), n_median=("n", "median"), judged_share=("n_judged", "sum"),
        eps=("eps", "mean"), eps_u=("eps_unjudged_as_nonrel", "mean"),
        align_c=("align_centroid_heldout", "mean"), align_q=("align_query", "mean"),
        align_exp=("align_expanded_heldout", "mean"), mu_gap=("mu_gap", "mean"), rel_spread=("rel_spread", "mean"), seed_spread=("seed_spread", "mean"))
    print(agg.round(3).to_string())
    agg.to_csv(OUT / "seed_contamination_summary.csv")
    # Bias prediction: held-out alignment of the seed centroid should fall linearly in eps.
    sub = df.dropna(subset=["eps", "align_centroid_heldout"]).copy()
    sub["qkey"] = sub.year + "_" + sub.qid
    m = smf.mixedlm("align_centroid_heldout ~ eps", sub, groups=sub["qkey"]).fit()
    print("\nalign_centroid_heldout ~ eps + (1|query):\n", m.summary().tables[1])
    # Does expansion help over the raw query, per rule? (paired over queries)
    gain = df.assign(g=df.align_expanded_heldout - df.align_query_heldout).groupby(["year", "rule"]).g.agg(["mean", "std", "count"])
    print("\nHeld-out alignment gain of v_q' over v_q:\n", gain.round(4))


if __name__ == "__main__":
    main()
