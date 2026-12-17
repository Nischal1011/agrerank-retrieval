"""Copula / diagnostic-test analysis of sparse-dense agreement on TREC DL'21 and DL'22.

Within each query's candidate pool, U = Phi(BM25) and V = Phi(dense) are the
empirical-CDF (percentile) transforms of Eq. (1), so (U, V) lives on the
empirical copula of the pool. Consensus seeding is the joint exceedance
{U > tau, V > tau}. With relevance R in {0,1}, Bayes gives

  LR_and(tau) = P(U>t,V>t | R=1) / P(U>t,V>t | R=0)
              = LR_U(t) * LR_V(t) * rho_1(t) / rho_0(t),
  rho_r(t)    = P(U>t,V>t | R=r) / (P(U>t | R=r) P(V>t | R=r)),

so the AND rule multiplies the two single-retriever likelihood ratios
(naive Bayes) up to the ratio of class-conditional dependence rho_1/rho_0.
rho_r = 1 is conditional independence; rho_0 >> 1 means the retrievers make
correlated false-positive errors, which erodes the gain from requiring agreement.

Relevance: grade >= 2 (TREC DL binary convention). Non-relevant: judged grade <= 1.
Unjudged passages are excluded from the main estimates (reported separately).
Uncertainty: query-level cluster bootstrap.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import OUT, load_qrels, load_query_cache, percentile_normalize

TAUS = np.round(np.arange(0.50, 0.99, 0.02), 2)
RNG = np.random.default_rng(1)
B = 2000


def build(year):
    qrels = load_qrels(year)
    rows = []
    for qid, pc in load_query_cache(year):
        if qid not in qrels:
            continue
        d = pc["doc_vecs"] @ pc["query_vec"]
        U, V = percentile_normalize(pc["sparse"]), percentile_normalize(d)
        g = np.array([qrels[qid].get(c, -1) for c in pc["cand_ids"]])
        rows.append(pd.DataFrame(dict(year=year, qid=qid, U=U, V=V, grade=g)))
    df = pd.concat(rows, ignore_index=True)
    df["judged"] = df.grade >= 0
    df["rel"] = df.grade >= 2
    return df


def lr_components(df, t):
    J = df[df.judged]
    r1, r0 = J[J.rel], J[~J.rel]
    def p(x, cond): return cond(x).mean()
    out = {}
    for name, x in [("1", r1), ("0", r0)]:
        pu, pv = (x.U > t).mean(), (x.V > t).mean()
        puv = ((x.U > t) & (x.V > t)).mean()
        out[f"pU_{name}"], out[f"pV_{name}"], out[f"pUV_{name}"] = pu, pv, puv
        out[f"rho_{name}"] = puv / (pu * pv) if pu * pv > 0 else np.nan
    out["LR_U"] = out["pU_1"] / out["pU_0"]
    out["LR_V"] = out["pV_1"] / out["pV_0"]
    out["LR_and"] = out["pUV_1"] / out["pUV_0"] if out["pUV_0"] > 0 else np.nan
    # PPV among judged passages in each region
    both = (J.U > t) & (J.V > t)
    out["ppv_and"] = J.rel[both].mean()
    out["ppv_dense_only"] = J.rel[(J.V > t) & (J.U <= t)].mean()
    out["ppv_bm25_only"] = J.rel[(J.U > t) & (J.V <= t)].mean()
    out["ppv_dense_any"] = J.rel[J.V > t].mean()
    out["ppv_neither"] = J.rel[(J.U <= t) & (J.V <= t)].mean()
    # sensitivity of the region (the paper's Table 3 quantity, P(region | relevant))
    out["sens_and"] = both[J.rel].mean()
    # consensus set size per query (all candidates, judged or not)
    out["n_consensus_median"] = df.assign(b=(df.U > t) & (df.V > t)).groupby("qid").b.sum().median()
    return out


def cluster_boot(df, t, keys):
    qids = df.qid.unique()
    groups = {q: g for q, g in df.groupby("qid")}
    vals = {k: [] for k in keys}
    for _ in range(B):
        samp = pd.concat([groups[q] for q in RNG.choice(qids, len(qids))], ignore_index=True)
        c = lr_components(samp, t)
        for k in keys:
            vals[k].append(c[k])
    return {k: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))) for k, v in vals.items()}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def region_table(df, t=0.8):
    J = df[df.judged]
    regions = {
        "Both high (consensus)": (J.U > t) & (J.V > t),
        "Dense high only": (J.V > t) & (J.U <= t),
        "BM25 high only": (J.U > t) & (J.V <= t),
        "Neither high": (J.U <= t) & (J.V <= t),
    }
    nrel = int(J.rel.sum())
    rows = []
    for name, m in regions.items():
        n, k = int(m.sum()), int(J.rel[m].sum())
        all_n = int(((df.U > t) & (df.V > t)).sum()) if name.startswith("Both") else None
        lo, hi = wilson(k, n)
        rows.append(dict(region=name, judged=n, relevant=k, ppv=k / n if n else np.nan, ppv_lo=lo, ppv_hi=hi,
                         share_of_relevant=k / nrel))
    return pd.DataFrame(rows), nrel


def kendall_by_class(df):
    out = {}
    for name, m in [("relevant", df.judged & df.rel), ("judged_nonrel", df.judged & ~df.rel), ("unjudged", ~df.judged), ("all", df.judged | ~df.judged)]:
        x = df[m]
        # average within-query Kendall tau (dependence of the two rankers inside a class)
        taus = [stats.kendalltau(g.U, g.V).statistic for _, g in x.groupby("qid") if len(g) >= 5]
        out[name] = dict(mean_within_query_tau=float(np.nanmean(taus)), n_queries=len(taus), n_passages=int(m.sum()))
    return out


def main():
    summary = {}
    curves = []
    for year in ["2021", "2022"]:
        df = build(year)
        J = df[df.judged]
        print(f"\n=== DL'{year[2:]}: {df.qid.nunique()} queries, {len(df)} candidates, "
              f"{int(df.judged.sum())} judged, {int(J.rel.sum())} relevant (grade>=2)")
        tab, nrel = region_table(df)
        print(tab.round(3).to_string(index=False))
        tab.to_csv(OUT / f"region_table_{year}.csv", index=False)
        for t in TAUS:
            c = lr_components(df, t); c.update(year=year, tau=float(t)); curves.append(c)
        keys = ["LR_U", "LR_V", "LR_and", "rho_1", "rho_0", "ppv_and", "ppv_dense_only", "ppv_dense_any", "sens_and"]
        c08 = lr_components(df, 0.8)
        ci = cluster_boot(df, 0.8, keys)
        print("tau=0.8 components:", {k: round(c08[k], 3) for k in keys})
        print("95% cluster-bootstrap CIs:", {k: tuple(round(x, 3) for x in v) for k, v in ci.items()})
        kt = kendall_by_class(df)
        print("within-query Kendall tau by class:", kt)
        summary[year] = dict(n_queries=int(df.qid.nunique()), n_candidates=len(df), n_judged=int(df.judged.sum()),
                             n_relevant=int(J.rel.sum()), tau08=c08, tau08_ci=ci, kendall=kt,
                             region_table=tab.to_dict(orient="records"))
    pd.DataFrame(curves).to_csv(OUT / "copula_curves.csv", index=False)
    json.dump(summary, open(OUT / "copula_summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
