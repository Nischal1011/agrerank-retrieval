"""Reproduce Table 2 from saved run files and add evaluation statistics:
paired randomization tests with Holm correction, query-bootstrap CIs on absolute
nDCG@10 differences, and a linear mixed model pooling DL'21 and DL'22.
"""
import json
import numpy as np
import pandas as pd
import pytrec_eval
from scipy import stats
import statsmodels.formula.api as smf
from common import CACHE, OUT, DS, load_qrels, load_run

SYSTEMS = ["BM25", "Dense", "RRF", "BM25CE", "DenseCE", "RRFCE", "AgreRank"]
RNG = np.random.default_rng(0)


def per_query(year, k=1000):
    qrels = load_qrels(year)
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "map", "recip_rank"})
    rows = []
    for s in SYSTEMS:
        run = load_run(CACHE / f"run_{DS[year]}_k{k}_{s}.txt")
        for qid, m in ev.evaluate(run).items():
            rows.append(dict(year=year, system=s, qid=qid, ndcg10=m["ndcg_cut_10"], map=m["map"], mrr=m["recip_rank"]))
    return pd.DataFrame(rows)


def randomization_test(a, b, B=100_000):
    d = a - b
    obs = abs(d.mean())
    signs = RNG.choice([-1.0, 1.0], size=(B, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return (1 + (null >= obs - 1e-12).sum()) / (B + 1)


def bootstrap_ci(d, B=20_000, level=0.95):
    idx = RNG.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(running, 1.0)
    return adj


def main():
    df = pd.concat([per_query("2021"), per_query("2022")])
    df.to_csv(OUT / "per_query_table2.csv", index=False)

    means = df.groupby(["year", "system"])[["ndcg10", "map", "mrr"]].mean().round(3)
    print("Reproduced Table 2 (means):\n", means.unstack(0))

    comps = []
    for year in ["2021", "2022"]:
        w = df[df.year == year].pivot(index="qid", columns="system", values="ndcg10")
        for base in ["DenseCE", "RRFCE", "BM25CE", "Dense", "RRF", "BM25"]:
            d = (w["AgreRank"] - w[base]).to_numpy()
            comps.append(dict(
                year=year, baseline=base, n=len(d), mean_diff=d.mean(),
                ci_lo=bootstrap_ci(d)[0], ci_hi=bootstrap_ci(d)[1],
                p_t=stats.ttest_rel(w["AgreRank"], w[base]).pvalue,
                p_wilcoxon=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                p_perm=randomization_test(w["AgreRank"].to_numpy(), w[base].to_numpy()),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                cohen_dz=d.mean() / d.std(ddof=1),
            ))
    comp = pd.DataFrame(comps)
    comp["p_perm_holm"] = holm(comp["p_perm"].to_numpy())
    print("\nAgreRank minus baseline, nDCG@10 (absolute):\n", comp.round(4).to_string())
    comp.to_csv(OUT / "pairwise_tests.csv", index=False)

    # Linear mixed model on the two CE baselines + AgreRank, pooled over years:
    # ndcg ~ system + year + (1 | query). Query is the unit of replication.
    sub = df[df.system.isin(["DenseCE", "RRFCE", "AgreRank"])].copy()
    sub["system"] = pd.Categorical(sub.system, categories=["AgreRank", "DenseCE", "RRFCE"])
    sub["qkey"] = sub.year + "_" + sub.qid
    lmm = smf.mixedlm("ndcg10 ~ C(system) + C(year)", sub, groups=sub["qkey"]).fit(reml=True)
    print("\n", lmm.summary())
    re_var = float(lmm.cov_re.iloc[0, 0]); resid = float(lmm.scale)
    out = dict(
        lmm_params=lmm.params.to_dict(), lmm_ci=lmm.conf_int().to_dict(), lmm_pvalues=lmm.pvalues.to_dict(),
        query_variance=re_var, residual_variance=resid, icc=re_var / (re_var + resid),
        table2=means.reset_index().to_dict(orient="records"),
    )
    json.dump(out, open(OUT / "eval_stats.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
