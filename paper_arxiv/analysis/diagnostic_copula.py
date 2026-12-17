"""Likelihood-ratio decomposition (Proposition 1) on the 100-query diagnostic corpus.

Source: data/results_with_timing/results_consensus_analysis.json (per relevant chunk: query id
and region) and results/consensus_analysis_v3.json (region x relevance counts over all
65,025 candidates). The diagnostic pool is the UNION of BM25 top-500 and dense top-500 over a
1,249-chunk corpus (src/reranker_eval/eval_agrerank.py), and labels are the chunks each
question was written from (known-item labels, every candidate labelled).

Uncertainty: the relevant-class quantities are resampled by query (cluster bootstrap); the
non-relevant class proportions use 64,880 candidates and are held fixed (per-query non-relevant
counts were not saved), so intervals are slightly too narrow for rho_0-dependent terms.
"""
import json
import numpy as np
from common import REPO, OUT

RNG = np.random.default_rng(7)
B = 5000

det = json.load(open(REPO / "data/results_with_timing/results_consensus_analysis.json"))
v3 = json.load(open(REPO / "results/consensus_analysis_v3.json"))
bp = v3["precision_analysis"]["bucket_precision"]
tau = v3["precision_analysis"]["threshold"]

# Non-relevant counts by region (fixed)
n0 = {r: bp[r]["total"] - bp[r]["relevant"] for r in bp}
N0 = sum(n0.values())
pU0 = (n0["both_high"] + n0["sparse_only"]) / N0
pV0 = (n0["both_high"] + n0["dense_only"]) / N0
pA0 = n0["both_high"] / N0
rho0 = pA0 / (pU0 * pV0)

rel = det["distribution_analysis"]["relevant_doc_details"]
by_q = {}
for r in rel:
    by_q.setdefault(r["query_id"], []).append(r["bucket"])
qids = sorted(by_q)


def comps(buckets):
    b = np.array(buckets)
    pU1 = np.isin(b, ["both_high", "sparse_only"]).mean()
    pV1 = np.isin(b, ["both_high", "dense_only"]).mean()
    pA1 = (b == "both_high").mean()
    out = dict(pU1=pU1, pV1=pV1, share_A=pA1, LR_U=pU1 / pU0, LR_V=pV1 / pV0,
               rho1=pA1 / (pU1 * pV1), rho0=rho0)
    out["LR_and"] = pA1 / pA0
    out["gain_over_dense_rule"] = out["LR_U"] * out["rho1"] / rho0  # Prop. 1: odds multiplier
    return out


point = comps([x for q in qids for x in by_q[q]])
boot = {k: [] for k in point}
for _ in range(B):
    s = RNG.choice(qids, len(qids))
    c = comps([x for q in s for x in by_q[q]])
    for k in c:
        boot[k].append(c[k])
ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in boot.items()}

# precision of regions (all candidates labelled)
prec = {r: bp[r]["relevant"] / bp[r]["total"] for r in bp}
dense_rule = (bp["both_high"]["relevant"] + bp["dense_only"]["relevant"]) / (bp["both_high"]["total"] + bp["dense_only"]["total"])
res = dict(tau=tau, n_queries=len(qids), n_relevant=len(rel), N_nonrel=N0,
           pU0=pU0, pV0=pV0, pA0=pA0, point=point, ci95=ci, precision=prec,
           precision_dense_rule=dense_rule, pool_mean_size=v3["precision_analysis"]["total_candidates"] / len(qids))
json.dump(res, open(OUT / "diagnostic_copula.json", "w"), indent=2)
print(json.dumps(res, indent=1))
