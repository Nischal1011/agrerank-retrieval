"""Score interpolation as forecast combination (Appendix G, Proposition 5).

Sweep the fusion weight gamma in Eq. (6) using the cached cross-encoder scores (no new CE
calls), for two first-stage scores: AgreRank stage 3 and the plain dense percentile. Also
estimate the Bates-Granger weight gamma* = (s_G^2 - s_CG) / (s_C^2 + s_G^2 - 2 s_CG) from the
centred errors of the two scores as predictors of graded relevance (grade/3) on judged
candidates inside the CE pool; both scores are put on the within-pool percentile scale.
Cross-year transfer: gamma tuned on one year and evaluated on the other.
"""
import json
import numpy as np
import pandas as pd
import pytrec_eval
from common import OUT, load_qrels, load_query_cache, percentile_normalize
from rerun_ce_depth import CE, agrerank_stage3, base_scores, ce_blend

GAMMAS = np.round(np.linspace(0, 1, 21), 2)
M = 400


def main():
    rows, bg = [], {}
    for year in ["2021", "2022"]:
        qrels = load_qrels(year)
        ce = CE(year)
        runs = {(b, g): {} for b in ["AgreRank", "Dense"] for g in GAMMAS}
        err = {b: [] for b in ["AgreRank", "Dense"]}
        for qid, pc in load_query_cache(year):
            if qid not in qrels:
                continue
            d, s, rrf = base_scores(pc)
            st3, _ = agrerank_stage3(pc, d, s, rrf)
            ctx = (pc["cand_ids"], pc["docs"], qid, pc["text"])
            for b, first in [("AgreRank", st3), ("Dense", percentile_normalize(d).astype(float))]:
                for g in GAMMAS:
                    sc = ce_blend(*ctx, first.copy(), M, ce, gamma=float(g))
                    runs[(b, g)][qid] = {pc["cand_ids"][j]: float(sc[j]) for j in range(len(sc))}
                top = np.argsort(first)[-M:]
                cev = ce.score(qid, pc["text"], [(pc["cand_ids"][i], pc["docs"].get(pc["cand_ids"][i], "")) for i in top])
                C, G = percentile_normalize(cev), percentile_normalize(first[top])
                grade = np.array([qrels[qid].get(pc["cand_ids"][i], -1) for i in top])
                j = grade >= 0
                err[b].append(pd.DataFrame(dict(qid=qid, C=C[j], G=G[j], y=grade[j] / 3)))
        ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
        for (b, g), run in runs.items():
            for qid, m in ev.evaluate(run).items():
                rows.append(dict(year=year, first_stage=b, gamma=g, qid=qid, ndcg10=m["ndcg_cut_10"]))
        for b, parts in err.items():
            e = pd.concat(parts)
            eC = (e.C - e.y) - (e.C - e.y).mean(); eG = (e.G - e.y) - (e.G - e.y).mean()
            sC, sG, sCG = eC.var(), eG.var(), np.cov(eC, eG)[0, 1]
            gstar = (sG - sCG) / (sC + sG - 2 * sCG)
            bg[f"{year}_{b}"] = dict(var_C=sC, var_G=sG, cov_CG=sCG, corr=sCG / np.sqrt(sC * sG), gamma_star=gstar,
                                    n_judged=len(e))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blend_gamma.csv", index=False)
    curve = df.groupby(["year", "first_stage", "gamma"]).ndcg10.mean().unstack("gamma")
    print(curve.round(3).T.to_string())
    xfer = {}
    for b in ["AgreRank", "Dense"]:
        for tr, te in [("2021", "2022"), ("2022", "2021")]:
            gbest = float(curve.loc[(tr, b)].idxmax())
            xfer[f"{b}_{tr}->{te}"] = dict(gamma_tuned=gbest, ndcg_test_at_tuned=float(curve.loc[(te, b), gbest]),
                                          ndcg_test_at_half=float(curve.loc[(te, b), 0.5]),
                                          ndcg_test_ce_only=float(curve.loc[(te, b), 1.0]))
    print(json.dumps(bg, indent=1)); print(json.dumps(xfer, indent=1))
    json.dump(dict(bates_granger=bg, transfer=xfer), open(OUT / "blend_gamma.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
