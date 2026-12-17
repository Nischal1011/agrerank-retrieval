"""Partial identification of consensus enrichment under pooled (MNAR) TREC judgments.

Regions at tau = 0.8 on the k = 1000 BM25 pool, U = pool-local BM25 percentile (the released
code), V = dense percentile:  A = {U>t, V>t},  D = {V>t, U<=t},  S = {U>t, V<=t},  O = rest.
For region r: N_r candidates, J_r judged, K_r judged relevant, j_r = J_r / N_r.
Precision p_r = P(rel | r) is not identified because unjudged labels are missing.

  No assumption (Manski):       p_r in [K_r/N_r, (K_r + N_r - J_r)/N_r]
  Monotone judging (MJ):        P(rel | r, unjudged) <= P(rel | r, judged)
                                => p_r in [K_r/N_r, K_r/J_r]            (sharp)
  Common discount kappa:        P(rel | r, unjudged) = kappa * P(rel | r, judged), all r
                                => p_r(kappa) = (K_r/J_r) (j_r + kappa (1 - j_r))

Targets: theta_D = p_A / p_D (consensus vs dense-only region) and
         theta_V = p_A / p_{A u D} (consensus vs the dense rule {V>t}; the Prop. 1 comparison),
         share_A = P(A | rel) (the paper's Table 3 quantity).
Each target is monotone in each p_r, so the identified set under MJ is attained at vertices.
Inference: Imbens-Manski (2004) 95% CIs for the identified interval, query cluster bootstrap.
"""
import itertools
import json
import numpy as np
import pandas as pd
from scipy import optimize, stats
from common import OUT, load_qrels, load_query_cache, percentile_normalize

TAU = 0.8
B = 2000
RNG = np.random.default_rng(5)
REG = ["A", "D", "S", "O"]


def counts(year):
    qrels = load_qrels(year)
    rows = []
    for qid, pc in load_query_cache(year):
        if qid not in qrels:
            continue
        d = pc["doc_vecs"] @ pc["query_vec"]
        U, V = percentile_normalize(pc["sparse"]) > TAU, percentile_normalize(d) > TAU
        g = np.array([qrels[qid].get(c, -1) for c in pc["cand_ids"]])
        reg = {"A": U & V, "D": V & ~U, "S": U & ~V, "O": ~U & ~V}
        row = dict(qid=qid)
        for r, m in reg.items():
            row["N" + r], row["J" + r], row["K" + r] = int(m.sum()), int((m & (g >= 0)).sum()), int((m & (g >= 2)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def targets(p, N):
    pV = (N["A"] * p["A"] + N["D"] * p["D"]) / (N["A"] + N["D"])
    tot = sum(N[r] * p[r] for r in REG)
    return dict(theta_D=p["A"] / p["D"], theta_V=p["A"] / pV, share_A=N["A"] * p["A"] / tot)


def summarize(c):
    N = {r: c["N" + r] for r in REG}; J = {r: c["J" + r] for r in REG}; K = {r: c["K" + r] for r in REG}
    lo = {r: K[r] / N[r] for r in REG}
    mar = {r: K[r] / J[r] for r in REG}                           # MJ upper = MAR point
    hi_manski = {r: (K[r] + N[r] - J[r]) / N[r] for r in REG}
    out = {"MAR": targets(mar, N), "unj0": targets(lo, N)}
    for name, hi in [("MJ", mar), ("Manski", hi_manski)]:
        vals = [targets({r: (lo[r] if b else hi[r]) for r, b in zip(REG, bits)}, N)
                for bits in itertools.product([0, 1], repeat=4)]
        out[name] = {k: (min(v[k] for v in vals), max(v[k] for v in vals)) for k in vals[0]}
    # common-discount curve
    out["kappa_curve"] = {float(kp): targets({r: mar[r] * (J[r] / N[r] + kp * (1 - J[r] / N[r])) for r in REG}, N)
                          for kp in np.round(np.linspace(0, 1, 21), 2)}
    # breakdown: differential discount needed to push theta_V to 1 given kappa_D (A's discount solved)
    def theta_V_k(kA, kD):
        p = dict(mar); p["A"] = mar["A"] * (J["A"] / N["A"] + kA * (1 - J["A"] / N["A"]))
        p["D"] = mar["D"] * (J["D"] / N["D"] + kD * (1 - J["D"] / N["D"]))
        return targets(p, N)["theta_V"]
    front = {}
    for kD in np.round(np.linspace(0, 1, 11), 2):
        f = lambda kA: theta_V_k(kA, kD) - 1
        front[float(kD)] = float(optimize.brentq(f, 0, 1)) if f(0) < 0 < f(1) else (0.0 if f(0) >= 0 else None)
    out["breakdown_kappaA_given_kappaD"] = front
    out["judging_rate"] = {r: J[r] / N[r] for r in REG}
    out["N"], out["J"], out["K"] = N, J, K
    return out


def im_ci(lo, hi, s_lo, s_hi, level=0.95):
    s = max(s_lo, s_hi, 1e-12); d = max(hi - lo, 0)
    C = optimize.brentq(lambda c: stats.norm.cdf(c + d / s) - stats.norm.cdf(-c) - level, 0, 10)
    return lo - C * s_lo, hi + C * s_hi


def main():
    res = {}
    for year in ["2021", "2022"]:
        df = counts(year)
        cols = [c for c in df.columns if c != "qid"]
        X = df[cols].to_numpy(float)
        pt = summarize(dict(zip(cols, X.sum(0))))
        boots = [summarize(dict(zip(cols, X[RNG.integers(0, len(X), len(X))].sum(0)))) for _ in range(B)]
        ci = {}
        for k in ["theta_D", "theta_V", "share_A"]:
            for a in ["MJ", "Manski"]:
                bl = np.array([b[a][k][0] for b in boots]); bh = np.array([b[a][k][1] for b in boots])
                ci[f"{a}_{k}"] = im_ci(pt[a][k][0], pt[a][k][1], bl.std(), bh.std())
            for a in ["MAR", "unj0"]:
                v = np.array([b[a][k] for b in boots]); ci[f"{a}_{k}"] = tuple(np.quantile(v, [0.025, 0.975]))
        pt["ci95"] = ci
        res[year] = pt
        print(f"\n=== DL'{year[2:]}  judging rates:", {r: round(v, 3) for r, v in pt["judging_rate"].items()})
        for k in ["theta_D", "theta_V", "share_A"]:
            print(f"{k:8s} MAR={pt['MAR'][k]:.2f} unj0={pt['unj0'][k]:.2f}  MJ set=[{pt['MJ'][k][0]:.2f},{pt['MJ'][k][1]:.2f}] "
                  f"IM-CI=[{ci['MJ_'+k][0]:.2f},{ci['MJ_'+k][1]:.2f}]  Manski=[{pt['Manski'][k][0]:.3f},{pt['Manski'][k][1]:.2f}]")
        print("common kappa theta_V:", {k: round(v["theta_V"], 2) for k, v in pt["kappa_curve"].items() if k in (0.0, 0.25, 0.5, 0.75, 1.0)})
        print("breakdown kappa_A*(kappa_D):", {k: (round(v, 3) if v is not None else None) for k, v in pt["breakdown_kappaA_given_kappaD"].items()})
    json.dump(res, open(OUT / "partial_id.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
