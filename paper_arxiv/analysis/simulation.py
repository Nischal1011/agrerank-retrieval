"""Monte Carlo study: when does consensus seeding beat dense seeding? (Appendix C)

Generative model for one query (N documents, m relevant):
  T_i ~ N(0,1)                         latent topicality, shared by both retrievers
  x_i = normalize(a R_i e1 + a (1-R_i) max(T_i,0) u + sigma z_i)     embeddings, dim p
        u = cos(theta) e1 + sin(theta) e2: topical distractors live near, not on, the relevant topic
  q   = normalize(e1 + s_q eta)        query embedding with encoding error
  D_i = <q, x_i>                       dense score
  S_i = delta R_i + lam T_i + eps_i    sparse score;  eps ~ N(0,1)   ("location" model)
                                       or S_i = lam T_i + (1 + delta R_i) eps_i  ("scale" model)
Pools: "full" (all N), "union" (top 30% by S U top 30% by D, about half the corpus; the diagnostic-corpus regime),
       "sparse-top-f" (top fraction f by S, f in {.2, .05, .01}; the TREC regime as f -> 0).
Within the pool: U, V = percentiles; consensus A = {U>.8, V>.8}.
Seeds (n=15): dense top-15 vs consensus top-15 by U*V (RRF top-15 fallback if |A| < 5).
Outcomes: Prop. 1 components; seed contamination eps; centroid alignment <xbar/|xbar|, e1>;
AP over the pool after expansion q' = normalize(.65 q + .35 xbar) with the gate of Eq. (4).
"""
import itertools
import numpy as np
import pandas as pd
from common import OUT

P, N, M = 64, 20000, 40
C0, G, SIGMA, S_Q = 0.35, 0.15, 0.14, 1.4
TAU, NSEED, ALPHA, BETA = 0.8, 15, 0.65, 0.5
QUERIES = 150


def pct(x):
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def ap(scores, rel):
    o = np.argsort(-scores); r = rel[o]
    if r.sum() == 0:
        return np.nan
    hits = np.cumsum(r)
    return float((hits[r] / (np.flatnonzero(r) + 1)).mean())


def one_query(rng, delta, lam, model, pool):
    R = np.zeros(N, bool); R[:M] = True
    T = rng.standard_normal(N)
    e1 = np.eye(P)[0]
    # relevant docs sit on the topic axis; non-relevant docs sit off it by an amount that grows
    # with their topicality T (shared with the sparse score -> class-0 dependence when lam > 0)
    loading = np.where(R, 1.0, C0 + G * T)
    X = loading[:, None] * e1 + SIGMA * rng.standard_normal((N, P))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    q = e1 + S_Q * rng.standard_normal(P) / np.sqrt(P); q /= np.linalg.norm(q)   # encoding error -> drift
    D = X @ q
    eps = rng.standard_normal(N)
    S = delta * R + lam * T + eps if model == "location" else lam * T + (1 + delta * R) * eps
    if pool == "full":
        idx = np.arange(N)
    elif pool == "union":
        k = int(0.3 * N)
        idx = np.union1d(np.argsort(-S)[:k], np.argsort(-D)[:k])
    else:  # "sparse-top-f": top fraction f by the sparse score
        idx = np.argsort(-S)[: int(N * float(pool.split("-")[-1]))]
    R, X, D, S = R[idx], X[idx], D[idx], S[idx]
    U, V = pct(S), pct(D)
    out = dict(n_pool=len(idx), n_rel=int(R.sum()))
    for c, m in [("1", R), ("0", ~R)]:
        out["U" + c], out["V" + c] = int((U[m] > TAU).sum()), int((V[m] > TAU).sum())
        out["A" + c], out["n" + c] = int(((U > TAU) & (V > TAU) & m).sum()), int(m.sum())
    A = np.flatnonzero((U > TAU) & (V > TAU))
    dense_seeds = np.argsort(-D)[:NSEED]
    if len(A) >= 5:
        cons_seeds = A[np.argsort(-(U[A] * V[A]))[:NSEED]]
    else:
        rrf = 1 / (60 + np.argsort(np.argsort(-D)) + 1) + 1 / (60 + np.argsort(np.argsort(-S)) + 1)
        cons_seeds = np.argsort(-rrf)[:NSEED]
    gate = BETA + (1 - BETA) * np.maximum(D, 0)
    out["ap_orig"] = ap(D * gate, R)
    for name, sd in [("dense", dense_seeds), ("cons", cons_seeds)]:
        xb = X[sd].mean(0)
        out[f"eps_{name}"] = float(1 - R[sd].mean())
        out[f"align_{name}"] = float(xb[0] / np.linalg.norm(xb))
        q2 = ALPHA * q + (1 - ALPHA) * xb; q2 /= np.linalg.norm(q2)
        out[f"ap_exp_{name}"] = ap((X @ q2) * gate, R)
    return out


def main():
    rng = np.random.default_rng(2026)
    grid = list(itertools.product(["location"], [0.0, 1.0, 2.0, 3.0], [0.0, 0.5, 1.0],
                                  ["full", "union", "sparse-top-0.2", "sparse-top-0.05", "sparse-top-0.01"]))
    rows = []
    for gi, (model, delta, lam, pool) in enumerate(grid):
        qs = pd.DataFrame([one_query(rng, delta, lam, model, pool) for _ in range(QUERIES)])
        s = qs.sum()
        pU1, pU0, pV1, pV0 = s.U1 / s.n1, s.U0 / s.n0, s.V1 / s.n1, s.V0 / s.n0
        rho1 = (s.A1 / s.n1) / (pU1 * pV1) if pU1 * pV1 > 0 else np.nan
        rho0 = (s.A0 / s.n0) / (pU0 * pV0)
        diff = qs.ap_exp_cons - qs.ap_exp_dense
        row = dict(model=model, delta=delta, lam=lam, pool=pool, n_pool=qs.n_pool.mean(), rel_in_pool=qs.n_rel.mean(),
                   LR_U=pU1 / pU0, LR_V=pV1 / pV0, rho1=rho1, rho0=rho0,
                   gain_over_dense_rule=(pU1 / pU0) * rho1 / rho0, share_A=s.A1 / s.n1,
                   eps_dense=qs.eps_dense.mean(), eps_cons=qs.eps_cons.mean(),
                   align_dense=qs.align_dense.mean(), align_cons=qs.align_cons.mean(),
                   ap_orig=qs.ap_orig.mean(), ap_exp_dense=qs.ap_exp_dense.mean(), ap_exp_cons=qs.ap_exp_cons.mean(),
                   d_ap=diff.mean(), d_ap_se=diff.std(ddof=1) / np.sqrt(diff.notna().sum()))
        rows.append(row)
        print(f"\r{gi+1}/{len(grid)}", end="", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "simulation.csv", index=False)
    print()
    print(df[["model", "delta", "lam", "pool", "LR_U", "LR_V", "rho0", "gain_over_dense_rule", "share_A",
              "eps_dense", "eps_cons", "align_dense", "align_cons", "ap_orig", "ap_exp_dense", "ap_exp_cons", "d_ap"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
