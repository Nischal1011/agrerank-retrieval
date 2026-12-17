"""Table of the gain decomposition (Appendix G) with paired randomization tests, from the per-query
outputs of rerun_ce_depth.py and rerun_seed_ablation.py (exact released implementation, k=1000)."""
import json
import numpy as np
import pandas as pd
from common import OUT

RNG = np.random.default_rng(0)


def perm_p(d, B=100_000):
    d = np.asarray(d)
    obs = abs(d.mean())
    flips = RNG.choice([-1.0, 1.0], size=(B, len(d)))
    return (np.sum(np.abs((flips * d).mean(1)) >= obs - 1e-15) + 1) / (B + 1)


ROWS = [  # (label, source, config)
    ("Dense+CE, M=200", "ce", "DenseCE@200"),
    ("Dense+CE, M=400", "ce", "DenseCE@400"),
    ("+ CE interpolated with Phi(s_de)", "ce", "DenseBlend@400"),
    ("+ geometric gate, no expansion", "seed", "No expansion (alpha=1)"),
    ("+ expansion from dense top-15 seeds", "seed", "Seeds: dense top-15"),
    ("+ consensus seeds (released AgreRank)", "seed", "AgreRank (released)"),
]


def main():
    out = {}
    for year in ["2021", "2022"]:
        ce = pd.read_csv(OUT / f"ce_depth_{year}.csv", dtype={"qid": str}).pivot(index="qid", columns="config", values="ndcg10")
        sd = pd.read_csv(OUT / f"seed_ablation_{year}.csv", dtype={"qid": str}).pivot(index="qid", columns="config", values="ndcg10")
        src = {"ce": ce, "seed": sd}
        rows, prev = [], None
        for label, s, c in ROWS:
            x = src[s][c]
            r = dict(row=label, ndcg10=float(x.mean()))
            if prev is not None:
                d = (x - prev).dropna()
                r.update(delta=float(d.mean()), p=float(perm_p(d)))
            rows.append(r); prev = x
        m = (ce["AgreRank@200 (matched)"] - ce["DenseCE@200"]).dropna()
        extra = dict(matched_depth=dict(agrerank=float(ce["AgreRank@200 (matched)"].mean()), delta=float(m.mean()), p=float(perm_p(m))))
        seeds = {c: float(sd[c].mean()) for c in sd.columns}
        nogate = (sd["AgreRank (released)"] - sd["AgreRank, no gating"]).dropna()
        extra["gate_contribution"] = dict(delta=float(nogate.mean()), p=float(perm_p(nogate)))
        cons_vs_dense = (sd["AgreRank (released)"] - sd["Seeds: dense top-15"]).dropna()
        extra["released_vs_dense_seeds"] = dict(delta=float(cons_vs_dense.mean()), p=float(perm_p(cons_vs_dense)))
        out[year] = dict(rows=rows, seeds=seeds, **extra)
        print(f"\n=== DL'{year[2:]}")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        print("seed rules:", {k: round(v, 4) for k, v in seeds.items()})
        print({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in extra.items()})
    json.dump(out, open(OUT / "decomposition.json", "w"), indent=2)


if __name__ == "__main__":
    main()
