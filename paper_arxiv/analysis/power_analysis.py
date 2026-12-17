"""Design analysis for the TREC comparisons (Appendix F).

For a paired comparison with per-query differences d_i (n queries, SD s_d):
  minimum detectable effect  MDE(n) = (z_{1-a/2} + z_{power}) * s_d / sqrt(n)   (normal approx.)
  queries needed for effect delta:   n(delta) = ((z_{1-a/2} + z_{power}) s_d / delta)^2
We also estimate the power of the paired randomization test itself by simulation: resample
queries with replacement from the observed centred differences, add a shift delta, and run
the sign-flip test (B_perm flips). This is a prospective design calculation, not "observed
power" for the realized test.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import OUT

RNG = np.random.default_rng(3)
ALPHA, POWER = 0.05, 0.8
Z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)


def sign_flip_p(d, nflip=2000):
    obs = abs(d.mean())
    flips = RNG.choice([-1.0, 1.0], size=(nflip, len(d)))
    return (np.sum(np.abs((flips * d).mean(1)) >= obs - 1e-15) + 1) / (nflip + 1)


def main():
    pq = pd.read_csv(OUT / "per_query_table2.csv", dtype={"qid": str})
    w = pq.pivot_table(index=["year", "qid"], columns="system", values="ndcg10")
    res, curves = {}, []
    for year in [2021, 2022]:
        W = w.loc[year]
        for base in ["DenseCE", "RRFCE"]:
            d = (W["AgreRank"] - W[base]).to_numpy()
            n, sd = len(d), d.std(ddof=1)
            key = f"{year}_{base}"
            res[key] = dict(n=n, mean=float(d.mean()), sd=float(sd), mde=float(Z * sd / np.sqrt(n)),
                            n_for_delta={str(x): int(np.ceil((Z * sd / x) ** 2)) for x in [0.01, 0.02, 0.03]})
            # simulated power of the randomization test at the observed effect, over n
            dc = d - d.mean()
            for nn in [25, 50, 75, 100, 150, 200]:
                for delta in [0.01, 0.02, 0.03]:
                    rej = np.mean([sign_flip_p(RNG.choice(dc, nn) + delta) < ALPHA for _ in range(400)])
                    curves.append(dict(year=year, baseline=base, n=nn, delta=delta, power=rej,
                                       power_normal=stats.norm.cdf(np.sqrt(nn) * delta / sd - stats.norm.ppf(1 - ALPHA / 2))))
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()})
    pd.DataFrame(curves).to_csv(OUT / "power_curves.csv", index=False)
    json.dump(res, open(OUT / "power.json", "w"), indent=2)
    print(pd.DataFrame(curves).pivot_table(index=["year", "baseline", "delta"], columns="n", values="power").round(2))


if __name__ == "__main__":
    main()
