"""Exact curves for Theorem 1: within-pool likelihood ratio of the selecting score.

Pool = top fraction f of the score mixture pi*F1 + (1-pi)*F0 (truncation point c with
Fbar_pi(c) = f). Within the pool the tau-percentile threshold t solves Fbar_pi(t) = (1-tau) f.
Theorem 1(i):  LR^(c)(tau) = [Fbar_1(t)/Fbar_1(c)] / [Fbar_0(t)/Fbar_0(c)].
Families (non-relevant F0 = N(0,1) unless stated):
  location  : F1 = N(delta, 1)            hazard ratio h0/h1 -> 1    => LR -> 1   (attenuation)
  scale     : F1 = N(0, s^2), s > 1       h0/h1 -> s^2               => LR -> (1-tau)^-kappa_inf > 1
  exp-rate  : F0 = Exp(1), F1 = Exp(1/b)  h0/h1 = b                  => LR -> (1-tau)^-(1-1/b)
All tail computations are on the log scale (scipy logsf) so f can go to 1e-9.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import logsumexp
from common import OUT

TAU, PI = 0.8, 1e-3
FRACS = np.logspace(0, -9, 91)


def families():
    out = {}
    for d in [1.0, 2.0, 3.0]:
        out[f"location, delta={d:g}"] = (stats.norm(0, 1), stats.norm(d, 1))
    for s in [1.5, 2.0]:
        out[f"scale, s={s:g}"] = (stats.norm(0, 1), stats.norm(0, s))
    out["exp-rate, b=2"] = (stats.expon(scale=1), stats.expon(scale=2))
    return out


def log_sf_mix(x, F0, F1):
    return logsumexp([np.log(PI) + F1.logsf(x), np.log1p(-PI) + F0.logsf(x)])


def solve(target_log, F0, F1):
    lo, hi = -50.0, 200.0
    return optimize.brentq(lambda x: log_sf_mix(x, F0, F1) - target_log, lo, hi, xtol=1e-12)


def main():
    rows = []
    for name, (F0, F1) in families().items():
        for f in FRACS:
            c = -np.inf if f >= 1 else solve(np.log(f), F0, F1)
            t = solve(np.log(f) + np.log(1 - TAU), F0, F1)
            l1 = F1.logsf(t) - (0.0 if np.isinf(c) else F1.logsf(c))
            l0 = F0.logsf(t) - (0.0 if np.isinf(c) else F0.logsf(c))
            lr = np.exp(l1 - l0)
            pi_pool = np.exp(np.log(PI) + (0.0 if np.isinf(c) else F1.logsf(c)) - np.log(f))
            rows.append(dict(family=name, frac=f, c=c, t=t, LR=lr, kappa_bar=np.log(lr) / -np.log(1 - TAU), pi_pool=pi_pool))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "theory_selection.csv", index=False)
    for name, g in df.groupby("family", sort=False):
        sel = g[np.isclose(np.log10(g.frac) % 2, 0) | np.isclose(np.log10(g.frac) % 2, 2)]
        print(name, " ".join(f"f=1e{np.log10(r.frac):.0f}:LR={r.LR:.2f}" for r in sel.itertuples()))


if __name__ == "__main__":
    main()
