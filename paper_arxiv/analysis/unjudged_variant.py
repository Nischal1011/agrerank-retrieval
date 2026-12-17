"""Variant of copula_analysis: unjudged passages counted as non-relevant (the convention nDCG/MAP use)."""
import pandas as pd
from copula_analysis import build, lr_components, wilson
from common import OUT
rows = []
for year in ["2021", "2022"]:
    df = build(year)
    df2 = df.assign(judged=True)  # everything treated as judged; unjudged -> rel False
    t = 0.8
    c = lr_components(df2, t)
    print(f"DL'{year[2:]} unjudged=nonrel:", {k: round(c[k], 4) for k in ["LR_U","LR_V","LR_and","rho_1","rho_0","ppv_and","ppv_dense_only","ppv_bm25_only","ppv_neither","sens_and"]})
    both = (df.U > t) & (df.V > t)
    print("   consensus fraction of pool:", round(both.mean(), 4), " (independence 0.04, comonotone 0.20)")
    for name, m in {"both": both, "dense_only": (df.V>t)&(df.U<=t), "bm25_only": (df.U>t)&(df.V<=t), "neither": (df.U<=t)&(df.V<=t)}.items():
        rows.append(dict(year=year, region=name, n=int(m.sum()), judged=int(df.judged[m].sum()), relevant=int(df.rel[m].sum()), judged_rate=df.judged[m].mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT / "region_judging_rates.csv", index=False)
