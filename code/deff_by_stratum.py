# Дизайны нөлөө давхаргаар (2024): descr.py-ийн Т3.5-тай ижил тодорхойлолт
# deff = Var_дизайн(p̂) / [p̂(1−p̂)/n], хэрэглээний индикатор 1[x_ij > 0], 29 бүлэг
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); import blca
d = pd.read_csv(sys.argv[1]); G = [c for c in d.columns if c.endswith("_cat")]
nm = {1: "Нийслэл", 2: "Аймгийн төв", 3: "Хөдөө (сумын төв ба хөдөө)"}
rows = []
for h, g in [(h, d[d.strata == h]) for h in (1, 2, 3)] + [("all", d)]:
    de = []
    for c in G:
        x = (g[c] > 0).astype(float).values
        m, se = blca.design_mean(x, g.hhweight.values, g.strata.values, g.psu.values)
        if 0 < m < 1: de.append((se / np.sqrt(m * (1 - m) / len(x))) ** 2)
    de = np.array(de); kish = 1 + (g.hhweight.std(ddof=0) / g.hhweight.mean()) ** 2
    rows.append(dict(stratum=nm.get(h, "Улс"), n=len(g), psu=g.psu.nunique(), hh_per_psu=g.groupby("psu").size().median(),
                     deff_med=np.median(de), deff_q1=np.percentile(de, 25), deff_q3=np.percentile(de, 75), deff_min=de.min(), deff_max=de.max(),
                     kish=kish, n_eff=len(g) / np.median(de), groups=len(de)))
print(pd.DataFrame(rows).round(2).to_string())
