# -*- coding: utf-8 -*-
"""freq.py-ийн үргэлжлэл: K = 10..16-д BIC (10 эхлэх утга)."""
import os
import sys, json, time
sys.argv = ["x"]
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "freq.py"), encoding="utf-8").read().split("t0 = time.time()")[0])
o = json.load(open(B + "out/freq.json"))
for K in range(10, 17):
    f = best_em(K, 10)
    p = (K - 1) + K * J * (R - 1)
    o["bic"][str(K)] = dict(ll=f["ll"], p=p, BIC=-2 * f["ll"] + p * np.log(n), aBIC=-2 * f["ll"] + p * np.log((n + 2) / 24),
                            n_best=f["n_best"], nstart=10, min_pi=float(f["pi"].min()))
    print(K, round(o["bic"][str(K)]["BIC"], 1), f["n_best"], round(float(f["pi"].min()), 3), flush=True)
json.dump(o, open(B + "out/freq.json", "w"), indent=1)
print("done")
