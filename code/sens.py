# -*- coding: utf-8 -*-
"""Мэдрэмжийн шалгалт: (a) өөр seed-ээр дасан зохицох сэмплер; (b) K=7 тогтмол SWOLCA.
Хэрэглээ: python sens.py adapt <seed> | k7"""
import os
import sys, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
from real_cov import covariates
from paths import B
d4 = pd.read_csv(B + "data/hh_2024.csv"); G = [c for c in d4.columns if c.endswith("_cat")]
X = d4[G].values.astype(np.int64); w = d4.hhweight.values; y = d4.cvd_any_adult.values.astype(int); V = covariates(d4).values
mode = sys.argv[1]; t = time.time()
if mode == "adapt":
    seed = int(sys.argv[2])
    f0 = blca.fit_lca(X, w=w, y=y, V=V, K=30, n_iter=3000, burn=1500, thin=3, seed=seed)
    Kh, nk = blca.choose_K(f0)
    pickle.dump(dict(seed=seed, K=Kh, dist=np.bincount(nk).tolist()), open(B + f"out/sens_adapt_{seed}.pkl", "wb"))
    print("adapt", seed, Kh, np.bincount(nk).tolist(), round(time.time() - t), flush=True)
else:
    Kf = int(mode[1:])
    f = blca.fit_lca(X, w=w, y=y, V=V, K=Kf, alpha=1.0, n_iter=6000, burn=3000, thin=3, seed=70 + Kf)
    f = blca.order_by_size(blca.relabel(f))
    pickle.dump(f, open(B + f"out/sens_k{Kf}.pkl", "wb"))
    print(mode, f["pi"].mean(0).round(3), round(time.time() - t), flush=True)
