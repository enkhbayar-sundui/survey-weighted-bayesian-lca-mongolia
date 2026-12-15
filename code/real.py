# -*- coding: utf-8 -*-
"""Бүлэг 5: ӨНЭЗС 2024, 2025 дээрх загварууд. Хэрэглээ: python real.py <stage>
stage: swolca | solca | wolca | wrpc | y2025"""
import os
import sys, pickle, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca

from paths import B
stage = sys.argv[1]
d4 = pd.read_csv(B + "data/hh_2024.csv"); d5 = pd.read_csv(B + "data/hh_2025.csv")
G = [c for c in d4.columns if c.endswith("_cat")]

def covariates(d):
    V = pd.DataFrame(index=d.index)
    for k, nm in {2: "loc_aimag", 3: "loc_soum", 4: "loc_rural"}.items():
        V[nm] = (d.location == k).astype(float)
    V["n40p"] = d.n_adult_40p.fillna(0).clip(upper=4)
    V["any60p"] = (d.n_60p.fillna(0) > 0).astype(float)
    V["head_female"] = d.head_female.fillna(0)
    V["head_age10"] = (d.head_age.fillna(d.head_age.median()) - 50) / 10
    V["hhsize_c"] = d.n_members.fillna(d.hhsize).clip(upper=10) - 3.5
    V["herder"] = d.herder
    for q in (2, 3, 4):
        V[f"q{q}"] = (d.quarter == q).astype(float)
    return V

def run(X, w, y=None, V=None, model="sup", s=None, strata=None, psu=None, seed=1, tag=""):
    t = time.time()
    if model == "wrpc":
        f0 = blca.fit_wrpc(X, s, w=w, K=30, n_iter=3000, burn=1500, thin=3, seed=seed)
    else:
        f0 = blca.fit_lca(X, w=w, y=y, V=V, K=30, n_iter=3000, burn=1500, thin=3, seed=seed)
    Kh, nk = blca.choose_K(f0)
    print(tag, "adaptive", round(time.time() - t), "s; K*=", Kh, "dist", np.bincount(nk).tolist(), flush=True)
    t = time.time()
    if model == "wrpc":
        f = blca.fit_wrpc(X, s, w=w, K=Kh, alpha=1.0, n_iter=6000, burn=3000, thin=3, seed=seed + 1)
    else:
        f = blca.fit_lca(X, w=w, y=y, V=V, K=Kh, alpha=1.0, n_iter=6000, burn=3000, thin=3, seed=seed + 1)
    f = blca.relabel(f)
    if model == "wrpc":   # λ, ν нь ангиас хамаарахгүй тул зөвхөн π, θ-г эрэмбэлнэ
        o = np.argsort(-f["pi"].mean(0)); f["pi"] = f["pi"][:, o]; f["theta"] = f["theta"][:, :, o, :]; f["pi_s"] = f["pi_s"][:, :, o]
    else:
        f = blca.order_by_size(f)
    print(tag, "fixed", round(time.time() - t), "s; pi", f["pi"].mean(0).round(3), flush=True)
    f["K_adaptive_dist"] = np.bincount(nk).tolist()
    if w is not None and model != "wrpc":
        t = time.time()
        f = blca.variance_adjust(f, "wrpc" if model == "wrpc" else model, X, w, strata, psu, y=y, V=V, s=s)
        print(tag, "adjust", round(time.time() - t), "s", f["adj_info"], flush=True)
    return f

X4 = d4[G].values.astype(np.int64)
if stage == "swolca":
    V4 = covariates(d4)
    f = run(X4, d4.hhweight.values, y=d4.cvd_any_adult.values.astype(int), V=V4.values, model="sup",
            strata=d4.strata.values, psu=d4.psu.values, seed=11, tag="SWOLCA2024")
    f["Vnames"] = list(V4.columns)
    pickle.dump(f, open(B + "out/swolca2024.pkl", "wb"))
elif stage == "solca":
    V4 = covariates(d4)
    f = run(X4, None, y=d4.cvd_any_adult.values.astype(int), V=V4.values, model="sup", seed=21, tag="SOLCA2024")
    f["Vnames"] = list(V4.columns)
    pickle.dump(f, open(B + "out/solca2024.pkl", "wb"))
elif stage == "wolca":
    f = run(X4, d4.hhweight.values, model="unsup", strata=d4.strata.values, psu=d4.psu.values, seed=31, tag="WOLCA2024")
    pickle.dump(f, open(B + "out/wolca2024.pkl", "wb"))
elif stage == "wrpc":
    s = (d4.quarter.values - 1).astype(np.int64)
    f = run(X4, d4.hhweight.values, model="wrpc", s=s, strata=d4.strata.values, psu=d4.psu.values, seed=41, tag="WRPC2024")
    pickle.dump(f, open(B + "out/wrpc2024.pkl", "wb"))
elif stage == "y2025":
    X5 = d5[G].values.astype(np.int64)
    f = run(X5, d5.hhweight.values, model="unsup", strata=d5.strata.values, psu=d5.psu.values, seed=51, tag="WOLCA2025")
    pickle.dump(f, open(B + "out/wolca2025.pkl", "wb"))
