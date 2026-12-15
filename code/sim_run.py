# -*- coding: utf-8 -*-
"""Бүлэг 4-ийн симуляци. Хэрэглээ: python sim_run.py <scenario> <rep_from> <rep_to> <outfile>"""
import os
import sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca, sim
from scipy.optimize import linear_sum_assignment

SCEN = {
    "S1": dict(design="srs", n=2000, cond=True),
    "S2": dict(design="stratclust", n=2000, cond=True),
    "S3": dict(design="stratclust", n=4000, cond=True),
    "S4": dict(design="stratclust", n=2000, cond=False),
}
scen, r0, r1, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cfg = SCEN[scen]
pop, truth = sim.make_population(seed=0)
K = 3
tb = truth["beta"] if cfg["cond"] else truth["beta_marg"]

def align(theta_mean):
    cost = np.abs(theta_mean[:, :, None, :] - truth["theta"][:, None, :, :]).sum((0, 3))
    a, c = linear_sum_assignment(cost); p = np.empty(K, int); p[c] = a
    return p

def metrics(name, pi_d, th_d, b_d, p, rows, rep, extra=None):
    def m(draws, tv):
        mean = draws.mean(0); lo, hi = np.quantile(draws, [.025, .975], 0)
        return np.abs(mean - tv), hi - lo, ((lo <= tv) & (tv <= hi)).astype(float)
    for par, d, tv in (("pi", pi_d[:, p], truth["pi"]), ("theta", th_d[:, :, p, :], truth["theta"])):
        ab, wd, cv = m(d, tv)
        rows.append(dict(scen=scen, rep=rep, model=name, par=par, bias=float(ab.mean()), width=float(wd.mean()), cover=float(cv.mean())))
    if b_d is not None:
        ab, wd, cv = m(b_d[:, p], tb)
        rows.append(dict(scen=scen, rep=rep, model=name, par="xi", bias=float(ab.mean()), width=float(wd.mean()), cover=float(cv.mean())))
    if extra:
        rows.append(extra)

rows = []
t0 = time.time()
for rep in range(r0, r1):
    idx, w, st, ps = sim.draw_sample(pop, n=cfg["n"], design=cfg["design"], seed=1000 + rep)
    X = pop["X"][idx]; y = pop["y"][idx]
    V = pop["V"][idx] if cfg["cond"] else np.zeros((len(idx), 0))
    # 1. SOLCA (жингүй)
    f = blca.fit_lca(X, w=None, y=y, V=V, K=K, alpha=1.0, n_iter=2000, burn=1000, thin=2, seed=rep)
    f = blca.relabel(f); p = align(f["theta"].mean(0))
    metrics("SOLCA", f["pi"], f["theta"], f["beta"], p, rows, rep)
    # 2. SWOLCA (жинтэй + засвар)
    f = blca.fit_lca(X, w=w, y=y, V=V, K=K, alpha=1.0, n_iter=2000, burn=1000, thin=2, seed=rep + 7)
    f = blca.relabel(f); p = align(f["theta"].mean(0))
    f = blca.variance_adjust(f, "sup", X, w, st, ps, y=y, V=V)
    metrics("SWOLCA", f["pi_adj"], f["theta_adj"], f["beta_adj"], p, rows, rep)
    metrics("SWOLCA_noadj", f["pi"], f["theta"], f["beta"], p, rows, rep)
    # 3. WOLCA хоёр алхамт: unsupervised жинтэй LCA -> модал анги -> survey probit
    g = blca.fit_lca(X, w=w, K=K, alpha=1.0, n_iter=2000, burn=1000, thin=2, seed=rep + 13)
    g = blca.relabel(g); p = align(g["theta"].mean(0))
    g = blca.variance_adjust(g, "unsup", X, w, st, ps)
    cp = blca.class_probs(g, X, use_adj=True)
    chat = cp.argmax(1)
    D = np.zeros((len(idx), K)); D[np.arange(len(idx)), chat] = 1
    D = np.hstack([D, V])
    b, se = blca.survey_probit(y, D, w, st, ps)
    # хоёр алхамт ξ-ийн "дээж": хэвийн ойролцоолол
    rng = np.random.default_rng(rep)
    bd = b[None, :K] + rng.standard_normal((1000, K)) * se[None, :K]
    inv = np.argsort(p)                    # p: үнэн анги -> үнэлсэн анги; bd баганыг үнэлсэн ангиар эрэмбэлсэн
    metrics("WOLCA", g["pi_adj"], g["theta_adj"], bd, p, rows, rep)
    print(scen, rep, round(time.time() - t0), flush=True)
    with open(outf, "w") as fh:
        json.dump(rows, fh)
