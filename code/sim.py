# -*- coding: utf-8 -*-
"""Монголын ӨНЭЗС-ийн дизайныг дуурайсан синтетик популяци ба түүвэрлэлт."""
import numpy as np
from scipy.special import ndtr

STRATA_POP = np.array([0.477, 0.202, 0.321])      # УБ, аймгийн төв, хөдөө (ӨНЭЗС 2024 жингээс)
STRATA_SAMP = np.array([0.166, 0.331, 0.503])     # түүврийн хуваарилалт (ӨНЭЗС 2024)
PI_STRATA = np.array([[0.55, 0.35, 0.10],          # стратум бүрийн ангийн магадлал (мэдээлэлтэй түүвэрлэлт)
                      [0.40, 0.40, 0.20],
                      [0.15, 0.30, 0.55]])
BETA = np.array([-1.0, -0.6, 0.0])                 # ангийн probit intercept
GAMMA = np.array([0.25, 0.35])                     # аймгийн төв, хөдөө (УБ лавлах)
SIGMA_PSU = 0.3                                    # PSU-ийн санамсаргүй нөлөө (кластержсан үр дүн)

def make_population(N=60000, J=20, R=4, K=3, mode_p=0.6, shared=0.3, conc=20, seed=0):
    rng = np.random.default_rng(seed)
    # PSU-ууд
    sizes, strata = [], []
    for h, sh in enumerate(STRATA_POP):
        Nh = int(N * sh); tot = 0
        while tot < Nh:
            m = int(rng.integers(40, 101)); sizes.append(m); strata.append(h); tot += m
    sizes = np.array(sizes); strata = np.array(strata); M = len(sizes)
    psu = np.repeat(np.arange(M), sizes); h = strata[psu]; Np = len(psu)
    # PSU бүрийн ангийн магадлал
    pi_psu = np.vstack([rng.dirichlet(conc * PI_STRATA[strata[m]]) for m in range(M)])
    u = rng.random(Np)[:, None]
    c = (u > np.cumsum(pi_psu[psu], 1)).sum(1)
    # профайлууд
    modes = rng.integers(0, R, (J, K))
    nsh = int(round(shared * J))
    modes[:nsh, :] = modes[:nsh, :1]                 # зарим бүлэг бүх ангид ижил моодтой
    for j in range(nsh, J):                           # бусдад ангиуд ялгаатай моодтой
        modes[j] = rng.permutation(R)[:K]
    theta = np.full((J, K, R), (1 - mode_p) / (R - 1))
    for j in range(J):
        for k in range(K):
            theta[j, k, modes[j, k]] = mode_p
    cum = np.cumsum(theta, -1)
    U = rng.random((Np, J))
    X = (U[:, :, None] > cum[np.arange(J)[None, :], c[:, None], :]).sum(-1).astype(np.int64)
    # үр дүн
    V = np.zeros((Np, 2)); V[h == 1, 0] = 1; V[h == 2, 1] = 1
    b_psu = rng.normal(0, SIGMA_PSU, M)
    eta = BETA[c] + V @ GAMMA + b_psu[psu]
    y = (rng.random(Np) < ndtr(eta)).astype(np.int64)
    att = 1 / np.sqrt(1 + SIGMA_PSU ** 2)            # PSU-ээр дундажилсан (маргинал) коэффициент
    truth = dict(pi=np.bincount(c, minlength=K) / Np, theta=theta, beta=BETA * att, gamma=GAMMA * att,
                 beta_marg=None)
    # маргинал загварын (стратумын ковариатгүй) үнэн утга: популяцийн түвшний probit-ийг тооцоолох
    pop = dict(X=X, y=y, V=V, c=c, h=h, psu=psu, sizes=sizes, strata_psu=strata, K=K, J=J, R=R)
    truth["beta_marg"] = np.array([_fit_probit_intercept(y[c == k]) for k in range(K)])
    return pop, truth

def _fit_probit_intercept(yk):
    from scipy.special import ndtri
    return float(ndtri(np.clip(yk.mean(), 1e-6, 1 - 1e-6)))

def draw_sample(pop, n=2000, design="stratclust", hh_per_psu=10, seed=1):
    rng = np.random.default_rng(seed)
    if design == "srs":
        idx = rng.choice(len(pop["y"]), n, replace=False)
        w = np.full(n, len(pop["y"]) / n)
        strata = np.zeros(n, int); psu = idx.copy()
        return idx, w, strata, psu
    idx, w, st, ps = [], [], [], []
    for h, frac in enumerate(STRATA_SAMP):
        m_h = int(round(n * frac / hh_per_psu))
        psus = np.where(pop["strata_psu"] == h)[0]
        sel = rng.choice(psus, m_h, replace=False)
        for p in sel:
            members = np.where(pop["psu"] == p)[0]
            take = rng.choice(members, min(hh_per_psu, len(members)), replace=False)
            idx.extend(take)
            w.extend([len(psus) / m_h * len(members) / len(take)] * len(take))
            st.extend([h] * len(take)); ps.extend([p] * len(take))
    return np.array(idx), np.array(w), np.array(st), np.array(ps)
