# -*- coding: utf-8 -*-
"""Давтамжийн (frequentist) жинлэсэн LCA-г SWOLCA-тай харьцуулах (Хавсралт).
1) Жинлэсэн pseudo-likelihood-ийг EM-ээр максимумчилна (Patterson ба бусад, 2002), олон эхлэх утга.
2) K = 4..9-д BIC, aBIC.
3) K = 6-д дизайнд суурилсан sandwich дисперс (Binder, 1983): H⁻¹ J H⁻¹, J – PSU-ийн нийлбэр онооны дисперс.
4) Хоёр алхамт арга: хамгийн их магадлалтай ангид оноож, жинлэсэн probit (sandwich SE),
   ангийн стандартчилсан ЗСӨ-ий магадлалын ялгааг SWOLCA-тай харьцуулна.
Хэрэглээ: python freq.py"""
import os
import sys, json, time
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import ndtr, log_ndtr, logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
from real_cov import covariates

from paths import B
d4 = pd.read_csv(B + "data/hh_2024.csv")
G = [c for c in d4.columns if c.endswith("_cat")]
X = d4[G].values.astype(np.int64)
n, J = X.shape; R = int(X.max()) + 1
w = blca.normalize_weights(d4.hhweight.values)          # Σw = n
st, ps = d4.strata.values, d4.psu.values
OH = np.zeros((n, J * R)); OH[np.arange(n)[:, None], np.arange(J) * R + X] = 1.0


def em(K, seed, maxit=2000, tol=1e-8):
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.ones(K) * 5)
    th = rng.dirichlet(np.ones(R), size=(J, K))           # J×K×R
    old = -np.inf
    for it in range(maxit):
        L = OH @ np.log(th).transpose(0, 2, 1).reshape(J * R, K) + np.log(pi)   # n×K
        lse = logsumexp(L, axis=1)
        ll = np.sum(w * lse)
        r = np.exp(L - lse[:, None])
        wr = w[:, None] * r
        pi = wr.sum(0) / wr.sum()
        th = (OH.T @ wr).reshape(J, R, K).transpose(0, 2, 1) + 1e-10
        th /= th.sum(-1, keepdims=True)
        if ll - old < tol * abs(ll):
            break
        old = ll
    return dict(pi=pi, theta=th, ll=ll, it=it, r=r)


def best_em(K, nstart):
    fits = [em(K, 1000 * K + s) for s in range(nstart)]
    lls = np.array([f["ll"] for f in fits])
    b = fits[int(lls.argmax())]
    # хамгийн сайн шийдэд хүрсэн эхлэх утгын тоо (локал максимумын асуудлын үзүүлэлт)
    b["n_best"] = int(np.sum(lls > lls.max() - 0.5))
    b["lls"] = lls
    return b


t0 = time.time()
out = {"n": n, "J": J, "R": R}
# --- 2) ангийн тооны сонголт
bic = {}
for K in range(4, 10):
    f = best_em(K, 20 if K != 6 else 50)
    p = (K - 1) + K * J * (R - 1)
    bic[K] = dict(ll=f["ll"], p=p, BIC=-2 * f["ll"] + p * np.log(n), aBIC=-2 * f["ll"] + p * np.log((n + 2) / 24),
                  n_best=f["n_best"], nstart=len(f["lls"]))
    if K == 6:
        f6 = f
    print(K, {k: round(v, 1) if isinstance(v, float) else v for k, v in bic[K].items()}, round(time.time() - t0), "s", flush=True)
out["bic"] = {str(k): v for k, v in bic.items()}

# --- SWOLCA-тай ангийг тааруулах (θ-ийн дундаж үнэмлэхүй ялгаа)
sw = __import__("pickle").load(open(B + "out/swolca2024.pkl", "rb"))
thS = sw["theta_adj"].mean(0)                             # J×K×R
K = 6
cost = np.array([[np.abs(f6["theta"][:, a, :] - thS[:, b, :]).mean() for b in range(K)] for a in range(K)])
ri, ci = linear_sum_assignment(cost)
perm = np.empty(K, int); perm[ci] = ri                    # SWOLCA анги b -> freq анги perm[b]
piF = f6["pi"][perm]; thF = f6["theta"][:, perm, :]; rF = f6["r"][:, perm]
out["match_cost"] = [float(cost[perm[b], b]) for b in range(K)]
out["theta_maxdiff"] = [float(np.abs(thF[:, b] - thS[:, b]).max()) for b in range(K)]

# --- 3) sandwich дисперс (blca-ийн jax функцуудыг ашиглана)
fit = dict(pi=piF[None], theta=thF[None], K=K, R=R)
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
ll1 = blca._unit_ll(fit, "unsup")
phi = jnp.asarray(blca._pack(fit, "unsup")[0])
grad1 = jax.jit(jax.vmap(jax.grad(ll1), in_axes=(None, 0, 0, 0, 0)))
hessc = jax.jit(jax.hessian(lambda p, oh, ww: jnp.sum(ww * jax.vmap(ll1, in_axes=(None, 0, None, None, None))(p, oh, 0, jnp.zeros(1), 0))))
P = phi.shape[0]; H = np.zeros((P, P)); Gs = np.zeros((n, P)); ch = 512
for a in range(0, n, ch):
    oh = jax.nn.one_hot(jnp.asarray(X[a:a + ch]), R); m = oh.shape[0]
    H -= np.asarray(hessc(phi, oh, jnp.asarray(w[a:a + ch])))
    Gs[a:a + ch] = np.asarray(grad1(phi, oh, jnp.zeros(m, int), jnp.zeros((m, 1)), jnp.zeros(m, int))) * w[a:a + ch, None]
Jm = blca.design_cov(Gs, st, ps)
Hi = np.linalg.inv(H + 1e-8 * np.eye(P))
Vs = Hi @ Jm @ Hi                                          # sandwich (дизайнд суурилсан)
Vm = Hi                                                    # загварт суурилсан (дизайныг үл тооцсон)
rng = np.random.default_rng(7)
def pi_ci(V):
    dr = rng.multivariate_normal(np.asarray(phi), V, size=4000, method="eigh")
    pd_ = blca._unpack_np(dr, fit, "unsup")["pi"]
    return [[float(piF[k]), float(np.quantile(pd_[:, k], .025)), float(np.quantile(pd_[:, k], .975))] for k in range(K)]
out["pi_freq_sandwich"] = pi_ci(Vs)
out["pi_freq_model"] = pi_ci(Vm)
out["pi_swolca"] = [[float(np.mean(sw["pi_adj"][:, k])), float(np.quantile(sw["pi_adj"][:, k], .025)),
                     float(np.quantile(sw["pi_adj"][:, k], .975))] for k in range(K)]
print("pi freq", np.round(piF, 4), "\npi swolca", np.round(sw["pi_adj"].mean(0), 4), flush=True)

# хамгийн их магадлалтай ангиллын тохирол
PS = np.load(B + "out/P_swolca2024.npy")
cF, cS = rF.argmax(1), PS.argmax(1)
out["agree_modal_w"] = float(np.sum(w * (cF == cS)) / w.sum())
out["maxprob_freq_median"] = float(np.median(rF.max(1)))
out["maxprob_freq_gt08"] = float(np.sum(w * (rF.max(1) > 0.8)) / w.sum())

# --- 4) хоёр алхамт арга: оноосон анги -> жинлэсэн probit, sandwich SE
y = d4.cvd_any_adult.values.astype(float)
V = covariates(d4).values
D = np.column_stack([np.ones(n)] + [(cF == k).astype(float) for k in range(1, K)] + [V])
def nll(b):
    mu = D @ b
    return -np.sum(w * np.where(y == 1, log_ndtr(mu), log_ndtr(-mu)))
def grad(b):
    mu = D @ b
    lam = np.where(y == 1, np.exp(-0.5 * mu**2 - log_ndtr(mu)), -np.exp(-0.5 * mu**2 - log_ndtr(-mu))) / np.sqrt(2 * np.pi)
    return -(D * (w * lam)[:, None]).sum(0)
res = minimize(nll, np.zeros(D.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
b = res.x; mu = D @ b
lam = np.where(y == 1, np.exp(-0.5 * mu**2 - log_ndtr(mu)), -np.exp(-0.5 * mu**2 - log_ndtr(-mu))) / np.sqrt(2 * np.pi)
U = D * (w * lam)[:, None]                                 # нэгж бүрийн оноо
Wh = w * lam * (lam + mu)                                  # probit-ийн ажиглагдсан мэдээлэл
Hb = (D * Wh[:, None]).T @ D
Hbi = np.linalg.inv(Hb)
Vb = Hbi @ blca.design_cov(U, st, ps) @ Hbi
dr = rng.multivariate_normal(b, Vb, size=4000)
Vc = V
wn = w / w.sum()
def std_prob(bb):
    base = bb[0] + Vc @ bb[K:]
    return np.array([np.sum(wn * ndtr(base + (bb[k] if k > 0 else 0.0))) for k in range(K)])
pr = np.array([std_prob(dr[s]) for s in range(0, 4000, 10)])
diff = 100 * (pr - pr[:, [0]])
out["twostep_cvd_std"] = [[float(np.mean(pr[:, k])), float(np.quantile(pr[:, k], .025)), float(np.quantile(pr[:, k], .975))] for k in range(K)]
out["twostep_diff"] = [[float(np.mean(diff[:, k])), float(np.quantile(diff[:, k], .025)), float(np.quantile(diff[:, k], .975))] for k in range(K)]
se = np.sqrt(np.diag(Vb))
from scipy.stats import norm
out["twostep_beta"] = [[float(b[k]), float(se[k]), float(2 * norm.sf(abs(b[k] / se[k])))] for k in range(1, K)]
r5 = json.load(open(B + "out/res5.json"))
out["swolca_diff"] = r5["cvd_std_diff"]; out["swolca_pgt0"] = r5["beta_diff_pgt0"]
print("2-step diff", np.round([x[0] for x in out["twostep_diff"]], 2), "\nswolca diff", np.round([x[0] for x in r5["cvd_std_diff"]], 2))
json.dump(out, open(B + "out/freq.json", "w"), indent=1)
print("done", round(time.time() - t0), "s")
