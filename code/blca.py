# -*- coding: utf-8 -*-
"""
Түүврийн жинг тооцсон Байесын далд ангийн загварууд.

  SOLCA / SWOLCA : supervised (probit үр дүнтэй) overfitted LCA, жингүй / жинтэй
  OLCA  / WOLCA  : unsupervised overfitted LCA, жингүй / жинтэй
  WRPC           : жинтэй robust profile clustering (дэд популяц бүрт нэг локал профильтэй хялбаршуулсан хувилбар)

Үнэлгээ: Gibbs сэмплер (numba). Жинг Savitsky & Toth (2016)-ийн pseudo-likelihood-оор
нөхцөлт тархалтын тооллогод (π, θ, ξ) оруулна. Дисперсийн засвар: Williams & Savitsky (2021)
sandwich засвар, jax-аар Hessian ба оноо тооцно.

Тэмдэглэгээ: X (n×J, 0..R-1), w (жин), y (0/1), V (n×q ковариат, тогтмолгүй),
strata, psu (дизайн).
"""
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr, ndtri

# ----------------------------------------------------------------------------- numba цөм
@njit(cache=True)
def _seed(s):
    np.random.seed(s)

@njit(cache=True)
def _sample_c(X, logtheta, logpi, extra):
    """c_i ~ Cat(∝ π_k ∏_j θ_{j,k,x_ij} · exp(extra_ik)); буцаана: c, P(c_i=k) (мөр бүр)."""
    n, J = X.shape
    K = logpi.shape[0]
    c = np.empty(n, np.int64)
    lp = np.empty(K)
    for i in range(n):
        m = -1e300
        for k in range(K):
            s = logpi[k] + extra[i, k]
            for j in range(J):
                s += logtheta[j, k, X[i, j]]
            lp[k] = s
            if s > m:
                m = s
        tot = 0.0
        for k in range(K):
            lp[k] = np.exp(lp[k] - m)
            tot += lp[k]
        u = np.random.random() * tot
        acc = 0.0
        ck = K - 1
        for k in range(K):
            acc += lp[k]
            if u <= acc:
                ck = k
                break
        c[i] = ck
    return c

@njit(cache=True)
def _theta_counts(X, c, w, K, R):
    n, J = X.shape
    cnt = np.zeros((J, K, R))
    for i in range(n):
        k = c[i]
        for j in range(J):
            cnt[j, k, X[i, j]] += w[i]
    return cnt

@njit(cache=True)
def _class_counts(c, w, K):
    out = np.zeros(K)
    for i in range(c.shape[0]):
        out[c[i]] += w[i]
    return out

# --- WRPC цөм
@njit(cache=True)
def _wrpc_step(X, s, c, logpi, theta_g, lam, nu, w, K, R, S):
    n, J = X.shape
    G = np.empty((n, J), np.int8)
    # G_ij
    for i in range(n):
        si = s[i]
        for j in range(J):
            a = nu[si, j] * theta_g[j, c[i], X[i, j]]
            b = (1.0 - nu[si, j]) * lam[si, j, X[i, j]]
            G[i, j] = 1 if np.random.random() < a / (a + b) else 0
    # c_i
    lp = np.empty(K)
    cn = np.empty(n, np.int64)
    for i in range(n):
        m = -1e300
        for k in range(K):
            v = logpi[s[i], k]
            for j in range(J):
                if G[i, j] == 1:
                    v += np.log(theta_g[j, k, X[i, j]])
            lp[k] = v
            if v > m:
                m = v
        tot = 0.0
        for k in range(K):
            lp[k] = np.exp(lp[k] - m)
            tot += lp[k]
        u = np.random.random() * tot
        acc = 0.0
        ck = K - 1
        for k in range(K):
            acc += lp[k]
            if u <= acc:
                ck = k
                break
        cn[i] = ck
    # тооллого
    cg = np.zeros((J, K, R)); cl = np.zeros((S, J, R)); g1 = np.zeros((S, J)); g0 = np.zeros((S, J))
    for i in range(n):
        si = s[i]
        for j in range(J):
            if G[i, j] == 1:
                cg[j, cn[i], X[i, j]] += w[i]
                g1[si, j] += w[i]
            else:
                cl[si, j, X[i, j]] += w[i]
                g0[si, j] += w[i]
    return cn, cg, cl, g1, g0

# ----------------------------------------------------------------------------- туслах
def _rdirichlet(alpha, rng):
    g = rng.gamma(alpha)
    g = np.maximum(g, 1e-300)
    return g / g.sum(axis=-1, keepdims=True)

def _rtruncnorm(mu, y, rng):
    """z ~ N(mu,1), y=1 бол z>0, y=0 бол z<=0 (урвуу CDF-ийн арга)."""
    u = rng.random(mu.shape[0])
    p0 = ndtr(-mu)                        # P(z<=0)
    p = np.where(y == 1, p0 + u * (1 - p0), u * p0)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return mu + ndtri(p)

def normalize_weights(w):
    w = np.asarray(w, float)
    return w * len(w) / w.sum()

# ----------------------------------------------------------------------------- LCA / SOLCA Gibbs
def fit_lca(X, w=None, y=None, V=None, K=30, alpha=None, eta=1.0, n_iter=4000, burn=2000,
            thin=2, seed=1, prior_sd=2.0, init_c=None, verbose=False):
    """Overfitted (supervised) LCA. w=None бол жингүй. y=None бол unsupervised.
    Probit: z_i = β_{c_i} + V_i γ + ε. β, γ ~ N(0, prior_sd²)."""
    rng = np.random.default_rng(seed)
    _seed(seed)
    X = np.ascontiguousarray(X, dtype=np.int64)
    n, J = X.shape
    R = int(X.max()) + 1
    wn = np.ones(n) if w is None else normalize_weights(w)
    sup = y is not None
    if sup:
        y = np.asarray(y, np.int64)
        V = np.zeros((n, 0)) if V is None else np.asarray(V, float)
        q = V.shape[1]
    if alpha is None:
        alpha = 1.0 / K
    alpha_v = np.full(K, alpha)
    # эхлэл
    c = rng.integers(0, K, n) if init_c is None else np.asarray(init_c, np.int64).copy()
    pi = _rdirichlet(alpha_v + _class_counts(c, wn, K), rng)
    theta = _rdirichlet(eta + _theta_counts(X, c, wn, K, R), rng)
    if sup:
        beta = np.zeros(K); gamma = np.zeros(q); z = np.where(y == 1, 0.5, -0.5)
    keep = set(range(burn, n_iter, thin))
    S = len(keep)
    out = dict(pi=np.empty((S, K)), theta=np.empty((S, J, K, R)), K=K, R=R, sup=sup)
    if sup:
        out["beta"] = np.empty((S, K)); out["gamma"] = np.empty((S, q))
    s_ix = 0
    prior_prec = 1.0 / prior_sd ** 2
    for it in range(n_iter):
        # 1. c
        if sup:
            mu = beta[None, :] + (V @ gamma)[:, None]          # n×K
            extra = -0.5 * (z[:, None] - mu) ** 2
        else:
            extra = np.zeros((n, K))
        c = _sample_c(X, np.log(theta), np.log(pi), extra)
        # 2. π, θ (жинлэсэн тооллого)
        pi = _rdirichlet(alpha_v + _class_counts(c, wn, K), rng)
        theta = _rdirichlet(eta + _theta_counts(X, c, wn, K, R), rng)
        if sup:
            # 3. z
            mu_i = beta[c] + V @ gamma
            z = _rtruncnorm(mu_i, y, rng)
            # 4. (β, γ): жинлэсэн Байесын шугаман регресс, дисперс 1
            D = np.zeros((n, K + q)); D[np.arange(n), c] = 1.0
            if q: D[:, K:] = V
            Dw = D * wn[:, None]
            P = D.T @ Dw + prior_prec * np.eye(K + q)
            L = np.linalg.cholesky(P)
            m = np.linalg.solve(P, Dw.T @ z)
            coef = m + np.linalg.solve(L.T, rng.standard_normal(K + q))
            beta, gamma = coef[:K], coef[K:]
        if it in keep:
            out["pi"][s_ix] = pi; out["theta"][s_ix] = theta
            if sup:
                out["beta"][s_ix] = beta; out["gamma"][s_ix] = gamma
            s_ix += 1
        if verbose and it % 500 == 0:
            print(it, np.round(np.sort(pi)[::-1][:8], 3), flush=True)
    out["last_c"] = c
    return out

def choose_K(fit, thresh=0.05):
    """Overfitted загвараас ангийн тоо: эзлэх хувь > thresh ангийн тооны медиан."""
    nk = (fit["pi"] > thresh).sum(axis=1)
    return int(np.median(nk)), nk

def relabel(fit, ref_theta=None):
    """Hungarian аргаар θ-г лавлах профайлтай тааруулж label switching-ийг засна."""
    S, J, K, R = fit["theta"].shape
    if ref_theta is None:
        ref_theta = fit["theta"][S // 2]
    perms = np.empty((S, K), np.int64)
    for s in range(S):
        cost = np.abs(fit["theta"][s][:, :, None, :] - ref_theta[:, None, :, :]).sum(axis=(0, 3))  # K×K
        r, cc = linear_sum_assignment(cost)
        p = np.empty(K, np.int64); p[cc] = r      # ref ангийн cc -> draw ангийн r
        perms[s] = p
    for key in ("pi", "beta"):
        if key in fit:
            fit[key] = np.take_along_axis(fit[key], perms, axis=1)
    fit["theta"] = np.stack([fit["theta"][s][:, perms[s], :] for s in range(S)])
    if "pi_s" in fit:
        fit["pi_s"] = np.stack([fit["pi_s"][s][:, perms[s]] for s in range(S)])
    return fit

def order_by_size(fit):
    """Ангиудыг эзлэх хувиар нь буурахаар эрэмбэлнэ."""
    o = np.argsort(-fit["pi"].mean(0))
    fit["pi"] = fit["pi"][:, o]; fit["theta"] = fit["theta"][:, :, o, :]
    if "beta" in fit: fit["beta"] = fit["beta"][:, o]
    return fit

def class_probs(fit, X, y=None, V=None, use_adj=False):
    """Posterior дундаж параметрээр өрх бүрийн ангийн магадлал."""
    key = "_adj" if use_adj else ""
    pi = fit["pi" + key].mean(0); th = fit["theta" + key].mean(0)
    lp = np.log(pi)[None, :] + sum(np.log(th[j, :, :][:, X[:, j]]).T for j in range(X.shape[1]))
    if y is not None and fit["sup"]:
        mu = fit["beta" + key].mean(0)[None, :] + (V @ fit["gamma" + key].mean(0))[:, None]
        lp = lp + np.where(y[:, None] == 1, np.log(np.clip(ndtr(mu), 1e-300, 1)), np.log(np.clip(ndtr(-mu), 1e-300, 1)))
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)

# ----------------------------------------------------------------------------- WRPC
def fit_wrpc(X, s, w=None, K=30, alpha=None, eta=1.0, n_iter=4000, burn=2000, thin=2, seed=1, verbose=False, nu_prior=(9.0, 1.0)):
    """WRPC (хялбаршуулсан): глобал профайл θ, дэд популяц s бүрийн ангийн тархалт π_s,
    локал профайл λ_sj (нэг локал кластер), ν_sj = P(j бүлэг s дэд популяцид глобал профайлыг дагах)."""
    rng = np.random.default_rng(seed); _seed(seed)
    X = np.ascontiguousarray(X, np.int64); s = np.asarray(s, np.int64)
    n, J = X.shape; R = int(X.max()) + 1; S_ = int(s.max()) + 1
    wn = np.ones(n) if w is None else normalize_weights(w)
    alpha = 1.0 / K if alpha is None else alpha
    c = rng.integers(0, K, n)
    def pi_draw(c):
        return np.vstack([_rdirichlet(np.full(K, alpha) + _class_counts(c[s == h], wn[s == h], K), rng) for h in range(S_)])
    pi = pi_draw(c)
    theta_g = _rdirichlet(eta + _theta_counts(X, c, wn, K, R), rng)
    lam = np.full((S_, J, R), 1.0 / R); nu = np.full((S_, J), 0.9)
    keep = set(range(burn, n_iter, thin)); Sd = len(keep)
    out = dict(pi_s=np.empty((Sd, S_, K)), pi=np.empty((Sd, K)), theta=np.empty((Sd, J, K, R)),
               lam=np.empty((Sd, S_, J, R)), nu=np.empty((Sd, S_, J)), K=K, R=R, sup=False, nsub=S_)
    ix = 0
    for it in range(n_iter):
        c, cg, cl, g1, g0 = _wrpc_step(X, s, c, np.log(pi), theta_g, lam, nu, wn, K, R, S_)
        pi = pi_draw(c)
        theta_g = _rdirichlet(eta + cg, rng)
        lam = _rdirichlet(eta + cl, rng)
        nu = rng.beta(nu_prior[0] + g1, nu_prior[1] + g0)
        if it in keep:
            out["pi_s"][ix] = pi; out["pi"][ix] = _class_counts(c, wn, K) / wn.sum()
            out["theta"][ix] = theta_g; out["lam"][ix] = lam; out["nu"][ix] = nu; ix += 1
        if verbose and it % 500 == 0:
            print(it, np.round(np.sort(out["pi"][max(ix-1,0)])[::-1][:8], 3), flush=True)
    return out

# ----------------------------------------------------------------------------- дизайны дисперс
def design_cov(scores, strata, psu):
    """Σ_i s_i-ийн давхаргажуулсан, PSU-г буцаан сонгох (with-replacement) дисперс. scores: n×p (жинлэсэн)."""
    import pandas as pd
    df = pd.DataFrame(np.asarray(scores)); df["h"] = np.asarray(strata); df["p"] = np.asarray(psu)
    T = df.groupby(["h", "p"]).sum()
    p = scores.shape[1]
    Jm = np.zeros((p, p))
    for h, g in T.groupby(level=0):
        A = g.values; nh = A.shape[0]
        if nh < 2: continue
        Ac = A - A.mean(0)
        Jm += nh / (nh - 1) * Ac.T @ Ac
    return Jm

def design_mean(y, w, strata, psu):
    """Жинлэсэн дундаж ба түүний Taylor шугамчлалын стандарт алдаа."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    m = np.sum(w * y) / np.sum(w)
    z = (w * (y - m) / np.sum(w))[:, None]
    return m, float(np.sqrt(design_cov(z, strata, psu)[0, 0]))

def design_ratio(num, den, w, strata, psu):
    """R = Σw·num / Σw·den ба стандарт алдаа (жишээ: P(талон | анги))."""
    num = np.asarray(num, float); den = np.asarray(den, float); w = np.asarray(w, float)
    Rr = np.sum(w * num) / np.sum(w * den)
    z = (w * (num - Rr * den) / np.sum(w * den))[:, None]
    return Rr, float(np.sqrt(design_cov(z, strata, psu)[0, 0]))

# ----------------------------------------------------------------------------- sandwich засвар (jax)
def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jax, jnp

def _pack(fit, model):
    """Хязгаарлалтгүй параметрт шилжүүлэх (log-ratio). Буцаана: S×p матриц."""
    pi = fit["pi"]; th = fit["theta"]
    a = np.log(pi[:, :-1]) - np.log(pi[:, -1:])
    b = (np.log(th[..., :-1]) - np.log(th[..., -1:])).reshape(th.shape[0], -1)
    parts = [a, b]
    if model == "sup":
        parts += [fit["beta"], fit["gamma"]]
    if model == "wrpc":
        lam = fit["lam"]; nu = np.clip(fit["nu"], 1e-9, 1 - 1e-9)
        parts += [(np.log(lam[..., :-1]) - np.log(lam[..., -1:])).reshape(lam.shape[0], -1),
                  (np.log(nu) - np.log1p(-nu)).reshape(nu.shape[0], -1)]
    return np.concatenate(parts, axis=1)

def _unpack_np(phi, fit, model):
    K, R = fit["K"], fit["R"]; J = fit["theta"].shape[1]
    S = phi.shape[0]; o = 0
    a = np.concatenate([phi[:, o:o + K - 1], np.zeros((S, 1))], 1); o += K - 1
    pi = np.exp(a - a.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
    nb = J * K * (R - 1)
    b = phi[:, o:o + nb].reshape(S, J, K, R - 1); o += nb
    b = np.concatenate([b, np.zeros((S, J, K, 1))], -1)
    th = np.exp(b - b.max(-1, keepdims=True)); th /= th.sum(-1, keepdims=True)
    res = dict(pi=pi, theta=th)
    if model == "sup":
        q = fit["gamma"].shape[1]
        res["beta"] = phi[:, o:o + K]; o += K
        res["gamma"] = phi[:, o:o + q]; o += q
    if model == "wrpc":
        S_ = fit["nsub"]; nl = S_ * J * (R - 1)
        l = phi[:, o:o + nl].reshape(S, S_, J, R - 1); o += nl
        l = np.concatenate([l, np.zeros((S, S_, J, 1))], -1)
        lam = np.exp(l - l.max(-1, keepdims=True)); lam /= lam.sum(-1, keepdims=True)
        res["lam"] = lam
        res["nu"] = 1 / (1 + np.exp(-phi[:, o:o + S_ * J].reshape(S, S_, J)))
    return res

def _unit_ll(fit, model):
    """Нэг нэгжийн маргинал лог-likelihood: (phi, onehot_x[J×R], y, v[q], s) -> скаляр."""
    jax, jnp = _jax()
    from jax.scipy.special import logsumexp
    from jax.scipy.stats import norm
    K, R = fit["K"], fit["R"]; J = fit["theta"].shape[1]
    q = fit["gamma"].shape[1] if model == "sup" else 0
    S_ = fit.get("nsub", 1)

    def ll(phi, oh, y, v, s):
        o = 0
        a = jnp.concatenate([phi[o:o + K - 1], jnp.zeros(1)]); o += K - 1
        logpi = a - logsumexp(a)
        nb = J * K * (R - 1)
        b = jnp.concatenate([phi[o:o + nb].reshape(J, K, R - 1), jnp.zeros((J, K, 1))], -1); o += nb
        logth = b - logsumexp(b, axis=-1, keepdims=True)              # J×K×R
        lt = jnp.einsum("jr,jkr->jk", oh, logth)                       # J×K
        if model == "wrpc":
            nl = S_ * J * (R - 1)
            l = jnp.concatenate([phi[o:o + nl].reshape(S_, J, R - 1), jnp.zeros((S_, J, 1))], -1); o += nl
            loglam = (l - logsumexp(l, axis=-1, keepdims=True))[s]       # J×R
            nu = jax.nn.sigmoid(phi[o:o + S_ * J].reshape(S_, J))[s]     # J
            ll_loc = jnp.einsum("jr,jr->j", oh, loglam)
            item = jnp.logaddexp(jnp.log(nu)[:, None] + lt, jnp.log1p(-nu)[:, None] + ll_loc[:, None])
            lk = logpi + item.sum(0)
        else:
            lk = logpi + lt.sum(0)
        if model == "sup":
            beta = phi[o:o + K]; o += K
            gamma = phi[o:o + q]; o += q
            mu = beta + jnp.dot(v, gamma)
            lk = lk + jnp.where(y == 1, norm.logcdf(mu), norm.logcdf(-mu))
        return logsumexp(lk)
    return ll

def variance_adjust(fit, model, X, w, strata, psu, y=None, V=None, s=None, ridge=1e-8, chunk=256):
    """Williams & Savitsky (2021): φ_adj = (φ_m − φ̄) R2⁻¹ R1 + φ̄.
    R1ᵀR1 = H⁻¹ J H⁻¹ (sandwich), R2ᵀR2 = H⁻¹ (posterior-ийн асимптот дисперс).
    Оноог нэгж бүрээр (vmap), Hessian-ийг хэсэгчлэн тооцно (санах ой хэмнэх)."""
    jax, jnp = _jax()
    wn = normalize_weights(w)
    n = X.shape[0]; R = fit["R"]
    phi = _pack(fit, model); phibar = jnp.asarray(phi.mean(0))
    ll = _unit_ll(fit, model)
    yv = np.zeros(n, np.int64) if y is None else np.asarray(y, np.int64)
    Vv = np.zeros((n, 1)) if V is None or np.asarray(V).shape[1] == 0 else np.asarray(V, float)
    sv = np.zeros(n, np.int64) if s is None else np.asarray(s, np.int64)
    pad = (-n) % chunk
    Xp = np.vstack([X, np.zeros((pad, X.shape[1]), np.int64)]); wp = np.concatenate([wn, np.zeros(pad)])
    yp = np.concatenate([yv, np.zeros(pad, np.int64)]); Vp = np.vstack([Vv, np.zeros((pad, Vv.shape[1]))])
    sp = np.concatenate([sv, np.zeros(pad, np.int64)])
    if model == "sup" and (V is None or np.asarray(V).shape[1] == 0):
        Vp = np.zeros((n + pad, 0))
    grad1 = jax.jit(jax.vmap(jax.grad(ll), in_axes=(None, 0, 0, 0, 0)))
    def chunk_total(p, oh, yy, vv, ss, ww):
        return jnp.sum(ww * jax.vmap(ll, in_axes=(None, 0, 0, 0, 0))(p, oh, yy, vv, ss))
    hess = jax.jit(jax.hessian(chunk_total))
    P = phi.shape[1]
    H = np.zeros((P, P)); Gs = np.zeros((n + pad, P))
    for a in range(0, n + pad, chunk):
        oh = jax.nn.one_hot(jnp.asarray(Xp[a:a + chunk]), R)
        args = (oh, jnp.asarray(yp[a:a + chunk]), jnp.asarray(Vp[a:a + chunk]), jnp.asarray(sp[a:a + chunk]))
        H -= np.asarray(hess(phibar, *args, jnp.asarray(wp[a:a + chunk])))
        Gs[a:a + chunk] = np.asarray(grad1(phibar, *args)) * wp[a:a + chunk, None]
    G = Gs[:n]
    H = 0.5 * (H + H.T)
    Jm = design_cov(G, strata, psu)
    ev, U = np.linalg.eigh(H)
    floor = max(ev.max() * 1e-10, ridge)
    nneg = int((ev < floor).sum())
    ev = np.maximum(ev, floor)
    Hinv = (U / ev) @ U.T
    V1 = Hinv @ Jm @ Hinv; V1 = 0.5 * (V1 + V1.T)
    V2 = Hinv
    def msqrt(M):
        e, Q = np.linalg.eigh(M); e = np.maximum(e, 0)
        return (Q * np.sqrt(e)) @ Q.T
    def minvsqrt(M):
        e, Q = np.linalg.eigh(M); e = np.maximum(e, e.max() * 1e-12)
        return (Q / np.sqrt(e)) @ Q.T
    A = minvsqrt(V2) @ msqrt(V1)
    phi_adj = (phi - phi.mean(0)) @ A + phi.mean(0)
    adj = _unpack_np(phi_adj, fit, model)
    for k, v in adj.items():
        fit[k + "_adj"] = v
    fit["adj_info"] = dict(p=P, n_nonpos_eig=nneg,
                           deff_median=float(np.median(np.diag(V1) / np.diag(V2))))
    return fit

# ----------------------------------------------------------------------------- survey probit (2 алхамт арга)
def survey_probit(y, D, w, strata, psu):
    """Жинлэсэн probit pseudo-MLE ба дизайнд суурилсан sandwich стандарт алдаа."""
    from scipy.optimize import minimize
    y = np.asarray(y, float); D = np.asarray(D, float); wn = normalize_weights(w)
    def nll(b):
        eta = D @ b
        return -np.sum(wn * (y * np.log(np.clip(ndtr(eta), 1e-300, 1)) + (1 - y) * np.log(np.clip(ndtr(-eta), 1e-300, 1))))
    def grad_i(b):
        eta = D @ b
        pdf = np.exp(-0.5 * eta ** 2) / np.sqrt(2 * np.pi)
        P = np.clip(ndtr(eta), 1e-12, 1 - 1e-12)
        g = (y - P) * pdf / (P * (1 - P))
        return D * g[:, None]
    r = minimize(nll, np.zeros(D.shape[1]), jac=lambda b: -(wn[:, None] * grad_i(b)).sum(0), method="BFGS")
    b = r.x
    eta = D @ b; pdf = np.exp(-0.5 * eta ** 2) / np.sqrt(2 * np.pi); P = np.clip(ndtr(eta), 1e-12, 1 - 1e-12)
    Wd = wn * pdf ** 2 / (P * (1 - P))
    H = (D * Wd[:, None]).T @ D
    Hinv = np.linalg.pinv(H)
    Jm = design_cov(grad_i(b) * wn[:, None], strata, psu)
    Vc = Hinv @ Jm @ Hinv
    return b, np.sqrt(np.diag(Vc))

def summarize(draws, ax=0):
    return np.mean(draws, ax), np.quantile(draws, 0.025, axis=ax), np.quantile(draws, 0.975, axis=ax)
