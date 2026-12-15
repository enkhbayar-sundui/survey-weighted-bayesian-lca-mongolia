# -*- coding: utf-8 -*-
"""Бүлэг 5: бодит өгөгдлийн загваруудын үр дүнг боловсруулах (хүснэгт, зураг, res5.json)."""
import sys, os, json, pickle
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#8a8984", "#1e9e6a"

fg = pd.read_csv(B + "data/food_groups.csv", encoding="utf-8-sig")
names = fg[fg.include == 1].drop_duplicates("group").set_index("group")["group_name"].to_dict()
names["G32"] = "Гадуур бэлтгэсэн хоол"
d4 = pd.read_csv(B + "data/hh_2024.csv"); d5 = pd.read_csv(B + "data/hh_2025.csv")
G = [c for c in d4.columns if c.endswith("_cat")]
GN = [names[g[:-4]] for g in G]
X4 = d4[G].values.astype(np.int64); X5 = d5[G].values.astype(np.int64)
w4, st4, ps4 = d4.hhweight.values, d4.strata.values, d4.psu.values
w5, st5, ps5 = d5.hhweight.values, d5.strata.values, d5.psu.values
res = {}
ld = lambda f: pickle.load(open(B + f"out/{f}.pkl", "rb")) if os.path.exists(B + f"out/{f}.pkl") else None
q = lambda a: (float(np.mean(a)), float(np.quantile(a, .025)), float(np.quantile(a, .975)))

def ess2(x):
    x = np.asarray(x, float); n = len(x); x = x - x.mean(); v = np.dot(x, x) / n
    if v == 0: return float(n)
    f = np.fft.rfft(np.concatenate([x, np.zeros(n)])); ac = np.fft.irfft(f * np.conj(f))[:n] / n / v
    tau = 1.0
    for t in range(1, n - 1, 2):
        p = ac[t] + ac[t + 1]
        if p < 0: break
        tau += 2 * p
    return float(n / tau)

def match(th_a, th_b):
    """th_b-ийн ангиудыг th_a-тай тааруулах (Hungarian, L1). Буцаана: dict a->b."""
    cost = np.abs(th_a[:, :, None, :] - th_b[:, None, :, :]).sum((0, 3))
    r, c = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(r, c)}, cost

def soft_probs(theta, pi, X):
    lp = np.log(pi)[None, :] + sum(np.log(theta[j][:, X[:, j]]).T for j in range(X.shape[1]))
    lp -= lp.max(1, keepdims=True); p = np.exp(lp); return p / p.sum(1, keepdims=True)

def em_pi(theta, X, w, it=500):
    K = theta.shape[1]; pi = np.full(K, 1 / K)
    L = sum(np.log(theta[j][:, X[:, j]]).T for j in range(X.shape[1]))
    for _ in range(it):
        lp = np.log(pi)[None, :] + L; lp -= lp.max(1, keepdims=True); p = np.exp(lp); p /= p.sum(1, keepdims=True)
        pi = (w[:, None] * p).sum(0) / w.sum()
    return pi, p

# ============================================================== SWOLCA 2024 (гол загвар)
sw = ld("swolca2024")
if sw is not None:
    K = sw["K"]; J = len(G)
    th = sw["theta"].mean(0)                       # J×K×R
    res["K"] = K; res["K_adaptive_dist"] = sw["K_adaptive_dist"]; res["adj_info"] = sw["adj_info"]
    res["pi_adj"] = [q(sw["pi_adj"][:, k]) for k in range(K)]
    res["pi_unadj"] = [q(sw["pi"][:, k]) for k in range(K)]
    # хүнсний бүлгийн профайл: дундаж түвшин E[x]=Σ r θ_r, хэрэглэх магадлал 1-θ_0, их түвшин θ_3
    EL = (th * np.arange(th.shape[2])[None, None, :]).sum(-1)       # J×K
    P0 = th[:, :, 0]; P3 = th[:, :, 3]
    prof = pd.DataFrame({"group": [g[:-4] for g in G], "name": GN})
    for k in range(K):
        prof[f"E{k+1}"] = EL[:, k]; prof[f"use{k+1}"] = 1 - P0[:, k]; prof[f"high{k+1}"] = P3[:, k]
        prof[f"mode{k+1}"] = th[:, k, :].argmax(1)
    # хүн амын дундаж (жинлэсэн) — харьцуулах суурь
    prof["use_pop"] = [np.average(X4[:, j] > 0, weights=w4) for j in range(J)]
    prof["E_pop"] = [np.average(X4[:, j], weights=w4) for j in range(J)]
    prof.to_csv(B + "tab/T5_1_profiles.csv", index=False)
    # бүрэн θ (хавсралт): CI-тай
    rows = []
    tha = sw["theta_adj"]
    for j in range(J):
        for k in range(K):
            for r in range(th.shape[2]):
                m, lo, hi = q(tha[:, j, k, r]); rows.append(dict(group=GN[j], cls=k + 1, level=r, mean=m, lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(B + "tab/TB_theta_full.csv", index=False)

    # ангийн гишүүнчлэлийн зөөлөн магадлал (y-гүй, хоолны мэдээллээр)
    P = soft_probs(th, sw["pi"].mean(0), X4)
    np.save(B + "out/P_swolca2024.npy", P)
    chat = P.argmax(1)
    res["assign_maxprob_median"] = float(np.median(P.max(1)))
    res["assign_maxprob_gt08"] = float(np.average(P.max(1) > 0.8, weights=w4))
    ent = -(P * np.log(np.clip(P, 1e-300, 1))).sum(1).sum()
    res["entropy_R2"] = float(1 - ent / (len(P) * np.log(K)))

    # Зураг 5.1: heatmap
    cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#b7d3f2", "#5b9be3", "#1f5fae", "#0d3a73"])
    o_cls = list(range(K))
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * K + 1.2, 7.6))
    im = ax.imshow(EL, aspect="auto", cmap=cm, vmin=0, vmax=3)
    for j in range(J):
        for k in range(K):
            ax.text(k, j, f"{EL[j,k]:.1f}", ha="center", va="center", fontsize=6.6,
                    color="white" if EL[j, k] > 1.7 else "#1f1f1e")
    ax.set_yticks(range(J)); ax.set_yticklabels(GN, fontsize=7.4)
    ax.set_xticks(range(K)); ax.set_xticklabels([f"А{k+1}\n{100*res['pi_adj'][k][0]:.0f}%" for k in range(K)], fontsize=7.6)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1, 2, 3])
    cb.ax.set_yticklabels(["0 хэрэглээгүй", "1 бага", "2 дунд", "3 их"], fontsize=7); cb.outline.set_visible(False)
    fig.tight_layout(); fig.savefig(B + "fig/F5_1_heatmap.png", dpi=220); plt.close(fig)

    # probit: β (ангийн), γ (ковариат)
    ba, ga = sw["beta_adj"], sw["gamma_adj"]
    res["beta_adj"] = [q(ba[:, k]) for k in range(K)]
    res["beta_unadj"] = [q(sw["beta"][:, k]) for k in range(K)]
    ref = 0  # хамгийн том анги
    res["beta_diff"] = [q(ba[:, k] - ba[:, ref]) for k in range(K)]
    res["beta_diff_pgt0"] = [float((ba[:, k] - ba[:, ref] > 0).mean()) for k in range(K)]
    res["gamma_adj"] = {nm: q(ga[:, i]) for i, nm in enumerate(sw["Vnames"])}
    # ангийн стандартчилсан CVD магадлал: бүх өрхийн ковариатаар дундажлана
    from real_cov import covariates
    V4 = covariates(d4).values
    sel = np.linspace(0, len(ba) - 1, 400).astype(int)
    wn = w4 / w4.sum()
    pr = np.array([[np.sum(wn * ndtr(ba[s, k] + V4 @ ga[s])) for k in range(K)] for s in sel])
    res["cvd_std"] = [q(pr[:, k]) for k in range(K)]
    res["cvd_std_diff"] = [q(100 * (pr[:, k] - pr[:, ref])) for k in range(K)]
    # дизайнд суурилсан түүхий тархалт (зөөлөн гишүүнчлэл)
    y = d4.cvd_any_adult.values.astype(float)
    res["cvd_raw"] = [blca.design_ratio(y * P[:, k], P[:, k], w4, st4, ps4) for k in range(K)]
    # ESS
    res["ess_pi"] = [ess2(sw["pi"][:, k]) for k in range(K)]
    res["ess_beta"] = [ess2(sw["beta"][:, k]) for k in range(K)]
    res["ess_gamma_min"] = float(min(ess2(sw["gamma"][:, i]) for i in range(sw["gamma"].shape[1])))
    res["n_draws"] = int(len(sw["pi"]))
    # trace зураг (хавсралт)
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 4.2), sharex=True)
    pal = ["#2a78d6", "#eb6834", "#1e9e6a", "#c8318a", "#7a4fd0", "#b08a16", "#0f9fb5", "#8a8984", "#d1453b", "#3b5bdb"]
    for k in range(K):
        ax[0].plot(sw["pi"][:, k], lw=0.5, color=pal[k % 10], label=f"А{k+1}")
        ax[1].plot(sw["beta"][:, k], lw=0.5, color=pal[k % 10])
    ax[0].set_ylabel("π"); ax[1].set_ylabel("β"); ax[1].set_xlabel("Хадгалсан дээжийн дугаар")
    ax[0].legend(ncol=K, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    fig.tight_layout(); fig.savefig(B + "fig/FA_trace.png", dpi=200); plt.close(fig)

    # ангийн шинж чанар (зөөлөн гишүүнчлэлээр жинлэсэн дундаж)
    def cm_(x):
        x = np.asarray(x, float); return [float(np.sum(w4 * P[:, k] * x) / np.sum(w4 * P[:, k])) for k in range(K)]
    ch = {}
    for kk, v in {1: "Нийслэл", 2: "Аймгийн төв", 3: "Сумын төв", 4: "Хөдөө"}.items():
        ch["loc_" + v] = cm_(d4.location == kk)
    for qq in (1, 2, 3, 4):
        ch[f"q{qq}"] = cm_(d4.quarter == qq)
    ch["herder"] = cm_(d4.herder); ch["hhsize"] = cm_(d4.n_members.fillna(d4.hhsize))
    ch["head_female"] = cm_(d4.head_female.fillna(0)); ch["head_age"] = cm_(d4.head_age.fillna(d4.head_age.median()))
    ch["any60p"] = cm_(d4.n_60p.fillna(0) > 0); ch["n_child"] = cm_(d4.n_child_u15.fillna(0))
    ch["food_stamp"] = cm_(d4.food_stamp.fillna(0)); ch["cvd"] = cm_(y)
    ch["ae"] = cm_(d4.ae_total)
    pd.DataFrame(ch, index=[f"А{k+1}" for k in range(K)]).T.to_csv(B + "tab/T5_4_class_chars.csv")
    res["chars"] = ch
    # байршил бүрийн ангийн бүтэц (P(анги | байршил))
    lc = {}
    for kk, v in {1: "Нийслэл", 2: "Аймгийн төв", 3: "Сумын төв", 4: "Хөдөө"}.items():
        m = (d4.location == kk).values.astype(float)
        lc[v] = [blca.design_ratio(P[:, k] * m, m, w4, st4, ps4) for k in range(K)]
    res["class_by_loc"] = lc
    # улирал бүрийн ангийн бүтэц (SWOLCA-ийн гишүүнчлэлээр)
    qc = {}
    for qq in (1, 2, 3, 4):
        m = (d4.quarter == qq).values.astype(float)
        qc[qq] = [blca.design_ratio(P[:, k] * m, m, w4, st4, ps4) for k in range(K)]
    res["class_by_q"] = qc

    # хүнсний талон
    fs = d4.food_stamp.fillna(0).values.astype(float)
    res["stamp_given_class"] = [blca.design_ratio(fs * P[:, k], P[:, k], w4, st4, ps4) for k in range(K)]
    res["class_given_stamp"] = [blca.design_ratio(P[:, k] * fs, fs, w4, st4, ps4) for k in range(K)]
    res["class_given_nostamp"] = [blca.design_ratio(P[:, k] * (1 - fs), 1 - fs, w4, st4, ps4) for k in range(K)]
    res["stamp_overall"] = blca.design_mean(fs, w4, st4, ps4)
    res["n_stamp_by_modal"] = np.bincount(chat[fs == 1], minlength=K).tolist()
    res["n_by_modal"] = np.bincount(chat, minlength=K).tolist()

    # ============================================================ SOLCA (жингүй) харьцуулалт
    so = ld("solca2024")
    if so is not None:
        mp, cost = match(th, so["theta"].mean(0))
        res["solca_K"] = so["K"]; res["solca_K_dist"] = so["K_adaptive_dist"]
        res["solca_map"] = mp
        res["solca_pi"] = {k: q(so["pi"][:, mp[k]]) for k in mp}
        res["solca_beta"] = {k: q(so["beta"][:, mp[k]]) for k in mp}
        res["solca_match_cost"] = {k: float(cost[k, mp[k]] / J) for k in mp}
        res["solca_gamma"] = {nm: q(so["gamma"][:, i]) for i, nm in enumerate(so["Vnames"])}

    # ============================================================ WOLCA 2 алхамт
    wo = ld("wolca2024")
    if wo is not None:
        mp, cost = match(th, wo["theta"].mean(0))
        res["wolca_K"] = wo["K"]; res["wolca_K_dist"] = wo["K_adaptive_dist"]; res["wolca_map"] = mp
        res["wolca_pi"] = {k: q(wo["pi_adj"][:, mp[k]]) for k in mp}
        res["wolca_match_cost"] = {k: float(cost[k, mp[k]] / J) for k in mp}
        Pw = blca.class_probs(wo, X4, use_adj=True)
        cw = Pw.argmax(1)
        inv = {v: k for k, v in mp.items()}
        Kw = wo["K"]
        Dm = np.zeros((len(d4), Kw)); Dm[np.arange(len(d4)), cw] = 1
        b, se = blca.survey_probit(y, np.hstack([Dm, V4]), w4, st4, ps4)
        res["wolca_beta"] = {inv.get(j, -1 - j): (float(b[j]), float(b[j] - 1.96 * se[j]), float(b[j] + 1.96 * se[j])) for j in range(Kw)}
        res["wolca_gamma"] = {nm: (float(b[Kw + i]), float(se[Kw + i])) for i, nm in enumerate(sw["Vnames"])}
        res["wolca_agree"] = float(np.average(np.array([inv.get(c, -9) for c in cw]) == chat, weights=w4))

    # ============================================================ WRPC: улирлын хазайлт
    wr = ld("wrpc2024")
    if wr is not None:
        mp, cost = match(th, wr["theta"].mean(0))
        res["wrpc_K"] = wr["K"]; res["wrpc_K_dist"] = wr["K_adaptive_dist"]; res["wrpc_map"] = mp
        res["wrpc_match_cost"] = {k: float(cost[k, mp[k]] / J) for k in mp}
        res["wrpc_pi_s"] = {int(s + 1): {k: q(wr["pi_s"][:, s, mp[k]]) for k in mp} for s in range(wr["pi_s"].shape[1])}
        nu = wr["nu"].mean(0)                               # S×J
        res["wrpc_nu"] = pd.DataFrame(nu.T, index=GN, columns=[f"Q{s+1}" for s in range(nu.shape[0])]).round(3).to_dict()
        lam = wr["lam"].mean(0)                             # S×J×R
        pd.DataFrame(nu.T, index=GN, columns=[f"Q{s+1}" for s in range(nu.shape[0])]).to_csv(B + "tab/T5_6_nu.csv")
        low = [(GN[j], s + 1, float(nu[s, j]), lam[s, j].round(3).tolist()) for s in range(nu.shape[0]) for j in range(J) if nu[s, j] < 0.5]
        res["wrpc_low_nu"] = low
        # Зураг 5.3: ν heatmap
        cm2 = LinearSegmentedColormap.from_list("o", ["#a63a12", "#eb6834", "#f6c7ae", "#f7f6f2"])
        GNs = [g.split(" (")[0] for g in GN]
        fig, ax = plt.subplots(figsize=(6.4, 7.6))
        im = ax.imshow(nu.T, aspect="auto", cmap=cm2, vmin=0.6, vmax=1)
        for j in range(J):
            for s in range(nu.shape[0]):
                ax.text(s, j, f"{nu[s,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if nu[s, j] < 0.72 else "#1f1f1e")
        ax.set_yticks(range(J)); ax.set_yticklabels(GNs, fontsize=7.6)
        ax.set_xticks(range(nu.shape[0])); ax.set_xticklabels([f"{s+1}-р\nулирал" for s in range(nu.shape[0])], fontsize=7.6)
        ax.tick_params(length=0)
        for s_ in ax.spines.values(): s_.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.outline.set_visible(False)
        cb.set_label("ν: глобал профайлыг дагах магадлал", fontsize=7.6)
        fig.tight_layout(); fig.savefig(B + "fig/F5_3_wrpc_nu.png", dpi=220); plt.close(fig)

    # ============================================================ 2025
    w25 = ld("wolca2025")
    if w25 is not None:
        mp, cost = match(th, w25["theta"].mean(0))
        res["y25_K"] = w25["K"]; res["y25_K_dist"] = w25["K_adaptive_dist"]; res["y25_map"] = mp
        res["y25_match_cost"] = {k: float(cost[k, mp[k]] / J) for k in mp}
        res["y25_pi"] = {k: q(w25["pi_adj"][:, mp[k]]) for k in mp}
        res["y25_pi_all"] = [q(w25["pi_adj"][:, k]) for k in range(w25["K"])]
        th25 = w25["theta"].mean(0)
        EL25 = (th25 * np.arange(th25.shape[2])[None, None, :]).sum(-1)
        pd.DataFrame(EL25, index=GN, columns=[f"А{k+1}" for k in range(w25["K"])]).to_csv(B + "tab/T5_7_profiles2025.csv")
    # 2024-ийн θ-г тогтмол барьж 2025-ийн хотын өрхийг проекцлох (хот = нийслэл + аймгийн төв)
    proj = {}
    for yr, d, X, w, st, ps in ((2024, d4, X4, w4, st4, ps4), (2025, d5, X5, w5, st5, ps5)):
        for area, m in (("urban", d.location.isin([1, 2]).values), ("ub", (d.location == 1).values),
                        ("rural", d.location.isin([3, 4]).values), ("all", np.ones(len(d), bool))):
            pi_e, Pp = em_pi(th, X[m], w[m])
            Pf = np.zeros((len(d), K)); Pf[m] = Pp; mm = m.astype(float)
            proj[f"{yr}_{area}"] = [blca.design_ratio(Pf[:, k] * mm, mm, w, st, ps) for k in range(K)]
            if yr == 2025 and area == "all":
                fs5 = d5.food_stamp.fillna(0).values.astype(float)
                res["stamp_given_class_2025"] = [blca.design_ratio(fs5 * Pf[:, k], Pf[:, k], w, st, ps) for k in range(K)]
    res["proj"] = proj

json.dump(res, open(B + "out/res5.json", "w"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps({k: res[k] for k in list(res)[:8]}, ensure_ascii=False, default=str)[:3000])
