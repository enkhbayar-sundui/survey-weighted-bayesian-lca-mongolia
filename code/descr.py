# -*- coding: utf-8 -*-
"""Бүлэг 3: тодорхойлох статистик, хүснэгт, зургууд."""
import os
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"

fg = pd.read_csv(B + "data/food_groups.csv", encoding="utf-8-sig")
names = fg[fg.include == 1].drop_duplicates("group").set_index("group")["group_name"].to_dict()
names["G32"] = "Гадуур бэлтгэсэн хоол"
d4 = pd.read_csv(B + "data/hh_2024.csv"); d5 = pd.read_csv(B + "data/hh_2025.csv")
G = [c[:-4] for c in d4.columns if c.endswith("_cat")]
res = {}

# --- Т3.1 түүврийн дизайн
rows = []
lab = {1: "Улаанбаатар", 2: "Аймгийн төв", 3: "Хөдөө"}
for y, d in ((2024, d4), (2025, d5)):
    for h in (1, 2, 3):
        s = d[d.strata == h]
        rows.append(dict(year=y, strata=lab[h], hh=len(s), psu=s.psu.nunique(), hh_share=len(s) / len(d),
                         w_share=s.hhweight.sum() / d.hhweight.sum(), w_min=s.hhweight.min(), w_max=s.hhweight.max()))
    rows.append(dict(year=y, strata="Нийт", hh=len(d), psu=d.psu.nunique(), hh_share=1, w_share=1,
                     w_min=d.hhweight.min(), w_max=d.hhweight.max()))
pd.DataFrame(rows).to_csv(B + "tab/T3_1_design.csv", index=False)

# --- Т3.2 бүлгүүд: бүтээгдэхүүний тоо, хэрэглэсэн хувь
cnt = fg[fg.include == 1].groupby("group").item.count().to_dict(); cnt["G32"] = 6
rows = []
for g in G:
    r = dict(group=g, name=names[g], n_items=cnt[g])
    for y, d in ((2024, d4), (2025, d5)):
        x = (d[g + "_cat"] > 0).astype(float)
        r[f"all_{y}"] = np.average(x, weights=d.hhweight)
        r[f"urb_{y}"] = np.average(x[d.urban == 1], weights=d.hhweight[d.urban == 1])
        r[f"rur_{y}"] = np.average(x[d.urban == 2], weights=d.hhweight[d.urban == 2])
        r[f"unw_{y}"] = x.mean()
    rows.append(r)
t32 = pd.DataFrame(rows); t32.to_csv(B + "tab/T3_2_groups.csv", index=False)

# --- Т3.3 ковариат, үр дүн (2024 ба 2025)
def wm(x, d): return np.average(x, weights=d.hhweight)
rows = []
for y, d in ((2024, d4), (2025, d5)):
    r = dict(year=y)
    for k, v in {1: "Нийслэл", 2: "Аймгийн төв", 3: "Сумын төв", 4: "Хөдөө"}.items():
        r["loc_" + v] = wm((d.location == k).astype(float), d)
    for k, v in {1: "Баруун", 2: "Хангай", 3: "Төв", 4: "Зүүн", 5: "Улаанбаатар"}.items():
        r["reg_" + v] = wm((d.region == k).astype(float), d)
    r["hhsize"] = wm(d.n_members.fillna(d.hhsize), d)
    r["n_adult_40p"] = wm(d.n_adult_40p.fillna(0), d)
    r["any_60p"] = wm((d.n_60p.fillna(0) > 0).astype(float), d)
    r["head_female"] = wm(d.head_female.fillna(0), d)
    r["head_age"] = wm(d.head_age.fillna(d.head_age.median()), d)
    r["herder"] = wm(d.herder, d)
    r["food_stamp"] = wm(d.food_stamp, d)
    r["food_stamp_n"] = int(d.food_stamp.sum())
    if y == 2024:
        r["cvd"] = wm(d.cvd_any_adult, d); r["cvd_n"] = int(d.cvd_any_adult.sum())
        m, se = blca.design_mean(d.cvd_any_adult, d.hhweight, d.strata, d.psu); r["cvd_se"] = se
    rows.append(r)
pd.DataFrame(rows).T.to_csv(B + "tab/T3_3_covariates.csv")

# CVD-ийн тархалт байршлаар (2024)
rows = []
for k, v in {1: "Нийслэл", 2: "Аймгийн төв", 3: "Сумын төв", 4: "Хөдөө"}.items():
    s = d4[d4.location == k]
    m, se = blca.design_mean(s.cvd_any_adult, s.hhweight, s.strata, s.psu)
    rows.append(dict(location=v, n=len(s), cvd=m, lo=m - 1.96 * se, hi=m + 1.96 * se))
pd.DataFrame(rows).to_csv(B + "tab/T3_4_cvd_location.csv", index=False)

# --- Т3.5 дизайны нөлөө (2024), хэд хэдэн бүлэгт
rows = []
for g in ["G14", "G08", "G23", "G02", "G19", "G11"]:
    x = (d4[g + "_cat"] > 0).astype(float).values
    m, se = blca.design_mean(x, d4.hhweight.values, d4.strata.values, d4.psu.values)
    se_srs = np.sqrt(m * (1 - m) / len(x))
    rows.append(dict(group=g, name=names[g], unweighted=x.mean(), weighted=m, se_srs=se_srs, se_design=se, deff=(se / se_srs) ** 2))
pd.DataFrame(rows).to_csv(B + "tab/T3_5_deff.csv", index=False)

# --- З3.1 улирлын хэлбэлзэл (2024), жижиг олон зураг, 95% интервал
sel = ["G08", "G07", "G06", "G15", "G14", "G23"]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for ax, g in zip(axs.flat, sel):
    ms, lo, hi = [], [], []
    for q in (1, 2, 3, 4):
        s = d4[d4.quarter == q]
        m, se = blca.design_mean((s[g + "_cat"] > 0).astype(float), s.hhweight, s.strata, s.psu)
        ms.append(m * 100); lo.append((m - 1.96 * se) * 100); hi.append((m + 1.96 * se) * 100)
    res.setdefault("season", {})[g] = dict(m=ms, lo=lo, hi=hi)
    ax.plot([1, 2, 3, 4], ms, color=BLUE, lw=2, zorder=2)
    ax.errorbar([1, 2, 3, 4], ms, yerr=[np.array(ms) - np.array(lo), np.array(hi) - np.array(ms)], fmt="o", ms=4.5, color=BLUE, ecolor="#6da7ec", elinewidth=1.2, capsize=2.5, zorder=3)
    for x_, v in zip([1, 2, 3, 4], ms):
        ax.annotate((f"{v:.1f}" if v < 10 else f"{v:.0f}"), (x_, v), textcoords="offset points", xytext=(9, 4), ha="center", fontsize=7.5, color="#52514e")
    ax.set_title(names[g] if len(names[g]) < 28 else names[g][:26] + "…", fontsize=9, color="#0b0b0b")
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["I", "II", "III", "IV"])
    ax.set_ylim(0, max(hi) * 1.25); ax.grid(axis="y", color="#e6e5e1", lw=0.6)
for ax in axs[:, 0]: ax.set_ylabel("Хэрэглэсэн өрх, %")
for ax in axs[1]: ax.set_xlabel("Улирал")
fig.tight_layout(); fig.savefig(B + "fig/F3_1_season.png", dpi=220); plt.close(fig)

# --- З3.2 жингүй ба жинтэй тархалт (2024), бүх бүлэг
t = t32.sort_values("all_2024")
fig, ax = plt.subplots(figsize=(6.6, 6.4))
yy = np.arange(len(t))
for i, (_, r) in enumerate(t.iterrows()):
    ax.plot([r.unw_2024 * 100, r.all_2024 * 100], [i, i], color="#c3c2b7", lw=1.2, zorder=1)
ax.scatter(t.unw_2024 * 100, yy, s=26, color=ORANGE, label="Жингүй", zorder=2, edgecolor="white", lw=0.8)
ax.scatter(t.all_2024 * 100, yy, s=26, color=BLUE, label="Жинтэй", zorder=3, edgecolor="white", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([n if len(n) < 34 else n[:32] + "…" for n in t.name], fontsize=7.8)
ax.set_xlabel("Сүүлийн 7 хоногт хэрэглэсэн өрх, %"); ax.grid(axis="x", color="#e6e5e1", lw=0.6)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(B + "fig/F3_2_weighted_vs_unweighted.png", dpi=220); plt.close(fig)

json.dump(res, open(B + "out/descr.json", "w"), ensure_ascii=False, indent=1)
print("ok")
