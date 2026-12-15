# -*- coding: utf-8 -*-
"""Бүлэг 5-ын нэмэлт зургууд (res5.json-оос)."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, GRID = "#1f1f1e", "#52514e", "#e6e5e0"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
r = json.load(open(B + "out/res5.json"))
CN = json.load(open(B + "code/class_names.json"))["short"]
K = r["K"]
LAB = [f"А{k+1} {CN[k]}" for k in range(K)]

# --- Зураг 5.2: байршил бүрийн ангийн бүтэц (100% хэвтээ багана)
locs = ["Нийслэл", "Аймгийн төв", "Сумын төв", "Хөдөө"]
fig, ax = plt.subplots(figsize=(8.2, 2.9))
for i, L in enumerate(locs):
    left = 0
    for k in range(K):
        v = r["class_by_loc"][L][k][0]
        ax.barh(i, v, left=left, color=PAL[k], height=0.62, edgecolor="white", linewidth=1.5,
                label=LAB[k] if i == 0 else None)
        if v > 0.06:
            ax.text(left + v / 2, i, f"{100*v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if k in (0, 5, 6) else INK)
        left += v
ax.set_yticks(range(4)); ax.set_yticklabels(locs); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13))
fig.tight_layout(); fig.savefig(B + "fig/F5_2_class_by_location.png", dpi=220); plt.close(fig)

# --- Зураг 5.4: ангийн стандартчилсан ЗСӨ-ий магадлал ба хүнсний талонд хамрагдалт
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
yy = np.arange(K)
m = np.array([c[0] for c in r["cvd_std"]]) * 100; lo = np.array([c[1] for c in r["cvd_std"]]) * 100; hi = np.array([c[2] for c in r["cvd_std"]]) * 100
ax[0].hlines(yy, lo, hi, color=MUTED, lw=1.4); ax[0].plot(m, yy, "o", color=PAL[0], ms=7, mec="white", mew=1.5)
ax[0].axvline(10.8, color=MUTED, ls="--", lw=0.8); ax[0].text(10.9, -0.75, "хүн амын дундаж 10.8%", fontsize=7, color=MUTED)
ax[0].set_xlabel("Зүрх судасны өвчнөөр тусламж авсан өрхийн\nстандартчилсан магадлал, % (95% CI)")
s = np.array(r["stamp_given_class"]); sm, se = s[:, 0] * 100, s[:, 1] * 100
ax[1].hlines(yy, np.maximum(sm - 1.96 * se, 0), sm + 1.96 * se, color=MUTED, lw=1.4)
ax[1].plot(sm, yy, "o", color=PAL[1], ms=7, mec="white", mew=1.5)
ax[1].axvline(r["stamp_overall"][0] * 100, color=MUTED, ls="--", lw=0.8)
ax[1].text(r["stamp_overall"][0] * 100 + 0.08, -0.75, f"дундаж {100*r['stamp_overall'][0]:.1f}%", fontsize=7, color=MUTED)
ax[1].set_xlabel("Хүнсний талон авдаг өрхийн хувь, %\n(95% итгэлцлийн интервал)")
ax[0].set_yticks(yy); ax[0].set_yticklabels(LAB); ax[0].invert_yaxis(); ax[0].set_ylim(K - 0.4, -1.1)
for a in ax:
    a.grid(axis="x", color=GRID, lw=0.6); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(B + "fig/F5_4_cvd_stamp.png", dpi=220); plt.close(fig)

# --- Зураг 5.5: хотын өрхийн ангийн бүтэц 2024 ба 2025 (2024-ийн профайлаар)
fig, ax = plt.subplots(figsize=(7.4, 3.2))
for area, col, off, nm in (("2024_urban", "#86b6ef", -0.15, "2024"), ("2025_urban", "#1c5cab", 0.15, "2025")):
    v = np.array(r["proj"][area]); mm, se = v[:, 0] * 100, v[:, 1] * 100
    ax.hlines(yy + off, mm - 1.96 * se, mm + 1.96 * se, color=MUTED, lw=1.2)
    ax.plot(mm, yy + off, "o", color=col, ms=7, mec="white", mew=1.2, label=nm)
ax.set_yticks(yy); ax.set_yticklabels(LAB); ax.invert_yaxis()
ax.set_xlabel("Хотын (нийслэл ба аймгийн төв) өрхүүдэд эзлэх хувь, % (95% итгэлцлийн интервал)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(B + "fig/F5_5_urban_2024_2025.png", dpi=220); plt.close(fig)

# --- Зураг 5.6 (WRPC): улирал бүрийн ангийн эзлэх хувь
if "wrpc_pi_s" in r:
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for k in range(K):
        if str(k) not in r["wrpc_pi_s"]["1"]: continue
        v = np.array([r["wrpc_pi_s"][str(s)][str(k)] for s in (1, 2, 3, 4)]) * 100
        ax.plot([1, 2, 3, 4], v[:, 0], "-o", color=PAL[k], lw=2, ms=6, mec="white", mew=1.2, label=LAB[k])
        ax.fill_between([1, 2, 3, 4], v[:, 1], v[:, 2], color=PAL[k], alpha=0.10, lw=0)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["1-р улирал", "2-р улирал", "3-р улирал", "4-р улирал"])
    ax.set_ylabel("Ангийн эзлэх хувь, %"); ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(); fig.savefig(B + "fig/F5_6_wrpc_pi_s.png", dpi=220); plt.close(fig)
print("ok")
