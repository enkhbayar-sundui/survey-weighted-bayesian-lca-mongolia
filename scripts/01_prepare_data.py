# -*- coding: utf-8 -*-
"""
ӨНЭЗС 2024, 2025 оны өгөгдлийг нэгтгэж, далд ангийн шинжилгээнд бэлтгэх скрипт.

Ажиллуулах:  python scripts/01_prepare_data.py      (төслийн үндсэн хавтаснаас)
Оролт:       data/raw/2024/data/*.dta, data/raw/2025/data/*.dta  (ҮСХ-ны бичил өгөгдөл, repo-д ороогүй)
Шаардлага:   pandas, numpy, pyreadstat

Гаралт (data/ хавтаст):
  hh_2024.csv / .dta, hh_2025.csv / .dta  - өрхийн түвшний шинжилгээний файл
  food_long_2024.csv, food_long_2025.csv   - өрх × бүлгийн тасралтгүй хэрэглээ (кг/ЖНХ/7 хоног)
  cutpoints.csv                             - 4 түвшинд ангилсан хязгаарын утгууд
  qa_report.txt                             - чанарын шалгалтын тайлан

Гол шийдвэрүүд (CONFIG хэсэгт өөрчилж болно):
  1. Хүнсний бүлэглэлт: data/food_groups.csv (гараар засварлана)
  2. Нэгжийг кг-эквивалент болгох: food_groups.csv-ийн kg_factor (л≈кг)
  3. Жишсэн насанд хүрэгч (ЖНХ): AE_SCALE доор. ҮСХ-ны албан ёсны жинлүүрээр солих нь зүйтэй.
  4. 4 түвшин: 0=хэрэглээгүй, 1/2/3 = эерэг хэрэглээний жинлэсэн тертиль.
     Тоо хэмжээний бүлгүүдэд хязгаарыг 2024 оноос (REF_YEAR) тогтоож 2025-д хэрэглэнэ -> жилүүд харьцуулагдана.
     Гадуур хооллолт (төгрөг) инфляцид өртдөг тул жил бүрт тусад нь тогтооно.
"""
import os, sys, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import pyreadstat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ CONFIG
REF_YEAR = 2024
GUEST_AE = 0.8          # зочны насны мэдээлэл байхгүй тул дундаж ЖНХ
def AE_SCALE(age, sex):
    """Жишсэн насанд хүрэгчийн энгийн (илчлэгийн хэрэгцээнд суурилсан) жинлүүр.
    АНХААР: ҮСХ ядуурлын тооцоонд өөрийн жинлүүр ашигладаг. Тэрийг олж авбал энд солино."""
    a = np.asarray(age, dtype=float); s = np.asarray(sex, dtype=float)
    ae = np.select([a < 5, a < 10, a < 15, a >= 60],
                   [0.4, 0.6, 0.8, 0.8],
                   default=np.where(s == 2, 0.8, 1.0))
    return np.where(np.isnan(a), 1.0, ae)

# Жил бүрийн файл, хувьсагчийн нэрийн зураглал
SPEC = {
 2024: dict(
    basic="2024/data/basicvars.dta",
    urb="2024/data/16_urb_diary.dta", urb_q="q1301",
    rur="2024/data/17_rur_food_7d.dta", rur_q="q1404",
    guests=[("2024/data/01_hhold.dta", "visitor", "ndays")],
    foodout="2024/data/19_foodout.dta", fo_q="q1310", fo_alcohol_item=6,
    indiv="2024/data/02_indiv.dta",
    member=lambda d: (d["q0113"] == 1) & (d["q0114"] != 2),
    member_cols=["q0113", "q0114"],
    hhold="2024/data/01_hhold.dta", herd_q="q0601",
    other_inc="2024/data/09_other_income.dta", stamp_q="q0520",
    health=True),
 2025: dict(
    basic="2025/data/basicvars.dta",
    urb="2025/data/15_urb_diary.dta", urb_q="q0901",
    rur="2025/data/16_rur_food_7d.dta", rur_q="q1002",
    guests=[("2025/data/15_urb_diary.dta", "visitor9", "ndays9"), ("2025/data/16_rur_food_7d.dta", "visitor10", "ndays10")],
    foodout="2025/data/18_foodout.dta", fo_q="q0910", fo_alcohol_item=6,
    indiv="2025/data/02_indiv.dta",
    member=lambda d: (d["q0101a"] == 1) & (d["q0110"] != 2),
    member_cols=["q0101a", "q0110"],
    hhold="2025/data/01_hhold.dta", herd_q="q0301",
    other_inc="2025/data/09_other_income.dta", stamp_q="q0503_13",
    health=False),
}

QA = []
def qa(msg): print(msg); QA.append(msg)
def rd(path, cols=None):
    df, _ = pyreadstat.read_dta(os.path.join(RAW, path), usecols=cols)
    return df

def wquantile(x, w, qs):
    """Жинлэсэн квантиль."""
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, x)

# ------------------------------------------------------------------ 1. Бүлэглэлт
fg = pd.read_csv(os.path.join(ROOT, "data", "food_groups.csv"), encoding="utf-8-sig")
fg = fg[fg["include"] == 1]
GROUPS = (fg[["group", "group_name"]].drop_duplicates().sort_values("group"))
GROUPS = pd.concat([GROUPS, pd.DataFrame([{"group": "G32", "group_name": "Гадуур бэлтгэсэн хоол (төгрөг)"}])])
GNAME = dict(zip(GROUPS.group, GROUPS.group_name))
qa(f"Бүлэг: {len(GNAME)} (үүнээс хүнсний {fg.group.nunique()} + гадуур хооллолт)")

def build_year(y):
    S = SPEC[y]
    qa(f"\n===== {y} =====")
    # --- basic, PSU засвар
    b = rd(S["basic"])
    bad = b.groupby("cluster")["strata"].nunique()
    bad = bad[bad > 1].index.tolist()
    if bad: qa(f"Давхрага дамнасан кластер: {bad} -> psu = strata*100000 + cluster")
    b["psu"] = b["strata"] * 100000 + b["cluster"]
    b["year"] = y
    qa(f"Өрх {len(b)}, PSU {b.psu.nunique()}, жингийн нийлбэр {b.hhweight.sum():,.0f}")

    # --- хувь хүн: гишүүд, ЖНХ, өрхийн бүтэц
    ic = ["identif", "q0102", "q0103", "q0105y"] + S["member_cols"]
    ind = rd(S["indiv"], ic)
    ind = ind[S["member"](ind)].copy()
    ind["ae"] = AE_SCALE(ind.q0105y, ind.q0103)
    g = ind.groupby("identif")
    hh = pd.DataFrame({
        "n_members": g.size(),
        "ae_members": g["ae"].sum(),
        "n_child_u15": g["q0105y"].apply(lambda a: (a < 15).sum()),
        "n_adult_40p": g["q0105y"].apply(lambda a: (a >= 40).sum()),
        "n_60p": g["q0105y"].apply(lambda a: (a >= 60).sum()),
    })
    head = ind[ind.q0102 == 1].drop_duplicates("identif").set_index("identif")
    hh["head_female"] = (head["q0103"] == 2).astype(float)
    hh["head_age"] = head["q0105y"]
    d = b.merge(hh, left_on="identif", right_index=True, how="left")
    diff = (d.n_members - d.hhsize).abs()
    qa(f"Гишүүдийн тоо basicvars.hhsize-тай зөрсөн өрх: {(diff > 0).sum()} ({(diff>0).mean():.1%})")

    # --- зочин: маягтын "Нийт хэд хоносон бэ? (хүн/өдөр)" -> ЖНХ += 0.8 * хүн-хоног / 7
    d["guest_ae"] = 0.0; d["guest_nights"] = 0.0
    if S["guests"]:
        parts = []
        for f, vcol, ncol in S["guests"]:
            gg = rd(f, ["identif", vcol, ncol]).groupby("identif")[[vcol, ncol]].max()
            parts.append(gg.rename(columns={vcol: "visitors", ncol: "nights"}))
        gn = pd.concat(parts).groupby(level=0).max()
        pos = (gn.visitors > 0) & (gn.nights > 0)
        ratio = float((gn.nights[pos] / gn.visitors[pos]).median())
        miss = (gn.visitors > 0) & gn.nights.isna()
        gn.loc[miss, "nights"] = gn.loc[miss, "visitors"] * ratio
        qa(f"Зочин: visitor>0 өрх {int((gn.visitors > 0).sum())}, хоног хоосон {int(miss.sum())} -> visitor x {ratio:.2f} (медиан хоног/зочин)")
        d = d.drop(columns=["guest_nights"]).merge(gn[["nights"]].rename(columns={"nights": "guest_nights"}),
                                                   left_on="identif", right_index=True, how="left")
        d["guest_nights"] = d["guest_nights"].fillna(0)
        d["guest_ae"] = GUEST_AE * d["guest_nights"] / 7.0
        qa(f"Зочинтой өрх: {(d.guest_nights > 0).mean():.1%}, дундаж guest_ae (зочинтой өрхөд) {d.guest_ae[d.guest_nights > 0].mean():.2f}")
    d["ae_total"] = d["ae_members"].fillna(d["hhsize"]) + d["guest_ae"]

    # --- хүнс: хот + хөдөө
    u = rd(S["urb"], ["identif", "item", S["urb_q"]]).rename(columns={S["urb_q"]: "qty"})
    r = rd(S["rur"], ["identif", "item", S["rur_q"]]).rename(columns={S["rur_q"]: "qty"})
    u["src"], r["src"] = "diary", "recall7d"
    f = pd.concat([u, r])
    f = f[f["qty"] > 0]
    f = f.merge(fg[["item", "kg_factor", "group"]], on="item", how="inner")
    f["kg"] = f["qty"] * f["kg_factor"]
    long = f.groupby(["identif", "group"])["kg"].sum().unstack(fill_value=0.0)
    long = long.reindex(index=d.identif, columns=sorted(fg.group.unique()), fill_value=0.0)
    long = long.div(d.set_index("identif")["ae_total"], axis=0)       # кг / ЖНХ / 7 хоног
    no_food = (long.sum(axis=1) == 0).sum()
    qa(f"Хүнсний бичлэггүй өрх: {no_food}")

    # --- гадуур хооллолт (төгрөг / ЖНХ / 7 хоног), архийг хассан
    fo = rd(S["foodout"], ["identif", "item", S["fo_q"]])
    if S["fo_alcohol_item"] is not None:
        fo = fo[fo["item"] != S["fo_alcohol_item"]]
    fo = fo.groupby("identif")[S["fo_q"]].sum()
    long["G32"] = (fo.reindex(long.index).fillna(0) / d.set_index("identif")["ae_total"]).values

    # --- бусад ковариат
    hho = rd(S["hhold"], ["identif", S["herd_q"]])
    d = d.merge(hho.rename(columns={S["herd_q"]: "herder"}), on="identif", how="left")
    d["herder"] = (d["herder"] == 1).astype(float)
    oi = rd(S["other_inc"], ["identif", S["stamp_q"]])
    stamp = oi.groupby("identif")[S["stamp_q"]].apply(lambda s: (pd.to_numeric(s, errors="coerce") > 0).any())
    d["food_stamp"] = d.identif.map(stamp).fillna(False).astype(float)
    qa(f"Хүнсний талон авсан өрх: n={int(d.food_stamp.sum())}, жинлэсэн {np.average(d.food_stamp, weights=d.hhweight):.1%}")
    qa(f"Малчин өрх (жинлэсэн): {np.average(d.herder, weights=d.hhweight):.1%}")

    # --- эрүүл мэнд (2024)
    if S["health"]:
        h = rd(S["indiv"], ["identif", "q0105y", "q0113", "q0114", "q0310a", "q0310b", "q0318a", "q0318b"])
        h = h[(h.q0113 == 1) & (h.q0114 != 2) & (h.q0105y >= 18)]
        h["cvd"] = h[["q0310a", "q0310b", "q0318a", "q0318b"]].eq(1).any(axis=1)
        d["cvd_any_adult"] = d.identif.map(h.groupby("identif")["cvd"].max()).fillna(False).astype(float)
        qa(f"Зүрх судасны үр дүнтэй өрх: n={int(d.cvd_any_adult.sum())}, жинлэсэн {np.average(d.cvd_any_adult, weights=d.hhweight):.1%}")
    else:
        d["cvd_any_adult"] = np.nan

    d["instrument"] = np.where(d["urban"] == 1, "diary", "recall7d")
    return d, long

data = {y: build_year(y) for y in SPEC}

# ------------------------------------------------------------------ 2. 4 түвшинд ангилах
cut_rows = []
def cutpoints(long, w, gcol):
    x = long[gcol].values; m = x > 0
    if m.sum() < 30: return (np.nan, np.nan)
    return tuple(wquantile(x[m], w[m], [1/3, 2/3]))

ref_d, ref_long = data[REF_YEAR]
w_ref = ref_d.set_index("identif").loc[ref_long.index, "hhweight"].values
CUTS = {}
for gcol in ref_long.columns:
    if gcol == "G32": continue
    CUTS[gcol] = cutpoints(ref_long, w_ref, gcol)
    cut_rows.append(dict(group=gcol, group_name=GNAME[gcol], basis=f"{REF_YEAR}", unit="кг/ЖНХ/7хоног", t1=CUTS[gcol][0], t2=CUTS[gcol][1]))

def categorize(x, c):
    out = np.zeros(len(x), dtype=int)
    pos = x > 0
    out[pos] = 1 + (x[pos] > c[0]).astype(int) + (x[pos] > c[1]).astype(int)
    return out

for y, (d, long) in data.items():
    w = d.set_index("identif").loc[long.index, "hhweight"].values
    cat = pd.DataFrame(index=long.index)
    for gcol in long.columns:
        if gcol == "G32":
            c = cutpoints(long, w, gcol)
            cut_rows.append(dict(group=gcol, group_name=GNAME[gcol], basis=f"{y}", unit="төгрөг/ЖНХ/7хоног", t1=c[0], t2=c[1]))
        else:
            c = CUTS[gcol]
        cat[f"{gcol}_cat"] = categorize(long[gcol].values, c)
    hhf = d.merge(cat, left_on="identif", right_index=True)
    hhf = hhf.merge(long.add_suffix("_kg"), left_on="identif", right_index=True)
    data[y] = (hhf, long)

# ------------------------------------------------------------------ 3. QA: бүлгийн хэрэглэгчдийн хувь, хот/хөдөө
qa("\n===== Бүлэг бүрийг хэрэглэсэн өрхийн хувь (жинлэсэн) =====")
rows = []
for y, (hhf, _) in data.items():
    for gcol in GNAME:
        x = (hhf[f"{gcol}_cat"] > 0).astype(float)
        rows.append(dict(year=y, group=gcol, name=GNAME[gcol],
                         all=np.average(x, weights=hhf.hhweight),
                         urban=np.average(x[hhf.urban == 1], weights=hhf.hhweight[hhf.urban == 1]),
                         rural=np.average(x[hhf.urban == 2], weights=hhf.hhweight[hhf.urban == 2])))
prev = pd.DataFrame(rows).pivot_table(index=["group", "name"], columns="year", values=["all", "urban", "rural"])
prev = (prev * 100).round(1)
qa(prev.to_string())
lowp = pd.DataFrame(rows).query("all < 0.05")
if len(lowp):
    qa("\nАНХААР: 5%-иас бага өрх хэрэглэсэн бүлэг (нэгтгэх эсвэл хасахыг бодох):")
    qa(lowp[["year", "group", "name", "all"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ 4. Хадгалах
pd.DataFrame(cut_rows).to_csv(os.path.join(OUT, "cutpoints.csv"), index=False, encoding="utf-8-sig")
keep_base = ["year", "identif", "psu", "cluster", "strata", "hhweight", "urban", "location", "region", "newaimag",
             "aimagsoum", "month", "quarter", "instrument", "hhsize", "n_members", "ae_total", "guest_ae",
             "n_child_u15", "n_adult_40p", "n_60p", "head_female", "head_age", "herder", "food_stamp", "cvd_any_adult"]
for y, (hhf, long) in data.items():
    cols = keep_base + [c for c in hhf.columns if c.endswith("_cat")] + [c for c in hhf.columns if c.endswith("_kg")]
    out = hhf[cols]
    out.to_csv(os.path.join(OUT, f"hh_{y}.csv"), index=False, encoding="utf-8-sig")
    lab = {f"{g}_cat": f"{g} {GNAME[g]} (0-3)"[:80] for g in GNAME}
    pyreadstat.write_dta(out, os.path.join(OUT, f"hh_{y}.dta"), column_labels=[lab.get(c, c) for c in out.columns])
    long.to_csv(os.path.join(OUT, f"food_long_{y}.csv"), encoding="utf-8-sig")
    qa(f"\nХадгалсан: analysis/hh_{y}.csv/.dta  ({len(out)} өрх, {out.shape[1]} хувьсагч)")

with open(os.path.join(OUT, "qa_report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(QA))
print("\nДууслаа.")
