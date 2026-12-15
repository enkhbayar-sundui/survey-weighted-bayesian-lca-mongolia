# Data / Өгөгдөл

ҮСХ-ны ӨНЭЗС-ийн бичил өгөгдөл энэ repository-д **ороогүй**. Өгөгдлийг Үндэсний статистикийн хорооноос
(https://www.nso.mn, микро өгөгдлийн хүсэлт) авч дараах байдлаар байршуулна:

```
data/raw/2024/data/  basicvars.dta 01_hhold.dta 02_indiv.dta 09_other_income.dta
                     16_urb_diary.dta 17_rur_food_7d.dta 19_foodout.dta
data/raw/2025/data/  basicvars.dta 01_hhold.dta 02_indiv.dta 09_other_income.dta
                     15_urb_diary.dta 16_rur_food_7d.dta 18_foodout.dta
```

Дараа нь `python scripts/01_prepare_data.py` нь `data/hh_2024.csv/.dta`, `data/hh_2025.csv/.dta`,
`data/food_long_*.csv`, `data/cutpoints.csv`, `data/qa_report.txt`-г үүсгэнэ. Эдгээр нь өрхийн түвшний
файл тул `.gitignore`-оор хасагдсан.

`food_groups.csv` — бүтээгдэхүүн (ӨНЭЗС-ийн асуулгын код) → хүнсний бүлгийн хөрвүүлэх хүснэгт
(`include = 0` бол хасагдсан бүтээгдэхүүн; `kg_factor` нь нэгжийг кг болгох коэффициент).

The HSES microdata (National Statistics Office of Mongolia) are not included. Request them from the NSO and
place them as shown above.
