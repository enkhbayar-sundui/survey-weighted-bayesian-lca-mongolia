# Data / Өгөгдөл

ҮСХ-ны ӨНЭЗС-ийн бичил өгөгдөл энэ repository-д **ороогүй**. ӨНЭЗС 2024 ба 2025 оны өгөгдлийг
Үндэсний статистикийн хорооны анхдагч мэдээллийн каталогоос (NADA) системд бүртгүүлсний дараа татаж авна:

- Каталог: <https://nada.nso.mn/mn/index.php/catalog/?page=1&sort_by=year&sort_order=desc&ps=15>
- ӨНЭЗС 2024: <https://nada.nso.mn/mn/index.php/catalog/118> (DDI-MN-NSO-HSES-2024-v0.1)
- ӨНЭЗС 2025: <https://nada.nso.mn/mn/index.php/catalog/125> (DDI-MN-NSO-HSES-2025-v0.1)

Өгөгдлийг ҮСХ-ны ашиглалтын нөхцөлийн дагуу ашиглана. Татсан файлуудыг дараах байдлаар байршуулна:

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

The HSES microdata (National Statistics Office of Mongolia) are not included. Download HSES 2024 (catalog/118)
and HSES 2025 (catalog/125) from the NSO NADA catalogue after registering, and place them as shown above.
