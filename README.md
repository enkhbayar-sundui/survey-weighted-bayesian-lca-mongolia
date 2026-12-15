# Survey-weighted Bayesian latent class analysis of household food consumption patterns in Mongolia

Code for the master's thesis **«Түүврийн жинг тооцсон Байесийн далд ангийн шинжилгээ: Монголын өрхийн хүнсний хэрэглээний хэв маяг (ӨНЭЗС 2024–2025)»** — *Survey-weighted Bayesian latent class analysis: household food consumption patterns in Mongolia (HSES 2024–2025)*.

- Author: Enkhbayar Sundui, MSc candidate in Statistics, National University of Mongolia
- Supervisor: Assoc. Prof. N. Purevtsogt
- Data: Household Socio-Economic Survey (HSES / ӨНЭЗС) 2024 and 2025, National Statistics Office of Mongolia (NSO / ҮСХ). **The microdata are not included** (see [Data](#data)).

[Монгол тайлбар доор](#монгол-тайлбар)

---

## What the code does

Food consumption patterns are identified from the 7-day household food module of the HSES with Bayesian **overfitted latent class models that account for the complex survey design** (stratification, clustering, unequal weights):

| Model | Purpose | Reference |
|---|---|---|
| **SWOLCA** – supervised weighted overfitted LCA | patterns estimated jointly with a binary outcome (probit) — here, whether an adult household member received care for cardiovascular disease | Wu et al. (2024) |
| **WOLCA** – weighted overfitted LCA | patterns only (no outcome); used for the 2025 replication | Wu et al. (2024) |
| **WRPC** – weighted robust profile clustering (simplified, weighted version of RPC) | subpopulation (here: survey quarter) deviations from the global patterns | Stephenson et al. (2020) |
| SOLCA / OLCA | unweighted counterparts, for comparison | |

Key ingredients, all implemented from scratch in [`code/blca.py`](code/blca.py):

1. **Pseudo-likelihood with normalised weights** (Savitsky & Toth, 2016): each household's likelihood is raised to the power w̃ᵢ = wᵢ·n/Σw.
2. **Overfitted mixture for the number of classes**: an adaptive run with K = 30, Dir(1/30) prior; the number of classes K\* is the median, over retained draws, of the number of classes with share > 5 %.
3. **Gibbs sampling** (Numba-compiled) for π, θ, class labels, and the probit part (Albert–Chib data augmentation); fixed run with K = K\*, α = 1.
4. **Label switching** fixed with the Hungarian algorithm (L1 distance between profiles); classes ordered by size.
5. **Williams & Savitsky (2021) post-processing variance adjustment** (sandwich H⁻¹JH⁻¹ with PSU-level score totals, computed with JAX autodiff), so posterior intervals have frequentist coverage under the survey design.
6. Design-based descriptive statistics (ratio estimator, Taylor linearisation), standardised outcome probabilities, a model-fit check (model-implied vs design-based marginal and pairwise consumption), a frequentist EM benchmark, and a simulation study that mimics the HSES design.

## Main results (HSES 2024, 15,513 households, 29 food groups × 4 levels)

- K\* = **6** patterns. Population shares: 22.2, 18.4, 17.1, 15.0, 14.1, 13.2 %.
- Patterns: А1 diverse, low quantity; А2 few foods, flour–meat dominated; А3 traditional meat & dairy; А4 processed foods & fruit; А5 diverse, high quantity; А6 beef & bread, little mutton.
- Standardised probability of CVD care: 10.9, 9.9, **14.1**, 9.7, 9.3, 11.4 %; А3 − А1 = +3.2 pp (95 % CrI 0.4; 6.3).
- Design effect of the sandwich adjustment: 3.68 (545 parameters). In the simulation, unadjusted 95 % intervals covered the truth only 80–87 % of the time; adjusted intervals 94–97 %.
- The six 2024 patterns re-appear in the 2025 data (WOLCA).

## Repository layout

```
scripts/01_prepare_data.py   raw HSES .dta  ->  household-level analysis files (data/hh_YYYY.csv/.dta)
data/food_groups.csv         product -> food group mapping (132 products; 124 kept in 28 groups, 8 excluded; + food away from home = 29)
data/README.md               which raw files are needed and where to put them
code/blca.py                 models: SWOLCA, WOLCA, SOLCA, OLCA, WRPC; sandwich adjustment; survey estimators
code/real_cov.py             probit covariates (location, age structure, head, household size, herder, quarter)
code/real.py                 fit the models to HSES 2024/2025
code/analyze.py              results: profiles, shares, standardised probabilities, tables, figures, out/res5.json
code/descr.py                descriptive statistics (Chapter 3)
code/sim.py, sim_run.py, sim_summary.py   simulation study mimicking the HSES design
code/sens.py, sens_match.py  sensitivity: other seeds, K = 5..7
code/freq.py, freq_bic.py    frequentist weighted EM + sandwich, BIC
code/ppc.py                  model-fit check (marginal and pairwise co-consumption)
code/deff_by_stratum.py      design effects by stratum
code/talon_sensitivity.py    food-voucher shares with parameter uncertainty propagated
code/figs4.py, figs5.py, figs_app.py   figures
stata/check_fruit_2025.do    Stata check: share of households with no fruit in the survey week (2025)
```

## How to run

```bash
pip install -r requirements.txt
# 1. put the NSO microdata in data/raw/2024/data/ and data/raw/2025/data/ (see data/README.md)
python scripts/01_prepare_data.py
# 2. descriptive statistics
python code/descr.py
# 3. models (each stage writes out/<model>.pkl)
python code/real.py swolca      # SWOLCA 2024 (main model)
python code/real.py wolca       # WOLCA 2024
python code/real.py solca       # unweighted comparison
python code/real.py wrpc        # WRPC 2024, quarters as subpopulations
python code/real.py y2025       # WOLCA 2025 replication
# 4. results and figures
python code/analyze.py
python code/figs4.py out/res5.json fig
python code/figs5.py
python code/figs_app.py
# 5. checks
python code/ppc.py
python code/freq.py && python code/freq_bic.py
python code/sens.py adapt 13     # other seed for the adaptive stage
python code/sens.py k5 && python code/sens.py k7 && python code/sens_match.py
python code/deff_by_stratum.py data/hh_2024.csv code
python code/talon_sensitivity.py
# 6. simulation (example: replications 0..49 of scenario S1)
python code/sim_run.py S1 0 50 sim/S1.json
python code/sim_summary.py
```

All paths are relative to the repository root; set `HSES_LCA_ROOT` to use another folder. Seeds are fixed in the scripts (`seed = 11` adaptive, `12` fixed stage for SWOLCA 2024), so results are reproducible.

## Data

The HSES microdata belong to the National Statistics Office of Mongolia (NSO) and can be downloaded, after free registration, from the NSO microdata catalogue (NADA): <https://nada.nso.mn/mn/index.php/catalog/?page=1&sort_by=year&sort_order=desc&ps=15>

| Survey | Catalogue entry | DDI ID |
|---|---|---|
| HSES 2024 (ӨНЭЗС 2024) | <https://nada.nso.mn/mn/index.php/catalog/118> | DDI-MN-NSO-HSES-2024-v0.1 |
| HSES 2025 (ӨНЭЗС 2025) | <https://nada.nso.mn/mn/index.php/catalog/125> | DDI-MN-NSO-HSES-2025-v0.1 |

Use of the data is subject to the NSO's terms of use. The microdata are **not** part of this repository, and `.gitignore` excludes `data/`, `*.dta` and all household-level outputs. Only aggregated results and the product-to-group mapping are published.

## Citation

Sundui, E. (2026). *Survey-weighted Bayesian latent class analysis: household food consumption patterns in Mongolia (HSES 2024–2025)* [Master's thesis, National University of Mongolia].

Methods: Wu, Williams, Savitsky & Stephenson (2024); Savitsky & Toth (2016); Williams & Savitsky (2021); Stephenson, Herring & Olshan (2020).

---

## Монгол тайлбар

Энэхүү repository нь **«Түүврийн жинг тооцсон Байесийн далд ангийн шинжилгээ: Монголын өрхийн хүнсний хэрэглээний хэв маяг (ӨНЭЗС 2024–2025)»** магистрын дипломын тооцооны код юм.

**Арга зүй.** ӨНЭЗС-ийн долоо хоногийн хүнсний хэрэглээг 29 бүлэг, 4 түвшинд (хэрэглээгүй, бага, дунд, их) хувиргаж, түүврийн жин, давхарга, ТАШН-ийг тооцсон илүүдэл ангитай Байесийн далд ангийн загвараар хэв маягийг тодорхойлно:

- **SWOLCA** — хэв маягийг зүрх судасны өвчнөөр тусламж авсан эсэхтэй (probit) нэг загварт хамт үнэлнэ;
- **WOLCA** — зөвхөн хэв маяг (2025 оны давтан шалгалт);
- **WRPC** — улирлын хазайлтыг шалгана.

Түүврийн жинг нормчилсон жингийн зэрэгт дэвшүүлсэн pseudo-likelihood-оор оруулж (Savitsky & Toth, 2016), ангийн тоог K = 30, α = 1/30 тохиргоотой дасан зохицох шатаар (5%-иас их ангийн тооны медиан) тогтоож, Gibbs түүвэрлэлтээр үнэлнэ. Давхарга ба кластерын нөлөөг Williams & Savitsky (2021)-ийн sandwich засвараар тооцно.

**Гол үр дүн (ӨНЭЗС 2024).** 6 хэв маяг (22.2, 18.4, 17.1, 15.0, 14.1, 13.2%); «Мах, цагаан идээ давамгайлсан уламжлалт» хэв маягийн өрхүүдийн зүрх судасны өвчнөөр тусламж авах стандартчилсан магадлал 14.1% буюу А1-ээс 3.2 пунктээр (0.4; 6.3) өндөр. 2024 оны зургаан хэв маяг 2025 оны өгөгдөлд дахин илэрсэн.

**Өгөгдөл.** ҮСХ-ны бичил өгөгдлийг энэ repository-д оруулаагүй. ӨНЭЗС 2024 ба 2025 оны өгөгдлийг ҮСХ-ны анхдагч мэдээллийн каталогоос (NADA) системд бүртгүүлсний дараа татаж авах боломжтой: <https://nada.nso.mn/mn/index.php/catalog/?page=1&sort_by=year&sort_order=desc&ps=15> (ӨНЭЗС 2024 — [catalog/118](https://nada.nso.mn/mn/index.php/catalog/118), ӨНЭЗС 2025 — [catalog/125](https://nada.nso.mn/mn/index.php/catalog/125)). Татсан файлуудыг `data/raw/` хавтсанд байршуулаад `scripts/01_prepare_data.py`-г ажиллуулна (`data/README.md`).

**Ажиллуулах дараалал** дээрх «How to run» хэсэгт бий.

## License

Code: MIT (see `LICENSE`). The thesis text, figures and NSO data are not covered by this license.
