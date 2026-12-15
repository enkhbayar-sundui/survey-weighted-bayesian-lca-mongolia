* =============================================================================
* check_fruit_2025.do
* Шалгах өгүүлбэр: «ӨНЭЗС 2025-ийн бичил өгөгдлөөр судалгааны долоо хоногт
*                  өрхийн 63% нь жимс хэрэглээгүй байна.»
*
* Жимс (G19) = 10601 Алим, 10602 Мандарин, 10603 Усан үзэм, 10604 Шийгуа,
*              10605 Байгалийн жимс, 10606 Хатаасан жимс, 10609 Бусад жимс
*   АНХААР: 10607 Байгалийн самар, 10608 Бусад самар нь жимсэнд ОРОХГҮЙ
*           (Хавсралт А: G20 «Самар, буурцагт ургамал»).
* Хот   (15_urb_diary.dta):  долоо хоногийн өдрийн тэмдэглэл, q0901 > 0
* Хөдөө (16_rur_food_7d.dta): сүүлийн 7 хоногийн асуулга, q1001 == 1 (Тийм) & q1002 > 0
* Түүврийн дизайн: жин hhweight, давхарга strata, ТАШН cluster (давхарга дотор)
*
* Хүлээгдэх үр дүн (Python-оор урьдчилан шалгасан, 7,859 өрх):
*   жингүй 62.62%;  жинлэсэн 62.57% (SE 1.02; 95% завсар ≈ 60.6–64.6)
*   хот 61.44% (SE 1.29), хөдөө 65.04% (SE 1.60)
*   => «63%» гэдэг нь 62.6%-ийг бүхэлчилсэн утга тул зөв.
* =============================================================================

version 15
clear all
set more off
global root "."        // төслийн үндсэн хавтас (cd хийсний дараа)

* -----------------------------------------------------------------------------
* А. ҮСХ-ны түүхий файлаас бие даан тооцох
* -----------------------------------------------------------------------------
local fruit "10601, 10602, 10603, 10604, 10605, 10606, 10609"

* 1) Хотын өрх: өдрийн тэмдэглэл
use identif item q0901 using "$root/data/raw/2025/data/15_urb_diary.dta", clear
keep if inlist(item, `fruit')
gen byte ate = (q0901 > 0 & !missing(q0901))
collapse (max) ate, by(identif)
tempfile urb
save `urb'

* 2) Хөдөөгийн өрх: 7 хоногийн асуулга
use identif item q1001 q1002 using "$root/data/raw/2025/data/16_rur_food_7d.dta", clear
keep if inlist(item, `fruit')
gen byte ate = (q1001 == 1 & q1002 > 0 & !missing(q1002))
collapse (max) ate, by(identif)
append using `urb'
collapse (max) ate, by(identif)
tempfile fruit
save `fruit'

* 3) Бүх өрх (жин, давхарга, ТАШН) — жимсний мөргүй өрх = хэрэглээгүй
use identif hhweight strata cluster urban using "$root/data/raw/2025/data/basicvars.dta", clear
merge 1:1 identif using `fruit', keep(master match)
tab _merge
replace ate = 0 if missing(ate)
gen byte nofruit = 1 - ate
label define yn 0 "Хэрэглэсэн" 1 "Хэрэглээгүй", replace
label values nofruit yn

count                                   // 7,859 өрх
tab nofruit                             // жингүй хувь
svyset cluster [pweight = hhweight], strata(strata)
svy: mean nofruit                       // жинлэсэн хувь ба SE
svy: proportion nofruit                 // хувь (logit завсар)
svy: mean nofruit, over(urban)          // хот / хөдөө
estat effects                           // дизайны нөлөө (deff)

* -----------------------------------------------------------------------------
* Б. Дипломын шинжилгээний файлтай тулгах (hh_2025.dta, G19_cat == 0)
* -----------------------------------------------------------------------------
preserve
    keep identif nofruit
    tempfile raw
    save `raw'
restore

use identif hhweight strata psu urban G19_cat using "$root/data/hh_2025.dta", clear
gen byte nofruit_thesis = (G19_cat == 0)
svyset psu [pweight = hhweight], strata(strata)
svy: mean nofruit_thesis

merge 1:1 identif using `raw', nogenerate
assert nofruit_thesis == nofruit       // хоёр тооцоо өрх бүрээр таарах ёстой
display as result "Түүхий файл ба шинжилгээний файлын үр дүн өрх бүрээр таарлаа."
