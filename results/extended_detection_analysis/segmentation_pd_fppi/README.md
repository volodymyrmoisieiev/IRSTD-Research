# Правка №4 · Другий етап · Pd–FPPI

**Повний тестовий прогін.** Перевірено 360 з 360 шардів. Відтворено 600
точок із FP32-карт і звірено 24 з 24 зафіксованих робочих точок.
Для вибірок із неповним покриттям подано 0 раніше виміряних точок
з ознакою `frozen_point_only`. У спільному порівнянні використано 720 точок YOLO з першого етапу.


Використано нативні FP32-імовірності після sigmoid, включний поріг `p >= t`, 8-зв’язні компоненти SAUF
і вихідне взаємно-однозначне центроїдне зіставлення при 3 px. Виконано вимірювання на зафіксованій сітці
від 0,05 до 0,999. Для YOLO збережено сітку першого етапу від 0,001 до 0,999. Показники одержано з сум
лічильників TP, FP і FN. За конвенцією оригінального оцінювача Precision дорівнює нулю, коли TP + FP = 0.
У знаменник FPPI входять усі кадри, включно з 510 негативними кадрами SIRST-V2.
Кільця позначають відтворені або перевірені робочі точки, ромби — збережені точки сегментації для вибірок
із неповним покриттям. Development Holdout і Full Calibration залишаються у матеріалах першого етапу.

| Матеріал | Файли |
| --- | --- |
| Тестова сегментація | [CSV](pd_fppi_segmentation_test.csv) · [PNG](pd_fppi_segmentation_test.png) · [SVG](pd_fppi_segmentation_test.svg) |
| Тестове порівняння всіх моделей | [CSV](pd_fppi_all_models_test.csv) · [PNG](pd_fppi_all_models_test.png) · [SVG](pd_fppi_all_models_test.svg) |
| Звірка робочих точок | [CSV](operating_points_verification.csv) |
| Агреговані дані та хеші | [JSON](segmentation_pd_fppi_metrics.json) · [Верифікація](verification.json) |

**Підпис для курсової.** Вісь FPPI має шкалу `symlog` із лінійною ділянкою 0–0,01 FPPI
та власний діапазон у кожній панелі. Кільця позначають заморожені основні точки. Для верстки використовуйте
SVG або PNG на ширину сторінки. Значення близьких маркерів наведено в CSV.

Середовище обох етапів, встановлення залежностей і [команди запуску](../REPRODUCIBILITY.md#запуск)
описано в [інструкції відтворення](../REPRODUCIBILITY.md). Звичайний локальний запуск і `--watch` потребують
прийнятого `outputs/segmentation_pd_fppi_analysis/drive_inventory.json`. NPZ розміщують у приватному
`downloads/` за полем `key` із `plan.json`. Для `--drive-adc` потрібні додаткові залежності та ADC на читання.
Режими `--report-available` і `--verify-only` працюють зі збереженими checkpoint-записами.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --plan
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --workers 2 --max-shards 8 --keep-downloads
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --report-available
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --verify-only
```

Журнал і часові мітки узгоджуються з повторним використанням 348 checkpoint-файлів без перезапису.
Повного набору їхніх файлових SHA-256 до історичного Resume серед доступних матеріалів не знайдено.
Фінальний snapshot фіксує digest `payload` усіх 360 записів. Незалежного криптографічного порівняння
всіх 348 файлів до й після історичного Resume немає.

Висновки стосуються зафіксованих чекпойнтів. Clean є підмножиною Official, а pooled External включає
три представлені зовнішні набори. Пороги між архітектурами мають різний зміст. Лінії з’єднують лише
виміряні точки в порядку порогів. Приватні NPZ, ID файлів Drive, журнал, план і checkpoint-файли
зберігаються в `outputs/segmentation_pd_fppi_analysis/`.
