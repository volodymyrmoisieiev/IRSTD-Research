# Зовнішнє оцінювання для §4.5

Робочі точки IRDST за бюджету FPPI 1,0 та допуску 3 px. Пороги з обох конфігурацій мають збігатися. Скрипт читає збережені лічильники без завантаження моделей. Перевірено з Python 3.12.16 та Matplotlib 3.10.0. Параметр `--no-plots` залишає тільки обчислення стандартною бібліотекою Python.

## Файли

- `dataset_statistics.csv` містить кількість кадрів, кадрів із цілями, порожніх кадрів та об’єктів. Порожній кадр має target_count = 0.
- `per_dataset_metrics.csv` містить об’єктні TP, FP, FN, F1 = 2TP/(2TP+FP+FN), Pd = TP/(TP+FN), FPPI = FP/N для кожної пари моделі й набору.
- `empty_frame_metrics.csv` розділяє FP на порожніх кадрах та кадрах із цілями. fppi_empty = fp_empty/empty_frames. fp_empty_fraction = fp_empty/FP. Частки подано в одиницях від 0 до 1. За нульового знаменника CSV містить N/A, JSON містить null.
- `extended_metrics.json` об’єднує три таблиці. `verification.json` фіксує контрольні суми SHA-256, покриття, пороги, допуск і перевірку 24 рядків еталонного CSV. У режимі пакета ідентифікатори кадрів повторно не перевіряються.
- `object_f1` та `sirst_v2_fppi` у PNG (300 dpi) і векторному SVG показують F1 за наборами й FPPI для всіх та порожніх кадрів SIRST-V2 відповідно.

На IRSTD-1k U-Net E12 досягає F1 0,7191 проти 0,6989 у SegFormer E12. На SIRST-V2 та NUDT-SIRST вища F1 у SegFormer E12. Усі 510 порожніх кадрів належать SIRST-V2.

## Відтворення з оригіналів

PowerShell із батьківського каталогу обох копій. У PATH потрібен Python із Matplotlib. Каталог виведення має бути новим або порожнім. Скрипт не копіює цей README. Кожен підкаталог стану в checkpoints повинен містити per_image.jsonl.gz.

```powershell
Set-Location IRSTD-Research
$g = "../IRSTD-Research-GitHub/results"
$c = "$g/cross_dataset"
$f = "outputs/cross_dataset_evaluation/f14e353ba8e3a7137fef6992b35f0ed71764fc5a7bafc2d252319de17a2e3e33/full"
$o = "results/cross_dataset/extended_analysis"
$common = @("--config", "$c/37_Cross_Dataset_Evaluation_Frozen.json", "--points", "$g/final_test/frozen_operating_points.json", "--metrics", "$c/cross_dataset_metrics.csv")
python -B cross_dataset_extended_analysis.py @common --manifest data/processed/external_test_v1/manifest.csv --checkpoints "$f/checkpoints" --out outputs/extended_reproduction
```

## Відтворення з компактного пакета

Перший запуск з оригіналів створює також frame_counts.json.gz у каталозі виведення. Локальний пакет збережено окремо від публічних таблиць. Команда нижче запускається з кореня IRSTD-Research. У самодостатній GitHub-копії для $g використовуйте "results" і передайте власний шлях до пакета.

```powershell
$g = "../IRSTD-Research-GitHub/results"
$c = "$g/cross_dataset"
python -B cross_dataset_extended_analysis.py --config "$c/37_Cross_Dataset_Evaluation_Frozen.json" --points "$g/final_test/frozen_operating_points.json" --metrics "$c/cross_dataset_metrics.csv" --package outputs/cross_dataset_extended_analysis/frame_counts.json.gz --out outputs/extended_from_package
```

У пакеті JSON поле frames містить відсортовані за числовими значеннями рядки для кожного набору. Перший елемент позначає кількість цілей, далі йдуть пари TP та FP у порядку checkpoints. FN дорівнює кількості цілей мінус TP. Пакет не містить ідентифікаторів зображень, координат, масок чи ваг. Перед використанням порівняйте SHA-256 пакета з package_sha256 в оригінальному verification.json.

## Публікація

THIRD_PARTY_NOTICES.md проєкту передбачає поширення агрегованих результатів. Дозвіл на поширення похідних покадрових лічильників для всіх трьох наборів не підтверджено. Зберігайте пакет окремо до уточнення умов у постачальників [IRSTD-1k](https://github.com/RuiZhang97/ISNet), [SIRST-V2](https://github.com/YimianDai/open-sirst-v2) і [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection). Для перевірки FPPI_empty за опублікованими таблицями достатньо поділити fp_empty на empty_frames, якщо останнє більше нуля.
