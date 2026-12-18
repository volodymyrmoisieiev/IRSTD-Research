# Відтворення правки №4

## Середовище

Обидва етапи виконано локально на CPU під Windows 10 Pro x64 (10.0.19045) у CPython 3.12.16. У вихідному середовищі перевірено NumPy 2.4.6 для FP32 і NPZ, OpenCV 4.14.0 (дистрибутив `opencv-python` 4.14.0.94) для декодування та SAUF, Pillow 11.3.0 для зображень і перевірки PNG, Matplotlib 3.10.0 для графіків і psutil 7.2.2 для обліку ресурсів на етапі 2. Обидва скрипти використовують Agg і DejaVu Sans із Matplotlib. У перевіреній збірці Matplotlib використано FreeType 2.6.1. Версії транзитивних залежностей графіки зафіксовано у [файлі залежностей](../../requirements-revision04.txt). ZIP, gzip, CSV, JSON і SHA-256 підтримує стандартна бібліотека Python.

Для аналізу без GUI використовується окремо перевірений дистрибутив `opencv-python-headless` 4.14.0.94 з тим самим API OpenCV 4.14.0. Створіть чисте середовище через установлений Python 3.12.16. Виконуйте команди з кореня проєкту.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-revision04.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/extended_detection_analysis.py --help
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --help
```

За наявності локального каталогу з відповідними wheels до `pip install` можна додати `--no-index --find-links <каталог-wheels>`. Для побайтового порівняння графіків використовуйте зафіксовані версії та чисту конфігурацію Matplotlib із комплектними шрифтами. Системні шрифти, бібліотеки рендерингу і налаштування Matplotlib можуть змінити байти. SVG зберігає текст і використовує шрифти програми перегляду.

Історичний прогін використовував локальний staging. Лише для окремого режиму `--drive-adc` встановіть `google-auth` і `requests` командою `python -m pip install google-auth requests` у цьому середовищі та використовуйте вже налаштовані Application Default Credentials із правом читання відповідних файлів. Для цього необов’язкового режиму не встановлено історичної пари перевірених версій. Локальні режими та публічна перевірка працюють без Google ADC і мережевого доступу до архіву.

## Що можна перевірити

| Доступні матеріали | Межі перевірки |
| --- | --- |
| Публічний комплект | Перевірка SHA-256 зі списків `files_sha256`, відповідності CSV таблицям із JSON, формул із наявних абсолютних лічильників і побудова графіків із публічних агрегатів. Методика доступна в коді, README, протоколі та опублікованих ноутбуках. Перевірка включає узгодженість публічних підсумків. |
| Приватні прийняті входи етапу 1 | Відтворення F1 при 1/3/5 px, стратифікованого Recall, агрегатів із готового калібрувального sweep та тестових кривих YOLO зі збережених кандидатів. |
| Приватні входи етапу 2 та збережені checkpoint-записи | Перевірка ідентичності аналізу, покриття й digest 360 записів. Повторний експорт тестових агрегатів і рисунків із цих записів. Для `--verify-only` потрібні також `export_snapshot.json` і наявний перевірений експорт. Для повного прийнятого прогону збережіть `pilot.json`. |
| Приватний FP32-архів та GT | Повний replay сегментації або контроль вибраних карт. Повторне читання двох пілотних NPZ вмикається окремо. |

До GitHub-комплекту не входять первинні кадри та GT-маски, ідентифікатори кадрів, маніфести з приватними записами, збережені покадрові й пооб’єктні дані, ваги, FP32-карти, NPZ/ZIP, квитанції прийнятих приватних прогонів, проміжні checkpoint-записи, кеш контрасту, інвентар Drive, локальні журнали та звіти аудиту. На них поширюються обмеження доступу та поширення первинних даних і матеріалів експерименту. Облікові дані та токени не зберігаються в комплекті. Із публічних агрегатів неможливо незалежно звірити вихідні покадрові передбачення і GT.

Для перевірки публічних хешів PowerShell виконайте з кореня проєкту:

```powershell
$results = 'results/extended_detection_analysis'
foreach ($folder in @($results, "$results/segmentation_pd_fppi")) {
    $report = Get-Content -Raw -LiteralPath "$folder/verification.json" | ConvertFrom-Json
    foreach ($entry in $report.files_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath "$folder/$($entry.Name)" -Algorithm SHA256).Hash -ne $entry.Value) {
            throw "SHA-256 differs for $folder/$($entry.Name)"
        }
    }
}
```

Для перевірки CSV і графіків за готовими JSON-таблицями код надає `verify_exports()`, `plot_tables()` етапу 1 і `plot_test()` етапу 2. Вихідні таблиці містяться в полі `tables` відповідних JSON метрик. Команда `--verify-only` етапу 2 має ширшу область перевірки й потребує приватних входів.

## Інвентар приватних входів

Шляхи відносні до кореня приватного проєкту. Далі `I` означає `outputs/final_test/<прийнятий-внутрішній-запуск>/`, `E` означає `outputs/cross_dataset_evaluation/<прийнятий-зовнішній-запуск>/full/`, а `S` означає `outputs/segmentation_pd_fppi_analysis/`. Імена прийнятих запусків зафіксовані як `INTERNAL_RUN` і `EXTERNAL_RUN` у скрипті етапу 1.

| Артефакт | Структура та призначення |
| --- | --- |
| `data/processed/irdst_real_splits.csv` | CSV у прийнятому порядку. Ключ IRDST складається з `original_split/image_id`. Потрібні членство `development_split`, `official_test`, `clean_test`, відносні `image_path`, `mask_path`, нативні `image_height`, `image_width`, `target_count`, `mask_foreground_pixels` і `pixel_sha256`. |
| `data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv` | CSV з `image_id` і `full_role`, зокрема `full_calibration` та `full_holdout` для початкового Train. |
| `data/processed/external_test_v1/manifest.csv` і `objects.csv` | Маніфест у прийнятому порядку з ключем `image_id`, джерелом `dataset_source`, відносними шляхами, розмірами, лічильниками, digest і полями політики декодування. `objects.csv` дає індекс компоненти, площу, рамку та центроїд кожного GT. Пул об’єднує три джерела. |
| Нативні зображення та GT | Файли у форматах вихідних наборів за відносними `image_path` і `mask_path`. Для етапу 1 потрібні обидва. Для replay потрібні GT-маски тієї ж форми, що FP32-карти, із foreground `mask > 0`. Об’єктний GT визначено як 8-зв’язні SAUF-компоненти з нативними центроїдами. Порожня маска представляє негативний кадр. |
| `outputs/eda/sample_targets.csv` | Приватна EDA-таблиця з `split`, `stem` і `local_contrast`; рядки Full Train підтверджують заморожені квартильні межі. `outputs/extended_detection_analysis/gt_local_contrast.csv.gz` є вихідним пооб’єктним кешем етапу 1. |
| Прийняті конфігурації та еталони | `I/frozen_configuration.json`, `I/frozen_operating_points.json`, `I/full_test_metrics.csv`, `I/development_holdout_metrics.csv`, `E/37_Cross_Dataset_Evaluation_Frozen.json`, `E/ACCEPTED.json`, `E/cross_dataset_metrics.csv`; також прийнятий `results/cross_dataset/extended_analysis/empty_frame_metrics.csv` для етапу 1. Опорні записи фіксують політику оцінювання, пороги, випуск External Full і контрольні метрики. |
| Збережене калібрування | `I/checkpoints/<стан>/calibration/{metrics.csv,per_image.jsonl.gz,COMPLETE.json}`. Покадровий запис містить ключ кадру, поріг, допуск, членство й TP/FP/FN. Заморожені бюджетні точки та їхні опорні лічильники зберігаються у `frozen_operating_points.json`. |
| Збережені результати і пари GT–прогноз | `I/checkpoints/<стан>/{test,holdout}/` та `E/checkpoints/<стан>/`. `per_image.jsonl.gz` містить покадрові лічильники та допуски; `per_object.jsonl.gz` містить нативні площі, центри й рамки GT, центри, рамки та scores прогнозів і список `matches` із `target_index`, `prediction_index` та `distance_px`. Формат JSONL передбачає один об’єкт на рядок, gzip є транспортним стисненням. |
| Кандидати YOLO | `raw_boxes.jsonl.gz` у внутрішніх `test/` і зовнішніх каталогах чотирьох станів YOLO. Запис за `image_key` містить паралельні масиви `boxes`, `centers`, `scores`, `grid_indices`, `classes` після one-to-one декодування й геометричної фільтрації, з мінімумом 0,001 і лімітом 300. |
| Квитанції й код | `COMPLETE.json` у відповідних каталогах станів фіксує `payload.files` з байтами та SHA-256. Потрібні прийняті `notebooks/05_UNet.ipynb`, `notebooks/27_All_Models_Final_Test_Colab.ipynb`, `notebooks/pilot_data.py`, `notebooks/external_test_data.py` і виконаний notebook 37 у `E/../executed_release/`. Для звірки реалізації потрібні `outputs/final_test_preparation/colab/27_All_Models_Final_Test_Assets.zip` і `outputs/cross_dataset_evaluation_preparation/colab/37_Cross_Dataset_Evaluation_Assets_v2.zip`. Ядра зв’язаних компонент і парування беруться з прийнятого коду. |
| Індекси FP32 | `I/RAW_PROBABILITY_SHARDS.csv` містить стан, відносний шлях, приватний ID, байти, SHA-256 і включні межі кадрів у 1-based нумерації. Приватний `E/../DRIVE_METADATA.json` зіставляє відносне ім’я з трійкою ID, розмір, digest. Індекси звіряються з квитанціями `COMPLETE.json` і порядком CSV-маніфестів. |
| NPZ | `raw_probabilities_<кінець:05d>.npz`, де кінець є включним 1-based номером останнього кадру. До 128 послідовних елементів на файл, 64 внутрішні та 26 зовнішніх шардів на кожен із чотирьох станів. Елементи `<ключ-кадру>.npy` у порядку маніфесту містять 2D FP32-імовірності після sigmoid, у [0, 1] і нативній формі H×W. Відкриваються з `allow_pickle=False`. Для локального staging ім’я файла в `S/downloads/` дорівнює `<cohort>_<стан>_<ім’я-NPZ>`, як у полі `key` локального `plan.json`. |
| Локальний інвентар staging | `S/drive_inventory.json` потрібен навіть зі всіма NPZ, доступними локально, для звичайного запуску й `--watch`. Це прийнятий запис метаданих архіву, зібраний під час перевірки доступу на читання. JSON є масивом груп `group: "<cohort>/<стан>"` з `files`; кожен елемент має `id`, `name`, цілий `size` у байтах і `can_download: true`. Відновіть оригінал із приватного комплекту. Режим `--drive-adc` може отримати інвентар через Drive. Файловий розмір і SHA-256 кожного staged NPZ додатково звіряються під час replay. |
| Стан етапу 2 | `S/plan.json` генерується з метаданих та існуючих записів. `S/checkpoints/<key>.json` містить `payload`, його канонічний digest `sha256` і `performance`. У payload є ідентичність аналізу, SHA-256 NPZ, digest впорядкованих кадрів, сітка, число звірених кадрів, межі FP32 та лічильники `[N,TP,FP,FN]` за порогами і вибірками. `pilot.json` фіксує пройдений пілот та два контрольні шарди, `export_snapshot.json` зв’язує експорт із digest payload, `status.json`, `last_failure.json`, `processing.log` описують хід роботи. Необов’язковий `connector_limit.json` містить метадані про межу розміру каналу staging для часткового експорту. |
| Входи з етапу 1 | `verification.json`, `pd_fppi_segmentation_test_points.csv` і `pd_fppi_yolo_test.csv` під `results/extended_detection_analysis/` потрібні для етапу 2. |

Мінімальний синтетичний приклад зв’язку ключів. Він показує частину полів внутрішнього маніфесту й не є вхідним файлом для перевірки прийнятого прогону.

```csv
original_split,image_id,image_path,mask_path,image_width,image_height,target_count,mask_foreground_pixels,official_test,clean_test
test,DEMO-FRAME,data/synthetic/example-image.tif,data/synthetic/example-mask.tif,64,48,1,3,True,True
```

Внутрішній `image_key` у JSONL у цьому прикладі має значення `test/DEMO-FRAME`, а елемент NPZ називається `test/DEMO-FRAME.npy`.

## Запуск

Етап 1, з приватними входами. `--compare-to` перевіряє байтову тотожність CSV, JSON метрик і рисунків до встановлення експортів у `--out`. Застосовуйте окремі каталоги для перевірочного запуску. `--internal-run` та `--external-run` задають каталоги тих самих прийнятих запусків, `--project` задає корінь приватного проєкту.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/extended_detection_analysis.py --workers 4 --compare-to results/extended_detection_analysis --out results/revision04-check --private-out outputs/revision04-check
```

Етап 2, планування й локальний запуск. Спочатку перевірте план, збережіть прийнятий інвентар і розміщуйте NPZ у staging за полем `key`. Копіюйте в тимчасове ім’я і перейменовуйте під остаточне після завершення запису. Звичайний запуск обробляє доступні очікувані шарди, `--watch` чекає наступні, а `--max-shards` обмежує кількість нових шардів у виклику. Повторіть команду запуску для Resume. Валідні збережені записи пропускаються, невалідний запис зупиняє обробку з діагностикою. `--keep-downloads` зберігає staged NPZ, інакше програма після успішної обробки залишає тільки два контрольні NPZ. Під час першого запуску пілотні шарди є передумовою обробки решти.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --plan
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --workers 2 --max-shards 8 --keep-downloads
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --workers 2 --watch --keep-downloads
```

Етап 2, експорт із записів або перевірка. Працюйте в окремій копії з приватними входами. Збережіть первинний snapshot окремо. Після оновлення команд у README змінився його SHA-256 у verification.json. Історичний snapshot належить версії 8120d09. Для поточної версії спершу створіть узгоджений snapshot через `--report-available` на повному комплекті з 360 записів, потім виконайте `--verify-only`. `--report-available` записує поточний експорт і snapshot, включаючи часткові результати за неповного покриття. `--verify-only` відтворює експорт у тимчасовому каталозі, звіряє його SHA-256, snapshot і збережений звіт та зберігає чинний експорт. Для спеціальної перевірки двох пілотних NPZ додайте `--repeat-controls` до `--verify-only` за наявності відповідних staged файлів.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --report-available
.\.venv\Scripts\python.exe -X utf8 -B .\scripts/analysis/segmentation_pd_fppi_analysis.py --verify-only
```

Для майбутнього Resume, коли запис шардів зупинено, збережіть повний перелік імен і **файлових** SHA-256 перед запуском в окремому приватному файлі. Після Resume повторно обчисліть SHA-256 для кожного старого імені та порівняйте з початковим переліком. Для діагностики інцидентів використовуйте `processing.log`; поле `last_recorded_failure_is_archive_integrity_error` стосується останнього збереженого запису помилки. Журнал і часові мітки історичного Resume узгоджуються з повторним використанням 348 записів, але повного набору їхніх файлових SHA-256 до Resume серед доступних матеріалів немає. Digest фінальних payload підтверджують поточний стан 360 записів.
