# Чутливість результатів IRDST до вилучення схожих кадрів

Основна оцінка — Official Test. Clean Test показує вплив очищення 176 кадрів. З обох множин окремо вилучено ті самі 28 кадрів з 28 цілями. Це залежні підмножини. Див. [аудит сцен](scene_mapping_audit.md).

## Відтворення

З кореня репозиторію у Python 3.12 з Matplotlib 3.10.0 виберіть одну команду. Перша потребує приватних джерел, друга показує довідку, третя використовує авторизований пакет.

~~~powershell
python scripts/analysis/test_sensitivity_analysis.py
python scripts/analysis/test_sensitivity_analysis.py --help
python scripts/analysis/test_sensitivity_analysis.py --bundle outputs/test_sensitivity_analysis/replay.zip --out outputs/replay/public --local outputs/replay/private
~~~

Для першого запуску потрібні локальні джерела. Самі публічні таблиці не містять покадрових лічильників. За замовчуванням скрипт шукає єдиний каталог запуску в outputs/final_test з full_test_metrics.csv. Для явного вибору використовуйте --final-dir. Відносні аргументи рахуються від робочого каталогу.

| Аргумент | Джерело за замовчуванням |
|---|---|
| --splits | data/processed/irdst_real_splits.csv |
| --roles | data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv |
| --similarity | outputs/data_leakage/verified_similarity_metrics.csv |
| --rules | outputs/data_leakage/summary.json |
| --metrics | full_test_metrics.csv у каталозі запуску |
| --points | frozen_operating_points.json у каталозі запуску |
| --checkpoints | checkpoints у каталозі запуску, для кожного стану test/per_image.jsonl.gz та test/COMPLETE.json |
| --out | results/final_test/sensitivity_analysis |
| --local | outputs/test_sensitivity_analysis |

Повторний запуск замінює однойменні похідні файли. README.md і scene_mapping_audit.md супроводжують скрипт як статичні документи. Для іншого --out вони копіюються з типового каталогу результатів.

## Метод

За notebooks/03_Data_Leakage.ipynb і 04_Dataset_Splitting.ipynb відібрано унікальні пари з когорт hash та id_gap. Для повного кадру й фону одночасно потрібні SSIM ≥ 0,990 та кореляція Пірсона ≥ 0,995. Після обмеження збереженим пулом розроблення залишилося 26 пар з Train та 2 з Validation (відбір епох). Кожна компонента містить два записи. Усі 56 кадрів мають унікальні хеші декодованих пікселів. Перелік пар не гарантує вичерпного виявлення подібності.

Робочі точки IRDST зафіксовані за fppi_cap = 1,0. Допуск зіставлення центрів становить 3 пікселі. Для кожної підмножини спочатку сумуються TP, FP, FN. Precision = TP/(TP+FP), Pd = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), FPPI = FP/кількість кадрів. Контрольні числа попереднього аудиту використовуються лише для перевірок.

## Файли

- subset_statistics.csv містить кількість кадрів і цілей. subset_metrics.csv містить 32 оцінки, частки подано від 0 до 1.
- metric_deltas.csv містить 24 порівняння. delta означає після мінус до, abs — модуль, pp — відсоткові пункти. FPPI подано у хибних спрацюваннях на кадр.
- excluded_frames_metrics.csv показує сумарний внесок вилучених кадрів. ranking.csv впорядковано за спаданням F1.
- sensitivity_metrics.json об’єднує п’ять таблиць. verification.json містить параметри, перевірки та SHA-256. Контрольна сума самого verification.json не включена.
- subset_structure та f1_deltas доступні у PNG (300 DPI) і SVG. segformer_imagenet-e12 відповідає SegFormer-B0 E12.

Максимальний модуль зміни F1 після вилучення 28 кадрів становить 0,01375 в. п. для Official Test і 0,01391 в. п. для Clean Test. Порядок восьми станів зберігся. Це описовий аналіз без оцінки статистичної значущості. Він не виключає витоку даних.

## Локальні дані

Не поширюйте pairs.csv, excluded_test_ids.txt, replay.zip та джерела з ідентифікаторами без підтвердження прав. ZIP містить відібрані лічильники, ID, пари, пороги, вихідні агрегати й хеші. Режим --bundle повторює агрегацію та числові перевірки, але не відновлює пари з первинного аудиту й не перевіряє вихідні файли повторно. Для перевірки порівняйте SHA-256 sensitivity_metrics.json обох запусків.
