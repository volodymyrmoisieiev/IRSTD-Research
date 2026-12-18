# Відтворюваність дослідження IRSTD-Research

## Перевірка з кореня репозиторію

Для базової перевірки та обліку навчання достатньо Python 3.12. Для графіків підготуйте окреме середовище з [фіксованими залежностями](requirements-revision04.txt) за інструкцією нижче.

~~~sh
python -B verify.py
python -B scripts/analysis/training_efficiency_analysis.py
~~~

[Історичні витрати й сценарії №3](results/training_efficiency_analysis/README.md) перевіряються за відкритими агрегатами. Повторних навчань для №3 не проводили. Первинні журнали залишаються приватними.

Після встановлення залежностей виконайте дві команди з кореня проєкту.

~~~sh
python -X utf8 -B scripts/analysis/verify_aggregates.py
python -X utf8 -B scripts/analysis/computational_efficiency_analysis.py --verify-only
~~~

Перша команда звіряє CSV з JSON для №1, №2 й обох етапів №4, перебудовує графіки №1 і №2 у тимчасовому каталозі, перевіряє формат графіків №4 та порівнює панель 46 кадрів з історичними полями часу. Друга перебудовує й побайтово звіряє 19 файлів №5. Для побайтового збігу графіків потрібне сумісне середовище, описане нижче.

Для №1 і №4 хеші коду у звітах про первинні запуски стосуються версії 8120d09 до переміщення скриптів. У переліках вихідних файлів оновлено лише SHA-256 змінених README. Поточні контрольні суми наведено в [маніфесті](repro/SHA256SUMS).

## Три рівні відтворення

| Рівень | Входи та перевірки | Межі |
| --- | --- | --- |
| Перебудова таблиць і графіків | Версія публічних агрегатів, файли конфігурацій і SHA-256. `verify.py` у публічному репозиторії перевіряє базовий комплект. Окремі скрипти перебудовують порівняння та результати правок. | Для правки №5 достатньо CPU і зафіксованого середовища графіки. |
| Повторне оцінювання за вагами | Вісім верифікованих файлів із реєстру релізу, відповідні кадри, GT, маніфести у замороженому порядку, оцінювач, зафіксовані пороги й документоване середовище. Для SegFormer потрібна ідентичність BN8-буферів. | Історичні входи IRDST-real та частина пакета оцінювання потребують авторизованого доступу. Новий прогін GPU дає нову сесію вимірювань. |
| Повторення історичного навчання | Початкові ваги, точні пакети й дані кожного етапу, середовища, RNG, курсори, стани оптимізатора, scheduler і scaler, журнали та точки відновлення. | Публічні дані дають змогу простежити протокол і походження прийнятих станів. Доступних матеріалів недостатньо, щоб підтвердити повний історичний replay і побайтову тотожність нових ваг. |

Відлік версій публічних входів для правки №5 ведеться від коміту `8120d0973ff61a0a29ba2c63773afddee174b8af`. Історичні посилання фіксують версію входів. [Аудит релізу в поточній структурі](docs/GITHUB_RELEASE_READINESS.md). [Перевірка публічного комплекту](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/GITHUB_RELEASE_READINESS.md)

## Послідовність етапів і джерела результатів

| Етап | Вхід, рішення та джерело результатів |
| --- | --- |
| 1. Дані та перевірка витоків | Записники 01–04 формують EDA, базове передоброблення, аудит дублікатів і розбиття. Development-ролі зафіксовано до використання Official Test. Записники 35–36 документують зовнішні набори та перевірку перетинів. [Записники](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/8120d0973ff61a0a29ba2c63773afddee174b8af/notebooks) |
| 2. Реалізація, пілоти й підтвердження | Записники 05–22 задають моделі, Overfit-перевірки, Pilot та діагностику. Записник 23 документує незалежне підтвердження перед Full. Навчальна GPU-панель 29 допомагала плануванню запусків E01. [Протокол, §§20–23](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/EXPERIMENT_PROTOCOL.md#20-notebook-training-defaults-2026-11-26) |
| 3. Full і продовження навчання | Записники 24–28 документують відновлення й Full для сегментації. Записники 30–34 покривають E02/E06, transfer і відновлення SegFormer BN8. Метрики епох для відбору містяться в `results/training/epochs.md`. [Історія епох](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/results/training/epochs.md) |
| 4. Calibration → Holdout → Official/Clean | Записник `27_All_Models_Final_Test_Colab.ipynb` зв’язує SHA-256 чекпойнтів, заморожені пороги, результати Holdout, рішення про доступ до тесту та прийняті квитанції. Внутрішня якість збережена у `full_test_metrics.*`, швидкодія у `runtime_metrics.*`. Clean Test є підмножиною Official Test і використовує ті самі передбачення. [Агрегати і реєстри фінального тесту](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/8120d0973ff61a0a29ba2c63773afddee174b8af/results/final_test) |
| 5. Зовнішня оцінка | Записник 37 використовує прийняті ваги і зафіксовані пороги на зовнішньому пулі. Публічний `runtime.json` містить паспорт середовища. Публічну якість читають із `cross_dataset_metrics.*`. [Зовнішні результати](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/8120d0973ff61a0a29ba2c63773afddee174b8af/results/cross_dataset) |
| 6. Додаткові аналізи | Спочатку перевіряють базові експорти, далі перебудовують чутливість і додаткову внутрішню та зовнішню якість із дозволених входів. Правка №5 бере окреме спільне навантаження Official Test з готових агрегатів. [Правка №1](results/final_test/sensitivity_analysis/README.md) · [Правка №2](results/cross_dataset/extended_analysis/README.md) · [Відтворення правки №4](results/extended_detection_analysis/REPRODUCIBILITY.md) · [Правка №5](results/computational_efficiency_analysis/README.md) |

Для повтору правки №1 потрібні авторизовані первинні джерела або локальний пакет `outputs/test_sensitivity_analysis/replay.zip`. Для повтору правки №2 потрібні авторизовані покадрові лічильники й маніфест або локальний пакет `outputs/cross_dataset_extended_analysis/frame_counts.json.gz`. Для правки №4 див. окремі інструкції публічної перевірки та повтору з авторизованим staging. Правка №5 перебудовує основні результати з публічних агрегатів.

## Вхідні дані, seeds і калібрування

| Джерело | Версія, розподіл і споживачі |
| --- | --- |
| IRDST-real | Основний розподіл містить Train 27 038, Epoch Selection 3 020, Joint Independent Confirmation 320, Calibration 716, Development Holdout 716 і Official Test 8 130. Clean Test залишає 7 954 кадри після виключення 176. [Ролі, SHA-256 основного маніфесту, overlay і впорядкованих ролей](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/results/final_test/dataset_manifest.json) |
| `external_test_v1` | У повному зовнішньому пулі 916 IRSTD-1k, 1 024 SIRST-V2 і 1 327 NUDT-SIRST. Підготовка вилучає 85 неоднозначних пар IRSTD-1k. Версії джерел, правила анотацій, SHA-256 архівів і маніфестів зафіксовано для оцінювача 37. [Відбитки даних і пакетів](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/repro/provenance.json) · [Підготовка зовнішніх даних](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/notebooks/36_External_Test_Preparation.ipynb) |

Основний seed становить 2026, seed фіксації overlay становить 20261129. Історичні пілоти мали окремі задані seeds, зокрема 2027 там, де це описано в протоколі. У Full функція `epoch_seed` обчислює `(seed + 3 * epoch + stream) % 2**32`. Runner задає seeds Python, NumPy і PyTorch, фіксує порядок і flip та зберігає RNG у схемі стану. Якщо під час перенесення CUDA RNG несумісний, відновлення використовує задокументоване правило з seed епохи. Це має значення для точного повтору порядку, числової траєкторії та ваг. [Навчальний протокол](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/EXPERIMENT_PROTOCOL.md#14-reproducibility-and-experiment-tracking) · [Реалізація збереження стану](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/notebooks/training_state.py)

Calibration спочатку обмежує точки заданим FPPI та `TP > 0`, далі максимізує нерозокруглений Object F1. За нічиєї вибирає спочатку менший FPPI, далі менший поріг. Пропуски `all_points_over_budget` залишаються пропусками. Після затвердження Holdout поріг використовується на Official, Clean та зовнішніх зрізах. Правка №5 читає готові точки для 3 px і FPPI cap 1,00. [Робочі пороги та калібрувальні квитанції](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/results/final_test/frozen_operating_points.json)

## Конфігурації та ідентичність чекпойнтів

| Стан або група станів | Конфігурація та походження |
| --- | --- |
| U-Net E12 | E01 Scratch, `base_32`. AdamW, LR 0,001 і weight decay 0,0001. |
| DNANet E10 і E12 | E01 Scratch, `reference_deep_supervision`. AdamW, LR 0,001 і weight decay 0,0001, чотири голови у тренуванні та fused head для оцінювання. Історія містить відновлення й перенесення середовища. |
| SegFormer ImageNet E12 | E06, SegFormer-B0 із MiT-B0, ініціалізованим ImageNet-1K. AdamW, LR 0,0003, weight decay 0,0001 і фізичний batch 1 з accumulation 4. Походження включає BN8 і selective FP32. Digest оцінених BN8-буферів доступний в агрегаті часу й таблиці правки №5. |
| YOLO Scratch E11/E12 і YOLO COCO E08/E12 | E02, одна single-channel single-class архітектура YOLO26n-P2 з двома ініціалізаціями. AdamW, LR 0,001, weight decay 0,0005, batch 2 з accumulation 2. |

Первинні джерела для повних конфігурацій, втрат, scheduler, прогресивного навчання та точних правил transfer доступні в [E01 policy](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/notebooks/e01_full_policy.json), [конфігурації E02/E06](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/notebooks/supplementary_config.json) і [протоколі](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/EXPERIMENT_PROTOCOL.md#23-e01-full-training-protocol-2026-11-29).

Походження, ім’я файла, епоха, покоління, псевдоніми, байти й SHA-256 кожного з восьми станів беруться з `release/v1.0.0/checkpoints.json` і звіряються з `checkpoint_provenance.json`. Запис `benchmark_protocol.json` правки №5 фіксує SHA-256 замороженої конфігурації оцінювання та її вхідних файлів. Для повторного оцінювання спочатку звірте файл ваг із реєстром. Далі звірте data-role digest, встановлений стек, порядок кадрів та BN8 для SegFormer і використайте зафіксовані пороги. [Реєстр ваг і SHA-256](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/8120d0973ff61a0a29ba2c63773afddee174b8af/release/v1.0.0) · [Оголошення релізу](https://github.com/volodymyrmoisieiev/IRSTD-Research/releases/tag/v1.0.0)

## Середовища і межі історичного повтору

- **Локальна перебудова правки №5.** Перевірено Windows 10 x64, CPython 3.12.16, NumPy 2.4.6, Pillow 11.3.0 і Matplotlib 3.10.0 з Agg, FreeType 2.6.1 та комплектними DejaVu Sans. Точні версії залежностей, zlib і SHA-256 шрифтів записані в `verification.json`. Однакові версії, збірки та шрифти потрібні для побайтового порівняння між середовищами. Для підготовки CPU-середовища використовується чинний `requirements-revision04.txt`. [Версії залежностей аналітичного середовища](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/requirements-revision04.txt) · [Машиночитаний паспорт побудови](results/computational_efficiency_analysis/verification.json)
- **Історичне фінальне оцінювання.** NVIDIA L4, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA build 13.0, driver 580.82.07, cuDNN 92801, NumPy 2.4.6, OpenCV 4.14.0, Pillow 11.3.0 та Ultralytics 8.4.214. Batch 1 FP32, TF32 off, deterministic algorithms, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, 4 потоки PyTorch і один OpenCV. Зовнішня оцінка має такий самий записаний стек і проводилася в іншій сесії. [Заморожена конфігурація](https://github.com/volodymyrmoisieiev/IRSTD-Research/blob/8120d0973ff61a0a29ba2c63773afddee174b8af/results/final_test/frozen_configuration.json)
- **Історичне навчання.** Середовища, GPU та гілки відновлення змінювалися. Для U-Net підтверджено приклад L4 із Python 3.13.16 і PyTorch 2.14.1+cu130. Для DNANet задокументовано спробу на A100-SXM4-40GB з cuDNN 92800, а також L4 і процедуру приймання BF16. У E06 є старт на T4 і перенесення на L4. Локальні технічні етапи E02 використовували RTX 3050 Laptop GPU. Для точного replay конкретної фази потрібні її runtime-звіт, pack SHA, відповідна гілка відновлення й схеми RNG/precision. Повний реєстр версій драйверів, ОС і wheels для всіх історичних VM у публічних матеріалах відсутній. `requirements.txt` описує загальне середовище, `notebooks/e01_colab_requirements*.txt` і `notebooks/e06_continuation_requirements.txt` описують свої фази, `demo/requirements.txt` описує демо. Приватні журнали `docs/TRAINING_OPERATIONS_HISTORY.md` і `docs/SUPPLEMENTARY_TRAINING_EVIDENCE.md` деталізують приймання й перенесення.

Публічний комплект містить код, чисті записники, агрегати, реєстри й digest. Для повторення історичного запуску з авторизованого сховища потрібні первинні кадри та GT, повні маніфести, виконані записники, прийняті пакети оцінювача, квитанції, журнали й відповідні стани навчання. Перевірений digest засвідчує ідентичність файла після отримання. Заморожений реєстр базового коміту містить `publication_status: unpublished` і непідтверджене право перерозповсюдження ваг. Це запис реєстру на момент фіксації. Оголошення релізу й локальна верифікація SHA-256 не підтверджують доступності всіх вкладень або права повторно їх поширювати. Умови поширення та повідомлення третіх сторін ведуться в [реєстрі релізу](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/8120d0973ff61a0a29ba2c63773afddee174b8af/release/v1.0.0).

## Офлайн-перебудова правки №5

Виконайте команди з кореня проєкту із сумісним CPython 3.12.16. В окремому CPU-середовищі залежності можна встановити з наявного локального набору wheel-файлів.

```powershell
python -m venv .venv-revision05
$python = '.\.venv-revision05\Scripts\python.exe'
& $python -m pip install --no-index --find-links $wheelDir -r requirements-revision04.txt
& $python -X utf8 -B .\scripts/analysis/computational_efficiency_analysis.py
& $python -X utf8 -B .\scripts/analysis/computational_efficiency_analysis.py --verify-only
```

`$wheelDir` вказує на вже наявний каталог із сумісними wheel-файлами. Якщо середовище вже підготовлене, достатньо останніх двох команд із шляхом до його Python. Скрипт читає публічні файли з `results/final_test/`, `release/v1.0.0/` і `repro/`. Параметр `--source-root` дає змогу вказати корінь цих входів явно. Процес побудови та перевірки працює офлайн і використовує тільки агреговані дані.
