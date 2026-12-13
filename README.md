# Рекомендательные системы: пять моделей с нуля на Steam

**Голов Михаил Андреевич, Б05-302**

ДЗ 2 — [i2i-рекомендации на данных Дзена](hw2/experiments.ipynb). [Подготовка данных и запуск](hw2/DATA.md).

ДЗ 1: сравнение персональных top-10 рекомендаций игр.
Датасет — [Steam Video Game and Bundle Data, UCSD / McAuley Lab](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam_data).
Используются Australian Users/Items и метаданные Steam Games. Исходные данные не публикуются.

Основной документ — [выполненный experiments.ipynb](experiments.ipynb).
[HTML-копия](experiments.html) открывается локально после скачивания.

## Датасет и ограничения курса

Retailrocket заменён полностью: загрузка, очистка, разбиение, пятая модель, метаданные FM,
все измерения, таблицы, графики и выводы пересчитаны на Steam.
Не используются Retailrocket, VK-LSVD, Yambda, Criteo, Wikispeedia, MovieLens, Netflix Prize или Last.fm.
Проверена указанная [ветка курса 26s-msai](https://github.com/girafe-ai/recsys/tree/26s-msai),
коммит `38bb9fdfa190676d21a4fb68f50d721521ae59b7`: Markdown, исходники, ноутбуки и текст PDF лекций.
Steam среди использованных датасетов не обнаружен. **Отдельное согласование преподавателя
не предоставлено**: локальный `tz.md` требует его для распространённого учебного benchmark.
Это организационный вопрос, который технические проверки не подтверждают.

Источник содержит 5 153 209 записей владения/игры, 88 310 записей пользовательских библиотек.
Дубликаты пар удалены, игры с нулевым playtime исключены. В выборке **268 741 взаимодействие,
5 062 пользователя и 3 000 игр**; train/validation/test: 215 515 / 26 456 / 26 770.
Подробные пропуски, исключения и разреженность: [data_stats.json](results/data_stats.json).

Отбор: первые 6000 user ID по SHA256(`42:user_id`), независимое распределение пар 80/10/10,
seed=42, затем top-3000 игр по train-популярности и пользователи с минимум 5 train-играми.
Все правила отбора каталога и активности используют только train.
В исходных взаимодействиях **нет timestamp**. Это восстановление скрытой части библиотеки,
а не временной прогноз. Метаданные — статический снимок; историческая доступность не доказана.

## Реализации

| Метод | Код и содержание |
|---|---|
| ItemKNN | [item_knn.py](models/item_knn.py): cosine, shrinkage, top-k соседей |
| iALS | [ials.py](models/ials.py): собственное решение взвешенных ridge-подзадач |
| EASE | [ease.py](models/ease.py): закрытая форма с нулевой диагональю |
| FM | [fm.py](models/fm.py): ID пользователя/игры, первый жанр и разработчик; BCE, negative sampling |
| PlaytimeALS | [custom_als.py](models/custom_als.py): target по суммарному времени игры |

Готовые рекомендательные модели не используются. NumPy/SciPy/PyTorch — алгебра и autograd/AdamW.
Для PlaytimeALS известный target `0.2 + 0.8*(1-exp(-minutes/tau))`, tau=120 или 600 минут;
неизвестный target=0. Confidence **одинакова** у iALS и PlaytimeALS:
`1+alpha*log(2)` для известных пар, 1 для неизвестных. Меняется сам target, а не только веса.

FM использует лишь контентные признаки, без скрытого playtime, отзывов и популярности.
Первый жанр упрощает многожанровые игры; пропуски — `UNKNOWN`.
Внутренние поля `category`/`parent` в коде FM означают жанр/разработчика.

## Протокол

Основная метрика до настройки — NDCG@10; дополнительная — Recall@10.
Кандидаты — весь train-каталог минус известные игры. Релевантность одинакова для всех моделей:
скрытая игра с положительным playtime. Настройки подбираются только на validation;
финальное обучение — train+validation, затем test. При равенстве score — меньший item ID.

24 validation trials: 4 ItemKNN, 4 iALS, 4 EASE, 4 FM, 8 PlaytimeALS.
Дополнительные контроли: Popularity, FM_ID_only с настройками FM и PlaytimeALS_matched с
настройками iALS. Парный пользовательский bootstrap CI проверяет различия NDCG.
Точные сетки и выбранные настройки: [protocol.json](results/protocol.json),
[best_params.json](results/best_params.json).

<!-- RESULTS -->
| Метод | NDCG@10 | Recall@10 |
|---|---:|---:|
| EASE | 0.2784 | 0.2880 |
| iALS | 0.2246 | 0.2536 |
| PlaytimeALS_matched | 0.2118 | 0.2288 |
| PlaytimeALS | 0.2118 | 0.2288 |
| ItemKNN | 0.2047 | 0.2127 |
| FM_ID_only | 0.1792 | 0.1935 |
| Popularity | 0.1676 | 0.1747 |
| FM | 0.1670 | 0.1810 |

Оценка на 4501 test-пользователе. Лучший обязательный метод — **EASE**.
В этом запуске метаданные FM ухудшили NDCG относительно ID-only FM: Δ=-0.01215,
парный bootstrap 95% CI [-0.01741; -0.00712]. PlaytimeALS уступил iALS: Δ=-0.01282,
95% CI [-0.01744; -0.00807]; matched-контроль дал то же различие, поскольку выбранные
настройки ALS совпали. Эвристика playtime здесь не улучшает восстановление бинарных взаимодействий.

Полные таблицы: [validation.csv](results/validation.csv), [test.csv](results/test.csv);
проверки: [verification.json](results/verification.json), [проверка материалов курса](results/course_dataset_check.json).
<!-- END RESULTS -->

## Запуск

Python 3.11. Для NVIDIA GPU:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 execute_notebook.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 verify_submission.py
```

Для CPU установите обычный torch. Устройство notebook выбирает автоматически;
отдельный запуск `python run_experiments.py --device cpu` или `cuda`.
Два gzip-файла (~74 MiB) скачиваются без регистрации с UCSD в `data/steam/`.
Формат источника — Python dictionary literals; разбирается безопасным `ast.literal_eval`.
Локальный кеш ускоряет повторное чтение; для его пересоздания удалите только
`data/steam/parsed_libraries.pkl`. URL, размеры и SHA-256: [data_manifest.json](results/data_manifest.json).
Seed=42, deterministic algorithms, TF32 отключён. Другие устройства/версии могут дать численные отличия.

Для первого знакомства: notebook разделы 2–4, затем `recsys/data.py`, `recsys/evaluation.py`,
`models/item_knn.py`, остальные модели и `run_experiments.py`.
Маленький пример соседей: `python -X utf8 example_neighbors.py`.

## Границы выводов

Один split/seed и небольшая сетка; bootstrap не учитывает вариативность разбиений.
Выборка активных пользователей и популярных игр не описывает cold-start. Неизвестные игры не равны
отрицательным оценкам. Нет логов показов; причинные выводы о пользе рекомендаций не делаются.
Playtime — косвенный сигнал, длинная сессия не обязательно означает удовлетворённость.

Исходные публикации: Pathak, Gupta, McAuley, *Generating and personalizing bundle recommendations
on Steam*, SIGIR 2017; Wan, McAuley, *Item recommendation on monotonic behavior chains*, RecSys 2018.
