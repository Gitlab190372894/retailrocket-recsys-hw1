# Данные и запуск ДЗ‑2

**ФИО студента:** Голов Михаил Андреевич.

[Формулировка задания](https://docs.google.com/document/d/1_gL7obhUxAD09bunubvA9k6y0zs4KZ-N4aznk_OrVWw/edit) · [Датасет Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1)

Локальная копия задания лежит в `hw2/sources/assignment.pdf`, датасет — в `hw2/data/zen_dataset/`. При необходимости повторите загрузку из папки `hw2` в PowerShell:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe --fail --location "https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz" --output data/zen_dataset.tar.gz
tar.exe -xzf data/zen_dataset.tar.gz -C data
```

Запуск из той же папки:

```powershell
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

В VS Code откройте `hw2/experiments.ipynb` и выберите ядро `hw2/.venv/Scripts/python.exe` (Python 3.11). При запуске через JupyterLab из папки `hw2`: `./.venv/Scripts/python.exe -m jupyterlab experiments.ipynb`.

- `user_ratings.gz` — gzip CSV с полями `userId`, `trainRatings`, `testRatings`. В каждом словаре ключ — ID объекта, значение — оценка 0 или 1. В файле нет столбца с временными метками.
- `item_meta.gz` — gzip CSV с полями `itemId`, `title`, `content`. Текстовые поля могут занимать несколько строк.
- `item_counts.csv` — дополнительный файл. Для baseline рассчитывайте популярность на выбранной обучающей истории.

Проверка исходных CSV после распаковки дала 75 910 строк с пользователями и 104 503 строки метаданных. Это объём до отбора и фильтрации.

## Протокол экспериментов

1. Разделить `trainRatings` функцией `split_train_ratings` из `models/split.py`: история, обучение аттрактивности и валидация в пропорции примерно 60/20/20, отдельно по пользователям и по оценкам 0 и 1, seed 42. Если нужна подвыборка, сформировать её по обучающей части, сохранить исходные `testRatings` выбранных пользователей и описать объём до и после фильтрации.
2. Раздел 3 ноутбука строит i2i-кандидатов на подвыборке. Пользователи отбираются по хешу ID, каталог ограничен 6 000 статьями по числу положительных оценок в истории. Источники кандидатов — TF‑IDF по заголовкам и Personalized PageRank. Модель связи обучается на автоматической разметке по текстам. Порог фильтра — 0,5, число опорных статей на пользователя — до 5, общий лимит Recall@100 — 100 кандидатов.
3. Раздел 4 обучает CatBoost с PairLogit на реальных оценках 0 и 1. Каждая группа содержит кандидатов одной опорной статьи у одного пользователя. Обе сортировки сравниваются по NDCG@10 на одинаковых группах Validation после фильтра. Группы с обоими классами строятся по максимум 20 опорным статьям из истории каждого пользователя.
4. Раздел 5 фиксирует выдачи до чтения `testRatings`. Списки объединяются по рангам с RRF (константа 10, до 5 опорных статей), вся известная часть `trainRatings` используется как маска просмотренных объектов. Популярность и оба i2i-варианта оцениваются на одной когорте по NDCG@10 и Recall@10. В знаменателе остаются все допустимые цели.
5. Показать для фильтра среднюю длину списков, долю связанных пар и Recall@M на одном лимите M. Зафиксировать seed, параметры, правила доступности каталога и число исключённых пользователей и целей. Привести примеры списков и выполнить ноутбук целиком.

## Материалы курса

Материалы курса — в [официальной ветке 26f](https://github.com/girafe-ai/recsys/tree/26f).

- [Семинар 10 — i2i, релевантность и аттрактивность](https://github.com/girafe-ai/recsys/blob/26f/seminars/10_i2i_lists/seminar.ipynb)
- [Лекция 10 — item-to-item](https://github.com/girafe-ai/recsys/blob/26f/lectures/10_item2item/slides.pdf)
- [Семинар 7 — PageRank и Personalized PageRank](https://github.com/girafe-ai/recsys/blob/26f/seminars/07_regression_ranking_content/seminar.ipynb)
- [Семинар 8 — CatBoost и DCN v2](https://github.com/girafe-ai/recsys/blob/26f/seminars/08_dcn_neural_ranking/seminar.ipynb)
