"""Build the executed Steam coursework notebook; formulas use Jupyter $$ blocks."""
from pathlib import Path
import nbformat as nbf


def build():
    cells=[]
    def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):
        compile(s.strip(), 'notebook_cell', 'exec')
        cells.append(nbf.v4.new_code_cell(s.strip()))
    md(r'''
# Персональные top-10 рекомендации игр Steam: пять моделей с нуля
**Голов Михаил Андреевич, Б05-302. Домашнее задание 1.**

Данные: [Steam Video Game and Bundle Data, UCSD / McAuley Lab](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam_data).
Используются `australian_users_items.json.gz` и `steam_games.json.gz`.
Источник: Pathak, Gupta, McAuley, *Generating and personalizing bundle recommendations on Steam*, SIGIR 2017;
Wan, McAuley, *Item recommendation on monotonic behavior chains*, RecSys 2018.

Задача — восстановить скрытые игры, в которые пользователь играл, по известной части библиотеки.
Сравниваем ItemKNN, iALS, EASE, FM и PlaytimeALS. Основная метрика **NDCG@10** выбрана до настройки;
дополнительная — **Recall@10**. Проверяем пользу жанра/разработчика и авторского таргета по минутам игры.

Проверена указанная ветка курса [26s-msai](https://github.com/girafe-ai/recsys/tree/26s-msai),
коммит `38bb9fdfa190676d21a4fb68f50d721521ae59b7`: исходники, Markdown, ноутбуки и текст PDF лекций.
Steam не обнаружен среди использованных датасетов. Не используются Retailrocket, VK-LSVD, Yambda,
Criteo, Wikispeedia, MovieLens, Netflix Prize или Last.fm. Отсутствие Steam в материалах не является
согласованием преподавателя: по локальному `tz.md` согласование распространённого benchmark остаётся открытым.
''')
    md(r'''
## 1. Воспроизведение
Python 3.11. Исходные данные (~74 MiB gzip) автоматически скачиваются с сайта UCSD без регистрации.
Данные и кеши в `data/steam/` не публикуются. URL, размеры и SHA-256 сохраняются в manifest.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 execute_notebook.py
.\.venv\Scripts\python.exe -X utf8 verify_submission.py
```

Для CPU установите обычную сборку torch; устройство выбирается автоматически. Отдельный запуск:
`python run_experiments.py --device cuda` (или `cpu`). Seed=42, deterministic algorithms,
TF32 отключён. Побитовое совпадение между разными GPU/версиями библиотек не гарантируется.
Полный notebook заново обучает модели; HTML экспортируется в `experiments.html`.
''')
    code('''
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='8'
os.environ['MKL_NUM_THREADS']='8'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Markdown
from recsys.data import download, prepare, metadata, records, interaction_matrices, relevance
from run_experiments import GRIDS, PRIMARY
plt.rcParams.update({'figure.dpi':120,'axes.grid':True,'grid.alpha':.2})
Path('figures').mkdir(exist_ok=True)
print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu', 'PyTorch:', torch.__version__)
''')
    md(r'''
## 2. Исходные данные и очистка
`user_id` — пользователь, `item_id` — игра, `playtime_forever` — суммарные **минуты** игры.
Одна положительная пара — одна игра с `playtime_forever > 0`; владение без игры удаляется.
Повторные библиотеки дают дубликаты пар: оставляем первое наблюдение. Пропуски удаляются.
Из метаданных берём первый жанр и разработчика, пропуски кодируем `UNKNOWN`.
Название используется только для чтения примеров; `playtime_2weeks`, отзывы, рейтинг и популярность в FM не входят.

Взаимодействия не имеют timestamp: дата релиза игры не заменяет дату действия пользователя.
Случайное разбиение проверяет восстановление библиотеки, а не прогноз будущего поведения.
Метаданные — единый снимок; историческая доступность жанров/разработчиков не доказана.
''')
    code('''
manifest=download()
display(pd.DataFrame(manifest).T)
raw_example=next(x for x in records(Path('data/steam/australian_users_items.json.gz')) if x['items'])
display(pd.DataFrame(raw_example['items']).head())
data=prepare()
stats=data['stats']
display(pd.Series(stats).to_frame('value'))
display(data['events'][['item_id','minutes','split','u','i']].head(10))
assert 100000 <= stats['rows'] <= 2000000 and stats['users']>=1000 and stats['items']>=1000
''')
    md(r'''
## 3. Выборка и EDA
Берём до 6000 пользователей в порядке SHA256(`42:user_id`), затем независимо распределяем уникальные
пары в train/validation/test с вероятностями 80/10/10 (NumPy RNG, seed=42, фиксированная сортировка).
Отбор каталога выполняется **после разбиения и только по train**: top-3000 по числу взаимодействий,
при равенстве меньший item ID. Оставляем пользователей с минимум пятью train-играми в каталоге.
Отброшенные неизвестные пользователи и объекты в validation/test учитываются в статистике.
В результате выборка смещена к активным пользователям и популярным играм; cold-start не оценивается.
''')
    code('''
meta=metadata(data['item_ids'])
display(pd.Series({k:v for k,v in meta.items() if k not in ['category','parent','titles','category_labels','parent_labels']}).to_frame('metadata'))
train=data['train']
fig,axes=plt.subplots(1,3,figsize=(15,4))
axes[0].hist(train.groupby('u').size(),bins=50,log=True); axes[0].set(xlabel='Train games per user',ylabel='Users')
axes[1].hist(train.groupby('i').size(),bins=50,log=True); axes[1].set(xlabel='Train users per game',ylabel='Games')
axes[2].hist(np.log1p(train.minutes),bins=50); axes[2].set(xlabel='log(1 + playtime minutes)',ylabel='Train pairs')
fig.tight_layout(); fig.savefig('figures/eda.png'); plt.show()
display(pd.Series(np.array(meta['category_labels'])[meta['category']]).value_counts().head(15).to_frame('games'))
''')
    md(r'''
## 4. Общий протокол оценки
Validation — скрытые сыгранные игры, отсутствующие в train; test — скрытые игры, отсутствующие
в train+validation. Общий критерий релевантности: `minutes > 0`, независимо от обучаемого таргета.
Кандидаты — **весь фиксированный train-каталог** минус известная библиотека. Отрицательные кандидаты
для оценки не сэмплируются. Пользователи без релевантных игр исключаются одинаково для всех моделей.
При равных score выбирается меньший внутренний item ID (он следует исходному числовому ID).
Настройки выбираем только по validation NDCG@10, затем переобучаем на train+validation.

$$
\operatorname{Recall}@10=\frac{|\operatorname{Rec}_{10}(u)\cap\operatorname{Rel}(u)|}{|\operatorname{Rel}(u)|}.
$$

$$
\operatorname{NDCG}@10=\frac{\sum_{j=1}^{10}\mathbf{1}[i_j\in\operatorname{Rel}(u)]/\log_2(j+1)}{\sum_{j=1}^{\min(10,|\operatorname{Rel}(u)|)}1/\log_2(j+1)}.
$$

Macro-average: каждый пользователь имеет одинаковый вес. Recall измеряет долю найденных игр,
NDCG учитывает позиции. Дополнительно показываем Precision, HitRate, охват каталога и bootstrap CI.
''')
    code('''
parts=[data[k] for k in ['train','validation','test']]
keys=[set(zip(p.u,p.i)) for p in parts]
assert not (keys[0]&keys[1] or keys[0]&keys[2] or keys[1]&keys[2])
assert set(data['train'].i)==set(range(data['shape'][1]))
for stage,known in [('validation',data['train']),('test',pd.concat(parts[:2]))]:
    users,truth,seen=relevance(data[stage],known,data['shape'])
    assert truth.multiply(seen).nnz==0
    print(stage,'evaluated users:',len(users),'relevant pairs:',truth.nnz)
''')
    md(r'''
## 5. Реализации и формулы
Все методы в отдельных файлах `models/`. NumPy/SciPy/PyTorch используются для алгебры и autograd;
готовые рекомендательные модели не используются.

### ItemKNN — `models/item_knn.py`
Для бинарной матрицы $X$ считаем $C=X^TX$, cosine со shrinkage:

$$
S_{ij}=\frac{C_{ij}}{\sqrt{C_{ii}C_{jj}}}\frac{C_{ij}}{C_{ij}+\beta},\quad S_{ii}=0.
$$

Оставляем top-k соседей в каждой строке. Score: $X_uS$.

### iALS — `models/ials.py`

$$
\min_{P,Q}\sum_{u,i}c_{ui}(y_{ui}-p_u^Tq_i)^2+\lambda(\|P\|_F^2+\|Q\|_F^2),\quad y_{ui}=X_{ui}.
$$

$c_{ui}=1+\alpha\log(1+X_{ui})$: одинаковая константа для всех наблюдаемых пар; для неизвестных $c=1,y=0$.
Это слабый отрицательный фон, не доказанный dislike. При фиксированном Q решаем ridge-подзадачи:

$$
p_u=(Q^TQ+\sum_{i\in I_u}(c_{ui}-1)q_iq_i^T+\lambda I)^{-1}\sum_{i\in I_u}c_{ui}y_{ui}q_i.
$$

Затем аналогично обновляем Q. Код решает линейные системы батчами, не обращает матрицы явно.

### EASE — `models/ease.py`

$$
\min_B\|X-XB\|_F^2+\lambda\|B\|_F^2,\quad\operatorname{diag}(B)=0.
$$

$A=(X^TX+\lambda I)^{-1}$, $B_{ij}=-A_{ij}/A_{jj}$ при $i\ne j$, диагональ нулевая; score $X_uB$.
Память $O(m^2)$ — одна из причин ограничить каталог.

### FM — `models/fm.py`
One-hot признаки: пользователь, игра, первый жанр, разработчик. В коде `category` означает жанр,
`parent` — разработчика (это внутренние имена массивов, иерархия категорий не предполагается).

$$
s(x)=b+\sum_jw_jx_j+\sum_{j<l}\langle v_j,v_l\rangle x_jx_l.
$$

Попарная сумма считается через $\frac12\sum_f[(\sum_jv_{jf}x_j)^2-\sum_jv_{jf}^2x_j^2]$.
BCEWithLogits, AdamW, четыре uniform negative на положительную пару; все известные train-пары
исключены из negative sampling. Неизвестная игра может быть скрытым позитивом — это ограничение.
FM_ID_only с теми же настройками и sampling проверяет вклад метаданных.

### PlaytimeALS — `models/custom_als.py`
Тот же ALS-решатель и **та же confidence**, но другой target для известных пар:

$$
y^{custom}_{ui}=0.2+0.8(1-e^{-t_{ui}/\tau}),\quad \tau\in\{120,600\}\ \text{minutes}.
$$

Для неизвестных пар $y=0$. $t$ — только playtime известной обучающей пары. Начальный уровень 0.2
сохраняет слабую положительность короткой сессии; насыщение не даёт тысячам часов доминировать.
Это авторская эвристика вовлечённости, не калиброванная вероятность. Меняется **сам target**,
а не только confidence. PlaytimeALS_matched использует настройки iALS и выбранный на validation
масштаб времени: так отделяем эффект таргета от иных гиперпараметров. Длительная игра не обязательно
означает удовлетворённость; общий test-критерий остаётся бинарным.
''')
    md('## 6. Поиск гиперпараметров\nПолная сетка ниже фиксирована до эксперимента. Лучший trial выбирается по validation NDCG@10; при равенстве — первый.')
    code('''
display(pd.DataFrame([{'model':name,'trials':len(grid),'search_space':str(grid)} for name,grid in GRIDS.items()]))
''')
    code('''
from run_experiments import main
main()
''')
    md('## 7. Результаты validation и финального test\nTest используется для сравнения только после окончания настройки всех пяти моделей. Дополнительные контроли не подбираются на test.')
    code('''
validation=pd.read_csv('results/validation.csv')
final=pd.read_csv('results/test.csv').sort_values('NDCG@10',ascending=False)
best=json.loads(Path('results/best_params.json').read_text(encoding='utf-8'))
display(validation)
display(final)
display(pd.Series(best).to_frame('selected parameters'))
fig,axes=plt.subplots(1,2,figsize=(13,4))
for ax,metric in zip(axes,['NDCG@10','Recall@10']):
    ax.barh(final.model,final[metric]); ax.set(xlabel=metric); ax.invert_yaxis()
fig.tight_layout(); fig.savefig('figures/test_metrics.png'); plt.show()
''')
    md('## 8. Примеры рекомендаций\nИгры показаны названиями из исходного metadata. Примеры — первые три test-пользователя, без ручного выбора удачных случаев.')
    code('''
examples=json.loads(Path('results/recommendation_examples.json').read_text(encoding='utf-8'))
display(pd.DataFrame(examples)[['model','internal_user_id','history_size','recommended_titles','relevant_internal_items']])
''')
    md('## 9. Выводы по полученным числам')
    code('''
comparisons=json.loads(Path('results/comparisons.json').read_text(encoding='utf-8'))
winner=final[final.model.isin(GRIDS)].iloc[0]
parts=[f"Лучший обязательный метод: **{winner['model']}**, NDCG@10={winner['NDCG@10']:.4f}, Recall@10={winner['Recall@10']:.4f}."]
for label,c in comparisons.items():
    lo,hi=c['paired_bootstrap_95_ci']
    conclusion='интервал включает ноль; уверенного различия нет' if lo<=0<=hi else ('положительное различие' if lo>0 else 'отрицательное различие')
    parts.append(f"**{label}:** ΔNDCG@10={c['mean_ndcg_difference']:+.4f}; парный пользовательский bootstrap 95% CI [{lo:+.4f}; {hi:+.4f}]; {conclusion}.")
display(Markdown('\\n\\n'.join(parts)))
protocol=json.loads(Path('results/protocol.json').read_text(encoding='utf-8'))
print('Experiment minutes:',round(protocol['total_seconds']/60,2))
display(pd.Series(json.loads(Path('results/environment.json').read_text(encoding='utf-8'))).to_frame('environment'))
''')
    md(r'''
## 10. Ограничения
- Случайный holdout оценивает реконструкцию библиотеки; выводы о будущем и причинном росте вовлечённости не следуют.
- Отбор по train предотвращает использование test-популярности, но смещает выборку к активным пользователям и популярным играм. Cold-start исключён и подсчитан.
- Нулевой playtime удалён; неизвестные игры не равны негативной оценке. Нет логов показов.
- Жанр/разработчик — статический снимок; историческая доступность не гарантирована. Первый жанр теряет остальные жанры.
- Один seed и один split, ограниченная сетка. Bootstrap по пользователям не заменяет повторение split/seed.
- Суммарное время игры — косвенный сигнал; таргет не обязан улучшить бинарные ranking-метрики.
- По локальному ТЗ согласование распространённого benchmark преподавателем остаётся открытым; Steam в проверенных материалах курса не найден.

Артефакты: `results/validation.csv`, `test.csv`, `best_params.json`, `protocol.json`, `environment.json`,
`data_manifest.json`, `data_stats.json`, `comparisons.json`, `per_user_metrics.npz`, примеры выдачи.
Проверка: `python -m unittest discover -s tests -v` и `python verify_submission.py`.
''')
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (Steam)','language':'python','name':'steam-recsys'},'language_info':{'name':'python','version':'3.11'}})
    nbf.write(nb,'experiments.ipynb')

if __name__=='__main__': build()
