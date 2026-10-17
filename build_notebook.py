"""Собрать учебный ноутбук; выполнение: python execute_notebook.py."""
from pathlib import Path
import nbformat as nbf


def build():
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(r"""
# Персональные top-10 рекомендации: пять моделей с нуля
**Голов Михаил Андреевич, Б05-302. Домашнее задание 1.**

Датасет: [Retailrocket, версия 2](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).
Сравниваем ItemKNN, iALS, EASE, FM с категориями и FunnelALS с авторским таргетом.
Код обучения и предсказаний написан в `models/`; готовые рекомендательные модели не используются.

**Исследовательский вопрос:** как хорошо разные методы рекомендуют новые для пользователя товары,
с которыми он затем взаимодействует? Улучшают ли результат категории товаров и градация типов событий?
Основная метрика **NDCG@10** выбрана до поиска параметров, дополнительная — **Recall@10**.

**Допуск датасета:** в проверенной ветке курса `girafe-ai/recsys`, `26f`, коммит `c514701`,
Retailrocket не обнаружен. Это не означает согласования: поскольку он широко используется,
по ТЗ требуется подтверждение преподавателя. Подтверждение не предоставлено.
""")
    md(r"""
## 1. Как повторить эксперимент

Python 3.11. Для NVIDIA GPU сначала установите совместимую CUDA-сборку PyTorch:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe execute_notebook.py
```
Для CPU можно установить обычный `torch==2.11.0`; `run_experiments.py --device cpu` тоже работает,
но медленнее. CUDA toolkit отдельно для wheel не нужен, нужен подходящий NVIDIA-драйвер.
`execute_notebook.py` регистрирует локальный kernel в `.venv/share/jupyter` и сохраняет выполненный
`experiments.ipynb`, а также HTML-копию `experiments.html`.

Все четыре исходных CSV загружаются публичным Kaggle API без токена, примерно 988 МБ после распаковки.
В `data/raw/` они кешируются и в Git не попадают. SHA-256 исходных файлов сохраняется в результатах.
Для повторного запуска обучения без Jupyter: `python run_experiments.py --device cuda`.
Seed = 42; TF32 отключён; включены детерминированные алгоритмы PyTorch. Между другими GPU,
версиями библиотек и CPU побитовая идентичность не гарантируется.
""")
    code("""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Markdown
from recsys.data import download, prepare, metadata, TRAIN_END, VAL_END
from run_experiments import GRIDS, PRIMARY

pd.set_option('display.max_colwidth', 120)
plt.rcParams.update({'figure.dpi': 120, 'axes.grid': True, 'grid.alpha': .2})
Path('figures').mkdir(exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Устройство:', device)
if device == 'cuda':
    print(torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__)
""")
    md(r"""
## 2. Данные и смысл полей

`events.csv` — журнал действий за май–сентябрь 2015 года:

| Поле | Смысл |
|---|---|
| timestamp | Время события, Unix milliseconds |
| visitorid | Обезличенный идентификатор посетителя |
| itemid | Обезличенный идентификатор товара |
| event | `view`, `addtocart`, `transaction` |
| transactionid | ID транзакции, только для покупки |

`item_properties_part1/2.csv` — изменения свойств товаров во времени;
`category_tree.csv` — связи категорий и родителей. Большинство свойств обезличены,
поэтому не пытаемся восстановить названия, бренды или смысл неизвестных числовых полей.

**Взаимодействие** — строка журнала. Несколько просмотров одной пары — отдельные наблюдения.
**Релевантный объект** — товар из фиксированного тёплого каталога, с которым пользователь
впервые относительно известной истории взаимодействовал в будущем окне: просмотрел,
добавил в корзину или купил. Это задача будущего вовлечения, **не предсказание покупки**.
Повторения одной будущей пары дают один релевантный объект.
""")
    code("""
manifest = download()
data = prepare()
raw = pd.read_csv('data/raw/events.csv')
display(raw.head())
display(pd.DataFrame(manifest).T)
stats = data['stats']
display(pd.DataFrame([
    {'Выборка': 'Исходная', 'События': stats['raw_rows'], 'Пользователи': stats['raw_users'], 'Товары': stats['raw_items']},
    {'Выборка': 'После очистки и отбора', 'События': stats['rows'], 'Пользователи': stats['users'], 'Товары': stats['items']},
]))
print('Разреженность итоговой матрицы:', f"{stats['sparsity']:.6%}")
assert 100_000 <= stats['rows'] <= 2_000_000
assert stats['users'] >= 1000 and stats['items'] >= 1000
""")
    md(r"""
## 3. EDA, очистка и отбор

Удаляем только полные дубликаты строк. Пропуск `transactionid` для просмотра или корзины
ожидаем и не считаем причиной удаления; идентификаторы, время и тип события обязательны.
Повторные действия в разные моменты времени сохраняем.

Отбор определяется **исключительно событиями до 1 августа**:

1. Исключаем пользователей с более 1000 событиями в train как эвристику аномальной активности.
   Это не доказательство бот-трафика и может исключить настоящих активных покупателей.
2. Выбираем 5000 самых частых товаров (ничьи разрешаем по itemid), чтобы EASE помещалась в память.
3. Оставляем пользователей минимум с двумя разными товарами из этого каталога в train.
4. Удаляем товары, не оставшиеся ни у одного выбранного пользователя; фиксируем ID-карты.
5. Сохраняем все события выбранных пользователей и товаров, включая будущие окна.

Ни test, ни validation не влияют на этот отбор. Он смещает эксперимент к активным пользователям
и популярным товарам: результаты нельзя переносить на весь магазин.
Резкий спад событий выбранной когорты после границы train ожидаем из-за такого отбора:
его нельзя интерпретировать как падение трафика всего магазина.
""")
    code("""
display(raw.isna().sum().rename('Пропуски').to_frame())
print('Удалено полных дубликатов:', stats['duplicates_removed'])
event_counts = pd.DataFrame({'Исходные': pd.Series(stats['events_raw']), 'Выбранные': pd.Series(stats['events_selected'])})
display(event_counts)
activity = data['train'].groupby('u').size()
popularity = data['train'].groupby('i').size().sort_values(ascending=False)
display(pd.DataFrame({'Активность пользователя': activity.describe(), 'Популярность товара': popularity.describe()}))
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(activity, bins=np.geomspace(1, activity.max()+1, 35))
axes[0].set(xscale='log', yscale='log', title='События на пользователя (train)', xlabel='Число событий', ylabel='Число пользователей')
axes[1].plot(np.arange(1, len(popularity)+1), popularity.to_numpy())
axes[1].set(xscale='log', yscale='log', title='Популярность товаров (train)', xlabel='Ранг товара', ylabel='События')
days = pd.to_datetime(data['events'].timestamp, unit='ms', utc=True).dt.floor('D')
days.value_counts().sort_index().plot(ax=axes[2])
axes[2].axvline(pd.Timestamp('2015-08-01',tz='UTC'), color='orange', label='validation')
axes[2].axvline(pd.Timestamp('2015-08-25',tz='UTC'), color='red', label='test')
axes[2].set(title='События выбранной когорты', xlabel='Дата UTC', ylabel='События')
axes[2].legend()
fig.tight_layout()
fig.savefig('figures/eda.png', bbox_inches='tight')
plt.show()
""")
    code("""
meta_train = metadata(data['item_ids'], TRAIN_END)
meta_final = metadata(data['item_ids'], VAL_END)
display(pd.DataFrame([
    {'Срез': name, 'Категории': m['n_categories'], 'Родители': m['n_parents'], 'Нет категории': m['missing_categories']}
    for name, m in [('train', meta_train), ('train+validation', meta_final)]
]))
category_frequency = pd.Series(meta_train['category']).value_counts()
fig, ax = plt.subplots(figsize=(9, 3))
category_frequency.head(20).plot.bar(ax=ax)
ax.set(title='20 крупнейших категорий в train-каталоге', xlabel='Внутренний код категории', ylabel='Число товаров')
fig.tight_layout()
fig.savefig('figures/categories.png', bbox_inches='tight')
plt.show()
""")
    md(r"""
## 4. Временной протокол

| Этап | Окно, UTC | Для чего |
|---|---|---|
| Train | время < 2015-08-01 | Отбор когорты, обучение при поиске |
| Validation | 2015-08-01 ≤ время < 2015-08-25 | Выбор настроек по NDCG@10 |
| Test | время ≥ 2015-08-25 | Финальное сравнение зафиксированных моделей |

После выбора параметров переобучаем на train+validation. Каталог и набор допустимых
пользователей остаются зафиксированными из исходного train. В validation исключаем товары,
известные из train, в test — известные из train+validation (любой тип события).
Все модели ранжируют **полный одинаковый каталог**, без sampled candidates.

Новые пользователи и объекты исключены: это явно **warm-start** эксперимент. Число исключённых
событий приведено ниже. Наличие будущей релевантности определяет, для каких пользователей можно
посчитать recall, но не влияет на обучение или выбор каталога. Размеры списков кандидатов
различаются между пользователями, но одинаковы между моделями для одного пользователя.

Признаки FM: one-hot ID пользователя, ID товара, категория и непосредственный родитель категории.
Категория помогает переносить информацию между товарами, родитель — между родственными категориями.
Используем последнее значение свойства **строго до момента рекомендации**. Неизвестная категория
получает отдельный код. Для validation признаки зафиксированы на 1 августа, для test — на 25 августа.
Будущий тип события, transactionid и будущие счётчики признаками не являются.
Дерево категорий не содержит времени изменений; считаем его статическим справочником.
Счётчики исключений по неизвестному пользователю и товару могут пересекаться: это не разбиение событий на непересекающиеся группы.

**Метрики, macro-average по пользователям:**

\[
Recall@10=\frac{|Rec_{10}(u)\cap Rel(u)|}{|Rel(u)|},\qquad
NDCG@10=\frac{\sum_{j=1}^{10}\frac{\mathbf1[i_j\in Rel(u)]}{\log_2(j+1)}}
{\sum_{j=1}^{\min(10,|Rel(u)|)}\frac1{\log_2(j+1)}}.
\]

Recall измеряет долю найденных будущих объектов; NDCG дополнительно поощряет верхние позиции.
Показываем также Precision, HitRate, долю охваченного каталога и 95% пользовательский bootstrap CI.
Bootstrap описывает неопределённость по выбранным пользователям, не по новым магазинам или эпохам времени.
""")
    code("""
from recsys.data import relevance
final_train = pd.concat([data['train'], data['validation']], ignore_index=True)
val_users, val_truth, val_seen = relevance(data['validation'], data['train'], data['shape'])
test_users, test_truth, test_seen = relevance(data['test'], final_train, data['shape'])
display(pd.DataFrame([
    {'Окно': 'validation', 'События': len(data['validation']), 'Пользователи оценки': len(val_users), 'Релевантные пары': val_truth.nnz},
    {'Окно': 'test', 'События': len(data['test']), 'Пользователи оценки': len(test_users), 'Релевантные пары': test_truth.nnz},
]))
display(pd.DataFrame({name: {key: value for key,value in stats.items() if key.startswith(name+'_') and ('raw_future' in key or 'unknown' in key or 'outside' in key)} for name in ['validation','test']}).fillna(''))
assert data['train'].timestamp.max() < TRAIN_END
assert data['validation'].timestamp.min() >= TRAIN_END
assert data['validation'].timestamp.max() < VAL_END
assert data['test'].timestamp.min() >= VAL_END
assert val_truth.multiply(val_seen).nnz == 0
assert test_truth.multiply(test_seen).nnz == 0
assert np.all(val_seen.getnnz(axis=1) >= 2)
print('Временные границы, warm-start и отсутствие известных товаров в relevance проверены.')
""")
    md(r"""
## 5. Пять собственных моделей

Пусть $X_{ui}=1$ при наличии любого события в обучающей истории, иначе 0; $n_{ui}$ — число событий.

### 5.1. ItemKNN — `models/item_knn.py`
Считаем совместные взаимодействия $C=X^TX$, затем
\[
S_{ij}=\frac{C_{ij}}{\sqrt{C_{ii}C_{jj}}}\frac{C_{ij}}{C_{ij}+\beta},\quad S_{ii}=0.
\]
Для каждого исходного товара сохраняем top-$k$ связей. Предсказание $s_u=X_uS$.
Cosine нормирует популярность, shrinkage снижает доверие к редким совпадениям.

### 5.2. iALS — `models/ials.py`
Матрица $P$ содержит по одному обучаемому вектору на пользователя, $Q$ — на товар;
их размеры $n_{users}\times d$ и $n_{items}\times d$. Размерность $d$ выбирается на validation.
\[
\min_{P,Q}\sum_{u,i}c_{ui}(y_{ui}-p_u^Tq_i)^2+
\lambda(\|P\|_F^2+\|Q\|_F^2),\quad
y_{ui}=X_{ui},\quad c_{ui}=1+\alpha\log(1+n_{ui}).
\]
Для отсутствующих пар $y=0,c=1$ — слабый фон, не достоверный dislike.
При фиксированном $Q$:
\[
p_u=\left(Q^TQ+\sum_{i\in I_u}(c_{ui}-1)q_iq_i^T+\lambda I\right)^{-1}
\sum_{i\in I_u}c_{ui}y_{ui}q_i.
\]
Затем аналогично обновляем объекты. В коде решаем линейные системы, не вычисляем обратные матрицы.
Готовые ALS-библиотеки не используются. Подзадачи вычисляются батчами на CUDA.

### 5.3. EASE — `models/ease.py`
\[
\min_B\|X-XB\|_F^2+\lambda\|B\|_F^2,\quad \operatorname{diag}(B)=0.
\]
Если $A=(X^TX+\lambda I)^{-1}$, то $B_{ij}=-A_{ij}/A_{jj}$ для $i\ne j$, $B_{ii}=0$.
Оценки $X_uB$. Диагональ запрещает копировать входной товар в его же предсказание.
Плотная матрица требует $O(m^2)$ памяти, поэтому каталог ограничен train-only отбором.

### 5.4. FM — `models/fm.py`
Для разреженного вектора one-hot признаков $x$:
\[
s(x)=b+\sum_jw_jx_j+\sum_{j<l}\langle v_j,v_l\rangle x_jx_l.
\]
Попарную сумму вычисляем через $\frac12\sum_f[(\sum_jv_{jf}x_j)^2-\sum_jv_{jf}^2x_j^2]$.
Обучаем BCEWithLogits + AdamW с weight decay; каждая известная train-пара положительна.
На одну положительную пару берём четыре равномерных неизвестных train-объекта того же пользователя,
отвергая все его известные пары. Это рабочее допущение о negatives; часть из них может быть интересна
пользователю. Validation/test не участвуют в sampling. Семпл фиксирован внутри запуска,
seed и sampling одинаковы для FM и контрольной FM только с ID; из-за разного числа признаков
это не обещает одинаковые начальные значения всех общих параметров.

### 5.5. FunnelALS — `models/custom_als.py`
Оптимизатор, $c_{ui}$ и формула предсказания совпадают с iALS, но **меняется сам таргет**:
\[
y^{custom}_{ui}=\begin{cases}
1,&\text{есть покупка},\\
0.7,&\text{есть корзина, нет покупки},\\
0.2+(a-0.2)(1-e^{-v_{ui}/3}),&\text{только просмотры},\\
0,&\text{нет событий},
\end{cases}\qquad a\in\{0.35,0.5\}.
\]
Здесь $v_{ui}$ — число просмотров только в известной истории. Повторные просмотры усиливают
таргет с насыщением; корзина и покупка задают более сильный уровень намерения.
Числа — авторская эвристика, не оценённые вероятности. Проверяем, полезна ли такая градация
для будущих взаимодействий; победа над бинарным таргетом не предполагается заранее.

Кроме отдельного подбора параметров FunnelALS, добавляем **FunnelALS_matched** с настройками
выбранного iALS и выбранным на validation $a$: разница с iALS тогда относится к таргету,
а не к изменению confidence или размерности. Критерий релевантности на test не меняется.

Источники: [Hu, Koren, Volinsky, 2008](https://yifanhu.net/PUB/cf.pdf),
[Steck, 2019](https://arxiv.org/abs/1905.03375),
[Rendle, 2010](https://www.ismll.uni-hildesheim.de/pub/pdfs/Rendle2010FM.pdf).
""")
    md("""
## 6. Поиск параметров и выполнение эксперимента

Ниже фиксируется всё пространство поиска **до обучения**. Выбираем максимум validation NDCG@10;
при равенстве оставляем первый вариант в объявленном порядке. Не используем early stopping по test.
После поиска обучаем модели заново на train+validation с seed=42.
Popularity — дополнительный ориентир; FM_ID_only и FunnelALS_matched — контрольные эксперименты,
они не заменяют пять обязательных моделей.
Следующая ячейка действительно обучает все модели, а не подставляет заранее написанные метрики.
""")
    code("""
print('Основная метрика:', PRIMARY)
display(pd.DataFrame([{'Модель':name, 'Вариант':i+1, **params} for name,grid in GRIDS.items() for i,params in enumerate(grid)]).fillna(''))
""")
    code("""
from run_experiments import main
_ = main(device=device)
""")
    md("## 7. Результаты validation и выбранные настройки")
    code("""
validation = pd.read_csv('results/validation.csv')
best = json.loads(Path('results/best_params.json').read_text(encoding='utf-8'))
display(validation.sort_values(['model','NDCG@10'], ascending=[True,False]))
display(pd.DataFrame([{'Модель':name, 'Выбранные параметры':json.dumps(p,ensure_ascii=False)} for name,p in best.items()]))
""")
    md("## 8. Итоговый test: одинаковые пользователи и полный каталог")
    code("""
test = pd.read_csv('results/test.csv').sort_values('NDCG@10', ascending=False)
display(test[['model','NDCG@10','Recall@10','Precision@10','HitRate@10','Coverage@10','ndcg_ci_low','ndcg_ci_high','fit_seconds','evaluated_users']].round(6))
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
positions = np.arange(len(test))
axes[0].barh(positions, test['NDCG@10'], color='#3677a8')
axes[0].errorbar(test['NDCG@10'],positions,xerr=np.vstack([test['NDCG@10']-test.ndcg_ci_low,test.ndcg_ci_high-test['NDCG@10']]),fmt='none',color='black',capsize=3)
axes[0].set_yticks(positions, test.model)
axes[0].invert_yaxis()
axes[0].set(title='NDCG@10 и 95% bootstrap CI', xlabel='NDCG@10')
axes[1].barh(positions,test['Recall@10'],color='#42a58c')
axes[1].set_yticks(positions,test.model)
axes[1].invert_yaxis()
axes[1].set(title='Recall@10',xlabel='Recall@10')
fig.tight_layout()
fig.savefig('figures/results.png',bbox_inches='tight')
plt.show()
comparisons = json.loads(Path('results/comparisons.json').read_text(encoding='utf-8'))
display(pd.DataFrame(comparisons).T)
""")
    md("## 9. Примеры рекомендаций и выводы")
    code("""
examples = pd.read_json('results/recommendation_examples.json')
display(examples[examples.internal_user_id == examples.internal_user_id.iloc[0]])
print('ID внутренние и обезличенные: датасет не содержит читаемых названий товаров.')
""")
    code("""
required = test[test.model.isin(['ItemKNN','iALS','EASE','FM','FunnelALS'])]
winner = required.iloc[0]
parts = [f"**Лучший из пяти обязательных методов:** {winner['model']}, NDCG@10 = {winner['NDCG@10']:.4f}, Recall@10 = {winner['Recall@10']:.4f}."]
for label, comparison in comparisons.items():
    lo,hi = comparison['paired_bootstrap_95_ci']
    delta = comparison['mean_ndcg_difference']
    interpretation = 'интервал включает ноль; уверенного различия по этому bootstrap нет' if lo <= 0 <= hi else ('положительное различие' if lo > 0 else 'отрицательное различие')
    parts.append(f"**{label}:** ΔNDCG@10 = {delta:+.4f}, парный 95% CI [{lo:+.4f}; {hi:+.4f}]; {interpretation}.")
parts.append('Утверждение о пользе метаданных основано на FM против FM_ID_only с одинаковыми настройками. Контроль FunnelALS_matched отделяет изменение таргета от прочих настроек. Отрицательный результат тоже содержателен: градация намерения не обязана улучшать прогноз любого будущего просмотра.')
display(Markdown('\\n\\n'.join(parts)))
protocol = json.loads(Path('results/protocol.json').read_text(encoding='utf-8'))
environment = json.loads(Path('results/environment.json').read_text(encoding='utf-8'))
print('Полное время эксперимента, мин:',round(protocol['total_seconds']/60,2))
display(pd.Series(environment).to_frame('Среда'))
""")
    md("""
## 10. Ограничения и границы выводов

- Результаты относятся к возвращающимся пользователям и популярному тёплому каталогу. Cold-start не решён.
- Основная релевантность — любое будущее взаимодействие, преимущественно просмотр. Метрики не доказывают рост покупок.
- Нет логов показов: неизвестные объекты не обязательно отрицательны; исторические действия зависят от старой системы выдачи.
- Окна глобальные, validation и test имеют похожую длительность, но не одинаковую интенсивность трафика.
- Товары/пользователи отобраны по train; это предотвращает look-ahead, но создаёт смещение выборки.
- Метаданные обезличены, часть категорий отсутствует. Используются только доступные на срезе категории и родители.
- Один временной split, один seed и ограниченная сетка параметров. Bootstrap по пользователям не заменяет несколько временных split и seed.
- Авторский target — проверяемая эвристика, а не калиброванная вероятность. Нет гарантии, что он лучше бинарного iALS.
- Внутренние ID в примерах позволяют проверить попадания, но без названий нельзя содержательно оценить смысл товаров.
- Требуется подтверждение преподавателя по допустимости Retailrocket. Его отсутствие не скрывается результатами эксперимента.

Воспроизводимые артефакты: `results/validation.csv`, `test.csv`, `best_params.json`, `protocol.json`,
`environment.json`, `data_manifest.json`, `comparisons.json`, пользовательские метрики и примеры выдачи.
""")
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python (Retailrocket)", "language": "python", "name": "retailrocket"},
        "language_info": {"name": "python", "version": "3.11"}})
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook_cell_{index}", "exec")
    nbf.write(notebook, "experiments.ipynb")


if __name__ == '__main__':
    build()
