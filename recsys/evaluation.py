"""Общие full-catalog ranking и метрики; одинаковая маска для всех моделей."""
import numpy as np


def ranking_metrics(recommendations, users, relevant, k=10):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    rows = []
    for user, ranked in zip(users, recommendations):
        truth = relevant.indices[relevant.indptr[user]:relevant.indptr[user + 1]]
        if not len(truth):
            raise ValueError("Метрики определены только для пользователей с релевантными объектами")
        hits = np.isin(ranked, truth)
        dcg = (hits * discounts).sum()
        ideal = discounts[:min(k, len(truth))].sum()
        rows.append([hits.sum() / len(truth), dcg / ideal, hits.sum() / k, float(hits.any())])
    values = np.asarray(rows)
    means = dict(zip(["Recall@10", "NDCG@10", "Precision@10", "HitRate@10"], values.mean(axis=0)))
    means["Coverage@10"] = len(np.unique(recommendations)) / relevant.shape[1]
    means["evaluated_users"] = len(users)
    return means, values


def evaluate(model, users, relevant, seen, k=10, batch_size=64):
    recommendations = []
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = np.array(model.score(batch), copy=True)
        if scores.shape != (len(batch), seen.shape[1]) or not np.isfinite(scores).all():
            raise ValueError("Неверные или нечисловые предсказания")
        for local, user in enumerate(batch):
            known = seen.indices[seen.indptr[user]:seen.indptr[user + 1]]
            scores[local, known] = -np.inf
            if np.isfinite(scores[local]).sum() < k:
                raise ValueError("В каталоге меньше K неизвестных кандидатов")
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        recommendations.append(ranked)
    recommendations = np.concatenate(recommendations)
    means, values = ranking_metrics(recommendations, users, relevant, k)
    return means, values, recommendations


def bootstrap_mean(values, seed=42, repeats=2000):
    """Пользовательский bootstrap; для разности подавать парные разности, не независимые выборки."""
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for i in range(repeats):
        means[i] = rng.choice(values, len(values), replace=True).mean()
    return np.quantile(means, [0.025, 0.975]).tolist()


class Popularity:
    def __init__(self, **kwargs):
        pass

    def fit(self, binary, **kwargs):
        self.scores = np.asarray(binary.sum(axis=0)).ravel().astype(float)
        return self

    def score(self, users):
        return np.tile(self.scores, (len(users), 1))
