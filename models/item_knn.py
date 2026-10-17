"""Item-based CF: cosine similarity, shrinkage и top-k связей."""
import numpy as np


class ItemKNN:
    def __init__(self, neighbors=100, shrink=10.0, **kwargs):
        self.neighbors = neighbors
        self.shrink = shrink

    def fit(self, binary, **kwargs):
        self.history = binary.astype(np.float32)
        cooccurrence = (self.history.T @ self.history).toarray()
        frequency = np.diag(cooccurrence).copy()
        denominator = np.sqrt(frequency[:, None] * frequency[None, :])
        similarity = np.divide(cooccurrence, denominator, out=np.zeros_like(cooccurrence), where=denominator > 0)
        similarity *= cooccurrence / (cooccurrence + self.shrink + 1e-12)
        np.fill_diagonal(similarity, 0)
        k = min(self.neighbors, similarity.shape[1] - 1)
        # Стабильная сортировка разрешает ничьи по внутреннему ID объекта.
        for row in similarity:
            order = np.argsort(-row, kind="stable")
            row[order[k:]] = 0
        self.weights = similarity
        return self

    def score(self, users):
        return np.asarray(self.history[users] @ self.weights)
