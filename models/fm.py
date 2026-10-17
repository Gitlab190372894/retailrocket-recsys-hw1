"""FM второго порядка: собственные признаки, forward, sampling, обучение и ranking."""
import numpy as np
import torch
from torch import nn


class _FM(nn.Module):
    def __init__(self, n_features, factors):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.linear = nn.Embedding(n_features, 1)
        self.factors = nn.Embedding(n_features, factors)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.factors.weight, std=0.05)

    def forward(self, indices):
        v = self.factors(indices)
        interactions = 0.5 * ((v.sum(dim=1) ** 2) - (v ** 2).sum(dim=1)).sum(dim=1)
        return self.bias + self.linear(indices).sum(dim=(1, 2)) + interactions


class FactorizationMachine:
    def __init__(self, factors=32, learning_rate=0.01, epochs=8, weight_decay=1e-4,
                 negatives=4, use_metadata=True, seed=42, device="cpu", batch_size=8192, **kwargs):
        self.factors = factors
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.negatives = negatives
        self.use_metadata = use_metadata
        self.seed = seed
        self.device = device
        self.batch_size = batch_size

    def _features(self, users, items):
        columns = [users, items + self.n_users]
        if self.use_metadata:
            columns.extend([self.category[items] + self.n_users + self.n_items,
                            self.parent[items] + self.n_users + self.n_items + self.n_categories])
        return torch.stack(columns, dim=-1)

    def fit(self, binary, metadata=None, **kwargs):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.n_users, self.n_items = binary.shape
        self.n_categories = metadata["n_categories"] if self.use_metadata else 0
        self.category = torch.tensor(metadata["category"], device=self.device) if self.use_metadata else None
        self.parent = torch.tensor(metadata["parent"], device=self.device) if self.use_metadata else None
        n_features = self.n_users + self.n_items
        if self.use_metadata:
            n_features += self.n_categories + metadata["n_parents"]
        self.net = _FM(n_features, self.factors).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        coo = binary.tocoo()
        positive_users = coo.row.astype(np.int64)
        positive_items = coo.col.astype(np.int64)
        # Uniform negative sampling: отвергаем ВСЕ известные train-пары, не только текущую.
        negative_users = np.repeat(positive_users, self.negatives)
        negative_items = rng.integers(0, self.n_items, len(negative_users))
        known_keys = np.sort(positive_users * self.n_items + positive_items)
        if np.any(binary.getnnz(axis=1) >= self.n_items):
            raise ValueError("У пользователя нет неизвестных кандидатов для sampling")
        while True:
            invalid = np.isin(negative_users * self.n_items + negative_items, known_keys)
            if not invalid.any():
                break
            negative_items[invalid] = rng.integers(0, self.n_items, invalid.sum())
        users = torch.tensor(np.concatenate([positive_users, negative_users]), device=self.device)
        items = torch.tensor(np.concatenate([positive_items, negative_items]), device=self.device)
        labels = torch.tensor(np.concatenate([np.ones(len(positive_users)), np.zeros(len(negative_users))]),
                              dtype=torch.float32, device=self.device)
        self.loss_history = []
        for _ in range(self.epochs):
            order = torch.tensor(rng.permutation(len(labels)), device=self.device)
            total = 0.0
            for batch in order.split(self.batch_size):
                logits = self.net(self._features(users[batch], items[batch]))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            self.loss_history.append(total / len(labels))
        self.net.eval()
        return self

    def score(self, users):
        result = []
        with torch.no_grad():
            for user in users:
                items = torch.arange(self.n_items, device=self.device)
                user_ids = torch.full_like(items, int(user))
                result.append(self.net(self._features(user_ids, items)).cpu().numpy())
        return np.stack(result)
