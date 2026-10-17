"""EASE (Steck, 2019): закрытая форма с нулевой диагональю."""
import numpy as np
import torch


class EASE:
    def __init__(self, regularization=100.0, device="cpu", **kwargs):
        self.regularization = regularization
        self.device = device

    def fit(self, binary, **kwargs):
        self.history = binary.astype(np.float32)
        gram = torch.as_tensor((binary.T @ binary).toarray(), dtype=torch.float64, device=self.device)
        gram.diagonal().add_(self.regularization)
        # solve вместо ручного inverse; матрица симметрична и положительно определена.
        precision = torch.linalg.solve(gram, torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device))
        weights = -precision / precision.diagonal()[None, :]
        weights.fill_diagonal_(0)
        self.weights = weights.float().cpu().numpy()
        return self

    def score(self, users):
        return np.asarray(self.history[users] @ self.weights)
