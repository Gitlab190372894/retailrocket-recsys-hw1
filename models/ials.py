"""iALS: собственные поочередные решения взвешенных ridge-подзадач на CPU/CUDA."""
import numpy as np
from scipy import sparse
import torch


class ImplicitALS:
    def __init__(self, factors=32, regularization=1.0, alpha=20.0, iterations=12,
                 seed=42, device="cpu", batch_size=256, **kwargs):
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed
        self.device = device
        self.batch_size = batch_size

    def _blocks(self, counts, targets):
        blocks = []
        for start in range(0, counts.shape[0], self.batch_size):
            end = min(start + self.batch_size, counts.shape[0])
            lengths = np.diff(counts.indptr[start:end + 1])
            width = max(1, int(lengths.max()))
            indices = np.zeros((end - start, width), dtype=np.int64)
            delta = np.zeros(indices.shape, dtype=np.float32)
            weighted_target = np.zeros_like(delta)
            for local, row in enumerate(range(start, end)):
                lo, hi = counts.indptr[row:row + 2]
                n = hi - lo
                indices[local, :n] = counts.indices[lo:hi]
                d = self.alpha * np.log1p(counts.data[lo:hi])
                delta[local, :n] = d
                weighted_target[local, :n] = (1 + d) * targets.data[lo:hi]
            blocks.append((start, end, torch.tensor(indices, device=self.device),
                           torch.tensor(delta, device=self.device),
                           torch.tensor(weighted_target, device=self.device)))
        return blocks

    def _update(self, fixed, blocks):
        gram = fixed.T @ fixed
        gram.diagonal().add_(self.regularization)
        result = []
        for start, end, indices, delta, weighted_target in blocks:
            observed = fixed[indices]
            a = gram[None, :, :] + torch.bmm(observed.transpose(1, 2), observed * delta[:, :, None])
            b = (observed * weighted_target[:, :, None]).sum(dim=1)
            result.append(torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1))
        return torch.cat(result)

    def fit(self, binary, counts=None, targets=None, **kwargs):
        if counts is None:
            counts = binary
        if targets is None:
            targets = binary
        counts = sparse.csr_matrix(counts, dtype=np.float32)
        targets = sparse.csr_matrix(targets, dtype=np.float32)
        assert np.array_equal(counts.indptr, targets.indptr)
        assert np.array_equal(counts.indices, targets.indices)
        rng = np.random.default_rng(self.seed)
        q = torch.tensor(rng.normal(0, 0.05, (counts.shape[1], self.factors)), dtype=torch.float32, device=self.device)
        user_blocks = self._blocks(counts, targets)
        item_blocks = self._blocks(counts.T.tocsr(), targets.T.tocsr())
        self.loss_history = []
        with torch.no_grad():
            for _ in range(self.iterations):
                p = self._update(q, user_blocks)
                q = self._update(p, item_blocks)
            self.users = p
            self.items = q
        self.history = binary
        return self

    def score(self, users):
        with torch.no_grad():
            return (self.users[torch.as_tensor(users, device=self.device)] @ self.items.T).cpu().numpy()
