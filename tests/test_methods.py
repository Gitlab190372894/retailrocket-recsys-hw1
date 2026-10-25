"""Проверки формул и инвариантов протокола, без готовых рекомендательных моделей."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from models.item_knn import ItemKNN
from models.ease import EASE
from models.ials import ImplicitALS
from models.fm import _FM
from recsys.data import interaction_matrices, relevance, metadata
from recsys.evaluation import ranking_metrics, evaluate


class MathematicalChecks(unittest.TestCase):
    def setUp(self):
        self.x = sparse.csr_matrix(np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32))

    def test_cosine_and_self_exclusion(self):
        model = ItemKNN(neighbors=2, shrink=0).fit(self.x)
        expected = np.full((3, 3), .5, dtype=np.float32)
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(model.weights, expected)
        np.testing.assert_allclose(model.score([0]), [[.5, .5, 1]])

    def test_ease_constrained_ridge_optimum(self):
        model = EASE(regularization=2).fit(self.x)
        gram = (self.x.T @ self.x).toarray()
        np.testing.assert_array_equal(np.diag(model.weights), 0)
        # Градиент по каждому свободному (внедиагональному) элементу равен нулю.
        gradient = (gram + 2 * np.eye(3)) @ model.weights - gram
        np.fill_diagonal(gradient, 0)
        np.testing.assert_allclose(gradient, 0, atol=1e-6)

    def test_als_update_matches_full_weighted_ridge(self):
        counts = self.x.copy()
        counts.data[:] = np.arange(1, counts.nnz + 1)
        target = self.x.copy()
        target.data[:] = np.linspace(.2, 1, target.nnz)
        model = ImplicitALS(factors=2, regularization=.7, alpha=3, batch_size=2)
        fixed = torch.tensor([[.1, .8], [.3, -.2], [.9, .4]])
        actual = model._update(fixed, model._blocks(counts, target)).numpy()
        q = fixed.numpy()
        expected = []
        for row in range(3):
            c = 1 + 3 * np.log1p(counts[row].toarray().ravel())
            y = target[row].toarray().ravel()
            expected.append(np.linalg.solve(q.T @ (c[:, None] * q) + .7 * np.eye(2), q.T @ (c * y)))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_fm_fast_formula_matches_explicit_pairs(self):
        torch.manual_seed(42)
        net = _FM(8, 3)
        features = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
        actual = net(features)
        expected = net.bias + net.linear(features).sum(dim=(1, 2))
        for j in range(4):
            for k in range(j + 1, 4):
                expected = expected + (net.factors(features[:, j]) * net.factors(features[:, k])).sum(dim=1)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(net.factors.weight.grad).all())

    def test_graded_target_changes_target_not_counts(self):
        frame = pd.DataFrame({'u':[0,0,0], 'i':[0,1,2], 'minutes':[1,120,10000]})
        binary, counts, custom = interaction_matrices(frame, (1,3))
        np.testing.assert_array_equal(binary.toarray(), [[1,1,1]])
        np.testing.assert_array_equal(counts.toarray(), binary.toarray())
        expected = .2+.8*(1-np.exp(-np.array([1,120,10000])/600))
        np.testing.assert_allclose(custom.toarray()[0], expected, rtol=1e-6)
        self.assertTrue(np.all(np.diff(custom.data)>0))
        _, counts2, target2 = interaction_matrices(frame, (1,3), playtime_scale=120)
        np.testing.assert_array_equal(counts.toarray(), counts2.toarray())
        self.assertGreater(target2[0,0], custom[0,0])

    def test_future_repeats_and_known_items_removed(self):
        known = pd.DataFrame({"u": [0], "i": [0], "minutes": [1]})
        future = pd.DataFrame({"u": [0, 0, 0], "i": [0, 1, 1]})
        users, truth, seen = relevance(future, known, (1, 3))
        np.testing.assert_array_equal(users, [0])
        np.testing.assert_array_equal(truth.toarray(), [[0, 1, 0]])
        self.assertEqual(seen[0, 0], 1)

    def test_metrics_hand_calculated(self):
        truth = sparse.csr_matrix(([1, 1], ([0, 0], [0, 2])), shape=(1, 12))
        ranking = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        means, _ = ranking_metrics(ranking, [0], truth)
        self.assertEqual(means['Recall@10'], 1)
        self.assertAlmostEqual(means['NDCG@10'], 1.5 / (1 + 1 / np.log2(3)))
        self.assertEqual(means['Precision@10'], .2)

    def test_ranker_masks_seen_and_breaks_ties_by_id(self):
        class Constant:
            def score(self, users):
                return np.ones((len(users), 12))
        truth = sparse.csr_matrix(([1], ([0], [11])), shape=(1, 12))
        seen = sparse.csr_matrix(([1], ([0], [0])), shape=(1, 12))
        _, _, ranking = evaluate(Constant(), np.array([0]), truth, seen)
        np.testing.assert_array_equal(ranking, [np.arange(1, 11)])

    def test_metadata_content_and_unknown_handling(self):
        import gzip
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'steam_games.json.gz'
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                stream.write(repr({'id':'1','genres':['Action','Indie'],'developer':'A','title':'Game'})+'\n')
                stream.write(repr({'id':'2','genres':[]})+'\n')
            result=metadata(np.array([1,2,3]),root=folder)
            labels=np.array(result['category_labels'])[result['category']]
            np.testing.assert_array_equal(labels,['Action','UNKNOWN','UNKNOWN'])
            self.assertEqual(result['missing_categories'],2)
            self.assertEqual(result['titles'],['Game','2','3'])


if __name__ == '__main__':
    unittest.main()
