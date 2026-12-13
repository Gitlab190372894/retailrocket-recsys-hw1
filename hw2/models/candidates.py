"""History-only item-to-item candidate retrieval for the Dzen experiment."""

import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from models.data import iter_items, iter_train_ratings
from models.split import split_train_ratings


PAIR_FEATURES = ["title_cosine", "ppr", "log_candidate_popularity"]


def load_candidate_data(data_path, *, seed, user_modulus, catalog_limit):
    """Choose users by stable ID hash and articles by history popularity."""
    def include_user(user_id):
        digest = hashlib.blake2b(f"{seed}:{user_id}".encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") % user_modulus == 0

    users = {}
    likes = Counter()
    rated_catalog = set()
    selected_ratings = 0
    for user_id, ratings in iter_train_ratings(
        data_path / "user_ratings.gz", include_user=include_user
    ):
        parts = split_train_ratings(user_id, ratings, seed=seed)
        users[user_id] = parts
        likes.update(item_id for item_id, label in parts["history"].items() if label == 1)
        rated_catalog.update(ratings)
        selected_ratings += len(ratings)

    item_ids = sorted(likes, key=lambda item_id: (-likes[item_id], item_id))[:catalog_limit]
    wanted = set(item_ids)
    metadata = {
        item_id: (title.strip(), content.strip()[:800])
        for item_id, title, content in iter_items(data_path / "item_meta.gz")
        if item_id in wanted
    }
    item_ids = [item_id for item_id in item_ids if item_id in metadata]
    index = {item_id: idx for idx, item_id in enumerate(item_ids)}
    data_sizes = {
        "sample_users": len(users),
        "sample_ratings": selected_ratings,
        "sample_items": len(rated_catalog),
        "catalog_items": len(index),
        "sample_ratings_in_catalog": sum(
            item_id in index
            for parts in users.values()
            for part in parts.values()
            for item_id in part
        ),
    }
    return users, item_ids, index, metadata, likes, data_sizes


def _top_positive(scores, count):
    indices = np.flatnonzero(scores > 0)
    if len(indices) > count:
        # Ties at the cutoff are resolved by the indexed item order.
        cutoff = np.partition(scores[indices], -count)[-count]
        above = indices[scores[indices] > cutoff]
        tied = indices[scores[indices] == cutoff][:count - len(above)]
        indices = np.concatenate((above, tied))
    return indices[np.lexsort((indices, -scores[indices]))]


def _transition_graph(users, index, *, neighbors):
    row_indices, item_indices = [], []
    for row, parts in enumerate(users.values()):
        visited = [
            index[item_id]
            for item_id, label in parts["history"].items()
            if label == 1 and item_id in index
        ]
        row_indices.extend([row] * len(visited))
        item_indices.extend(visited)
    shape = (len(users), len(index))
    history = sparse.csr_matrix(
        (np.ones(len(item_indices), dtype=np.float32), (row_indices, item_indices)),
        shape=shape,
    )
    cooccurrence = (history.T @ history).tocsr()
    item_frequency = np.sqrt(cooccurrence.diagonal())
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()

    sources, targets, weights = [], [], []
    for anchor in range(len(index)):
        start, stop = cooccurrence.indptr[anchor:anchor + 2]
        candidates = cooccurrence.indices[start:stop]
        counts = cooccurrence.data[start:stop]
        scores = counts / (item_frequency[anchor] * item_frequency[candidates])
        top = _top_positive(scores, neighbors)
        weight = scores[top]
        sources.extend([anchor] * len(top))
        targets.extend(candidates[top])
        weights.extend(weight / weight.sum())
    return sparse.csr_matrix(
        (np.asarray(weights, dtype=np.float32), (sources, targets)),
        shape=(len(index), len(index)),
    )


def build_candidates(
    users, item_ids, index, metadata, likes, *, top_per_source, graph_neighbors,
    ppr_steps, restart=0.25, batch_size=128,
):
    """Union of title TF-IDF and truncated Personalized PageRank neighbors."""
    titles = [metadata[item_id][0] for item_id in item_ids]
    text = TfidfVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.float32).fit_transform(titles)
    transition = _transition_graph(users, index, neighbors=graph_neighbors).T.tocsr()
    log_popularity = np.log1p([likes[item_id] for item_id in item_ids])

    batches = []
    for start in range(0, len(index), batch_size):
        stop = min(start + batch_size, len(index))
        anchors = np.arange(start, stop)
        columns = np.arange(len(anchors))
        similarity = (text[anchors] @ text.T).toarray()

        # At each step, the walker returns to its own anchor with probability restart.
        walk = np.zeros((len(index), len(anchors)), dtype=np.float32)
        walk[anchors, columns] = 1
        for _ in range(ppr_steps):
            walk = (1 - restart) * (transition @ walk)
            walk[anchors, columns] += restart
        similarity[columns, anchors] = 0
        walk[anchors, columns] = 0

        for local, anchor in enumerate(anchors):
            from_text = _top_positive(similarity[local], top_per_source)
            from_graph = _top_positive(walk[:, local], top_per_source)
            candidates = np.union1d(from_text, from_graph)
            if not len(candidates):
                continue
            batches.append(
                pd.DataFrame(
                    {
                        "anchor": anchor,
                        "candidate": candidates,
                        "from_title": np.isin(candidates, from_text),
                        "from_graph": np.isin(candidates, from_graph),
                        "title_cosine": similarity[local, candidates],
                        "ppr": walk[candidates, local],
                        "log_candidate_popularity": log_popularity[candidates],
                    }
                )
            )
    return pd.concat(batches, ignore_index=True)
