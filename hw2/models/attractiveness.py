"""Learn to sort relevant Dzen candidates using observed user preferences."""

from collections import Counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy import sparse

from models.candidates import PAIR_FEATURES


RANK_FEATURES = [
    *PAIR_FEATURES, "body_cosine", "relevance", "history_like_rate",
    "anchor_history_like_rate", "anchor_history_observations",
]


def attractiveness_features(scored, users, item_index):
    """Estimate item and directed pair preference rates from Train history."""
    filtered = scored.loc[scored["keep"]].reset_index(drop=True)
    items, user_rows, ratings = [], [], []
    for user_row, parts in enumerate(users.values()):
        for item, rating in parts["history"].items():
            if item in item_index:
                items.append(item_index[item])
                user_rows.append(user_row)
                ratings.append(rating)

    shape = (len(item_index), len(users))
    coordinates = (items, user_rows)
    known = sparse.csr_matrix((np.ones(len(ratings), dtype=np.int32), coordinates), shape=shape)
    positive = sparse.csr_matrix((np.asarray(ratings, dtype=np.int32), coordinates), shape=shape)
    positive.eliminate_zeros()

    like_counts = np.asarray(positive.sum(axis=1)).ravel()
    rating_counts = np.asarray(known.sum(axis=1)).ravel()
    item_prior = (like_counts + 1) / (rating_counts + 2)

    anchors = filtered["anchor"].to_numpy()
    candidates = filtered["candidate"].to_numpy()
    paired_likes = np.empty(len(filtered), dtype=np.int32)
    paired_observations = np.empty(len(filtered), dtype=np.int32)
    for start in range(0, len(filtered), 2048):
        stop = start + 2048
        anchor_likes = positive[anchors[start:stop]]
        target_ids = candidates[start:stop]
        paired_likes[start:stop] = np.asarray(
            anchor_likes.multiply(positive[target_ids]).sum(axis=1)
        ).ravel()
        paired_observations[start:stop] = np.asarray(
            anchor_likes.multiply(known[target_ids]).sum(axis=1)
        ).ravel()

    prior = item_prior[candidates]
    prior_weight = 10
    conditional_rate = (paired_likes + prior_weight * prior) / (
        paired_observations + prior_weight
    )
    return filtered.assign(
        history_like_rate=prior,
        anchor_history_like_rate=conditional_rate,
        anchor_history_observations=np.log1p(paired_observations),
    )


def build_ranking_groups(pairs, users, item_index, *, partition, anchors_per_user):
    """Keep groups with an observed 0 and 1 among the same filtered candidates."""
    if partition not in {"train", "validation"}:
        raise ValueError("Attractiveness groups use Train examples or Validation.")
    by_anchor = {
        int(anchor): list(zip(group.index, group["candidate"]))
        for anchor, group in pairs.groupby("anchor", sort=False)
    }

    pair_rows, labels, group_ids = [], [], []
    counts = Counter(groups_considered=0, groups_empty=0, groups_single_label=0, groups_ranked=0)
    for parts in users.values():
        anchors = [
            item_index[item]
            for item, rating in parts["history"].items()
            if rating == 1 and item in item_index
        ][:anchors_per_user]
        observed = {
            item_index[item]: rating
            for item, rating in parts[partition].items()
            if item in item_index
        }
        for anchor in anchors:
            counts["groups_considered"] += 1
            rows = [
                (pair_row, observed[candidate])
                for pair_row, candidate in by_anchor.get(anchor, ())
                if candidate in observed
            ]
            if not rows:
                counts["groups_empty"] += 1
                continue
            if {rating for _, rating in rows} != {0, 1}:
                counts["groups_single_label"] += 1
                continue
            pair_rows.extend(pair_row for pair_row, _ in rows)
            labels.extend(rating for _, rating in rows)
            group_ids.extend([counts["groups_ranked"]] * len(rows))
            counts["groups_ranked"] += 1

    groups = pairs.loc[pair_rows].reset_index(drop=True).assign(group=group_ids, label=labels)
    counts["candidates_with_ratings"] = len(groups)
    return groups, counts


def fit_attractiveness(train_groups, *, seed):
    if train_groups.empty:
        raise ValueError("No training groups contain both ratings.")
    pool = Pool(
        train_groups[RANK_FEATURES],
        label=train_groups["label"],
        group_id=train_groups["group"],
    )
    return CatBoostRanker(
        loss_function="PairLogit", iterations=160, depth=4, learning_rate=0.07,
        random_seed=seed, thread_count=4, allow_writing_files=False, verbose=False,
    ).fit(pool)


def compare_attractiveness(ranked_groups, *, k=10):
    """Compare two orders for each fixed group using the same real ratings."""
    discounts = 1 / np.log2(np.arange(2, k + 2))
    measurements = []
    for group_id, group in ranked_groups.groupby("group", sort=False):
        labels = group["label"].to_numpy()
        item_ids = group["candidate"].to_numpy()
        ideal = discounts[:min(k, int(labels.sum()))].sum()
        scores = []
        for field in ("relevance", "attractiveness"):
            order = np.lexsort((item_ids, -group[field].to_numpy()))[:k]
            scores.append(float(labels[order] @ discounts[:len(order)] / ideal))
        measurements.append((group_id, *scores))
    return pd.DataFrame(
        measurements, columns=["group", "relevance_ndcg", "attractiveness_ndcg"]
    ).set_index("group")
