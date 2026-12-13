"""Merge i2i lists and evaluate the frozen system against final test labels."""

from collections import Counter

import numpy as np
import pandas as pd


METHODS = ("popularity", "relevance", "attractiveness")


def build_top_lists(pairs, *, score):
    ordered = pairs.sort_values(
        ["anchor", score, "candidate"], ascending=[True, False, True]
    )
    return {
        int(anchor): group["candidate"].tolist()
        for anchor, group in ordered.groupby("anchor", sort=False)
    }


def merge_i2i(anchors, lists, seen, *, k, rank_constant=10):
    """Combine the ranks of the same candidate across several i2i lists."""
    scores = Counter()
    for anchor in anchors:
        for rank, candidate in enumerate(lists.get(anchor, ()), start=1):
            if candidate not in seen:
                scores[candidate] += 1 / (rank_constant + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:k]


def build_recommendations(pairs, users, item_ids, item_index, history_likes, *, k=10):
    """Freeze three recommendation lists per user before opening the test labels."""
    i2i_lists = {
        method: build_top_lists(pairs, score=method)
        for method in ("relevance", "attractiveness")
    }
    popular = sorted(
        range(len(item_ids)), key=lambda idx: (-history_likes[item_ids[idx]], idx)
    )

    recommendations = {}
    seen_by_user = {}
    anchor_count = {}
    for user_id, parts in users.items():
        history = parts["history"]
        anchors = [
            item_index[item]
            for item, label in history.items()
            if label == 1 and item in item_index
        ][:5]
        seen = {
            item_index[item]
            for part in parts.values()
            for item in part
            if item in item_index
        }
        anchor_count[user_id] = len(anchors)
        seen_by_user[user_id] = seen
        popular_items = []
        for candidate in popular:
            if candidate not in seen:
                popular_items.append(candidate)
                if len(popular_items) == k:
                    break
        recommendations[user_id] = {
            "popularity": popular_items,
            **{
                method: merge_i2i(anchors, lists, seen, k=k)
                for method, lists in i2i_lists.items()
            },
        }
    return recommendations, seen_by_user, anchor_count


def evaluate_test(
    test_ratings, recommendations, seen_by_user, anchor_count, item_index, *, k=10,
):
    """Use one full eligible target set and one cohort across all three methods."""
    discounts = 1 / np.log2(np.arange(2, k + 2))
    counts = Counter(
        users_with_test=0, users_without_target=0, evaluated_users=0,
        evaluated_without_anchors=0, positive_outside_catalog=0,
        positive_already_seen=0, eligible_positive=0,
    )
    records = []
    for user_id, ratings in test_ratings:
        counts["users_with_test"] += 1
        seen = seen_by_user[user_id]
        targets = set()
        for item, label in ratings.items():
            if label != 1:
                continue
            index = item_index.get(item)
            if index is None:
                counts["positive_outside_catalog"] += 1
            elif index in seen:
                counts["positive_already_seen"] += 1
            else:
                targets.add(index)
        if not targets:
            counts["users_without_target"] += 1
            continue

        counts["eligible_positive"] += len(targets)
        counts["evaluated_users"] += 1
        counts["evaluated_without_anchors"] += anchor_count[user_id] == 0
        ideal = discounts[:min(k, len(targets))].sum()
        for method in METHODS:
            ranked = recommendations[user_id][method][:k]
            hits = np.fromiter((item in targets for item in ranked), dtype=int)
            records.append({
                "user": user_id, "method": method,
                "NDCG@10": float(hits @ discounts[:len(hits)] / ideal),
                "Recall@10": float(hits.sum() / len(targets)),
                "mean_length": len(ranked),
            })

    if counts["users_with_test"] != len(recommendations):
        raise ValueError("The test file does not match the selected user cohort.")
    if not records:
        raise ValueError("No test users have eligible positive targets.")
    per_user = pd.DataFrame.from_records(records)
    summary = per_user.groupby("method")[["NDCG@10", "Recall@10", "mean_length"]].mean()
    return summary.reindex(METHODS), counts
