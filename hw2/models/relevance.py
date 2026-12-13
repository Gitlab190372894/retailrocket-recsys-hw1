"""Fit a relevance filter and measure the cost of filtering candidates."""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from models.candidates import PAIR_FEATURES


def fit_relevance(pairs, item_ids, metadata, *, seed, threshold=0.5):
    """Train on independent text-derived labels and score on held-out item pairs."""
    titles, bodies = zip(*(metadata[item_id] for item_id in item_ids))
    articles = [f"{title} {body}" for title, body in zip(titles, bodies)]
    character_vectors = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), min_df=3, max_features=40_000,
        dtype=np.float32,
    ).fit_transform(articles)
    body_vectors = TfidfVectorizer(
        min_df=3, max_features=30_000, dtype=np.float32,
    ).fit_transform(bodies)
    with threadpool_limits(limits=4):
        body_embeddings = normalize(
            TruncatedSVD(n_components=48, random_state=seed).fit_transform(body_vectors)
        )

    left = pairs["anchor"].to_numpy()
    right = pairs["candidate"].to_numpy()
    pair_key = np.minimum(left, right) * len(item_ids) + np.maximum(left, right)
    # Keep both directions of a pair on the same side of the holdout.
    heldout = ((pair_key.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> 61) < 2
    teacher = np.empty(len(pairs), dtype=np.float32)
    body_cosine = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), 4096):
        end = start + 4096
        a, b = left[start:end], right[start:end]
        lexical = np.asarray(character_vectors[a].multiply(character_vectors[b]).sum(axis=1)).ravel()
        semantic = np.einsum("ij,ij->i", body_embeddings[a], body_embeddings[b])
        teacher[start:end] = (lexical + np.maximum(semantic, 0)) / 2
        body_cosine[start:end] = np.asarray(
            body_vectors[a].multiply(body_vectors[b]).sum(axis=1)
        ).ravel()

    cutoff = float(np.quantile(teacher[~heldout], 0.8))
    labels = teacher >= cutoff
    with_body = pairs.assign(body_cosine=body_cosine)
    features = with_body[[*PAIR_FEATURES, "body_cosine"]]
    with threadpool_limits(limits=4):
        model = HistGradientBoostingClassifier(
            max_iter=60, max_leaf_nodes=15, class_weight="balanced", random_state=seed
        ).fit(features.loc[~heldout], labels[~heldout])
        scores = model.predict_proba(features)[:, 1]

    scored = with_body.assign(
        pair_holdout=heldout,
        text_label=labels,
        relevance=scores,
        keep=scores >= threshold,
    )
    return scored, cutoff


def compare_relevance(scored, users, index, *, candidate_limit, anchors_per_user):
    """Compare candidate recall at one budget and one validation cohort."""
    ordered = scored.sort_values(
        ["anchor", "relevance", "candidate"], ascending=[True, False, True]
    )
    by_anchor = {
        int(anchor): list(zip(group["candidate"], group["relevance"], group["keep"]))
        for anchor, group in ordered.groupby("anchor", sort=False)
    }

    user_recalls = []
    user_pool_sizes = []
    outside_targets = 0
    targets_without_anchor = 0
    no_anchor = 0
    no_target = 0
    for parts in users.values():
        history = parts["history"]
        seen = {index[item_id] for item_id in history if item_id in index}
        anchors = [
            index[item_id]
            for item_id, label in history.items()
            if label == 1 and item_id in index
        ][:anchors_per_user]
        validation_positives = [
            item_id for item_id, label in parts["validation"].items() if label == 1
        ]
        targets = {index[item_id] for item_id in validation_positives if item_id in index}
        outside_targets += len(validation_positives) - len(targets)
        if not anchors:
            no_anchor += 1
            targets_without_anchor += len(targets)
            continue
        if not targets:
            no_target += 1
            continue

        before, after = {}, {}
        for anchor in anchors:
            for item, score, keep in by_anchor.get(anchor, ()):
                if item in seen:
                    continue
                before[item] = max(score, before.get(item, 0))
                if keep:
                    after[item] = max(score, after.get(item, 0))
        pools = [
            sorted(scores, key=lambda item: (-scores[item], item))[:candidate_limit]
            for scores in (before, after)
        ]
        user_recalls.append([len(targets.intersection(pool)) / len(targets) for pool in pools])
        user_pool_sizes.append([len(pool) for pool in pools])

    heldout = scored[scored["pair_holdout"]]
    survivors = scored[scored["keep"]]
    pair_survivors = heldout[heldout["keep"]]
    assert len(heldout) and len(user_recalls)
    before_pool, after_pool = np.mean(user_pool_sizes, axis=0)
    before_recall, after_recall = np.mean(user_recalls, axis=0)
    metrics = pd.DataFrame(
        {
            "before": [
                len(heldout), heldout["text_label"].mean(), len(scored) / len(index),
                before_pool, before_recall,
            ],
            "after": [
                len(pair_survivors), pair_survivors["text_label"].mean(),
                len(survivors) / len(index), after_pool, after_recall,
            ],
        },
        index=["pair_count", "relevance_share", "mean_item_list", "mean_user_pool", "recall"],
    )
    counts = {
        "evaluated_users": len(user_recalls),
        "users_without_anchor": no_anchor,
        "users_without_target": no_target,
        "validation_positives_outside_catalog": outside_targets,
        "validation_positives_without_anchor": targets_without_anchor,
    }
    return metrics, counts
