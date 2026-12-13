"""Reproducible, per-user splits of the original train ratings."""

import hashlib
import random


PARTITIONS = ("history", "train", "validation")


def split_train_ratings(
    user_id: str, ratings: dict[str, int], *, seed: int
) -> dict[str, dict[str, int]]:
    """Split each label group into roughly 60%, 20%, and 20% partitions."""
    digest = hashlib.blake2b(f"{seed}\0{user_id}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    items_by_rating = {0: [], 1: []}
    for item_id, rating in ratings.items():
        items_by_rating[rating].append(item_id)

    partitions: dict[str, dict[str, int]] = {name: {} for name in PARTITIONS}
    for rating, items in items_by_rating.items():
        items.sort()
        rng.shuffle(items)
        size = len(items)

        # Keep a historical example first, then make training and validation
        # available when the label has enough observations.
        holdout_size = max(1, (size + 2) // 5)
        train_size = holdout_size if size >= 2 else 0
        validation_size = holdout_size if size >= 3 else 0
        history_end = size - train_size - validation_size
        train_end = history_end + train_size

        partitions["history"].update(dict.fromkeys(items[:history_end], rating))
        partitions["train"].update(dict.fromkeys(items[history_end:train_end], rating))
        partitions["validation"].update(dict.fromkeys(items[train_end:], rating))

    return partitions
