"""Read the original Dzen gzip CSV files without loading them into memory."""

import ast
import csv
import gzip
import json
from collections.abc import Callable, Collection
from pathlib import Path


# The source contains article bodies larger than the csv default of 128 KiB.
csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))


def _read_rating_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _parse_ratings(raw: str) -> dict[str, int]:
    # Dzen stores numeric IDs as single-quoted strings. JSON decoding is
    # substantially faster on the full file than parsing a Python AST.
    try:
        return json.loads(raw.replace("'", '"'))
    except json.JSONDecodeError:
        return ast.literal_eval(raw)


def iter_train_ratings(path: Path, *, include_user: Callable[[str], bool] | None = None):
    """Yield training ratings without decoding test labels."""
    for row in _read_rating_rows(path):
        user_id = row["userId"]
        if include_user is None or include_user(user_id):
            yield user_id, _parse_ratings(row["trainRatings"])


def iter_ratings(path: Path):
    """Yield user IDs and both ratings dictionaries."""
    for row in _read_rating_rows(path):
        yield (
            row["userId"],
            _parse_ratings(row["trainRatings"]),
            _parse_ratings(row["testRatings"]),
        )


def iter_test_ratings(path: Path, user_ids: Collection[str]):
    """Read the untouched test labels of selected users for final evaluation."""
    for row in _read_rating_rows(path):
        user_id = row["userId"]
        if user_id in user_ids:
            yield user_id, _parse_ratings(row["testRatings"])


def iter_items(path: Path):
    """Yield item IDs and the two text fields."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row["itemId"], row["title"], row["content"]
