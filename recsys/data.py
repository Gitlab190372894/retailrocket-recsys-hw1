"""Retailrocket: воспроизводимая загрузка, train-only отбор, временные срезы."""
from pathlib import Path
import hashlib
import json
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

SOURCE = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"
FILES = {"events.csv": 94237913, "category_tree.csv": 14454,
         "item_properties_part1.csv": 484315749, "item_properties_part2.csv": 408929907}
TRAIN_END = int(pd.Timestamp("2015-08-01", tz="UTC").timestamp() * 1000)
VAL_END = int(pd.Timestamp("2015-08-25", tz="UTC").timestamp() * 1000)


def download(root="data/raw"):
    """Публичный Kaggle API; секреты и Kaggle SDK не нужны. Архив не распаковываем целиком."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        dst = root / name
        if dst.exists() and dst.stat().st_size == size:
            continue
        tmp = root / (name + ".download")
        url = f"https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset/{name}"
        print(f"Загрузка {name}...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as output:
            shutil.copyfileobj(response, output)
        if zipfile.is_zipfile(tmp):
            with zipfile.ZipFile(tmp) as archive, archive.open(name) as source, dst.open("wb") as output:
                shutil.copyfileobj(source, output)
            tmp.unlink()
        else:
            tmp.replace(dst)
        if dst.stat().st_size != size:
            raise ValueError(f"Размер {name} отличается от версии 2: проверьте источник")
    manifest = {}
    for name in FILES:
        h = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        manifest[name] = {"bytes": (root / name).stat().st_size, "sha256": h.hexdigest()}
    return manifest


def prepare(root="data/raw", max_items=5000):
    raw = pd.read_csv(Path(root) / "events.csv")
    stats = {"raw_rows": len(raw), "raw_users": raw.visitorid.nunique(),
             "raw_items": raw.itemid.nunique(), "missing": raw.isna().sum().to_dict(),
             "events_raw": raw.event.value_counts().to_dict()}
    clean = raw.drop_duplicates().copy()
    stats["duplicates_removed"] = len(raw) - len(clean)
    required = ["timestamp", "visitorid", "event", "itemid"]
    clean = clean.dropna(subset=required)
    clean = clean[clean.event.isin(["view", "addtocart", "transaction"])].copy()
    # Все правила отбора смотрят только на прошлое, до TRAIN_END.
    past = clean[clean.timestamp < TRAIN_END]
    activity = past.groupby("visitorid").size()
    safe_users = activity[activity <= 1000].index
    past = past[past.visitorid.isin(safe_users)]
    counts = past.groupby("itemid").size().rename("count").reset_index()
    catalog = counts.sort_values(["count", "itemid"], ascending=[False, True]).head(max_items).itemid
    past = past[past.itemid.isin(catalog)]
    user_counts = past.groupby("visitorid").itemid.nunique()
    users = np.sort(user_counts[user_counts >= 2].index.to_numpy())
    past = past[past.visitorid.isin(users)]
    items = np.sort(past.itemid.unique())
    selected = clean[clean.visitorid.isin(users) & clean.itemid.isin(items)].copy()
    selected["u"] = pd.Index(users).get_indexer(selected.visitorid)
    selected["i"] = pd.Index(items).get_indexer(selected.itemid)
    selected = selected.sort_values(["timestamp", "visitorid", "itemid", "event"], kind="stable").reset_index(drop=True)
    assert 100_000 <= len(selected) <= 2_000_000
    assert len(users) >= 1000 and len(items) >= 1000
    train = selected[selected.timestamp < TRAIN_END].copy()
    val = selected[(selected.timestamp >= TRAIN_END) & (selected.timestamp < VAL_END)].copy()
    test = selected[selected.timestamp >= VAL_END].copy()
    stats.update({"rows": len(selected), "users": len(users), "items": len(items),
                  "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
                  "unique_pairs": selected[["u", "i"]].drop_duplicates().shape[0],
                  "events_selected": selected.event.value_counts().to_dict(),
                  "train_end": TRAIN_END, "validation_end": VAL_END,
                  "selection": "train-only top-5000 items; users >=2 distinct retained items; <=1000 train events"})
    stats["sparsity"] = 1 - stats["unique_pairs"] / (len(users) * len(items))
    # Отдельно считаем исключения во внешних будущих окнах, без маскировки cold-start.
    for name, lo, hi in [("validation", TRAIN_END, VAL_END), ("test", VAL_END, np.iinfo(np.int64).max)]:
        window = clean[(clean.timestamp >= lo) & (clean.timestamp < hi)]
        stats[name + "_raw_future_rows"] = len(window)
        stats[name + "_unknown_user_rows"] = int((~window.visitorid.isin(users)).sum())
        stats[name + "_outside_catalog_rows"] = int((~window.itemid.isin(items)).sum())
    return {"events": selected, "train": train, "validation": val, "test": test,
            "user_ids": users, "item_ids": items, "shape": (len(users), len(items)), "stats": stats}


def interaction_matrices(frame, shape, view_ceiling=0.5):
    """Одинаковая count/confidence для базового и авторского ALS; меняется target."""
    grouped = frame.groupby(["u", "i", "event"]).size().unstack(fill_value=0)
    for event in ["view", "addtocart", "transaction"]:
        if event not in grouped:
            grouped[event] = 0
    u = grouped.index.get_level_values("u").to_numpy()
    i = grouped.index.get_level_values("i").to_numpy()
    n = grouped.sum(axis=1).to_numpy(dtype=np.float32)
    views = grouped["view"].to_numpy()
    # Повторные просмотры: плавное насыщение, корзина и покупка меняют целевой уровень.
    target = 0.2 + (view_ceiling - 0.2) * (1 - np.exp(-views / 3.0))
    target = np.where(grouped.addtocart.to_numpy() > 0, 0.7, target)
    target = np.where(grouped.transaction.to_numpy() > 0, 1.0, target)
    count = sparse.csr_matrix((n, (u, i)), shape=shape, dtype=np.float32)
    binary = count.copy()
    binary.data[:] = 1
    custom = sparse.csr_matrix((target.astype(np.float32), (u, i)), shape=shape)
    assert np.array_equal(count.indices, custom.indices)
    return binary, count, custom


def relevance(future, known, shape):
    """Уникальные будущие пары, которых нет в известной истории; любые три типа событий."""
    future_matrix = sparse.csr_matrix((np.ones(len(future)), (future.u, future.i)), shape=shape)
    future_matrix.data[:] = 1
    seen, _, _ = interaction_matrices(known, shape)
    future_matrix = future_matrix - future_matrix.multiply(seen)
    future_matrix.eliminate_zeros()
    users = np.flatnonzero(future_matrix.getnnz(axis=1) > 0)
    return users, future_matrix, seen


def metadata(item_ids, cutoff, root="data/raw"):
    """Последнее известное значение категории строго до cutoff (никаких будущих снимков)."""
    pieces = []
    for filename in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        for chunk in pd.read_csv(Path(root) / filename, dtype={"property": "str", "value": "str"}, chunksize=500_000):
            chunk = chunk[(chunk.property == "categoryid") & (chunk.timestamp < cutoff)
                          & chunk.itemid.isin(item_ids)]
            if len(chunk):
                pieces.append(chunk)
    if pieces:
        snapshots = pd.concat(pieces).sort_values(["timestamp", "value"], kind="stable")
        snapshots = snapshots.drop_duplicates("itemid", keep="last").set_index("itemid")
        categories = snapshots.value.reindex(item_ids).fillna("UNKNOWN").astype(str)
    else:
        categories = pd.Series("UNKNOWN", index=item_ids)
    tree = pd.read_csv(Path(root) / "category_tree.csv")
    parents = {str(int(row.categoryid)): str(int(row.parentid)) if pd.notna(row.parentid) else "ROOT"
               for row in tree.itertuples()}
    parent_values = categories.map(parents).fillna("UNKNOWN")
    cat_codes, cat_labels = pd.factorize(categories, sort=True)
    parent_codes, parent_labels = pd.factorize(parent_values, sort=True)
    return {"category": cat_codes.astype(np.int64), "parent": parent_codes.astype(np.int64),
            "n_categories": len(cat_labels), "n_parents": len(parent_labels),
            "missing_categories": int((categories == "UNKNOWN").sum()),
            "category_labels": list(map(str, cat_labels)), "parent_labels": list(map(str, parent_labels)),
            "cutoff": cutoff}


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
