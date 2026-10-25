"""Steam Australian libraries: deterministic holdout and train-only selection."""
import ast
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import shutil
import urllib.request
import numpy as np
import pandas as pd
from scipy import sparse

SOURCE = 'https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam_data'
BASE = 'https://mcauleylab.ucsd.edu/public_datasets/data/steam/'
FILES = ['australian_users_items.json.gz', 'steam_games.json.gz']
SHA256 = {
    'australian_users_items.json.gz': '0b329f79ddf450aba0aad923c8cb6d1affac0c98efaf70242d22fd10987a8d99',
    'steam_games.json.gz': '20aaed0cbbb35a8a7e481b6941c18ad515c5808b5cf32767c163bcb36e3c7e0a',
}

def download(root='data/steam'):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in FILES:
        dst = root / name
        if not dst.exists():
            tmp = root / (name + '.download')
            print(f'Downloading {name}', flush=True)
            with urllib.request.urlopen(BASE + name, timeout=120) as src, tmp.open('wb') as out:
                shutil.copyfileobj(src, out)
            with gzip.open(tmp, 'rb') as stream:
                while stream.read(1024 * 1024):
                    pass
            tmp.replace(dst)
        with dst.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != SHA256[name]:
            raise ValueError(f'Source version/hash mismatch: {name}. Remove corrupt cache or review upstream changes.')
        manifest[name] = dict(bytes=dst.stat().st_size, sha256=digest, url=BASE + name)
    return manifest

def records(path):
    # Source uses Python literals, not strict JSON. Never use eval.
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield ast.literal_eval(line)

@lru_cache(maxsize=2)
def prepare(root='data/steam', max_items=3000, max_users=6000):
    path = Path(root) / FILES[0]
    cache = Path(root) / 'parsed_libraries.pkl'
    if cache.exists() and cache.stat().st_mtime_ns > path.stat().st_mtime_ns:
        raw, source_stats = pd.read_pickle(cache)
    else:
        rows, source_users = [], 0
        for user in records(path):
            source_users += 1
            rows.extend((user['user_id'], int(item['item_id']), item['playtime_forever']) for item in user['items'])
        raw = pd.DataFrame(rows, columns=['user_id', 'item_id', 'minutes'])
        source_stats = dict(source_user_records=source_users)
        pd.to_pickle((raw, source_stats), cache)
    stats = dict(source_stats, raw_rows=len(raw), raw_users=raw.user_id.nunique(),
                 raw_items=raw.item_id.nunique(), missing=raw.isna().sum().to_dict())
    clean = raw.dropna().drop_duplicates(['user_id', 'item_id'], keep='first')
    stats['duplicate_pairs_removed'] = len(raw.dropna()) - len(clean)
    stats['zero_playtime_pairs_removed'] = int((clean.minutes <= 0).sum())
    clean = clean[clean.minutes > 0].copy()
    # Sampling uses IDs only, never held-out item identities or playtime.
    users = sorted(clean.user_id.unique(), key=lambda x: hashlib.sha256(('42:' + x).encode()).digest())[:max_users]
    clean = clean[clean.user_id.isin(users)].sort_values(['user_id', 'item_id']).copy()
    # No interaction timestamps. Split BEFORE all activity/catalog filtering.
    rng = np.random.default_rng(42)
    clean['split'] = rng.choice(['train', 'validation', 'test'], len(clean), p=[.8, .1, .1])
    past = clean[clean.split == 'train']
    counts = past.groupby('item_id').size().rename('count').reset_index()
    catalog = counts.sort_values(['count', 'item_id'], ascending=[False, True]).head(max_items).item_id
    past = past[past.item_id.isin(catalog)]
    activity = past.groupby('user_id').size()
    users = np.sort(activity[activity >= 5].index.to_numpy())
    past = past[past.user_id.isin(users)]
    items = np.sort(past.item_id.unique())
    selected = clean[clean.user_id.isin(users) & clean.item_id.isin(items)].copy()
    selected['u'] = pd.Index(users).get_indexer(selected.user_id)
    selected['i'] = pd.Index(items).get_indexer(selected.item_id)
    parts = {name: selected[selected.split == name].copy() for name in ['train', 'validation', 'test']}
    stats.update(rows=len(selected), users=len(users), items=len(items), unique_pairs=len(selected),
        train_rows=len(parts['train']), validation_rows=len(parts['validation']), test_rows=len(parts['test']),
        selection=f'SHA256(seed:user_id) first {max_users} users; independent pair split 80/10/10 seed=42; train-only top-{max_items} items; >=5 train games',
        sparsity=1-len(selected)/(len(users)*len(items)))
    for name in ['validation', 'test']:
        window = clean[clean.split == name]
        stats[name+'_unknown_user_rows'] = int((~window.user_id.isin(users)).sum())
        stats[name+'_outside_catalog_rows'] = int((~window.item_id.isin(items)).sum())
    assert 100_000 <= len(selected) <= 2_000_000
    assert len(users) >= 1000 and len(items) >= 1000
    return dict(events=selected, **parts, user_ids=users, item_ids=items, shape=(len(users), len(items)), stats=stats)

def interaction_matrices(frame, shape, playtime_scale=600):
    pairs = frame.groupby(['u','i']).minutes.sum()
    u, i = (pairs.index.get_level_values(k).to_numpy() for k in ['u','i'])
    binary = sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32), (u,i)), shape=shape)
    # Constant confidence in BOTH variants isolates the target effect.
    counts = binary.copy()
    target = .2 + .8 * (-np.expm1(-pairs.to_numpy(dtype=float)/playtime_scale))
    custom = sparse.csr_matrix((target.astype(np.float32), (u,i)), shape=shape)
    return binary, counts, custom

def relevance(future, known, shape):
    matrix = sparse.csr_matrix((np.ones(len(future)), (future.u,future.i)), shape=shape)
    matrix.data[:] = 1
    seen, _, _ = interaction_matrices(known, shape)
    matrix = matrix - matrix.multiply(seen)
    matrix.eliminate_zeros()
    return np.flatnonzero(matrix.getnnz(axis=1)>0), matrix, seen

def metadata(item_ids, root='data/steam'):
    games = {}
    for game in records(Path(root)/FILES[1]):
        if str(game.get('id','')).isdigit():
            games[int(game['id'])] = game
    categories, developers, titles = [], [], []
    for item in item_ids:
        game = games.get(int(item), {})
        # Content only: no reviews, sentiment, popularity or held-out playtime.
        categories.append((game.get('genres') or ['UNKNOWN'])[0])
        developers.append(game.get('developer') or 'UNKNOWN')
        titles.append(game.get('title') or game.get('app_name') or str(item))
    cat_codes, cats = pd.factorize(np.array(categories), sort=True)
    dev_codes, devs = pd.factorize(np.array(developers), sort=True)
    return dict(category=cat_codes.astype(np.int64), parent=dev_codes.astype(np.int64),
        n_categories=len(cats), n_parents=len(devs), missing_categories=categories.count('UNKNOWN'),
        missing_developers=developers.count('UNKNOWN'), category_labels=list(cats), parent_labels=list(devs), titles=titles,
        snapshot_limitation='Static metadata snapshot; historical availability cannot be verified. Offline reconstruction only.')

def json_default(value):
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)

def save_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=json_default),encoding='utf-8')
