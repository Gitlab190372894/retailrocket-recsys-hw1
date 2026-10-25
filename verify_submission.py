"""Проверить фактические артефакты сдачи после полного выполнения ноутбука."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import nbformat

from recsys.data import prepare, relevance, save_json, SHA256
from run_experiments import GRIDS


def verify():
    required = ['README.md', 'experiments.ipynb', 'experiments.html', 'requirements.txt', '.gitignore',
                'models/item_knn.py', 'models/ials.py', 'models/ease.py', 'models/fm.py', 'models/custom_als.py']
    assert all(Path(p).is_file() for p in required)
    nb = nbformat.read('experiments.ipynb', as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in code_cells)
    errors = [o for c in code_cells for o in c.outputs if o.output_type == 'error']
    assert not errors, errors
    assert len([o for c in code_cells for o in c.outputs if 'image/png' in o.get('data', {})]) >= 2
    assert any('from run_experiments import main' in c.source and 'main()' in c.source for c in code_cells)
    assert Path('experiments.html').stat().st_size > 100_000
    validation = pd.read_csv('results/validation.csv')
    final = pd.read_csv('results/test.csv').set_index('model')
    best = json.loads(Path('results/best_params.json').read_text(encoding='utf-8'))
    protocol = json.loads(Path('results/protocol.json').read_text(encoding='utf-8'))
    environment = json.loads(Path('results/environment.json').read_text(encoding='utf-8'))
    assert len(validation) == sum(map(len, GRIDS.values()))
    assert set(GRIDS).issubset(final.index)
    assert set(final.index) == set(best)
    assert final.evaluated_users.nunique() == 1
    assert np.isfinite(final.select_dtypes(include='number').to_numpy()).all()
    for metric in ['NDCG@10', 'Recall@10', 'Precision@10', 'HitRate@10', 'Coverage@10']:
        assert final[metric].between(0, 1).all()
    for model, grid in GRIDS.items():
        trials = validation[validation.model == model]
        assert len(trials) == len(grid)
        winner = trials.sort_values('trial', kind='stable').loc[lambda x: x['NDCG@10'] == x['NDCG@10'].max()].iloc[0]
        assert best[model] == json.loads(winner.params)
        assert all(json.loads(trials.iloc[i].params) == grid[i] for i in range(len(grid)))
    assert {k:v for k,v in best['PlaytimeALS_matched'].items() if k != 'playtime_scale'} == best['iALS']
    assert {k:v for k,v in best['FM_ID_only'].items() if k != 'use_metadata'} == best['FM']
    assert best['FM_ID_only']['use_metadata'] is False
    data = prepare()
    split_pairs = [set(zip(data[stage].u, data[stage].i)) for stage in ['train', 'validation', 'test']]
    assert not (split_pairs[0] & split_pairs[1] or split_pairs[0] & split_pairs[2] or split_pairs[1] & split_pairs[2])
    assert set(data['train'].i) == set(range(data['shape'][1]))
    assert data['train'].groupby('u').size().min() >= 5
    assert 100_000 <= data['stats']['rows'] <= 2_000_000
    assert min(data['shape']) >= 1000
    known = pd.concat([data['train'],data['validation']], ignore_index=True)
    users, truth, seen = relevance(data['test'], known, data['shape'])
    assert len(users) == protocol['test_users'] == final.evaluated_users.iloc[0]
    arrays = np.load('results/per_user_metrics.npz')
    np.testing.assert_array_equal(arrays['users'], users)
    for name in final.index:
        values = arrays[name]
        assert values.shape == (len(users), 4)
        np.testing.assert_allclose(values.mean(axis=0), final.loc[name, ['Recall@10','NDCG@10','Precision@10','HitRate@10']].to_numpy(dtype=float))
    examples = json.loads(Path('results/recommendation_examples.json').read_text(encoding='utf-8'))
    assert len(examples) == 3 * len(final)
    for example in examples:
        user = example['internal_user_id']
        ranked = example['recommended_internal_items']
        assert len(ranked) == len(set(ranked)) == 10
        assert min(ranked) >= 0 and max(ranked) < data['shape'][1]
        assert not set(ranked) & set(seen[user].indices)
        assert sorted(example['relevant_internal_items']) == sorted(truth[user].indices.tolist())
    manifest = json.loads(Path('results/data_manifest.json').read_text(encoding='utf-8'))
    for name, info in manifest.items():
        path = Path('data/steam') / name
        assert path.stat().st_size == info['bytes']
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024), b''):
                digest.update(chunk)
        assert digest.hexdigest() == info['sha256'] == SHA256[name]
    report = {'notebook_executed_without_errors': True, 'executed_code_cells': len(code_cells),
              'validation_trials': len(validation), 'final_models_and_controls': len(final),
              'sample_rows': data['stats']['rows'], 'users': data['shape'][0], 'items': data['shape'][1],
              'test_users': len(users), 'same_users_and_candidates': True, 'hyperparameters_selected_on_validation': True,
              'per_user_metrics_match_tables': True, 'example_rankings_exclude_known': True,
              'raw_file_hashes_verified': True, 'environment': environment,
              'open_organizational_item': 'Steam instructor approval not supplied; not found in course branch 26s-msai 38bb9fd'}
    source_files = sorted(Path('models').glob('*.py')) + sorted(Path('recsys').glob('*.py'))
    source_files += [Path('run_experiments.py'), Path('requirements.txt')]
    report['source_sha256'] = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in source_files}
    save_json('results/verification.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    verify()
