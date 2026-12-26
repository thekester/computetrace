from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

import pytest

from computetrace.analysis import WEIGHTS, trajectory_id
from computetrace.grid import write_grid_analysis
from computetrace.paired_grid import PLAN_PATH, make_plan, paired_schedule_folds
from computetrace.study import read_csv


def test_frozen_plan_pairs_schedule_calibration_on_identical_test_checkpoints(tmp_path):
    plan = json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    assert plan == make_plan()
    assert len({run['seed'] for run in plan['full']}) == 16
    rows = []
    seen_irregular = defaultdict(set)
    for run in plan['full']:
        assert len(set(run['checkpoint_steps'])) == 24
        assert set(run['irregular_steps']).isdisjoint(plan['shared_steps'])
        assert seen_irregular[run['size']].isdisjoint(run['irregular_steps'])
        seen_irregular[run['size']].update(run['irregular_steps'])
        for step in run['checkpoint_steps']:
            digest = sha256(f"{run['run_id']}-{step}".encode()).hexdigest()
            key = sha256(f"{run['run_id']}:{step}:{digest}".encode()).hexdigest()[:20]
            rows.append({'family': 'controlled', 'role': 'primary', 'trajectory': run['run_id'], 'ref': f'step{step}',
                         'checkpoint_id': key, 'weights_hash': digest, 'revision': digest, 'device': 'cpu',
                         'source_sha256': 'a' * 64, 'torch': 'fixture',
                         'precision': 'float32', 'cpu_threads': 4, 'arm': 'baseline', 'width': run['width'],
                         'blocks': run['blocks'], 'completed_steps': 512, 'tokens_per_optimizer_step': 4096,
                         'optimizer_steps': step, 'tokens_seen': step * 4096,
                         'started_utc': '2026-01-01T00:00:00+00:00', 'finished_utc': '2026-01-01T00:00:01+00:00',
                         'step': step, 'train_tokens': 4096 * step, 'size': run['size'], 'seed': run['seed'],
                         'parameter_count': {'1m': 936192, '5m': 5020160}[run['size']], 'architecture': 'controlled-decoder-v1',
                         'context': 128, 'batch_size': 32, 'learning_rate': .0003, 'weight_decay': .01, 'initialization_std': .02,
                         'optimizer': 'AdamW', 'learning_rate_schedule': 'constant', 'gradient_clipping': 1.0, 'dtype': 'float32',
                         'tokenizer_sha256': plan['tokenizer_sha256'], 'token_stream_sha256': plan['token_stream_sha256'],
                         'validation_token_stream_sha256': plan['validation_sha256'],
                         'parameters': {'1m': 936192, '5m': 5020160}[run['size']], 'reference_flops': '',
                         'validation_nll': 6 - math.log10(step)} | {name: .5 for name in WEIGHTS})
    shared, irregular = {}, {}
    for case in paired_schedule_folds(rows, plan):
        fold = case.fold
        (shared if fold.protocol == 'paired_shared_grid' else irregular)[fold.name] = fold
    assert len(shared) == len(irregular) == 16
    for name in shared:
        known, unseen = shared[name], irregular[name]
        assert known.test == unseen.test
        assert len(known.train) == len(unseen.train) == 84
        assert Counter(map(trajectory_id, known.train)) == Counter(map(trajectory_id, unseen.train))
        assert min(row['step'] for row in unseen.train) < min(plan['test_steps'])
        assert max(row['step'] for row in unseen.train) > max(plan['test_steps'])
        assert {row['train_tokens'] for row in unseen.train}.isdisjoint(row['train_tokens'] for row in unseen.test)
    schedules = ('paired_shared_grid', 'paired_irregular_grid')
    for options in (dict(replicates=100), dict(candidates={'extra': WEIGHTS})):
        with pytest.raises(ValueError, match="frozen"):
            write_grid_analysis(rows, tmp_path, schedules, paired_plan=plan, **options)
    write_grid_analysis(rows, tmp_path, schedules, paired_plan=plan)
    primary = json.loads((tmp_path / 'paired_schedule_decision.json').read_text(encoding='utf-8'))
    assert (primary['checkpoints'], primary['trajectories'], primary['bootstrap_replicates']) == (96, 16, 20000)
    assert len(read_csv(tmp_path / 'paired_schedule_checkpoints.csv')) == 96
    effects = read_csv(tmp_path / 'paired_schedule_trajectories.csv')
    assert len(effects) == 16
    assert sum(float(r['absolute_log10_error_reduction']) for r in effects) / 16 == pytest.approx(primary['estimate'])
    from computetrace.grid_reporting import write_schedule_comparison
    forecasts = read_csv(tmp_path / 'predictions.csv')
    with pytest.raises(ValueError, match='targets'):
        write_schedule_comparison(tmp_path, [p for p in forecasts if p['step'] != '80'])
    with pytest.raises(ValueError, match='calibration'):
        write_schedule_comparison(tmp_path, [p | {'calibration_n': 80} for p in forecasts])
    for edit in ({'device': 'cuda'}, {'precision': 'bf16 autocast with fp32 weights'}, {'cpu_threads': 8},
                 {'tokens_seen': 0}, {'completed_steps': 480}, {'ref': 'alias'}, {'revision': 'wrong'},
                 {'checkpoint_id': rows[1]['checkpoint_id']}, {'finished_utc': '2025-01-01T00:00:00+00:00'},
                 {'checkpoint_id': 'f' * 20}, {'torch': 'changed'}, {'source_sha256': 'b' * 64},
                 {'started_utc': '2025-01-01T00:00:00+00:00'}):
        with pytest.raises(ValueError):
            list(paired_schedule_folds([rows[0] | edit, *rows[1:]], plan))
