from collections import Counter, defaultdict
import math
from pathlib import Path

import pytest

from computetrace.analysis import GRID_PROTOCOLS, Fold, duration_folds, make_grid_folds, trajectory_id
from computetrace.grid import PUBLIC_INPUTS, controlled_rows, write_grid_analysis
from computetrace.grid_reporting import checkpoint_pairs, error_columns, paired_summary, score_group
from computetrace.study import read_csv, write_csv


def test_published_panel_holdouts_remove_positions_with_a_matched_control():
    rows = read_csv(Path('results/pythia-standard-seeds/features.csv'))
    by_protocol = defaultdict(list)
    for case in make_grid_folds(rows):
        by_protocol[case.fold.protocol].append(case)

    assert len(by_protocol['seed_holdout']) == 9
    assert len(by_protocol['seed_step_holdout']) == 54
    assert len(by_protocol['interpolation_holdout']) == 36
    assert len(by_protocol['extrapolation_holdout']) == 18
    assert len(by_protocol['matched_step_control']) == 270

    baseline = {case.fold.name: case.fold.train for case in by_protocol['seed_holdout']}
    exclusions = {}
    for case in by_protocol['seed_step_holdout']:
        fold = case.fold
        target = fold.test[0]
        assert case.require_disjoint_steps
        assert {trajectory_id(row) for row in fold.train}.isdisjoint(map(trajectory_id, fold.test))
        assert {row['step'] for row in fold.train}.isdisjoint({target['step']})
        assert {row['train_tokens'] for row in fold.train}.isdisjoint({target['train_tokens']})
        assert len(fold.train) == 10
        exclusions[(target['trajectory'], target['ref'])] = fold.train

    for case in by_protocol['matched_step_control']:
        fold = case.fold
        target = fold.test[0]
        original = baseline[target['trajectory']]
        double = exclusions[(target['trajectory'], target['ref'])]
        assert len(original) == 12
        assert Counter(map(trajectory_id, fold.train)) == Counter(map(trajectory_id, double))
        assert sum(row['train_tokens'] == target['train_tokens'] for row in fold.train) == 2
        assert case.control_removed_tokens not in {int(row['train_tokens']) for row in fold.train}


def test_different_batch_sizes_compare_tokens_instead_of_optimizer_steps():
    def row(trajectory, step, batch):
        return dict(family='controlled', trajectory=trajectory, step=step,
                    train_tokens=step * batch, ref=f'step{step}')

    train = [row('a', s, 12) for s in (1, 2, 4, 5)]
    target = row('b', 4, 6)
    cases = {case.fold.protocol: case for case in duration_folds(Fold('seed_holdout', 'b', train, [target]), 'fixture')}
    case = cases['seed_step_holdout']
    assert not case.require_disjoint_steps
    assert {row['step'] for row in case.fold.train} == {1, 4, 5}
    assert {row['train_tokens'] for row in case.fold.train}.isdisjoint({24})
    assert cases['interpolation_holdout'].fold.train == case.fold.train


def test_grid_audit_reproduces_reference_rows(tmp_path):
    rows = [row for path in PUBLIC_INPUTS for row in read_csv(path)]
    runs = write_grid_analysis(rows, tmp_path, GRID_PROTOCOLS, replicates=100)
    assert set(runs['protocols_executed']) == set(GRID_PROTOCOLS) - {
        'irregular_grid_holdout', 'paired_shared_grid', 'paired_irregular_grid'}
    result = {(row['protocol'], row['signals']): row for row in read_csv(tmp_path / 'summary.csv')
              if row['comparison'] == 'standard_pythia_same_size' and row['support_region'] == 'all'}
    for signal, known, double in (('loss', 12, 1), ('weights', 27, 21), ('loss+weights', 35, 14)):
        assert int(result['seed_holdout', signal]['within_30_count']) == known
        assert int(result['seed_step_holdout', signal]['within_30_count']) == double
    control = result['matched_step_control', 'loss+weights']
    assert (int(control['within_30_count']), int(control['prediction_rows']),
            int(control['unique_checkpoints'])) == (174, 270, 54)
    assert int(control['checkpoints']) == 54
    archived = {
        (row['trajectory'], row['ref'], row['signals']): float(row['predicted_log10_tokens'])
        for row in read_csv(Path('results/v0.2/seeds/predictions.csv'))
        if row['method'] == 'ridge' and row['protocol'] == 'standard_seed_holdout'
        and row['signals'] in {'loss', 'weights', 'loss+weights'}
    }
    regenerated = {
        (row['trajectory'], row['ref'], row['signals']): float(row['predicted_log10_tokens'])
        for row in read_csv(tmp_path / 'predictions.csv')
        if row['method'] == 'ridge' and row['protocol'] == 'seed_holdout'
    }
    assert len(archived) == len(regenerated) == 162
    assert regenerated == pytest.approx(archived, abs=1e-12, rel=0)
    summaries = read_csv(tmp_path / 'paired_summary.csv')
    matched = next(row for row in summaries if row['protocol'] == 'matched_step_control'
                   and row['baseline'] == 'loss' and row['candidate'] == 'loss+weights'
                   and row['metric'] == 'within_30_gain')
    assert (int(matched['paired_prediction_rows']), int(matched['checkpoints']), int(matched['trajectories'])) == (270, 54, 9)
    for case in make_grid_folds(rows):
        fold = case.fold
        if fold.protocol == 'size_holdout':
            assert {row['parameters'] for row in fold.train}.isdisjoint(row['parameters'] for row in fold.test)
        if fold.protocol == 'corpus_holdout':
            assert {row['family'] for row in fold.train}.isdisjoint(row['family'] for row in fold.test)
            assert {row['train_tokens'] for row in fold.train} == {row['train_tokens'] for row in fold.test}
        if fold.protocol == 'architecture_holdout':
            assert {row['family'] for row in fold.train + fold.test} == {'pythia', 'datadecide'}
            assert {row['family'] for row in fold.train}.isdisjoint(row['family'] for row in fold.test)


def test_controlled_join_rejects_ground_truth_columns(tmp_path):
    features, truth = tmp_path / 'features.csv', tmp_path / 'truth.csv'
    write_csv(features, [{'checkpoint_id': 'a', 'train_tokens': 100}])
    write_csv(truth, [{'checkpoint_id': 'a', 'train_tokens': 100, 'role': 'primary'}])
    with pytest.raises(ValueError, match='Ground-truth metadata'):
        controlled_rows(features, truth)

    write_csv(features, [{'checkpoint_id': 'b', 'validation_nll': 2.0}])
    with pytest.raises(ValueError, match='one-to-one'):
        controlled_rows(features, truth)


def test_error_factors_weight_repeated_controls_by_checkpoint():
    def row(ref, log_error):
        return {'family': 'test', 'trajectory': 'run', 'ref': ref, 'absolute_log10_residual': abs(log_error)} | error_columns(log_error)

    scores = score_group([row('a', 0), row('a', 0), row('a', 1), row('b', -2)])
    assert scores['prediction_rows'] == 4
    assert scores['checkpoints'] == 2
    assert scores['log10_mae'] == pytest.approx(7 / 6)
    assert scores['median_error_factor'] == pytest.approx(55)
    assert scores['within_30_fraction'] == pytest.approx(1 / 3)
    assert scores['above_2x_fraction'] == pytest.approx(2 / 3)
    assert scores['above_10x_fraction'] == pytest.approx(.5)
    assert error_columns(math.log10(.7))['within_30']
    assert not error_columns(-math.log10(2))['above_2x']


def test_paired_resampling_counts_trajectories_and_averages_controls():
    rows = []
    for trajectory, gains in (('a', [0., 0., 1.]), ('b', [1.])):
        for gain in gains:
            rows.append({'comparison': 'fixture', 'protocol': 'matched_step_control', 'baseline': 'loss',
                         'candidate': 'weights', 'family': 'f', 'trajectory': trajectory, 'size': 1, 'ref': 'step1',
                         'absolute_log10_error_reduction': gain, 'within_30_gain': gain,
                         'above_2x_reduction': gain, 'above_10x_reduction': gain})
    result = next(paired_summary(list(checkpoint_pairs(rows)), 100))
    assert (result['trajectories'], result['checkpoints'], result['paired_prediction_rows']) == (2, 2, 4)
    assert result['estimate'] == pytest.approx(2 / 3)
    assert result['ci_low'] == pytest.approx(1 / 3)
    assert result['ci_high'] == pytest.approx(1.)


def test_existing_irregular_cohort_excludes_every_test_duration():
    root = Path('results/controlled-history')
    rows = controlled_rows(root / 'features.csv', root / 'ground_truth.csv')
    irregular = [case.fold for case in make_grid_folds(rows) if case.fold.protocol == 'irregular_grid_holdout']
    assert len(irregular) == 15
    assert sum(len(fold.test) for fold in irregular) == 225
    for fold in irregular:
        assert {row['trajectory'] for row in fold.train}.isdisjoint(row['trajectory'] for row in fold.test)
        assert {row['train_tokens'] for row in fold.train}.isdisjoint(row['train_tokens'] for row in fold.test)
