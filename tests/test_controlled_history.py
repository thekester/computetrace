import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from computetrace.analysis import WEIGHTS
from computetrace.controlled import Decoder, configuration, make_plan, run_training
from computetrace.controlled_export import collisions, export
from computetrace.grid import controlled_rows
from computetrace.matrix_profile import inspect_profile, matched_size_shifts
from computetrace.study import read_csv, write_json


def test_checked_in_plan_freezes_irregular_disjoint_positions_and_screen_arms():
    plan = make_plan()
    assert plan == json.loads(Path('configs/controlled-history.json').read_text(encoding='utf-8'))
    by_size = defaultdict(set)
    assert len(plan['full']) == 15
    assert sum(len(run['checkpoint_steps']) for run in plan['full']) == 225
    for run in plan['full']:
        saved = run['checkpoint_steps']
        assert saved == sorted(set(saved))
        assert 0 < saved[0] < saved[-1] <= run['max_steps']
        assert run['max_steps'] * plan['tokens_per_step'] <= 10_000_000
        assert by_size[run['size']].isdisjoint(saved)
        by_size[run['size']].update(saved)
    assert all(len(steps) == 75 for steps in by_size.values())
    control, *arms = plan['screen']
    assert len(arms) == 6
    for arm in arms:
        changes = {key for key, value in control.items() if arm[key] != value} - {'run_id', 'arm'}
        assert changes in ({'lr'}, {'init_std'}, {'weight_decay'})


def test_decoder_is_causal_and_ties_the_input_embedding():
    torch.manual_seed(7)
    model = Decoder(17, 32, 1, 0.02).eval()
    tokens = torch.tensor([[2, 3, 5, 7], [2, 3, 5, 11]])
    with torch.inference_mode():
        logits = model(tokens)
    assert logits.shape == (2, 4, 17)
    torch.testing.assert_close(logits[0, :3], logits[1, :3])
    assert all('head' not in key for key in model.state_dict())


def test_matrix_profiles_keep_normalization_moments_and_spectrum_distinct(tmp_path):
    weights = tmp_path / 'model.safetensors'
    matrix = torch.tensor([[3.0, 0.0], [0.0, 1.0]])
    save_file({'blocks.0.qkv.weight': matrix, 'blocks.1.qkv.weight': 2 * matrix}, str(weights))
    profile, matrices, layers, groups = inspect_profile(weights, theoretical_std=0.02, spectral=True)
    first, second = matrices
    assert first['matrix_type'] == 'attention_qkv'
    assert first['rms'] == pytest.approx(math.sqrt(2.5))
    assert first['rms_times_sqrt_fan_in'] == pytest.approx(math.sqrt(5))
    assert first['rms_over_theoretical_init'] == pytest.approx(math.sqrt(2.5) / 0.02)
    assert first['exact_kurtosis'] == pytest.approx(first['kurtosis'])
    assert first['approx_spectral_norm'] == pytest.approx(3.0)
    assert first['approx_stable_rank'] == pytest.approx(10 / 9)
    assert second['previous_layer_cosine'] == pytest.approx(1.0)
    assert layers[0]['pooled_sample_q50'] == pytest.approx(0.5)
    assert profile['weight_rms_attention'] == groups[0]['rms']


def test_collision_screen_uses_exposure_ratio_and_all_weight_dimensions():
    features = [{'checkpoint_id': key, **dict.fromkeys(WEIGHTS, value)} for key, value in
                (('early', 0.0), ('late', 2.0), ('near', 0.1), ('far', 0.1), ('too_close', 0.1))]
    features[3][WEIGHTS[-1]] = 0.75
    truth = [{'checkpoint_id': key, 'arm': arm, 'train_tokens': tokens} for key, arm, tokens in
             (('early', 'control', 100), ('late', 'control', 500), ('near', 'lr-low', 250),
              ('far', 'lr-high', 250), ('too_close', 'decay-high', 190))]
    pairs = {(row['treatment_checkpoint'], row['control_checkpoint']): row['within_prespecified_band']
             for row in collisions(features, truth)}
    assert pairs['near', 'early']
    assert not pairs['far', 'early']
    assert ('too_close', 'early') not in pairs


def test_size_shift_uses_only_exactly_matched_budgets():
    rows = [dict(family='fixture', role='primary', parameters=n, train_tokens=100,
                 weight_rms=n**-0.5, weight_rms_times_sqrt_fan_in=1) for n in (100, 400, 900)]
    rows.append(rows[0] | {'train_tokens': 50})
    raw, normalized = matched_size_shifts(rows)
    assert raw['tokens'] == normalized['tokens'] == 100
    assert raw['log_rms_on_log_parameters_slope'] == pytest.approx(-0.5)
    assert raw['max_min_rms_ratio'] == pytest.approx(3)
    assert normalized['log_rms_on_log_parameters_slope'] == pytest.approx(0)
    assert normalized['max_min_rms_ratio'] == pytest.approx(1)


def test_training_export_and_join_preserve_count_and_hide_ground_truth(tmp_path):
    data, runs, output = (tmp_path / name for name in ('data', 'runs', 'output'))
    data.mkdir()
    np.save(data / 'train.npy', np.arange(8193, dtype=np.uint16) % 17)
    np.save(data / 'validation.npy', np.arange(16385, dtype=np.uint16) % 17)
    write_json(data / 'corpus.json', {'vocab_size': 17, 'tokenizer': 'fixture', 'tokenizer_sha256': 'tokenizer',
                                      'corpus': 'fixture', 'train_shard_sha256': 'raw', 'train_sha256': 'train',
                                      'validation_sha256': 'val'})
    plan = configuration('smoke', '1m', 9, 2, [1, 2]) | {'width': 32, 'blocks': 1}
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run_training(plan, data, runs, 'cpu', 1)
        export(runs, output, 1)
    finally:
        torch.set_num_threads(threads)

    features, truth = output / 'features.csv', output / 'ground_truth.csv'
    joined = controlled_rows(features, truth)
    assert [int(row['train_tokens']) for row in joined] == [4096, 8192]
    assert {'train_tokens', 'step', 'seed', 'initialization_std', 'weights_hash'}.isdisjoint(read_csv(features)[0])
    assert all(math.isfinite(float(row['validation_nll'])) for row in joined)
