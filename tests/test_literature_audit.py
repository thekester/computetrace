import numpy as np
import pytest
import torch

from computetrace.analysis import Fold
from computetrace.compute import flop_conventions
from computetrace.controlled import Decoder
from computetrace.grid import summary_rows
from computetrace.grid_reporting import error_columns
from computetrace.symmetry import permute_mlp, summaries
from computetrace.study import require_fresh_output, validate_exposure


def test_relabeling_mlp_preserves_logits_and_exact_statistics_but_changes_coordinate_samples(tmp_path):
    from computetrace.analysis import EXACT_WEIGHTS
    from computetrace.matrix_profile import inspect_profile
    torch.manual_seed(12)
    model = Decoder(17, 64, 2, .02).double().eval()
    x = torch.tensor([[2, 5, 1, 0]])
    with torch.inference_mode():
        logits = model(x)
        before = summaries(model)
        permute_mlp(model, 72)
        torch.testing.assert_close(model(x), logits, atol=1e-12, rtol=0)
        after = summaries(model)
    assert before['exact'] == pytest.approx(after['exact'], abs=1e-12, rel=0)
    assert before['sampled']['weight_kurtosis'] != after['sampled']['weight_kurtosis']
    path = tmp_path / 'fixture.pt'
    torch.save(model.state_dict(), path)
    profile, *_ = inspect_profile(path)
    np.testing.assert_allclose([profile[k] for k in EXACT_WEIGHTS], list(after['exact'].values()), atol=1e-12, rtol=0)


@pytest.mark.parametrize('metadata', [{'repo': 'suite/model'}, {'weights_hash': 'same'}])
def test_splitting_an_aliased_training_history_is_rejected(metadata):
    with pytest.raises(ValueError, match='aliased'):
        Fold('test', 'test', [dict(trajectory='a', **metadata)], [dict(trajectory='b', **metadata)])


@pytest.mark.parametrize('tied,remaining', [(True, 80), (False, 60)])
def test_vocabulary_exclusion_counts_shared_weights_once(tied, remaining):
    arch = dict(input_embedding_parameters=20, output_head_parameters=20, tied_head=tied,
                block_projection_parameters=30, hidden_size=4, blocks=1, context_length=16)
    result = flop_conventions(100, 10, arch)
    assert result['parameters_without_vocabulary'] == remaining
    assert result['flops_6nd_without_vocabulary'] == 60 * remaining
    assert flop_conventions(100, None, arch)['flops_6nd_without_vocabulary'] is None


def test_unequal_control_multiplicity_does_not_change_trajectory_scores():
    def row(ref, residual):
        return dict(protocol='matched_step_control', comparison='case', method='ridge', signals='weights',
                    family='f', ref=ref, trajectory='one', calibration_n=5, tokens=10, duration_region=None,
                    predicted_tokens=10**(1+residual), log10_residual=residual, absolute_log10_residual=abs(residual),
                    **error_columns(residual))
    summary = next(summary_rows([row('a', 0), row('a', 0), row('b', 1)]))
    assert summary['log10_mae'] == pytest.approx(.5)
    assert summary['macro_log10_mae'] == pytest.approx(.5)
    assert summary['macro_within_30_percent'] == pytest.approx(50.)
    assert summary['macro_mape_percent'] == pytest.approx(450.)
    assert summary['macro_geometric_error_factor'] == pytest.approx(np.sqrt(10))


def test_pythia_clock_check_catches_aliases_and_wrong_labels():
    row = dict(family='pythia-standard', trajectory='run', ref='step2', step=2, train_tokens=4194304)
    validate_exposure([row])
    for edit in ({'ref': 'step3'}, {'train_tokens': 4194305}):
        with pytest.raises(ValueError, match='Pythia'):
            validate_exposure([row | edit])
    with pytest.raises(ValueError, match='Duplicate'):
        validate_exposure([row, row])


def test_extraction_resumes_only_incomplete_outputs(tmp_path):
    (tmp_path / 'work').mkdir()
    require_fresh_output(tmp_path, resume_work=True)
    (tmp_path / 'features.csv').touch()
    with pytest.raises(ValueError, match='fresh'):
        require_fresh_output(tmp_path, resume_work=True)


def test_network_access_requires_explicit_opt_in(monkeypatch, tmp_path):
    from computetrace import cli
    states = []
    monkeypatch.setattr(cli, 'extract', lambda args: states.append(args.offline))
    for flags in ([], ['--offline'], ['--allow-download']):
        monkeypatch.setattr('sys.argv', ['computetrace', 'extract', '--output', str(tmp_path), *flags])
        cli.main()
    assert states == [True, True, False]


def test_identical_data_under_different_paths_is_not_a_validation_shard(tmp_path):
    from computetrace.controlled_data import prepare
    train, val = tmp_path / 'train', tmp_path / 'val'
    train.write_bytes(b'duplicate')
    val.write_bytes(b'duplicate')
    with pytest.raises(ValueError, match='different shards'):
        prepare(train, val, tmp_path / 'out', 12)
