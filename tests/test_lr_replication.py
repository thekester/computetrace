from computetrace.lr_replication import ARMS, SEEDS, decision


def test_exposure_threshold_and_fixed_sample():
    assert len(SEEDS) == len(set(SEEDS)) == 12
    assert ARMS[1][1] / ARMS[0][1] >= 2
    assert ARMS[1][2] * 2 == ARMS[0][2]


def test_exact_interval_decision_preserves_inconclusive_outcomes():
    assert decision(0, 12)['classification'] == 'INCONCLUSIVE'
    assert decision(7, 12)['classification'] == 'REPLICATED'
    assert decision(0, 20)['classification'] == 'CONTRADICTED'
