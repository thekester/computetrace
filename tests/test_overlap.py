import numpy as np
import pytest

from computetrace.overlap import coverage, matches
from computetrace.rescore import validation_masks


def test_overlaps_across_chunks_repeated_phrases_and_partial_training():
    validation = np.array([4, 5, 6, 7, 8, 9], dtype=np.uint16)
    train = np.array([2, 4, 5, 6, 7, 8, 1, 5, 6, 7, 8, 9], dtype=np.uint16)
    spans = list(matches(train, validation, width=3, chunk_size=2))
    assert spans == [dict(train_start=1, validation_start=0, length=5),
                     dict(train_start=7, validation_start=1, length=5)]
    assert coverage(spans, 3, 6, 3)["covered_targets"] == 0
    assert coverage(spans, 4, 6, 3)["covered_targets"] == 2
    assert coverage(spans, len(train), 6, 3)["matched_validation_windows"] == 4
    assert coverage(spans, len(train), 6, 3)["covered_targets"] == 5


def test_overlap_filter_matches_brute_force_even_with_collisions(monkeypatch):
    from computetrace import overlap
    rng = np.random.default_rng(433)
    a, b = [rng.integers(0, 3, length, dtype=np.uint16) for length in (200, 30)]
    monkeypatch.setattr(overlap, "candidate_buckets", lambda arr, n: np.zeros(len(arr)-n+1, dtype=np.uint32))
    spans = list(matches(a, b, width=4, chunk_size=13))
    for k in (4, 5, 8):
        expected = [j for j in range(len(b)-k+1)
                    if any(np.array_equal(a[i:i+k], b[j:j+k]) for i in range(len(a)-k+1))]
        result = coverage(spans, len(a), len(b), k)
        assert result["matched_validation_windows"] == len(expected)
        assert result["covered_targets"] == len({t for j in expected for t in range(j, j+k) if t > 0})


def test_loss_masks_handle_first_token_and_context_boundary():
    masks = validation_masks([dict(validation_start=1, length=16)], 49, context=16)
    assert masks["full"].sum() == 48
    assert np.array_equal(np.flatnonzero(masks["exclude_targets"]), np.arange(16, 48))
    # Token 16 is also context for the next window.
    assert np.array_equal(np.flatnonzero(masks["exclude_windows"]), np.arange(32, 48))
    with pytest.raises(ValueError, match="Invalid"):
        validation_masks([dict(validation_start=40, length=16)], 49, context=16)


def test_story_matches_exclude_eos_and_unterminated_final_document():
    from computetrace.overlap import story_summary
    ids = np.array([0] + [4]*8 + [0] + [5]*8 + [0] + [6]*17, dtype=np.uint16)
    summary = story_summary([dict(train_start=0, validation_start=0, length=len(ids))], ids, ids, 0, (16,))
    assert summary["complete_validation_stories"] == summary["identical_complete_stories"] == 2
    assert summary["longest_match_at_least_16"] == 17
    assert summary["coverage"][0]["covered_targets"] == 17
