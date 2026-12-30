import numpy as np

import build_avatar_library as lib


def _sample(rng, left_frames=0, right_frames=30):
    seq = np.zeros((30, 180))
    seq[:, lib.POSE] = rng.normal(size=(30, 21))
    seq[:, lib.FACE] = rng.normal(size=(30, 33))
    seq[:right_frames, lib.RIGHT] = rng.normal(size=(right_frames, 63))
    seq[:left_frames, lib.LEFT] = rng.normal(size=(left_frames, 63))
    return seq


def test_mirror_swaps_sides_negates_x_and_is_its_own_inverse():
    rng = np.random.default_rng(0)
    seq = _sample(rng, left_frames=10, right_frames=30)
    m = lib.mirror(seq)
    # the old right hand is now the left hand, with x negated and y unchanged
    assert np.allclose(m[:, lib.LEFT][:, 0::3], -seq[:, lib.RIGHT][:, 0::3])
    assert np.allclose(m[:, lib.LEFT][:, 1::3], seq[:, lib.RIGHT][:, 1::3])
    # left shoulder (pose point 1) takes the right shoulder's place
    assert np.allclose(m[:, 3:6] * [-1, 1, 1], seq[:, 6:9])
    # untracked frames stay exactly zero
    assert not lib.present(m[:, lib.RIGHT][10:]).any()
    assert np.allclose(lib.mirror(m), seq)


def test_prepare_makes_recordings_right_dominant_and_drops_weak_second_hand():
    rng = np.random.default_rng(1)
    left_handed = _sample(rng, left_frames=30, right_frames=5)
    out = lib.prepare(left_handed.tolist())
    assert out is not None
    assert lib.present(out[:, lib.RIGHT]).all()          # dominant hand moved to the right side
    assert not lib.present(out[:, lib.LEFT]).any()       # 5 of 30 frames is too few: dropped


def test_prepare_rejects_recordings_with_too_little_hand_tracking():
    rng = np.random.default_rng(2)
    assert lib.prepare(_sample(rng, right_frames=10).tolist()) is None


def test_fill_gaps_interpolates_missing_frames():
    seq = np.zeros((30, 180))
    seq[0, lib.RIGHT] = 1.0
    seq[10, lib.RIGHT] = 3.0
    assert lib.fill_gaps(seq, lib.RIGHT)
    assert np.allclose(seq[5, lib.RIGHT], 2.0)
    assert np.allclose(seq[20, lib.RIGHT], 3.0)          # holds the last value after the end


def test_typicality_ranks_the_outlier_last():
    rng = np.random.default_rng(3)
    base = _sample(rng)
    cands = [base + rng.normal(scale=0.01, size=base.shape) * (base != 0) for _ in range(5)]
    cands.append(base * 5)
    assert lib.rank_by_typicality(cands)[-1] == 5
