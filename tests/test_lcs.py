from features.lcs import lcs_length, normalized_lcs_score


def test_lcs_length_classic():
    assert lcs_length([1, 2, 3], [1, 2, 3]) == 3
    assert lcs_length([1, 2, 3], [2, 3, 4]) == 2
    assert lcs_length([], [1]) == 0


def test_normalized_lcs():
    s = normalized_lcs_score([1, 2, 3], [1, 2, 3], mode="max_length")
    assert abs(s - 1.0) < 1e-9
