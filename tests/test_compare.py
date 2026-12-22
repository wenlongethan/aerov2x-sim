import pytest

from aerov2x.conflict.compare import poisson_ci, sign_flip_p


@pytest.mark.parametrize("k, lo, hi", [(0, 0.0, 3.6889), (2, 0.2422, 7.2247), (12, 6.2006, 20.9616)])
def test_poisson_interval_matches_tables(k, lo, hi):
    assert poisson_ci(k) == (pytest.approx(lo, abs=1e-3), pytest.approx(hi, abs=1e-3))


def test_sign_flip():
    assert sign_flip_p([1.0] * 10) == 2 / 1024
    assert sign_flip_p([0.0, 0.0]) == 1.0
    assert sign_flip_p([None]) is None
