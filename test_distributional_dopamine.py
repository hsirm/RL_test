import pytest

from distributional_dopamine import CUES, TAUS, expectile, learn


def test_expectile_known_values():
    assert expectile("safe", 0.5) == pytest.approx(5.0)
    assert expectile("risky", 0.9) == pytest.approx(9.0)


@pytest.mark.parametrize("cue", CUES)
@pytest.mark.parametrize("seed", range(3))
def test_cells_learn_the_exact_expectiles(cue, seed):
    predictions = learn(cue, seed=seed)
    assert predictions == pytest.approx([expectile(cue, t) for t in TAUS], abs=0.25)
    assert predictions == sorted(predictions)  # from pessimistic to optimistic


def test_only_the_spread_separates_the_cues():
    safe, risky = learn("safe"), learn("risky")
    classic = TAUS.index(0.5)
    assert safe[classic] == pytest.approx(risky[classic], abs=0.25)
    assert risky[-1] - risky[0] > 3 * (safe[-1] - safe[0])
