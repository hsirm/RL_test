import pytest

from dopamine_td import CUE, REWARD, TRIAL_LENGTH, probe, train

GAMMA = 0.98


@pytest.fixture(scope="module")
def trained():
    return train(gamma=GAMMA)


def test_untrained_response_is_at_the_reward():
    _, history = train(trials=1)
    assert history[0][REWARD] == 1.0
    assert sum(abs(e) for e in history[0]) == 1.0


def test_trained_response_moves_to_the_cue(trained):
    errors = probe(trained[0])
    assert errors[CUE] == pytest.approx(GAMMA ** (REWARD - CUE), abs=0.01)
    others = [e for t, e in enumerate(errors) if t != CUE]
    assert others == pytest.approx([0.0] * (TRIAL_LENGTH - 1), abs=0.01)


def test_omitted_reward_gives_a_dip_at_the_expected_time(trained):
    errors = probe(trained[0], rewarded=False)
    assert errors[REWARD] == pytest.approx(-1.0, abs=0.01)
    assert min(range(TRIAL_LENGTH), key=errors.__getitem__) == REWARD


def test_response_travels_backwards_during_training(trained):
    _, history = trained
    peak_times = [max(range(TRIAL_LENGTH), key=errors.__getitem__) for errors in history]
    assert peak_times[0] == REWARD
    assert peak_times[-1] == CUE
    assert all(later <= earlier for earlier, later in zip(peak_times, peak_times[1:]))


def test_values_match_discounted_reward(trained):
    values, _ = trained
    for t in range(CUE, REWARD):
        assert values[t] == pytest.approx(GAMMA ** (REWARD - 1 - t), abs=0.01)
    assert values[:CUE] == [0.0] * CUE
    assert values[REWARD:] == [0.0] * (TRIAL_LENGTH - REWARD)


def test_probe_does_not_change_values(trained):
    values, _ = trained
    before = list(values)
    probe(values, rewarded=False)
    assert values == before
