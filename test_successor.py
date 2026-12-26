import pytest

from successor import (
    LEFT_END,
    N,
    RIGHT_END,
    START,
    discover,
    explore,
    preferred_direction,
    sr_values,
)

GAMMA = 0.95


@pytest.fixture(scope="module", params=range(3))
def learned(request):
    rewards = [0.0] * N
    rewards[LEFT_END] = 1.0
    return explore(rewards, gamma=GAMMA, seed=request.param)


def exact_visits(target):
    """Expected discounted future visits to `target` for a random walk."""
    visits = [0.0] * N
    for _ in range(2000):
        for s in range(N):
            future = 0.0 if s in (LEFT_END, RIGHT_END) else (visits[s - 1] + visits[s + 1]) / 2
            visits[s] = (s == target) + GAMMA * future
    return visits


def test_sr_matches_expected_future_visits(learned):
    _, sr, _ = learned
    assert [row[START] for row in sr] == pytest.approx(exact_visits(START), abs=0.5)


def test_both_learners_agree_before_the_discovery(learned):
    values, sr, rewards = learned
    assert sr_values(sr, rewards) == pytest.approx(values, abs=0.05)
    assert preferred_direction(values) == "left"
    assert preferred_direction(sr_values(sr, rewards)) == "left"


def test_only_the_sr_changes_its_choice_after_the_discovery(learned):
    values, sr, rewards = learned
    new_values, new_rewards = discover(values, rewards, RIGHT_END, 3.0)
    assert new_values[RIGHT_END] == pytest.approx(3.0, abs=0.01)
    assert preferred_direction(new_values) == "left"
    assert preferred_direction(sr_values(sr, new_rewards)) == "right"
