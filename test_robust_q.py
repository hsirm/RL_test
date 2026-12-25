import pytest

from cliff_walking import GOAL, greedy_path
from robust_q import evaluate, robust_value, train


@pytest.fixture(scope="module", params=range(3))
def agents(request):
    """(standard Q-table, robust Q-table) trained with the same seed."""
    return train(0.0, seed=request.param), train(0.1, seed=request.param)


def test_robust_value_mixes_best_and_worst_action():
    assert robust_value([1.0, 0.0, -3.0, 2.0], rho=0.0) == 2.0
    assert robust_value([1.0, 0.0, -3.0, 2.0], rho=0.1) == pytest.approx(1.5)


def test_robust_agent_keeps_away_from_the_cliff(agents):
    standard_path, robust_path = map(greedy_path, agents)
    assert standard_path[-1] == robust_path[-1] == GOAL
    assert len(standard_path) - 1 == 13
    assert len(robust_path) - 1 == 17
    assert min(row for row, _ in robust_path) == 0  # uses the row farthest from the cliff


def test_robustness_costs_reward_without_disturbances(agents):
    standard, robust = agents
    assert evaluate(standard, slip=0.0, episodes=1) == (-13, 1.0)
    assert evaluate(robust, slip=0.0, episodes=1) == (-17, 1.0)


@pytest.mark.parametrize("slip", [0.05, 0.1, 0.2, 0.3])
def test_robust_agent_wins_under_unseen_disturbances(agents, slip):
    standard, robust = agents
    standard_reward, standard_clean = evaluate(standard, slip)
    robust_reward, robust_clean = evaluate(robust, slip)
    assert robust_reward > standard_reward
    assert robust_clean > standard_clean


def test_robust_agent_degrades_more_slowly(agents):
    standard_loss, robust_loss = (
        evaluate(q, slip=0.0)[0] - evaluate(q, slip=0.3)[0] for q in agents
    )
    assert robust_loss < standard_loss / 2


def test_training_is_reproducible():
    assert train(0.1, episodes=50, seed=1) == train(0.1, episodes=50, seed=1)


@pytest.mark.parametrize("rho", [-0.1, 1.0])
def test_invalid_rho_is_rejected(rho):
    with pytest.raises(ValueError):
        train(rho)
