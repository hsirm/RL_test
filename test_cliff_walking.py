import pytest

from cliff_walking import COLS, GOAL, START, greedy_path, step, train

UP, RIGHT, DOWN, LEFT = range(4)


def edge_cells(path):
    """Number of visited cells directly above the cliff."""
    return sum(row == 2 and 0 < col < COLS - 1 for row, col in path)


def test_cliff_resets_to_start():
    assert step(START, RIGHT) == (START, -100, False)
    assert step((2, 5), DOWN) == (START, -100, False)


def test_edges_block_movement():
    assert step(START, LEFT) == (START, -1, False)
    assert step((0, 11), UP) == ((0, 11), -1, False)


def test_goal_ends_episode():
    assert step((2, 11), DOWN) == (GOAL, -1, True)


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValueError):
        train("dqn", episodes=1)


@pytest.mark.parametrize("seed", range(5))
def test_q_learning_is_shorter_but_sarsa_is_safer(seed):
    q_table, q_rewards = train("q_learning", seed=seed)
    sarsa_table, sarsa_rewards = train("sarsa", seed=seed)
    q_path, sarsa_path = greedy_path(q_table), greedy_path(sarsa_table)

    assert q_path[-1] == sarsa_path[-1] == GOAL
    assert len(q_path) - 1 == 13  # shortest possible path
    assert len(sarsa_path) > len(q_path)
    assert edge_cells(q_path) == COLS - 2
    assert edge_cells(sarsa_path) <= 1  # some seeds step along the edge once, then move away
    assert sum(sarsa_rewards[-500:]) > sum(q_rewards[-500:])


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_training_is_reproducible(algorithm):
    assert train(algorithm, episodes=50, seed=1) == train(algorithm, episodes=50, seed=1)
