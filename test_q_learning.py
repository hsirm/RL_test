import pytest

from q_learning import GridWorld, evaluate, train

UP, RIGHT, DOWN, LEFT = range(4)


def test_walls_and_edges_block_movement():
    env = GridWorld()
    assert env.step(UP)[0] == (0, 0)
    env.step(RIGHT)
    assert env.step(DOWN)[0] == (0, 1)


def test_pit_terminates_with_penalty():
    env = GridWorld()
    for action in (RIGHT, RIGHT, RIGHT):
        env.step(action)
    assert env.step(DOWN) == ((1, 3), -1.0, True, False)


def test_episode_is_truncated_at_step_limit():
    env = GridWorld(max_steps=2)
    assert env.step(UP)[2:] == (False, False)
    assert env.step(UP)[2:] == (False, True)


@pytest.mark.parametrize("seed", range(5))
def test_agent_learns_shortest_path(seed):
    env = GridWorld()
    q, rewards = train(env, seed=seed)
    total, path = evaluate(env, q)
    assert path[-1] == (3, 3)
    assert len(path) - 1 == 6  # Manhattan distance from S to G
    assert total == pytest.approx(0.95)
    assert sum(rewards[-100:]) > sum(rewards[:100])


def test_training_is_reproducible():
    assert train(GridWorld(), episodes=50, seed=1) == train(GridWorld(), episodes=50, seed=1)
