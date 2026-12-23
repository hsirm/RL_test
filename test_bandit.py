import pytest

from bandit import ARMS, POLICIES, argmax, run, summarize


@pytest.mark.parametrize("policy", POLICIES)
def test_every_arm_is_tried_and_all_steps_are_used(policy):
    counts, _, regret = run(policy, steps=300)
    assert sum(counts) == 300
    assert min(counts) >= 1
    assert regret > 0


@pytest.mark.parametrize("policy", POLICIES)
def test_runs_are_reproducible(policy):
    assert run(policy, seed=1) == run(policy, seed=1)


def test_equal_arms_give_zero_regret():
    assert run("ucb1", arms=(0.5, 0.5, 0.5))[2] == 0


def test_ucb1_finds_the_best_arm():
    for seed in range(20):
        counts, means, _ = run("ucb1", seed=seed)
        assert argmax(counts) == argmax(ARMS)
        assert means[argmax(ARMS)] == pytest.approx(max(ARMS), abs=0.05)


def test_exploration_beats_greedy_on_average():
    greedy_regret, _ = summarize("greedy")
    assert summarize("epsilon_greedy")[0] < greedy_regret
    assert summarize("ucb1")[0] < greedy_regret


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        run("thompson")
    with pytest.raises(ValueError):
        run("ucb1", steps=len(ARMS) - 1)
