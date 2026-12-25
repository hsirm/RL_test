import random

import pytest

from two_step import (
    AGENTS,
    COMMON,
    drift,
    effects,
    model_based_values,
    simulate,
    stay_probabilities,
)


def test_model_based_values_use_the_transition_probabilities():
    assert model_based_values([[1.0, 0.2], [0.0, 0.0]]) == pytest.approx([0.7, 0.3])
    assert model_based_values([[0.0, 0.0], [0.4, 1.0]]) == pytest.approx([0.3, 0.7])


def test_reward_probabilities_stay_in_bounds():
    rng, p = random.Random(0), 0.5
    for _ in range(5000):
        p = drift(p, rng)
        assert 0.25 <= p <= 0.75


def test_stay_probabilities_on_a_hand_made_log():
    log = [
        (0, True, True),  # stay
        (0, True, True),  # switch
        (1, False, False),  # stay
        (1, True, False),  # switch
        (0, False, True),  # stay
        (0, True, True),  # last trial, no next choice
    ]
    assert stay_probabilities(log) == {
        (True, True): 0.5,
        (True, False): 0.0,
        (False, True): 1.0,
        (False, False): 1.0,
    }


@pytest.mark.parametrize("agent", AGENTS)
def test_common_transitions_have_the_right_frequency(agent):
    log = simulate(agent)
    assert sum(common for _, _, common in log) / len(log) == pytest.approx(COMMON, abs=0.02)


@pytest.mark.parametrize("seed", range(5))
def test_model_free_agent_shows_only_a_reward_effect(seed):
    reward, interaction = effects(stay_probabilities(simulate("model_free", seed=seed)))
    assert reward > 0.25
    assert abs(interaction) < 0.05


@pytest.mark.parametrize("seed", range(5))
def test_model_based_agent_shows_only_an_interaction(seed):
    reward, interaction = effects(stay_probabilities(simulate("model_based", seed=seed)))
    assert abs(reward) < 0.05
    assert interaction > 0.15


@pytest.mark.parametrize("agent", AGENTS)
def test_simulation_is_reproducible(agent):
    assert simulate(agent, trials=200, seed=1) == simulate(agent, trials=200, seed=1)


def test_unknown_agent_is_rejected():
    with pytest.raises(ValueError):
        simulate("random")
