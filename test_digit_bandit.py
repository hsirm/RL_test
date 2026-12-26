import random

import pytest

from digit_bandit import (
    DIGITS,
    TEMPLATES,
    accuracy,
    learned_classifier,
    nearest_template,
    new_weights,
    noisy_image,
    policy,
    train,
)


def test_untrained_policy_is_uniform():
    assert policy(new_weights(), TEMPLATES[0]) == pytest.approx([1 / len(DIGITS)] * len(DIGITS))


def test_noise_flips_the_expected_share_of_pixels():
    rng = random.Random(0)
    assert noisy_image(2, 0.0, rng) == TEMPLATES[2]
    flips = sum(a != b for _ in range(1000) for a, b in zip(noisy_image(2, 0.1, rng), TEMPLATES[2]))
    assert flips / (1000 * len(TEMPLATES[2])) == pytest.approx(0.1, abs=0.01)


@pytest.mark.parametrize("seed", range(3))
def test_agent_learns_to_read_digits_from_reward(seed):
    agent = learned_classifier(train(seed=seed))
    assert [agent(t) for t in TEMPLATES] == list(range(len(DIGITS)))
    assert accuracy(agent) > 0.95
    assert accuracy(agent) == pytest.approx(accuracy(nearest_template), abs=0.03)
