import random

import pytest

from text_rl import (
    finetune,
    fit_bigrams,
    generate,
    log_ratio,
    optimal_positive_share,
    reward,
    summarize,
)

BASE = fit_bigrams()


def test_bigram_probabilities():
    assert BASE["<s>"] == {"the": 1.0}
    assert BASE["the"] == pytest.approx({"movie": 0.4, "plot": 0.3, "acting": 0.3})
    assert all(sum(options.values()) == pytest.approx(1) for options in BASE.values())


def test_reward_counts_sentiment_words():
    assert reward("the movie was very good".split()) == 1
    assert reward("the plot was boring".split()) == -1


def test_base_model_has_no_divergence_from_itself():
    assert log_ratio(BASE, BASE, generate(BASE, random.Random(0))) == 0


@pytest.mark.parametrize("seed", range(3))
def test_kl_penalty_reaches_the_best_trade_off(seed):
    base_share, _ = summarize(BASE, BASE)
    share, _ = summarize(finetune(BASE, beta=1.0, seed=seed), BASE)
    assert share > base_share + 0.3
    assert share == pytest.approx(optimal_positive_share(base_share, 1.0), abs=0.07)


@pytest.mark.parametrize("seed", range(3))
def test_without_the_penalty_the_model_drifts_away(seed):
    share, kl = summarize(finetune(BASE, beta=0.0, seed=seed), BASE)
    _, penalized_kl = summarize(finetune(BASE, beta=1.0, seed=seed), BASE)
    assert share > 0.98
    assert kl > 2 * penalized_kl
