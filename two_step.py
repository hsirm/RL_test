"""Model-free vs. model-based choice in the two-step task (standard library only).

The first choice leads to one of two second-stage states: usually its "common" state,
sometimes the other, "rare" one. A second choice there may pay a reward. What the agent
does on the next trial shows how it learns:

- model-free: repeats a rewarded first choice, whichever transition led to the reward
- model-based: uses the transition probabilities, so a reward after a rare transition
  makes it switch to the other first choice
"""

import argparse
import math
import random

COMMON = 0.7  # probability that first choice a leads to second-stage state a
AGENTS = ("model_free", "model_based")
OUTCOMES = tuple((rewarded, common) for rewarded in (True, False) for common in (True, False))


def softmax_choice(values, beta, rng):
    """Choose between two options."""
    p_first = 1 / (1 + math.exp(-beta * (values[0] - values[1])))
    return 0 if rng.random() < p_first else 1


def drift(p, rng, sd=0.025, low=0.25, high=0.75):
    """One step of a Gaussian random walk, reflected at the bounds."""
    p += rng.gauss(0, sd)
    if p < low:
        p = 2 * low - p
    elif p > high:
        p = 2 * high - p
    return min(max(p, low), high)


def model_based_values(q2):
    """First-stage values computed from the transition model and second-stage values."""
    best = [max(q2[0]), max(q2[1])]
    return [COMMON * best[a] + (1 - COMMON) * best[1 - a] for a in (0, 1)]


def simulate(agent, trials=20000, alpha=0.5, beta=5.0, seed=0):
    """Return a list of (first choice, rewarded, common transition), one per trial."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent: {agent!r}")
    rng = random.Random(seed)
    reward_p = [[rng.uniform(0.25, 0.75) for _ in range(2)] for _ in range(2)]
    q1 = [0.5, 0.5]  # model-free first-stage values
    q2 = [[0.5, 0.5], [0.5, 0.5]]  # second-stage values, used by both agents
    log = []
    for _ in range(trials):
        choice = softmax_choice(q1 if agent == "model_free" else model_based_values(q2), beta, rng)
        common = rng.random() < COMMON
        state = choice if common else 1 - choice
        second = softmax_choice(q2[state], beta, rng)
        rewarded = rng.random() < reward_p[state][second]
        q1[choice] += alpha * (rewarded - q1[choice])
        q2[state][second] += alpha * (rewarded - q2[state][second])
        reward_p = [[drift(p, rng) for p in row] for row in reward_p]
        log.append((choice, rewarded, common))
    return log


def stay_probabilities(log):
    """Return {(rewarded, common): probability of repeating the first choice}."""
    stays = {outcome: [0, 0] for outcome in OUTCOMES}
    for (choice, rewarded, common), (next_choice, _, _) in zip(log, log[1:]):
        stays[rewarded, common][0] += next_choice == choice
        stays[rewarded, common][1] += 1
    return {k: stayed / n if n else math.nan for k, (stayed, n) in stays.items()}


def effects(stay):
    """Return (reward effect, reward x transition interaction) on the stay probability."""
    after_common = stay[True, True] - stay[False, True]
    after_rare = stay[True, False] - stay[False, False]
    return (after_common + after_rare) / 2, (after_common - after_rare) / 2


def main():
    parser = argparse.ArgumentParser(description="Simulate the two-step task.")
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2")

    for agent in AGENTS:
        stay = stay_probabilities(simulate(agent, trials=args.trials, seed=args.seed))
        print(f"{agent}: probability of repeating the first choice")
        for rewarded, common in OUTCOMES:
            p = stay[rewarded, common]
            label = f"{'rewarded' if rewarded else 'unrewarded'}, {'common' if common else 'rare'}"
            bar = "" if math.isnan(p) else "#" * round(p * 40)
            print(f"  {label:<19} {p:.2f} {bar}")
        reward, interaction = effects(stay)
        print(f"  reward effect {reward:+.2f}, reward x transition {interaction:+.2f}\n")


if __name__ == "__main__":
    main()
