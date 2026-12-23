"""Greedy vs. epsilon-greedy vs. UCB1 on a Bernoulli multi-armed bandit (standard library only)."""

import argparse
import math
import random

ARMS = (0.2, 0.35, 0.5, 0.65, 0.8)  # win probability of each arm


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def greedy(counts, means, t, rng):
    return argmax(means)


def epsilon_greedy(counts, means, t, rng, eps=0.1):
    if rng.random() < eps:
        return rng.randrange(len(means))
    return argmax(means)


def ucb1(counts, means, t, rng):
    return argmax([m + math.sqrt(2 * math.log(t) / n) for m, n in zip(means, counts)])


POLICIES = {"greedy": greedy, "epsilon_greedy": epsilon_greedy, "ucb1": ucb1}


def run(policy, arms=ARMS, steps=2000, seed=0):
    """Pull every arm once, then follow the policy. Return (pulls per arm, estimates, regret).

    Regret is the expected reward lost compared with always pulling the best arm.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")
    if steps < len(arms):
        raise ValueError("steps must be at least the number of arms")
    rng = random.Random(seed)
    counts, means = [0] * len(arms), [0.0] * len(arms)
    for t in range(steps):
        arm = t if t < len(arms) else POLICIES[policy](counts, means, t, rng)
        reward = 1.0 if rng.random() < arms[arm] else 0.0
        counts[arm] += 1
        means[arm] += (reward - means[arm]) / counts[arm]
    regret = sum(n * (max(arms) - p) for n, p in zip(counts, arms))
    return counts, means, regret


def summarize(policy, runs=200, **kwargs):
    """Return (mean regret, mean share of pulls on the best arm) over seeds 0..runs-1."""
    regret = share = 0.0
    for seed in range(runs):
        counts, _, r = run(policy, seed=seed, **kwargs)
        regret += r / runs
        share += counts[argmax(kwargs.get("arms", ARMS))] / sum(counts) / runs
    return regret, share


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()
    if args.steps < len(ARMS):
        parser.error(f"--steps must be at least {len(ARMS)}")
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    print(f"{args.runs} runs of {args.steps} steps, arms {ARMS}")
    for policy in POLICIES:
        regret, share = summarize(policy, runs=args.runs, steps=args.steps)
        print(f"{policy:>14}: mean regret {regret:6.1f}, best arm pulled {share:.0%} of the time")


if __name__ == "__main__":
    main()
