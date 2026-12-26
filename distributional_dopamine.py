"""RL + neuroscience: a distributional code for reward (standard library only).

Each simulated dopamine cell learns from positive and negative prediction errors at
different rates. Optimistic cells settle on high predictions and pessimistic cells on low
ones, so together they describe the whole reward distribution and not just its mean.
"""

import random

TAUS = (0.1, 0.3, 0.5, 0.7, 0.9)  # 0.1 = pessimistic, 0.5 = classic TD, 0.9 = optimistic
CUES = {  # cue: ((reward, probability), ...), both with mean 5
    "safe": ((4.0, 0.5), (6.0, 0.5)),
    "risky": ((0.0, 0.5), (10.0, 0.5)),
}


def sample(cue, rng):
    outcomes, weights = zip(*CUES[cue])
    return rng.choices(outcomes, weights)[0]


def learn(cue, trials=20000, alpha=0.02, seed=0):
    """Return the learned prediction of each cell, averaged over the second half of training."""
    rng = random.Random(seed)
    predictions = [0.0] * len(TAUS)
    averages = [0.0] * len(TAUS)
    half = trials // 2
    for trial in range(trials):
        reward = sample(cue, rng)
        for i, tau in enumerate(TAUS):
            error = reward - predictions[i]
            rate = alpha * (tau if error > 0 else 1 - tau)
            predictions[i] += rate * error
            if trial >= half:
                averages[i] += predictions[i] / (trials - half)
    return averages


def expectile(cue, tau):
    """Exact value at which up- and downward updates balance (found by bisection)."""
    low = min(x for x, _ in CUES[cue])
    high = max(x for x, _ in CUES[cue])
    for _ in range(60):
        mid = (low + high) / 2
        up = sum(p * tau * max(x - mid, 0) for x, p in CUES[cue])
        down = sum(p * (1 - tau) * max(mid - x, 0) for x, p in CUES[cue])
        low, high = (mid, high) if up > down else (low, mid)
    return (low + high) / 2


def main():
    print(f"{'cell (tau)':<12}" + "".join(f"{tau:>7}" for tau in TAUS))
    for cue in CUES:
        print(f"{cue + ' cue':<12}" + "".join(f"{v:7.2f}" for v in learn(cue)))
        print(f"{'  exact':<12}" + "".join(f"{expectile(cue, tau):7.2f}" for tau in TAUS))
    print("\nThe classic cell (0.5) cannot tell the cues apart. The spread across cells can.")


if __name__ == "__main__":
    main()
