"""TD-learning model of dopamine reward prediction errors (standard library only).

A cue is followed by a reward after a fixed delay. The TD error plays the role of the
phasic dopamine response: it moves from the reward to the cue with training, and dips
below zero when an expected reward is left out.
"""

import argparse

TRIAL_LENGTH = 20
CUE, REWARD = 5, 15  # time steps


def run_trial(values, alpha=0.1, gamma=0.98, rewarded=True):
    """Run one trial, update `values` in place and return the TD error at each time step.

    values[t] is the predicted future reward at time t. Time is only tracked from the cue
    onwards, and the cue itself comes as a surprise, so values before the cue stay at 0.
    """
    errors = [0.0] * TRIAL_LENGTH
    for t in range(1, TRIAL_LENGTH):
        reward = 1.0 if rewarded and t == REWARD else 0.0
        errors[t] = reward + gamma * values[t] - values[t - 1]
        if t - 1 >= CUE:
            values[t - 1] += alpha * errors[t]
    return errors


def train(trials=500, alpha=0.1, gamma=0.98):
    """Return (values, TD errors of every trial)."""
    values = [0.0] * TRIAL_LENGTH
    history = [run_trial(values, alpha, gamma) for _ in range(trials)]
    return values, history


def probe(values, gamma=0.98, rewarded=True):
    """Return the TD errors of one trial without learning from it."""
    return run_trial(list(values), alpha=0.0, gamma=gamma, rewarded=rewarded)


def render(errors, width=20):
    lines = []
    for t, error in enumerate(errors):
        size = round(abs(error) * width)
        left = ("-" * size if error < 0 else "").rjust(width)
        right = ("+" * size if error > 0 else "").ljust(width)
        label = {CUE: "cue", REWARD: "reward time"}.get(t, "")
        lines.append(f"{t:>3} {left}|{right} {label}".rstrip())
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="TD-learning model of dopamine responses.")
    parser.add_argument("--trials", type=int, default=500)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    values, history = train(args.trials)
    conditions = (
        ("before training, reward given", history[0]),
        (f"after {args.trials} trials, reward given", probe(values)),
        (f"after {args.trials} trials, reward left out", probe(values, rewarded=False)),
    )
    for title, errors in conditions:
        print(f"{title}: TD error at cue {errors[CUE]:+.2f}, at reward time {errors[REWARD]:+.2f}")
        print(render(errors), end="\n\n")


if __name__ == "__main__":
    main()
