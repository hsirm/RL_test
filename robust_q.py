"""Standard vs. action-robust Q-learning on Cliff Walking (standard library only).

Both agents are trained in the same undisturbed environment. The robust agent assumes that,
with probability rho, an adversary picks the worst action instead of its own. Both are then
tested in an environment they have never seen, where some moves are replaced by random ones.
"""

import argparse
import random

from cliff_walking import ACTIONS, COLS, GOAL, ROWS, START, greedy_action, greedy_path, render, step


def robust_value(action_values, rho):
    """State value when an adversary takes over with probability rho. rho=0 is Q-learning."""
    return (1 - rho) * max(action_values) + rho * min(action_values)


def train(rho=0.0, episodes=3000, alpha=0.5, gamma=1.0, eps=0.2, seed=0):
    """Train without disturbances and return the Q-table."""
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1)")
    rng = random.Random(seed)
    q = {(r, c): [0.0] * len(ACTIONS) for r in range(ROWS) for c in range(COLS)}
    for _ in range(episodes):
        state, done = START, False
        while not done:
            if rng.random() < eps:
                action = rng.randrange(len(ACTIONS))
            else:
                action = greedy_action(q, state)
            nxt, reward, done = step(state, action)
            target = reward if done else reward + gamma * robust_value(q[nxt], rho)
            q[state][action] += alpha * (target - q[state][action])
            state = nxt
    return q


def evaluate(q, slip, episodes=1000, max_steps=500, seed=0):
    """Run the greedy policy while each move is random with probability `slip`.

    Return (mean reward, share of episodes that reach the goal without any fall).
    """
    rng = random.Random(seed)
    total, clean = 0, 0
    for _ in range(episodes):
        state, done, falls = START, False, 0
        for _ in range(max_steps):
            slipped = rng.random() < slip
            action = rng.randrange(len(ACTIONS)) if slipped else greedy_action(q, state)
            state, reward, done = step(state, action)
            total += reward
            falls += reward == -100
            if done:
                break
        clean += done and falls == 0
    return total / episodes, clean / episodes


def main():
    parser = argparse.ArgumentParser(description="Standard vs. action-robust Q-learning.")
    parser.add_argument("--rho", type=float, default=0.1, help="adversary probability in training")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.rho < 1:
        parser.error("--rho must be in [0, 1)")

    agents = {"standard": train(0.0, seed=args.seed), "robust": train(args.rho, seed=args.seed)}
    for name, q in agents.items():
        path = greedy_path(q)
        outcome = "reaches the goal" if path[-1] == GOAL else "does not reach the goal"
        print(f"{name}: undisturbed run {outcome} in {len(path) - 1} steps")
        print(render(path), end="\n\n")

    print("mean reward (episodes without a fall)")
    print(f"{'slip':>5} {'standard':>17} {'robust':>17}")
    for slip in (0.0, 0.05, 0.1, 0.2, 0.3):
        cells = []
        for q in agents.values():
            reward, clean = evaluate(q, slip)
            cells.append(f"{reward:8.1f} ({clean:4.0%})".rjust(17))
        print(f"{slip:>5} {cells[0]} {cells[1]}")


if __name__ == "__main__":
    main()
