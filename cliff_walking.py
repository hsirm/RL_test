"""SARSA vs. Q-learning on Cliff Walking (standard library only).

Both agents explore with a fixed epsilon. Q-learning (off-policy) learns the shortest
path along the cliff edge; SARSA (on-policy) accounts for its own random steps, so it
keeps away from the edge and collects more reward while training.
"""

import argparse
import random

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ALGORITHMS = ("q_learning", "sarsa")


def step(state, action):
    """Return (state, reward, done). Falling off the cliff costs 100 and resets to START."""
    row = min(max(state[0] + ACTIONS[action][0], 0), ROWS - 1)
    col = min(max(state[1] + ACTIONS[action][1], 0), COLS - 1)
    if row == ROWS - 1 and 0 < col < COLS - 1:
        return START, -100, False
    return (row, col), -1, (row, col) == GOAL


def greedy_action(q, state):
    return max(range(len(ACTIONS)), key=lambda a: q[state][a])


def train(algorithm, episodes=2000, alpha=0.1, gamma=1.0, eps=0.1, seed=0):
    """Return (Q-table, reward per episode)."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    rng = random.Random(seed)
    q = {(r, c): [0.0] * len(ACTIONS) for r in range(ROWS) for c in range(COLS)}

    def choose(state):
        if rng.random() < eps:
            return rng.randrange(len(ACTIONS))
        return greedy_action(q, state)

    rewards = []
    for _ in range(episodes):
        state, total, done = START, 0, False
        action = choose(state)
        while not done:
            nxt, reward, done = step(state, action)
            if algorithm == "sarsa":
                next_action = choose(nxt)
                future = q[nxt][next_action]
            else:
                future = max(q[nxt])
            target = reward if done else reward + gamma * future
            q[state][action] += alpha * (target - q[state][action])
            if algorithm == "q_learning":
                next_action = choose(nxt)  # chosen after the update
            state, action, total = nxt, next_action, total + reward
        rewards.append(total)
    return q, rewards


def greedy_path(q, max_steps=100):
    """Follow the greedy policy from START. Return the visited states."""
    state, path, done = START, [START], False
    while not done and len(path) <= max_steps:
        state, _, done = step(state, greedy_action(q, state))
        path.append(state)
    return path


def render(path):
    visited = set(path)

    def cell(r, c):
        if (r, c) == START:
            return "S"
        if (r, c) == GOAL:
            return "G"
        if r == ROWS - 1:
            return "C"
        return "*" if (r, c) in visited else "."

    return "\n".join(" ".join(cell(r, c) for c in range(COLS)) for r in range(ROWS))


def main():
    parser = argparse.ArgumentParser(description="SARSA vs. Q-learning on Cliff Walking.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    for algorithm in ALGORITHMS:
        q, rewards = train(algorithm, episodes=args.episodes, seed=args.seed)
        last = rewards[-500:]
        path = greedy_path(q)
        outcome = "reaches the goal" if path[-1] == GOAL else "does not reach the goal"
        print(f"{algorithm}: mean training reward, last {len(last)} episodes: "
              f"{sum(last) / len(last):.1f}")
        print(f"greedy run {outcome} in {len(path) - 1} steps")
        print(render(path), end="\n\n")


if __name__ == "__main__":
    main()
