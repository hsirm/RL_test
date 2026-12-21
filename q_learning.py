"""Tabular Q-learning on a small deterministic GridWorld (standard library only)."""

import argparse
import random

GRID = (
    "S...",
    ".#.X",
    "...X",
    "X..G",
)
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ARROWS = "^>v<"


class GridWorld:
    """S = start, G = goal (+1), X = pit (-1), # = wall. Each other step costs 0.01."""

    def __init__(self, grid=GRID, max_steps=50):
        self.grid = grid
        self.rows, self.cols = len(grid), len(grid[0])
        self.max_steps = max_steps
        self.start = next(
            (r, c) for r in range(self.rows) for c in range(self.cols) if grid[r][c] == "S"
        )
        self.reset()

    def reset(self):
        self.pos = self.start
        self.steps = 0
        return self.pos

    def step(self, action):
        """Return (state, reward, terminated, truncated)."""
        dr, dc = ACTIONS[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] != "#":
            self.pos = (r, c)
        self.steps += 1
        cell = self.grid[self.pos[0]][self.pos[1]]
        if cell == "G":
            return self.pos, 1.0, True, False
        if cell == "X":
            return self.pos, -1.0, True, False
        return self.pos, -0.01, False, self.steps >= self.max_steps


def greedy_action(q, state):
    return max(range(len(ACTIONS)), key=lambda a: q[state][a])


def train(env, episodes=2000, alpha=0.2, gamma=0.95, eps_start=1.0, eps_end=0.05, seed=0):
    """Train with a linearly decaying epsilon. Return (Q-table, reward per episode)."""
    rng = random.Random(seed)
    q = {(r, c): [0.0] * len(ACTIONS) for r in range(env.rows) for c in range(env.cols)}
    rewards = []
    for episode in range(episodes):
        eps = eps_start + (eps_end - eps_start) * episode / max(1, episodes - 1)
        state, total, done = env.reset(), 0.0, False
        while not done:
            if rng.random() < eps:
                action = rng.randrange(len(ACTIONS))
            else:
                action = greedy_action(q, state)
            nxt, reward, terminated, truncated = env.step(action)
            # Bootstrap on truncation, but never past a terminal state.
            target = reward if terminated else reward + gamma * max(q[nxt])
            q[state][action] += alpha * (target - q[state][action])
            state, total, done = nxt, total + reward, terminated or truncated
        rewards.append(total)
    return q, rewards


def evaluate(env, q):
    """Run one greedy episode. Return (total reward, visited states)."""
    state, total, done = env.reset(), 0.0, False
    path = [state]
    while not done:
        state, reward, terminated, truncated = env.step(greedy_action(q, state))
        path.append(state)
        total += reward
        done = terminated or truncated
    return total, path


def render_policy(env, q):
    return "\n".join(
        " ".join(
            cell if cell in "#XG" else ARROWS[greedy_action(q, (r, c))]
            for c, cell in enumerate(row)
        )
        for r, row in enumerate(env.grid)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    env = GridWorld()
    q, rewards = train(env, episodes=args.episodes, seed=args.seed)
    window = min(100, len(rewards))
    print(f"mean reward, first {window} episodes: {sum(rewards[:window]) / window:.3f}")
    print(f"mean reward, last {window} episodes:  {sum(rewards[-window:]) / window:.3f}")
    total, path = evaluate(env, q)
    print(f"greedy run: reward {total:.2f} in {len(path) - 1} steps")
    print(render_policy(env, q))


if __name__ == "__main__":
    main()
