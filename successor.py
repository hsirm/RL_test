"""RL + neuroscience: successor representation vs. model-free values (standard library only).

An animal explores a track with a reward at the left end. Later it finds a big reward at the
right end, without walking there from the middle. The successor representation (SR) stores
which places follow which, so it can use the new reward everywhere at once. A model-free
learner only updates the place where it saw the reward.
"""

import random

N = 11  # places on the track; both ends are terminal
START, LEFT_END, RIGHT_END = N // 2, 0, N - 1


def explore(rewards, episodes=5000, alpha=0.02, gamma=0.95, seed=0):
    """Random walks on the track. Return (model-free values, SR matrix, learned rewards)."""
    rng = random.Random(seed)
    values = [0.0] * N
    sr = [[0.0] * N for _ in range(N)]
    learned_rewards = [0.0] * N
    for _ in range(episodes):
        place, done = START, False
        while not done:
            done = place in (LEFT_END, RIGHT_END)
            nxt = None if done else place + rng.choice((-1, 1))
            future = 0.0 if done else values[nxt]
            values[place] += alpha * (rewards[place] + gamma * future - values[place])
            for s in range(N):
                future = 0.0 if done else sr[nxt][s]
                sr[place][s] += alpha * ((s == place) + gamma * future - sr[place][s])
            learned_rewards[place] += alpha * (rewards[place] - learned_rewards[place])
            place = nxt
    return values, sr, learned_rewards


def sr_values(sr, learned_rewards):
    return [sum(m * r for m, r in zip(row, learned_rewards)) for row in sr]


def discover(values, learned_rewards, place, reward, visits=20, alpha=0.5):
    """Put the animal directly at an end of the track, where it finds `reward`."""
    values, learned_rewards = list(values), list(learned_rewards)
    for _ in range(visits):
        values[place] += alpha * (reward - values[place])
        learned_rewards[place] += alpha * (reward - learned_rewards[place])
    return values, learned_rewards


def preferred_direction(values):
    return "left" if values[START - 1] > values[START + 1] else "right"


def main():
    rewards = [0.0] * N
    rewards[LEFT_END] = 1.0
    values, sr, learned = explore(rewards)
    new_values, new_learned = discover(values, learned, RIGHT_END, 3.0)

    print("choice at the start     model-free   SR")
    before = preferred_direction(values), preferred_direction(sr_values(sr, learned))
    after = preferred_direction(new_values), preferred_direction(sr_values(sr, new_learned))
    print(f"before the discovery    {before[0]:<12} {before[1]}")
    print(f"after the discovery     {after[0]:<12} {after[1]}")

    print("\nSR 'place field' of the middle place (expected future visits from each place):")
    for place in range(N):
        print(f"{place:>3} {sr[place][START]:.2f} {'#' * round(sr[place][START] * 15)}")


if __name__ == "__main__":
    main()
