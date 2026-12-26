"""RL + computer vision: learn to read digits from reward alone (standard library only).

The agent sees a noisy 5x5 image and names a digit. It is only told whether it was right
(reward 1) or wrong (reward 0), never the correct answer. A linear softmax policy is trained
with REINFORCE.
"""

import math
import random

DIGITS = (
    (".###.", "#...#", "#...#", "#...#", ".###."),
    ("..#..", ".##..", "..#..", "..#..", ".###."),
    ("####.", "....#", ".###.", "#....", "#####"),
    ("####.", "....#", "..##.", "....#", "####."),
    ("#..#.", "#..#.", "#####", "...#.", "...#."),
)
TEMPLATES = [[float(c == "#") for row in digit for c in row] for digit in DIGITS]
PIXELS = len(TEMPLATES[0])


def noisy_image(digit, noise, rng):
    """Flip each pixel with probability `noise`."""
    return [1 - p if rng.random() < noise else p for p in TEMPLATES[digit]]


def policy(weights, image):
    """Return the probability of naming each digit. The last weight of each row is a bias."""
    scores = [sum(w * p for w, p in zip(row, image)) + row[PIXELS] for row in weights]
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    return [e / sum(exps) for e in exps]


def new_weights():
    return [[0.0] * (PIXELS + 1) for _ in DIGITS]


def train(steps=10000, lr=0.1, noise=0.1, seed=0):
    rng = random.Random(seed)
    weights, baseline = new_weights(), 0.0
    for _ in range(steps):
        digit = rng.randrange(len(DIGITS))
        image = noisy_image(digit, noise, rng)
        probs = policy(weights, image)
        guess = rng.choices(range(len(DIGITS)), probs)[0]
        reward = float(guess == digit)
        advantage = reward - baseline
        baseline += 0.01 * (reward - baseline)
        for k, row in enumerate(weights):
            step = lr * advantage * ((k == guess) - probs[k])
            for i, p in enumerate(image):
                row[i] += step * p
            row[PIXELS] += step
    return weights


def accuracy(classify, images=2000, noise=0.1, seed=1):
    """Share of new noisy images that `classify` names correctly."""
    rng = random.Random(seed)
    correct = 0
    for _ in range(images):
        digit = rng.randrange(len(DIGITS))
        correct += classify(noisy_image(digit, noise, rng)) == digit
    return correct / images


def learned_classifier(weights):
    def classify(image):
        probs = policy(weights, image)
        return probs.index(max(probs))

    return classify


def nearest_template(image):
    """Best possible classifier for this noise. It knows the clean digits."""
    distances = [sum(a != b for a, b in zip(image, t)) for t in TEMPLATES]
    return distances.index(min(distances))


def main():
    agent = learned_classifier(train())
    print("accuracy on new images")
    print(f"{'noise':>6} {'chance':>8} {'agent':>8} {'best possible':>14}")
    for noise in (0.0, 0.1, 0.2):
        print(f"{noise:>6} {1 / len(DIGITS):>8.0%} {accuracy(agent, noise=noise):>8.1%} "
              f"{accuracy(nearest_template, noise=noise):>14.1%}")

    image = noisy_image(4, 0.1, random.Random(3))
    print(f"\nexample, a noisy 4 that the agent reads as {agent(image)}:")
    for r in range(5):
        print("".join("#" if p else "." for p in image[5 * r:5 * r + 5]))


if __name__ == "__main__":
    main()
