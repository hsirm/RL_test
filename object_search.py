"""RL + computer vision: move a box onto an object in an image (standard library only).

A bright 3x3 object is hidden in a noisy 12x12 image. The agent moves a 3x3 box one pixel at
a time and decides when to stop. It sees on which side of the box the extra brightness is,
computed from the pixels. In training it gets a small reward for moving closer, a small
penalty for any other move, and the overlap with the object (IoU) when it stops.
"""

import random

SIZE, BOX = 12, 3
ACTIONS = ("up", "down", "left", "right", "stop")
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
MAX_STEPS = 30


def make_image(rng):
    """Return (image, (row, col) of the object's top-left pixel)."""
    image = [[rng.uniform(0, 0.2) for _ in range(SIZE)] for _ in range(SIZE)]
    row, col = rng.randrange(SIZE - BOX + 1), rng.randrange(SIZE - BOX + 1)
    for r in range(row, row + BOX):
        for c in range(col, col + BOX):
            image[r][c] = rng.uniform(0.7, 1.0)
    return image, (row, col)


def profiles(image):
    """Extra brightness of each row and each column compared with the background."""
    background = sorted(p for row in image for p in row)[SIZE * SIZE // 2]
    rows = [sum(p - background for p in row) for row in image]
    cols = [sum(row[c] - background for row in image) for c in range(SIZE)]
    return rows, cols


def side(profile, start, threshold=1.25):
    """-1 / 1 if there is extra brightness before / after the box, else 0."""
    before, after = sum(profile[:start]), sum(profile[start + BOX:])
    if max(before, after) < threshold:
        return 0
    return -1 if before > after else 1


def observe(profile_pair, box):
    return side(profile_pair[0], box[0]), side(profile_pair[1], box[1])


def iou(a, b):
    """Intersection over union of two boxes given by their top-left pixels."""
    overlap = max(0, BOX - abs(a[0] - b[0])) * max(0, BOX - abs(a[1] - b[1]))
    return overlap / (2 * BOX * BOX - overlap)


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move(box, action):
    dr, dc = MOVES[action]
    return tuple(min(max(x, 0), SIZE - BOX) for x in (box[0] + dr, box[1] + dc))


def random_box(rng):
    return rng.randrange(SIZE - BOX + 1), rng.randrange(SIZE - BOX + 1)


def train(episodes=5000, alpha=0.1, gamma=0.8, eps=0.2, seed=0):
    """Q-learning with a new image in every episode."""
    rng = random.Random(seed)
    q = {(v, h): [0.0] * len(ACTIONS) for v in (-1, 0, 1) for h in (-1, 0, 1)}
    for _ in range(episodes):
        image, target = make_image(rng)
        seen, box = profiles(image), random_box(rng)
        state = observe(seen, box)
        for _ in range(MAX_STEPS):
            if rng.random() < eps:
                action = rng.randrange(len(ACTIONS))
            else:
                action = q[state].index(max(q[state]))
            if ACTIONS[action] == "stop":
                q[state][action] += alpha * (iou(box, target) - q[state][action])
                break
            new_box = move(box, ACTIONS[action])
            reward = 0.05 if distance(new_box, target) < distance(box, target) else -0.05
            nxt = observe(seen, new_box)
            q[state][action] += alpha * (reward + gamma * max(q[nxt]) - q[state][action])
            state, box = nxt, new_box
    return q


def evaluate(q, images=1000, seed=1):
    """Return (mean IoU, mean number of moves) on new images. q=None acts at random."""
    rng = random.Random(seed)
    total_iou = total_moves = 0
    for _ in range(images):
        image, target = make_image(rng)
        seen, box = profiles(image), random_box(rng)
        for _ in range(MAX_STEPS):
            if q is None:
                action = rng.choice(ACTIONS)
            else:
                values = q[observe(seen, box)]
                action = ACTIONS[values.index(max(values))]
            if action == "stop":
                break
            box = move(box, action)
            total_moves += 1
        total_iou += iou(box, target)
    return total_iou / images, total_moves / images


def main():
    q = train()
    for name, table in (("random", None), ("trained", q)):
        overlap, moves = evaluate(table)
        print(f"{name:>8} agent: mean IoU {overlap:.2f} after {moves:.1f} moves")

    print("\nlearned policy (where the brightness is -> action)")
    vertical, horizontal = {-1: "above", 0: "", 1: "below"}, {-1: "left", 0: "", 1: "right"}
    for (v, h), values in q.items():
        place = " ".join(filter(None, (vertical[v], horizontal[h]))) or "inside the box"
        print(f"  {place:<15} -> {ACTIONS[values.index(max(values))]}")


if __name__ == "__main__":
    main()
