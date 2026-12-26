import random

import pytest

from object_search import BOX, SIZE, evaluate, iou, make_image, move, observe, profiles, train


def test_iou():
    assert iou((2, 2), (2, 2)) == 1
    assert iou((2, 2), (2, 3)) == pytest.approx(6 / 12)
    assert iou((0, 0), (5, 5)) == 0


def test_box_stays_inside_the_image():
    assert move((0, 0), "up") == (0, 0)
    assert move((SIZE - BOX, 0), "down") == (SIZE - BOX, 0)
    assert move((3, 3), "right") == (3, 4)


def test_observation_points_to_the_object():
    rng, correct = random.Random(0), 0
    for _ in range(200):
        image, (row, col) = make_image(rng)
        expected = (row > 4) - (row < 4), (col > 4) - (col < 4)
        correct += observe(profiles(image), (4, 4)) == expected
    assert correct / 200 > 0.95


@pytest.mark.parametrize("seed", range(3))
def test_trained_agent_finds_objects_in_new_images(seed):
    trained_iou, moves = evaluate(train(seed=seed))
    random_iou, _ = evaluate(None)
    assert random_iou < 0.15
    assert trained_iou > 0.85
    assert moves < 9
