# RL_test

A small reinforcement learning test: tabular Q-learning on a 4x4 GridWorld.

```
S . . .      S  start
. # . X      G  goal (+1)
. . . X      X  pit (-1)
X . . G      #  wall
```

Every other step costs 0.01, so the agent has to find the shortest safe path.

## Run

The script needs only Python 3:

```
python q_learning.py
python q_learning.py --episodes 500 --seed 3
```

It prints the mean reward early and late in training, the result of one greedy run, and the learned policy.

## Test

```
pip install pytest
python -m pytest
```
