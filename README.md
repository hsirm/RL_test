# RL_test

Five small reinforcement learning tests. The scripts need only Python 3.

## 1. Q-learning on a 4x4 GridWorld

```
S . . .      S  start
. # . X      G  goal (+1)
. . . X      X  pit (-1)
X . . G      #  wall
```

Every other step costs 0.01, so the agent has to find the shortest safe path.

```
python q_learning.py
python q_learning.py --episodes 500 --seed 3
```

It prints the mean reward early and late in training, the result of one greedy run, and the learned policy.

## 2. SARSA vs. Q-learning on Cliff Walking

```
. . . . . . . . . . . .
. . . . . . . . . . . .      S  start
. . . . . . . . . . . .      G  goal
S C C C C C C C C C C G      C  cliff (-100, back to start)
```

Every other step costs 1. Both agents take a random action 10% of the time while training.

```
python cliff_walking.py
```

With the default settings (2000 episodes, seed 0):

| Algorithm | Greedy path | Mean training reward, last 500 episodes |
|---|---|---|
| Q-learning | 13 steps, along the cliff edge | -48.6 |
| SARSA | 15 steps, one row away from the edge | -19.8 |

Q-learning finds the shortest path but often falls while exploring. SARSA learns a longer, safer path.

## 3. Exploration on a multi-armed bandit

Five arms pay 1 with probability 0.2, 0.35, 0.5, 0.65 and 0.8. The agent has to find the best one while losing as little reward as possible.

```
python bandit.py
```

With the default settings (200 runs of 2000 steps):

| Policy | Mean regret | Best arm pulled |
|---|---|---|
| Greedy | 156.0 | 65% |
| Epsilon-greedy (0.1) | 75.6 | 88% |
| UCB1 | 106.7 | 79% |

Regret is the expected reward lost compared with always pulling the best arm. Greedy often gets stuck on a worse arm because it never explores.

## 4. Neuroscience: dopamine as a TD error

A cue is followed by a reward 10 time steps later. A TD-learning agent learns to predict the reward, and its TD error stands in for the short burst of activity in dopamine neurons.

```
python dopamine_td.py
```

With the default settings (500 trials):

| Condition | TD error at the cue | TD error at the reward time |
|---|---|---|
| Before training, reward given | 0.00 | +1.00 |
| After training, reward given | +0.82 | 0.00 |
| After training, reward left out | +0.82 | -1.00 |

The response moves from the reward to the cue, and an expected reward that does not arrive gives a dip. This is a simplified version of the model discussed in:

Schultz W, Dayan P, Montague PR (1997). A neural substrate of prediction and reward. *Science* 275(5306):1593-1599. [doi:10.1126/science.275.5306.1593](https://doi.org/10.1126/science.275.5306.1593)

## 5. Neuroscience: habit vs. planning in the two-step task

A first choice leads to one of two second-stage states: its common one 70% of the time, the other (rare) one 30% of the time. A second choice there may pay a reward. The question is whether the agent repeats its first choice on the next trial.

```
python two_step.py
```

Probability of repeating the first choice with the default settings (20000 trials, seed 0):

| Previous trial | Model-free agent | Model-based agent |
|---|---|---|
| Rewarded, common transition | 0.90 | 0.65 |
| Rewarded, rare transition | 0.90 | 0.44 |
| Unrewarded, common transition | 0.56 | 0.45 |
| Unrewarded, rare transition | 0.58 | 0.66 |

The model-free agent only cares whether it was rewarded. The model-based agent also takes the transition into account: after a rewarded rare transition it tends to switch, because the other first choice is more likely to lead back to the rewarded state. Human choices in this task reflected both influences:

Daw ND, Gershman SJ, Seymour B, Dayan P, Dolan RJ (2011). Model-based influences on humans' choices and striatal prediction errors. *Neuron* 69(6):1204-1215. [doi:10.1016/j.neuron.2011.02.027](https://doi.org/10.1016/j.neuron.2011.02.027)

The agents here are simplified versions of the ones in the paper.

## Run the tests

```
pip install pytest
python -m pytest
```
