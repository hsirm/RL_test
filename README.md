# RL_test

Eleven small reinforcement learning tests. The scripts need only Python 3.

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

## 6. Robustness: standard vs. action-robust Q-learning

Both agents train on Cliff Walking without any disturbance. The robust agent assumes that, with probability `rho` = 0.1, an adversary picks the worst action, so it uses this value for the next state:

```
(1 - rho) * max Q(s', a) + rho * min Q(s', a)
```

Both are then tested where each move is replaced by a random one with probability `slip`, which neither has seen in training.

```
python robust_q.py
python robust_q.py --rho 0.2
```

Mean reward over 1000 episodes, and the share of episodes without a fall (seed 0):

| Slip | Standard | Robust |
|---|---|---|
| 0 | -13.0 (100%) | -17.0 (100%) |
| 0.05 | -27.9 (88%) | -19.0 (99%) |
| 0.1 | -41.4 (78%) | -21.4 (98%) |
| 0.2 | -82.2 (60%) | -29.1 (93%) |
| 0.3 | -133.2 (48%) | -39.3 (88%) |

The robust agent takes the row farthest from the cliff. That costs 4 extra steps when nothing goes wrong and pays off as soon as there are disturbances.

The adversary follows the probabilistic action-robust setting in:

Tessler C, Efroni Y, Mannor S (2019). Action Robust Reinforcement Learning and Applications in Continuous Control. *ICML*, PMLR 97:6215-6224. [Link](https://proceedings.mlr.press/v97/tessler19a.html)

## 7. RL + neuroscience: successor representation

An animal explores a track with a reward at the left end, then finds a bigger reward at the right end. The successor representation (SR) stores which places follow which, so the new reward changes its values everywhere at once. A model-free learner only updates the place where it saw the reward.

```
python successor.py
```

| Choice at the start | Model-free | SR |
|---|---|---|
| Before the discovery | left | left |
| After the discovery | left | right |

Background: Stachenfeld KL, Botvinick MM, Gershman SJ (2017). The hippocampus as a predictive map. *Nature Neuroscience* 20(11):1643-1653. [doi:10.1038/nn.4650](https://doi.org/10.1038/nn.4650)

## 8. RL + computer vision: reading digits from reward

The agent sees a noisy 5x5 image of a digit (0 to 4) and names it. It is only told whether it was right, never the correct answer. A linear softmax policy is trained with REINFORCE on images with 10% flipped pixels.

```
python digit_bandit.py
```

Accuracy on 2000 new images (chance is 20%):

| Flipped pixels | Agent | Best possible |
|---|---|---|
| 0% | 100.0% | 100.0% |
| 10% | 98.9% | 99.0% |
| 20% | 91.2% | 92.7% |

## 9. RL + NLP: tuning a tiny language model

A bigram model is estimated from ten short sentences, then tuned with REINFORCE to write positive ones. A KL penalty with strength `beta` keeps it close to the original model.

```
python text_rl.py
```

| Model | Positive sentences | KL from the base model |
|---|---|---|
| Base | 31% | 0.00 |
| Tuned, beta = 1 | 76% | 0.44 |
| Tuned, beta = 0 | 100% | 2.54 |

Without the penalty the model gets the full reward but keeps repeating a few sentences.

Background: Ziegler DM et al. (2019). Fine-Tuning Language Models from Human Preferences. [arXiv:1909.08593](https://arxiv.org/abs/1909.08593)

## 10. RL + neuroscience: a distributional code for reward

Each simulated dopamine cell learns from positive and negative prediction errors at different rates (`tau`). Two cues have the same mean reward of 5: "safe" pays 4 or 6, "risky" pays 0 or 10.

```
python distributional_dopamine.py
```

Learned prediction of each cell:

| Cue | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| Safe | 4.20 | 4.61 | 5.01 | 5.41 | 5.80 |
| Risky | 1.02 | 3.05 | 5.06 | 7.05 | 9.02 |

The classic cell (0.5) cannot tell the cues apart, but the spread across cells can.

Background: Dabney W et al. (2020). A distributional code for value in dopamine-based reinforcement learning. *Nature* 577:671-675. [doi:10.1038/s41586-019-1924-6](https://doi.org/10.1038/s41586-019-1924-6)

## 11. RL + computer vision: finding an object

A bright 3x3 object is hidden in a noisy 12x12 image. The agent moves a 3x3 box one pixel at a time and decides when to stop. It sees on which side of the box the extra brightness is, computed from the pixels.

```
python object_search.py
```

On 1000 new images:

| Agent | Mean overlap (IoU) | Mean number of moves |
|---|---|---|
| Random | 0.05 | 4.0 |
| Trained | 0.94 | 6.5 |

Background: Caicedo JC, Lazebnik S (2015). Active Object Localization with Deep Reinforcement Learning. *ICCV*, 2488-2496. [Link](https://openaccess.thecvf.com/content_iccv_2015/html/Caicedo_Active_Object_Localization_ICCV_2015_paper.html)

## Run the tests

```
pip install pytest
python -m pytest
```
