# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the SARSA control algorithm using the Gymnasium `FrozenLake-v1` environment. The objective is to learn an optimal action-value function (Q-table) that enables the agent to reach the goal while avoiding the holes in the environment. The agent uses an epsilon-greedy policy to balance exploration and exploitation during training.


## Software Requirements



## Environment Description

The project uses the `FrozenLake-v1` environment from Gymnasium. It is a grid-based environment in which the agent must move from the starting state to the goal while avoiding holes.

The environment contains **16 states (4 × 4 grid)** and **4 possible actions**:

- `0` – Left
- `1` – Down
- `2` – Right
- `3` – Up

The agent receives a reward when it successfully reaches the goal. SARSA learns the Q-values through repeated interaction with the environment using an epsilon-greedy policy.



## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm


## Python Program

```python

# -------------------------------------------------
# SARSA Training
# -------------------------------------------------
# Write your code here




```
---

## Output

```text
Final Q-table:
[[0.78170442 0.77336026 0.7074021  0.74797571]
 [0.74485939 0.         0.51576365 0.61423603]
 [0.39209723 0.67222248 0.42627401 0.44891752]
 [0.55317496 0.         0.29927014 0.30343113]
 [0.81031707 0.85571214 0.         0.76361376]
 [0.         0.         0.         0.        ]
 [0.         0.87948782 0.         0.52520388]
 [0.         0.         0.         0.        ]
 [0.80145019 0.         0.94860681 0.80072912]
 [0.80381585 0.84363584 0.96707959 0.        ]
 [0.94545653 0.989992   0.         0.83925215]
 [0.         0.         0.         0.        ]
 [0.         0.         0.         0.        ]
 [0.         0.97510319 0.98852319 0.95447389]
 [0.97785089 0.98882688 1.         0.92907209]
 [0.         0.         0.         0.        ]]

State Value Function:
0.78 0.74 0.67 0.55
0.86 0.00 0.88 0.00
0.95 0.97 0.99 0.00
0.00 0.99 1.00 0.00

Learned Policy:
L L D L
D L D L
R R D L
L R R L

Average reward over last 1000 episodes: 0.934

<img width="1114" height="615" alt="image" src="https://github.com/user-attachments/assets/fa1c484e-16ab-42dd-9465-de247a6c7f42" />


```

---

## Result
```text



```

---

## Inference
```text



```
---

