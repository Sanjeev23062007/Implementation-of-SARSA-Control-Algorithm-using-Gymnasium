# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the SARSA control algorithm using the Gymnasium `FrozenLake-v1` environment. The objective is to learn an optimal action-value function (Q-table) that enables the agent to reach the goal while avoiding the holes in the environment. The agent uses an epsilon-greedy policy to balance exploration and exploitation during training.


## Software Requirements
- Python 3.x
- Gymnasium
- NumPy
- Matplotlib
- Jupyter Notebook / JupyterLab / Google Colab / VS Code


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

Initialize the FrozenLake-v1 environment.

Get the number of states and possible actions.

Initialize the Q-table with zeros.

Set the learning parameters:

Learning rate α

Discount factor γ

Exploration rate ε

Select an initial state and choose an action using the epsilon-greedy policy.

Perform the selected action in the environment.

Observe the next state and reward.

If the episode is completed, update the Q-value using the received reward.

Otherwise, select the next action using the epsilon-greedy policy.

Update the Q-value using the SARSA equation:

Q(S,A) = Q(S,A) + α[R + γQ(S',A') - Q(S,A)]
11. Move to the next state and action.
12. Reduce epsilon gradually to decrease exploration.
13. Repeat the process for the specified number of episodes.
14. Calculate the learned policy and plot the learning curve.


## Python Program

```python

# -------------------------------------------------
# SARSA Training
# -------------------------------------------------
# -------------------------------------------------
# SARSA Training
# -------------------------------------------------

rewards_all_episodes = []

for episode in range(num_episodes):
    state, info = env.reset()
    action = epsilon_greedy_action(state, epsilon)
    total_reward = 0

    for step in range(max_steps_per_episode):
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            q_table[state, action] += alpha * (
                reward - q_table[state, action]
            )
            break

        next_action = epsilon_greedy_action(next_state, epsilon)

        td_target = reward + gamma * q_table[next_state, next_action]
        td_error = td_target - q_table[state, action]

        q_table[state, action] += alpha * td_error

        state = next_state
        action = next_action

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards_all_episodes.append(total_reward)

print("Training completed.")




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
```
<img width="1114" height="615" alt="image" src="https://github.com/user-attachments/assets/fa1c484e-16ab-42dd-9465-de247a6c7f42" />



---

## Result


The SARSA algorithm was successfully trained using the FrozenLake-v1 environment.
The average reward increased gradually from a low value and reached approximately
0.9 after sufficient training. The learning curve became stable at a high reward,
showing that the agent learned an effective policy for reaching the goal.


---

## Inference

The results show that SARSA successfully learned the optimal action policy through
continuous interaction with the environment. The increasing average reward
indicates that the agent improved its decision-making over time and learned to
reach the goal while avoiding the holes.


---

