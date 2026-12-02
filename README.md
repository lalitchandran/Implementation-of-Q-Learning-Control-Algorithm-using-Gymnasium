# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

---

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The environment is slippery, so an intended action may move the agent in a different direction. The agent must learn, from experience alone, a policy that reaches the goal without falling into a hole.

The objective of this experiment is to:

1. Train an agent with the off-policy Q-Learning update over many episodes.
2. Use epsilon-greedy action selection with a decaying epsilon for exploration and exploitation.
3. Learn the action-value function $Q(s,a)$ that approximates the optimal action values.
4. Derive the estimated state-value function and the learned policy from the final Q-table.
5. Measure performance as the average reward over the last 1000 episodes and plot the learning curve.

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The experiment uses the Gymnasium `FrozenLake-v1` environment with the default 4 × 4 map and slippery dynamics.

```
SFFF
FHFH
FFFH
HFFG
```

Here `S` is the start state, `F` is a frozen (safe) tile, `H` is a hole, and `G` is the goal.

| Component | Description |
|---|---|
| Environment | `FrozenLake-v1` |
| Map | 4 × 4 default map (`map_name="4x4"`) |
| Observation space | 16 discrete states |
| Action space | 4 discrete actions |
| Actions | 0 = Left, 1 = Down, 2 = Right, 3 = Up |
| Reward | +1 for reaching the goal, 0 otherwise |
| Terminal states | Goal (state 15) and hole states (5, 7, 11, 12) |
| Slipperiness | Enabled (`is_slippery=True`) |
| Number of episodes | 10,000 |
| Max steps per episode | 100 |
| Learning rate ($\alpha$) | 0.1 |
| Discount factor ($\gamma$) | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay (per episode) | 0.9995 |

---

## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $\max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

Because the target uses the best action in the next state rather than the action the agent actually takes, Q-Learning is an **off-policy** method. It learns the value of the greedy policy even while the agent behaves epsilon-greedily.

When the transition ends an episode (goal or hole), the bootstrapped term is dropped, so the target is just the reward.

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

Here $\epsilon$ starts at 1.0 and is multiplied by 0.9995 after each episode, but never falls below 0.05.

---

## Algorithm

1. Create the Gymnasium `FrozenLake-v1` environment (4 × 4, slippery).
2. Initialize the Q-table $Q(s,a) = 0$ for all state-action pairs.
3. Set the hyperparameters: $\alpha$, $\gamma$, $\epsilon$, $\epsilon_{\min}$, and the decay factor.
4. For each episode:
   - Reset the environment.
   - For each step in the episode:
     - Choose action $A$ from the current state $S$ using epsilon-greedy.
     - Take action $A$, observe reward $R$ and next state $S'$.
     - Update $Q(S,A) \leftarrow Q(S,A) + \alpha\,[R + \gamma \max_a Q(S',a) - Q(S,A)]$, using 0 for the future term if the episode has ended.
     - Set $S \leftarrow S'$.
     - Stop the episode if it terminated or was truncated.
   - Decay $\epsilon$, and store the episode's total reward.
5. Derive the state-value function $V(s) = \max_a Q(s,a)$ and the greedy policy $\pi(s) = \arg\max_a Q(s,a)$.
6. Report the Q-table, state values, policy, and the average reward over the last 1000 episodes, and plot the moving-average learning curve.

---

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------

env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration rate
epsilon_min = 0.05
epsilon_decay = 0.9995

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((env.observation_space.n, env.action_space.n))

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):
    """
    Selects an action using epsilon-greedy strategy.
    """
    if np.random.random() < epsilon:
        return env.action_space.sample()
    return np.argmax(Q[state])

# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps_per_episode):

        action = epsilon_greedy_action(state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        # Off-policy target: uses the best next action, not the one actually taken
        best_next_value = np.max(Q[next_state])
        q_target = reward + gamma * best_next_value * (1 - (terminated or truncated))
        Q[state, action] = Q[state, action] + alpha * (q_target - Q[state, action])

        total_reward += reward
        state = next_state

        if terminated or truncated:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    episode_rewards.append(total_reward)

state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)

print("Q-Learning Training Completed!")
print("Final Epsilon:", epsilon)

# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)

# -------------------------------------------------
# Output
# -------------------------------------------------

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - FrozenLake")
plt.grid(True)
plt.show()

env.close()
```

---

## Output

<img width="487" height="603" alt="image" src="https://github.com/user-attachments/assets/3889d12a-f139-4869-b484-b29f14ae2eb3" />


### Learning Curve

Moving average of episode reward (window of 500 episodes) plotted against episode number.
<img width="753" height="525" alt="image" src="https://github.com/user-attachments/assets/4176c540-60f0-46f1-9382-571334cd4404" />

---

## Result

Q-Learning was trained for 10,000 episodes on the 4 × 4 slippery FrozenLake environment with epsilon-greedy exploration. The final Q-table gave a start-state value of $V(\text{start}) \approx \_\_\_\_$, with the learned action at the start state being `\_\_\_`. The average reward over the last 1000 episodes was `\_\_\_\_`.

---

## Inference

- Q-Learning is off-policy: its target uses $\max_a Q(S_{t+1},a)$, so it estimates the values of the greedy policy regardless of the exploratory actions taken during training.
- Compared with SARSA on the same map and hyperparameters, Q-Learning's values are typically less cautious near holes, because its target assumes the best action will be taken in the next state even when exploration might choose a risky one.
- The Q-values for hole states and the goal state remain zero, since episodes end on entering them and their action values are never bootstrapped from.
- The learned policy should point toward the goal while avoiding holes. Because the environment is slippery, some greedy actions may still lead into a hole with some probability.
- The average reward over the last 1000 episodes is measured while epsilon is at its minimum of 0.05, so about 5% of actions in those episodes are random.
- Results vary between runs because the environment and exploration are random and no seed is set. Comparing Q-Learning and SARSA fairly would require averaging over several seeds.
