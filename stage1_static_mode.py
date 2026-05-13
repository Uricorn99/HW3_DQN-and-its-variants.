"""Stage 1 - Static Mode 基線 DQN

機制：
    S1 Replay Buffer (FIFO)
    S2 Target Network (Hard Update)
    Epsilon-greedy 探索
    標準 TD Target：y = r + gamma * max_a' Q_target(s', a')

嚴格遵守：TF2 + tf.keras + tf.GradientTape，禁止 model.fit()。
"""
from __future__ import annotations

import os
import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from gridworld import Gridworld, STATE_DIM, NUM_ACTIONS


# ====================================================================== #
# Replay Buffer (S1)
# ====================================================================== #
class ReplayBuffer:
    """標準 FIFO 經驗回放緩衝區，用以打散樣本相關性。"""

    def __init__(self, capacity: int):
        self._buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self._buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int32),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self._buffer)


# ====================================================================== #
# Q-Network
# ====================================================================== #
def build_q_network(state_dim: int, num_actions: int) -> tf.keras.Model:
    """簡潔 MLP Q-Network。"""
    inputs = tf.keras.Input(shape=(state_dim,), name="state")
    x = tf.keras.layers.Dense(128, activation="relu")(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    q_values = tf.keras.layers.Dense(num_actions, activation="linear", name="q_values")(x)
    return tf.keras.Model(inputs, q_values, name="DQN")


# ====================================================================== #
# Agent
# ====================================================================== #
@dataclass
class DQNConfig:
    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 10_000
    min_buffer: int = 500
    target_update_every: int = 200  # 步數
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5_000


class DQNAgent:
    def __init__(self, state_dim: int, num_actions: int, config: DQNConfig):
        self.cfg = config
        self.num_actions = num_actions

        self.online_net = build_q_network(state_dim, num_actions)
        self.target_net = build_q_network(state_dim, num_actions)
        self.target_net.set_weights(self.online_net.get_weights())

        self.optimizer = tf.keras.optimizers.Adam(learning_rate=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size)
        self.train_step = 0

    # ------------------------------ ε-greedy ------------------------------ #
    def epsilon(self) -> float:
        frac = min(1.0, self.train_step / self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def select_action(self, state: np.ndarray) -> int:
        if np.random.rand() < self.epsilon():
            return np.random.randint(self.num_actions)
        q = self.online_net(state[None, :], training=False).numpy()[0]
        return int(np.argmax(q))

    # ------------------------------ Target Net (S2) ------------------------------ #
    def maybe_update_target(self):
        if self.train_step % self.cfg.target_update_every == 0:
            self.target_net.set_weights(self.online_net.get_weights())

    # ------------------------------ 訓練 ------------------------------ #
    @tf.function
    def _train_step(self, states, actions, rewards, next_states, dones):
        # 標準 DQN TD Target：使用 Target Net 取 max
        next_q = self.target_net(next_states, training=False)
        max_next_q = tf.reduce_max(next_q, axis=1)
        td_target = rewards + (1.0 - dones) * self.cfg.gamma * max_next_q

        with tf.GradientTape() as tape:
            q_values = self.online_net(states, training=True)
            action_mask = tf.one_hot(actions, self.num_actions, dtype=tf.float32)
            q_taken = tf.reduce_sum(q_values * action_mask, axis=1)
            loss = tf.reduce_mean(tf.square(tf.stop_gradient(td_target) - q_taken))

        grads = tape.gradient(loss, self.online_net.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.online_net.trainable_variables))
        return loss

    def learn(self):
        if len(self.buffer) < max(self.cfg.min_buffer, self.cfg.batch_size):
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.cfg.batch_size)
        loss = self._train_step(
            tf.convert_to_tensor(states),
            tf.convert_to_tensor(actions),
            tf.convert_to_tensor(rewards),
            tf.convert_to_tensor(next_states),
            tf.convert_to_tensor(dones),
        )
        self.train_step += 1
        self.maybe_update_target()
        return float(loss.numpy())


# ====================================================================== #
# 訓練流程
# ====================================================================== #
def train(num_episodes: int = 400, save_prefix: str = "stage1"):
    env = Gridworld(mode="static", max_steps=50, seed=42)
    agent = DQNAgent(STATE_DIM, NUM_ACTIONS, DQNConfig())

    episode_rewards: list[float] = []
    step_losses: list[float] = []

    for ep in range(num_episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.buffer.push(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                step_losses.append(loss)
            state = next_state
            total_reward += reward
        episode_rewards.append(total_reward)

        if (ep + 1) % 20 == 0:
            avg = np.mean(episode_rewards[-20:])
            print(f"[Stage1] Ep {ep+1:4d} | AvgReward(20)={avg:7.3f} | eps={agent.epsilon():.3f}")

    _plot_metrics(episode_rewards, step_losses, save_prefix)
    return episode_rewards, step_losses


def _plot_metrics(rewards, losses, prefix):
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IMAGE")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(rewards, label="Episode Reward", color="tab:blue", alpha=0.5)
    if len(rewards) >= 10:
        kernel = np.ones(10) / 10
        smooth = np.convolve(rewards, kernel, mode="valid")
        plt.plot(range(len(smooth)), smooth, label="Moving Avg (10)", color="tab:red")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(f"{prefix} - Reward per Episode")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_reward.png"), dpi=120)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="tab:orange", alpha=0.7)
    plt.xlabel("Training Step")
    plt.ylabel("MSE Loss")
    plt.title(f"{prefix} - Loss per Step")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_loss.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    random.seed(42)
    train(num_episodes=400, save_prefix="stage1")
