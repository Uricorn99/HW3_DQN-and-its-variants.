"""Stage 2 - Player Mode：Double DQN + Dueling DQN

延伸 Stage 1，新增：
    S3 Double DQN：online 選動作，target 評估價值，緩解 Q 值高估。
    S4 Dueling DQN：將 Q(s,a) 拆解為 V(s) + (A(s,a) - mean A)，
                   提升狀態價值估計穩定度。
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
# Replay Buffer
# ====================================================================== #
class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buffer: deque = deque(maxlen=capacity)

    def push(self, *transition):
        self._buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self._buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int32),
            np.asarray(r, dtype=np.float32),
            np.asarray(ns, dtype=np.float32),
            np.asarray(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self._buffer)


# ====================================================================== #
# Dueling Q-Network (S4)
# ====================================================================== #
def build_dueling_q_network(state_dim: int, num_actions: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(state_dim,), name="state")
    x = tf.keras.layers.Dense(128, activation="relu")(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)

    # Value stream V(s)
    value = tf.keras.layers.Dense(64, activation="relu")(x)
    value = tf.keras.layers.Dense(1, activation="linear", name="V")(value)

    # Advantage stream A(s, a)
    advantage = tf.keras.layers.Dense(64, activation="relu")(x)
    advantage = tf.keras.layers.Dense(num_actions, activation="linear", name="A")(advantage)

    # 聚合：Q = V + (A - mean(A))，去除恆等性使分解唯一
    q_values = tf.keras.layers.Lambda(
        lambda a_v: a_v[1] + (a_v[0] - tf.reduce_mean(a_v[0], axis=1, keepdims=True))
    )([advantage, value])

    return tf.keras.Model(inputs, q_values, name="DuelingDQN")


# ====================================================================== #
# Agent
# ====================================================================== #
@dataclass
class DoubleDuelingDQNConfig:
    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 20_000
    min_buffer: int = 1_000
    target_update_every: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 8_000


class DoubleDuelingDQNAgent:
    def __init__(self, state_dim: int, num_actions: int, config: DoubleDuelingDQNConfig):
        self.cfg = config
        self.num_actions = num_actions
        self.online_net = build_dueling_q_network(state_dim, num_actions)
        self.target_net = build_dueling_q_network(state_dim, num_actions)
        self.target_net.set_weights(self.online_net.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size)
        self.train_step = 0

    def epsilon(self) -> float:
        frac = min(1.0, self.train_step / self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def select_action(self, state: np.ndarray) -> int:
        if np.random.rand() < self.epsilon():
            return np.random.randint(self.num_actions)
        q = self.online_net(state[None, :], training=False).numpy()[0]
        return int(np.argmax(q))

    def maybe_update_target(self):
        if self.train_step % self.cfg.target_update_every == 0:
            self.target_net.set_weights(self.online_net.get_weights())

    @tf.function
    def _train_step(self, states, actions, rewards, next_states, dones):
        # ---- Double DQN (S3) ----
        # 1) Online 網路選擇下一步最佳動作
        next_q_online = self.online_net(next_states, training=False)
        next_actions = tf.argmax(next_q_online, axis=1, output_type=tf.int32)
        # 2) Target 網路評估該動作的 Q 值
        next_q_target = self.target_net(next_states, training=False)
        next_action_mask = tf.one_hot(next_actions, self.num_actions, dtype=tf.float32)
        next_q_value = tf.reduce_sum(next_q_target * next_action_mask, axis=1)

        td_target = rewards + (1.0 - dones) * self.cfg.gamma * next_q_value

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
        s, a, r, ns, d = self.buffer.sample(self.cfg.batch_size)
        loss = self._train_step(
            tf.convert_to_tensor(s), tf.convert_to_tensor(a),
            tf.convert_to_tensor(r), tf.convert_to_tensor(ns),
            tf.convert_to_tensor(d),
        )
        self.train_step += 1
        self.maybe_update_target()
        return float(loss.numpy())


# ====================================================================== #
# 訓練流程
# ====================================================================== #
def train(num_episodes: int = 600, save_prefix: str = "stage2"):
    env = Gridworld(mode="player", max_steps=50, seed=123)
    agent = DoubleDuelingDQNAgent(STATE_DIM, NUM_ACTIONS, DoubleDuelingDQNConfig())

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

        if (ep + 1) % 25 == 0:
            avg = np.mean(episode_rewards[-25:])
            print(f"[Stage2] Ep {ep+1:4d} | AvgReward(25)={avg:7.3f} | eps={agent.epsilon():.3f}")

    _plot_metrics(episode_rewards, step_losses, save_prefix)
    return episode_rewards, step_losses


def _plot_metrics(rewards, losses, prefix):
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IMAGE")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(rewards, color="tab:blue", alpha=0.5, label="Episode Reward")
    if len(rewards) >= 20:
        kernel = np.ones(20) / 20
        smooth = np.convolve(rewards, kernel, mode="valid")
        plt.plot(range(len(smooth)), smooth, color="tab:red", label="Moving Avg (20)")
    plt.xlabel("Episode"); plt.ylabel("Total Reward")
    plt.title(f"{prefix} - Reward per Episode (Double + Dueling DQN)")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_reward.png"), dpi=120); plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="tab:orange", alpha=0.7)
    plt.xlabel("Training Step"); plt.ylabel("MSE Loss")
    plt.title(f"{prefix} - Loss per Step")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_loss.png"), dpi=120); plt.close()


if __name__ == "__main__":
    tf.random.set_seed(123); np.random.seed(123); random.seed(123)
    train(num_episodes=600, save_prefix="stage2")
