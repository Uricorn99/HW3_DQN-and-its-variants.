"""Stage 3 - Random Mode：PER + 穩定化技巧

於 Stage 2 (Double + Dueling) 之上，新增：
    S5 Prioritized Experience Replay (簡化比例式優先級, SumTree)。
    Stabilization：
        - tf.clip_by_norm 進行梯度裁剪，避免梯度爆炸。
        - tf.keras.optimizers.schedules.PolynomialDecay 學習率退火。
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from gridworld import Gridworld, STATE_DIM, NUM_ACTIONS


# ====================================================================== #
# SumTree for Prioritized Experience Replay
# ====================================================================== #
class SumTree:
    """二元 SumTree：葉節點儲存優先級 (priority)，
    透過內部節點以 O(log n) 進行採樣與更新。"""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = np.empty(capacity, dtype=object)
        self.write = 0
        self.size = 0

    def _propagate(self, idx: int, change: float):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    def total(self) -> float:
        return float(self.tree[0])

    def add(self, priority: float, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float):
        idx = self._retrieve(0, s)
        data_idx = idx - (self.capacity - 1)
        return idx, float(self.tree[idx]), self.data[data_idx]


class PrioritizedReplayBuffer:
    """簡化比例式 PER。

    優先級：p_i = (|delta_i| + eps) ** alpha
    重要性取樣權重：w_i = (N * P(i)) ** (-beta)，beta 由 beta_start 線性退火至 1。
    """

    def __init__(self, capacity: int, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 20_000,
                 eps: float = 1e-6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_priority = 1.0
        self._step = 0

    def __len__(self):
        return self.tree.size

    def _beta(self) -> float:
        frac = min(1.0, self._step / self.beta_steps)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def push(self, *transition):
        # 新樣本給予當前最大優先級，確保至少被採樣一次
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)

    def sample(self, batch_size: int):
        batch, idxs, priorities = [], [], []
        segment = self.tree.total() / batch_size
        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            idx, p, data = self.tree.get(s)
            # 安全防呆：若取到空槽位，回退到任意有效資料
            if data is None:
                # 理論上不會發生 (因 segment 取樣)；保險處理
                data = self.tree.data[random.randrange(self.tree.size)]
                p = self.max_priority ** self.alpha
            batch.append(data)
            idxs.append(idx)
            priorities.append(p)

        priorities = np.asarray(priorities, dtype=np.float64)
        sampling_prob = priorities / max(self.tree.total(), 1e-8)
        beta = self._beta()
        weights = (self.tree.size * sampling_prob) ** (-beta)
        weights /= weights.max() + 1e-8
        self._step += 1

        s, a, r, ns, d = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int32),
            np.asarray(r, dtype=np.float32),
            np.asarray(ns, dtype=np.float32),
            np.asarray(d, dtype=np.float32),
            np.asarray(weights, dtype=np.float32),
            idxs,
        )

    def update_priorities(self, idxs, td_errors):
        for idx, err in zip(idxs, td_errors):
            p = (abs(float(err)) + self.eps)
            self.max_priority = max(self.max_priority, p)
            self.tree.update(idx, p ** self.alpha)


# ====================================================================== #
# Dueling Q-Network (重用 Stage 2 設計)
# ====================================================================== #
def build_dueling_q_network(state_dim: int, num_actions: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(state_dim,), name="state")
    x = tf.keras.layers.Dense(128, activation="relu")(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)

    value = tf.keras.layers.Dense(64, activation="relu")(x)
    value = tf.keras.layers.Dense(1, activation="linear")(value)

    advantage = tf.keras.layers.Dense(64, activation="relu")(x)
    advantage = tf.keras.layers.Dense(num_actions, activation="linear")(advantage)

    q = tf.keras.layers.Lambda(
        lambda a_v: a_v[1] + (a_v[0] - tf.reduce_mean(a_v[0], axis=1, keepdims=True))
    )([advantage, value])
    return tf.keras.Model(inputs, q, name="DuelingDQN")


# ====================================================================== #
# Agent
# ====================================================================== #
@dataclass
class RainbowLiteConfig:
    gamma: float = 0.97
    initial_lr: float = 5e-4
    end_lr: float = 5e-5
    lr_decay_steps: int = 30_000
    batch_size: int = 64
    buffer_size: int = 50_000
    min_buffer: int = 2_000
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay_steps: int = 15_000
    grad_clip_norm: float = 10.0
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_steps: int = 30_000


class PERDoubleDuelingDQNAgent:
    def __init__(self, state_dim: int, num_actions: int, cfg: RainbowLiteConfig):
        self.cfg = cfg
        self.num_actions = num_actions

        self.online_net = build_dueling_q_network(state_dim, num_actions)
        self.target_net = build_dueling_q_network(state_dim, num_actions)
        self.target_net.set_weights(self.online_net.get_weights())

        # 學習率排程 (Stabilization)
        lr_schedule = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=cfg.initial_lr,
            decay_steps=cfg.lr_decay_steps,
            end_learning_rate=cfg.end_lr,
            power=1.0,
        )
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

        self.buffer = PrioritizedReplayBuffer(
            capacity=cfg.buffer_size,
            alpha=cfg.per_alpha,
            beta_start=cfg.per_beta_start,
            beta_steps=cfg.per_beta_steps,
        )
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
    def _train_step(self, states, actions, rewards, next_states, dones, is_weights):
        # Double DQN target
        next_q_online = self.online_net(next_states, training=False)
        next_actions = tf.argmax(next_q_online, axis=1, output_type=tf.int32)
        next_q_target = self.target_net(next_states, training=False)
        next_mask = tf.one_hot(next_actions, self.num_actions, dtype=tf.float32)
        next_q_value = tf.reduce_sum(next_q_target * next_mask, axis=1)
        td_target = rewards + (1.0 - dones) * self.cfg.gamma * next_q_value

        with tf.GradientTape() as tape:
            q_values = self.online_net(states, training=True)
            mask = tf.one_hot(actions, self.num_actions, dtype=tf.float32)
            q_taken = tf.reduce_sum(q_values * mask, axis=1)
            td_error = tf.stop_gradient(td_target) - q_taken
            # 加權 Huber Loss：對離群值更具魯棒性
            huber = tf.keras.losses.Huber(reduction=tf.keras.losses.Reduction.NONE)
            sample_loss = huber(tf.stop_gradient(td_target)[:, None], q_taken[:, None])
            loss = tf.reduce_mean(is_weights * sample_loss)

        grads = tape.gradient(loss, self.online_net.trainable_variables)
        # 梯度裁剪 (Stabilization)
        clipped = [tf.clip_by_norm(g, self.cfg.grad_clip_norm) for g in grads]
        self.optimizer.apply_gradients(zip(clipped, self.online_net.trainable_variables))
        return loss, td_error

    def learn(self):
        if len(self.buffer) < max(self.cfg.min_buffer, self.cfg.batch_size):
            return None
        s, a, r, ns, d, w, idxs = self.buffer.sample(self.cfg.batch_size)
        loss, td_error = self._train_step(
            tf.convert_to_tensor(s), tf.convert_to_tensor(a),
            tf.convert_to_tensor(r), tf.convert_to_tensor(ns),
            tf.convert_to_tensor(d), tf.convert_to_tensor(w),
        )
        self.buffer.update_priorities(idxs, td_error.numpy())
        self.train_step += 1
        self.maybe_update_target()
        return float(loss.numpy())


# ====================================================================== #
# 訓練
# ====================================================================== #
def train(num_episodes: int = 1000, save_prefix: str = "stage3"):
    env = Gridworld(mode="random", max_steps=50, seed=2024)
    agent = PERDoubleDuelingDQNAgent(STATE_DIM, NUM_ACTIONS, RainbowLiteConfig())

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
            print(f"[Stage3] Ep {ep+1:4d} | AvgReward(25)={avg:7.3f} | eps={agent.epsilon():.3f}")

    _plot_metrics(episode_rewards, step_losses, save_prefix)
    return episode_rewards, step_losses


def _plot_metrics(rewards, losses, prefix):
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IMAGE")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(rewards, color="tab:blue", alpha=0.4, label="Episode Reward")
    if len(rewards) >= 30:
        kernel = np.ones(30) / 30
        smooth = np.convolve(rewards, kernel, mode="valid")
        plt.plot(range(len(smooth)), smooth, color="tab:red", label="Moving Avg (30)")
    plt.xlabel("Episode"); plt.ylabel("Total Reward")
    plt.title(f"{prefix} - Reward per Episode (PER + Double + Dueling)")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_reward.png"), dpi=120); plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="tab:orange", alpha=0.6)
    plt.xlabel("Training Step"); plt.ylabel("Weighted Huber Loss")
    plt.title(f"{prefix} - Loss per Step")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_loss.png"), dpi=120); plt.close()


if __name__ == "__main__":
    tf.random.set_seed(2024); np.random.seed(2024); random.seed(2024)
    train(num_episodes=1000, save_prefix="stage3")
