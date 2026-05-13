"""Gridworld 環境 (參考 DRL in Action 教材)

提供三種難度模式：
    - static : 玩家、牆、陷阱、目標皆固定位置 (最簡單)
    - player : 僅玩家位置隨機，其餘固定 (中等)
    - random : 所有元素皆隨機放置 (最困難，含稀疏獎勵)

狀態以 4x4x4 的 one-hot 張量表示，4 個通道分別代表
玩家 (P)、牆 (W)、陷阱 (-)、目標 (+)。為方便 MLP，
回傳時會展平為 64 維向量。

採用通用語言：
    Player / Wall / Pit / Goal 即為領域實體名稱。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple

GRID_SIZE = 4
NUM_CHANNELS = 4  # player, wall, pit, goal
STATE_DIM = GRID_SIZE * GRID_SIZE * NUM_CHANNELS  # 64
NUM_ACTIONS = 4  # up, down, left, right

# Channel index
CH_PLAYER, CH_WALL, CH_PIT, CH_GOAL = 0, 1, 2, 3

# Reward shaping
REWARD_STEP = -1.0
REWARD_PIT = -10.0
REWARD_GOAL = 10.0

ACTION_DELTAS = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1),   # right
}


@dataclass
class Positions:
    player: Tuple[int, int]
    wall: Tuple[int, int]
    pit: Tuple[int, int]
    goal: Tuple[int, int]


class Gridworld:
    """OOP 封裝的 Gridworld 環境，介面類似 gym。"""

    def __init__(self, mode: str = "static", max_steps: int = 50, seed: int | None = None):
        if mode not in ("static", "player", "random"):
            raise ValueError(f"未知模式: {mode}")
        self.mode = mode
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self._positions: Positions | None = None
        self._steps = 0
        self._done = False

    # ------------------------------------------------------------------ #
    # 初始化各模式之元素位置
    # ------------------------------------------------------------------ #
    def _all_cells(self):
        return [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]

    def _sample_unique(self, k: int):
        cells = self._all_cells()
        idx = self._rng.choice(len(cells), size=k, replace=False)
        return [cells[i] for i in idx]

    def _init_positions(self) -> Positions:
        if self.mode == "static":
            return Positions(player=(0, 0), wall=(1, 1), pit=(1, 2), goal=(3, 3))
        if self.mode == "player":
            wall, pit, goal = (1, 1), (1, 2), (3, 3)
            occupied = {wall, pit, goal}
            cells = [c for c in self._all_cells() if c not in occupied]
            player = cells[self._rng.integers(0, len(cells))]
            return Positions(player=player, wall=wall, pit=pit, goal=goal)
        # random mode
        player, wall, pit, goal = self._sample_unique(4)
        return Positions(player=player, wall=wall, pit=pit, goal=goal)

    # ------------------------------------------------------------------ #
    # 狀態組裝
    # ------------------------------------------------------------------ #
    def _build_state(self) -> np.ndarray:
        grid = np.zeros((GRID_SIZE, GRID_SIZE, NUM_CHANNELS), dtype=np.float32)
        p = self._positions
        grid[p.player[0], p.player[1], CH_PLAYER] = 1.0
        grid[p.wall[0], p.wall[1], CH_WALL] = 1.0
        grid[p.pit[0], p.pit[1], CH_PIT] = 1.0
        grid[p.goal[0], p.goal[1], CH_GOAL] = 1.0
        # 加入極小高斯噪聲避免完全對稱 (參考 DRL in Action 技巧)
        grid += self._rng.normal(0.0, 0.01, size=grid.shape).astype(np.float32)
        return grid.flatten()

    # ------------------------------------------------------------------ #
    # gym-like API
    # ------------------------------------------------------------------ #
    def reset(self) -> np.ndarray:
        self._positions = self._init_positions()
        self._steps = 0
        self._done = False
        return self._build_state()

    def step(self, action: int):
        if self._done:
            raise RuntimeError("Episode 已結束，請先呼叫 reset()")
        dr, dc = ACTION_DELTAS[int(action)]
        pr, pc = self._positions.player
        nr, nc = pr + dr, pc + dc

        # 邊界與牆壁阻擋：保持原位
        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
            nr, nc = pr, pc
        if (nr, nc) == self._positions.wall:
            nr, nc = pr, pc

        self._positions.player = (nr, nc)
        self._steps += 1

        reward = REWARD_STEP
        done = False
        if self._positions.player == self._positions.pit:
            reward = REWARD_PIT
            done = True
        elif self._positions.player == self._positions.goal:
            reward = REWARD_GOAL
            done = True
        elif self._steps >= self.max_steps:
            done = True

        self._done = done
        return self._build_state(), float(reward), bool(done), {}

    # ------------------------------------------------------------------ #
    # 視覺化 (除錯用)
    # ------------------------------------------------------------------ #
    def render_ascii(self) -> str:
        board = [["."] * GRID_SIZE for _ in range(GRID_SIZE)]
        p = self._positions
        board[p.wall[0]][p.wall[1]] = "W"
        board[p.pit[0]][p.pit[1]] = "-"
        board[p.goal[0]][p.goal[1]] = "+"
        board[p.player[0]][p.player[1]] = "P"
        return "\n".join(" ".join(row) for row in board)
