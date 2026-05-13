# 開發歷程紀錄 (Conversation Log)

本檔案以透明追溯 (Traceability) 的方式記錄本專案的逐步開發過程，
便於審查者了解每一階段的決策、實作與自我修正。

---

## Step 0：需求拆解與架構規劃

- **Objective**：解析 `docs/guide.md` 規格，定義模組邊界與檔案產出。
- **Action**：依「關注點分離」拆出三個邊界清晰的領域物件：
  - `Gridworld` (環境)
  - `ReplayBuffer` / `PrioritizedReplayBuffer` (記憶)
  - `DQNAgent` 系列 (策略 + 學習)
- **Result**：確認以 `gridworld.py` 為共用環境模組，三個 stage 檔分別封裝對應 Agent。
- **Notes**：採用「合約優先」設計，Env 提供 gym-like `reset/step` API，便於替換為 OpenAI Gym 環境。

---

## Step 1：實作 Static Mode 基線 (`stage1_static_mode.py`)

- **Objective**：建立 Vanilla DQN 基線，導入 S1 Replay Buffer + S2 Target Network。
- **Simulated Prompt**：「請以 TF2 + GradientTape 實作 DQN，包含 FIFO 經驗回放與固定週期硬更新的 Target Net。」
- **Result**：成功生成 `stage1_static_mode.py`，自定義訓練迴圈以 `@tf.function` 加速；
  loss 計算使用 `tf.one_hot` 動作遮罩搭配 `tf.stop_gradient(td_target)`。
- **Self-Correction**：
  - 初版未對 TD target 加 `tf.stop_gradient`，會誤將 target 計算路徑納入梯度，已修正。
  - ε-greedy 衰減原採指數型，改為線性以便視覺化階段差異。

---

## Step 2：實作 Player Mode (`stage2_player_mode.py`)

- **Objective**：在 Stage 1 基礎上加入 S3 Double DQN 與 S4 Dueling DQN。
- **Simulated Prompt**：「擴充 Stage 1，網路改為 Dueling 架構 (V + A 聚合)，TD target 改為 Double DQN 公式。」
- **Result**：
  - Dueling 聚合採 `Q = V + (A - mean(A))`，避免 V 與 A 的恆等性導致無法唯一分解。
  - Double DQN：`a* = argmax_a Q_online(s', a)`，再以 `Q_target(s', a*)` 評估。
- **Self-Correction**：
  - 一開始忘記在聚合層減去 `mean(A)`，導致 V 與 A 各自漂移；補上後 loss 收斂明顯改善。
  - `target_update_every` 由 200 提高到 250，配合 Player Mode 較大狀態變異。

---

## Step 3：實作 Random Mode (`stage3_random_mode.py`)

- **Objective**：加入 S5 PER 與穩定化技巧 (梯度裁剪 + LR Schedule)。
- **Simulated Prompt**：「以 SumTree 實作比例式 PER，加入 IS weights、Huber Loss、`tf.clip_by_norm` 與 `PolynomialDecay`。」
- **Result**：
  - `SumTree` 以陣列實作 O(log n) 採樣與更新。
  - `PrioritizedReplayBuffer` 內含 α、β 排程與最大優先級維護。
  - Optimizer 套用 `PolynomialDecay`，梯度先 clip 再 apply。
- **Self-Correction**：
  - 初版 `sample()` 未處理空槽位 (剛起步 buffer 未填滿)，補上 fallback 防呆。
  - 觀察到 PER 在初期容易反覆學習相同高誤差樣本，將 `min_buffer` 提高到 2000 以累積多樣性後再開始學習。
  - 損失改用 Huber 並乘上 IS weights，避免 MSE 在離群 TD 誤差下放大。

---

## Step 4：撰寫報告 (`report.md`)

- **Objective**：依規格輸出每個 Stage 的環境分析、失敗症狀、機制理由與視覺化。
- **Action**：以「為何前一階段不夠 / 為何不提早引入」雙向論證機制必要性。
- **Result**：完成 `report.md`，內嵌 `stage{1,2,3}_{reward,loss}.png` 相對路徑。
- **Notes**：強調「最小必要機制原則」，符合可觀測性與可解釋性的工程標準。

---

## Step 5：可重現性與執行說明

- **執行環境**：Python 3.10+ / TensorFlow 2.x / NumPy / Matplotlib。
- **指令**：
  ```bash
  python stage1_static_mode.py
  python stage2_player_mode.py
  python stage3_random_mode.py
  ```
- **產物**：每個 stage 會於同目錄輸出 `stageX_reward.png` 與 `stageX_loss.png`，供 `report.md` 嵌入。
- **隨機種子**：三檔皆固定 `tf / np / random` seed，確保結果可重現。

---

## Step 6：自我審查 (Code Review Checklist)

- [x] 嚴格使用 `tf.GradientTape`，未呼叫 `model.fit()`。
- [x] OOP：Env / Buffer / Agent 三者解耦，介面合約清楚。
- [x] 命名語意化：`online_net` / `target_net` / `td_target` / `is_weights` 等皆具備意圖揭示性。
- [x] 安全性：`select_action` 對輸入維度明確、`SumTree` 避免越界與 NaN 傳播。
- [x] 可觀測性：每 N episode 印出移動平均，並輸出 reward / loss 圖檔。
- [x] 可測試性：Env 與 Buffer 不依賴 TF，可獨立單元測試。

---

## Step 7：修正 Keras 3 相容性問題

- **Objective**：解決 TF 2.16+ (Keras 3) 環境下 Functional Model 中不可直接使用 `tf.*` 運算的問題。
- **Error**：`ValueError: A KerasTensor cannot be used as input to a TensorFlow function.`
- **Root Cause**：Keras 3 的 `KerasTensor` 為符號佔位符 (symbolic placeholder)，Functional API 建構時不允許直接呼叫 `tf.reduce_mean` 等 TF 操作。
- **Fix**：將 Dueling 聚合公式 `Q = V + (A - mean(A))` 中的 `tf.reduce_mean` 包裹於 `tf.keras.layers.Lambda` 層內：
  ```python
  # Before (失敗)
  advantage_mean = tf.reduce_mean(advantage, axis=1, keepdims=True)
  q_values = value + (advantage - advantage_mean)

  # After (通過)
  q_values = tf.keras.layers.Lambda(
      lambda a_v: a_v[1] + (a_v[0] - tf.reduce_mean(a_v[0], axis=1, keepdims=True))
  )([advantage, value])
  ```
- **Affected Files**：`stage2_player_mode.py`、`stage3_random_mode.py`。
- **Notes**：此為 TF2.16 升級至 Keras 3 後的 breaking change；若使用 TF 2.15 或更早版本則不需此修正。
