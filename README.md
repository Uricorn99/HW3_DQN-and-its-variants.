# DRL HW3：DQN 漸進式實作報告

## 📌 專案總覽

本專案以 TensorFlow 2.x + `tf.keras` + `tf.GradientTape` 自定義訓練迴圈實作三階段 DQN，
針對 Gridworld 三種難度模式 (Static / Player / Random) 漸進導入機制 S1–S5：

| Stage | 環境模式 | 機制 | 對應檔案 |
|------|-----------|------|----------|
| 1 | Static (Easy)   | S1 Replay Buffer + S2 Target Network | `stage1_static_mode.py` |
| 2 | Player (Medium) | S3 Double DQN + S4 Dueling DQN       | `stage2_player_mode.py` |
| 3 | Random (Hard)   | S5 PER + 梯度裁剪 + LR Schedule       | `stage3_random_mode.py` |

採用領域驅動設計 (DDD) 思維：`Gridworld`、`ReplayBuffer`、`Agent` 為三個邊界清晰的領域物件，
彼此透過明確的合約 (gym-like API、`push/sample` 介面) 解耦，便於後續替換或擴充。

---

## 🟢 Stage 1：Static Mode

### 1. 環境分析
- **難度**：Easy。所有元素 (Player、Wall、Pit、Goal) 皆固定於同一座標。
- **特性**：狀態分布單一、最佳路徑唯一；屬於確定性 MDP，理論上即使 Tabular Q-learning 也能收斂。

### 2. 失敗症狀分析 (若不使用進階機制)
- **無 Replay Buffer**：時序連續樣本高度相關，造成梯度估計偏差，Q 值劇烈震盪甚至發散。
- **無 Target Network**：bootstrap 目標隨 online 權重每步漂移，形成「追逐自己尾巴」的不穩定回歸目標，loss 曲線會出現週期性尖峰。

### 3. 機制選擇與排他理由
- **採用 S1 + S2**：兩者分別解決樣本相關性與目標漂移，是 Vanilla DQN 的最小可行集。
- **不採 Double DQN**：Static 模式 Q 值高估影響有限 (狀態空間極小)，過度設計反而增加實作複雜度。
- **不採 PER**：獎勵密集 (每步 -1，到達目標 +10)，學習信號充足，無需優先級採樣。

### 4. 視覺化
![Stage 1 Reward](IMAGE/stage1_reward.png)
![Stage 1 Loss](IMAGE/stage1_loss.png)

**預期解讀**：
- *Reward*：應於 ~150 episode 內收斂至接近 +6 ~ +8 (最短路徑約 4 步至 6 步)，移動平均線平穩上升。
- *Loss*：初期高峰反映探索期 TD 誤差大，隨 Target Network 週期同步而呈鋸齒下降，最終趨近於零。

---

## 🟡 Stage 2：Player Mode

### 1. 環境分析
- **難度**：Medium。Wall / Pit / Goal 固定，僅 Player 起始位置隨機。
- **特性**：狀態分布擴展為 13 種起點 (4×4 扣除 3 個被佔位置)，需學習一個能泛化至不同起點的策略。

### 2. 失敗症狀分析
- **僅用 Stage 1 設定**：Q 值在不同起點間相互干擾，常出現 *Q 值高估* (max 操作的系統性偏差) 導致策略過度自信地走向 Pit。
- **無 Dueling**：Q(s,a) 必須同時學習狀態價值與動作優勢，當多數動作優劣相近 (如已接近目標時)，價值估計訊噪比低。

### 3. 機制選擇與排他理由
- **S3 Double DQN**：online 選動作、target 評估，移除 max 偏差；對於起點隨機導致的價值估計擾動特別有效。
- **S4 Dueling DQN**：拆解 V(s) + A(s,a)，使「狀態本身好不好」與「動作之間相對優劣」分離學習，加速跨起點泛化。
- **不採 PER**：獎勵仍非稀疏，PER 帶來的取樣偏差修正成本 (IS weights、SumTree) 暫不必要。

### 4. 視覺化
![Stage 2 Reward](IMAGE/stage2_reward.png)
![Stage 2 Loss](IMAGE/stage2_loss.png)

**預期解讀**：
- *Reward*：移動平均應穩定爬升至正報酬 (約 +3 ~ +6)，比 Stage 1 起步較慢但最終穩定。
- *Loss*：因 Double DQN 抑制過估，loss 峰值較 Stage 1 更早收斂，曲線更平滑。

---

## 🔴 Stage 3：Random Mode

### 1. 環境分析
- **難度**：Hard。所有元素位置完全隨機，每個 episode 都是新的 MDP 子任務。
- **特性**：
  - *稀疏正獎勵*：隨機初始化下，多數 episode 因步數耗盡或落入 Pit 而結束，正向經驗稀少。
  - *環境隨機性*：策略需以「相對位置」泛化，純記憶式 Q 表完全失效。
  - *訓練不穩定*：價值估計變異大、梯度尺度差異懸殊。

### 2. 失敗症狀分析
- **沿用 Stage 2**：罕見的高價值 transition 在 FIFO Buffer 中被快速覆寫，agent 學不到稀疏正回報訊號 → reward 長期停留在負值。
- **無梯度裁剪 / LR Schedule**：在隨機環境中偶發大 TD 誤差會引發梯度爆炸，loss 與 Q 值出現 NaN 或劇烈震盪。

### 3. 機制選擇與排他理由
- **S5 PER**：以 |TD error| 比例採樣，使稀有但高資訊量的 transition 被反覆學習；以 IS weights 抵銷取樣偏差。
- **梯度裁剪 (`tf.clip_by_norm`)**：硬性限制單步更新幅度，杜絕梯度爆炸。
- **LR Schedule (PolynomialDecay)**：高初始學習率快速逼近、後期低學習率精細收斂，緩解訓練後期震盪。
- **Huber Loss + IS weighting**：對離群 TD 誤差更具魯棒性，與 PER 組合效果最佳。

### 4. 視覺化
![Stage 3 Reward](IMAGE/stage3_reward.png)
![Stage 3 Loss](IMAGE/stage3_loss.png)

**預期解讀**：
- *Reward*：早期長時間負報酬 (探索期)，~400 episode 後移動平均明顯抬升，最終穩定於正值區間 (+1 ~ +4)。
- *Loss*：因 PER 不斷餵入高 TD 誤差樣本，平均 loss 不會單調下降，但 *最大值* 與震盪幅度應隨 LR 衰減而收斂。

---

## ✅ 總結

| 觀察點 | Stage 1 | Stage 2 | Stage 3 |
|--------|---------|---------|---------|
| 訓練穩定度 | 高 | 中高 | 中 (需穩定化技巧) |
| 收斂速度 | 快 | 中 | 慢 |
| 泛化需求 | 無 | 跨起點 | 跨整盤佈局 |
| 關鍵成敗機制 | Target Net | Double + Dueling | PER + Stabilization |

本專案以「最小必要機制原則」逐階段引入新元件，避免一次堆疊全部 trick，
使每項機制的貢獻得以可觀測 (Observability) 地驗證，符合工程上「可測試性」與「可解釋性」的標準。
