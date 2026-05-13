# 🎯 DRL Homework 3: DQN and its Variants - Implementation Task

## 📝 Context & Objective
You are an expert Deep Reinforcement Learning (DRL) engineer. Your task is to implement a progressively evolving Deep Q-Network (DQN) project based on the "DRL in Action" GitHub repository baseline. The project must solve three environment modes (Static, Player, Random) incrementally using specific DQN mechanisms (S1 to S5).

## 🛠️ Technical Constraints (STRICT)
*   **Framework:** TensorFlow 2.x and `tf.keras`. PyTorch is NOT allowed.
*   **Training Loop:** MUST use custom training loops with `tf.GradientTape`. 
*   **Prohibited:** DO NOT use `model.fit()`.
*   **Structure:** Object-Oriented Programming (OOP) design. Agent, ReplayBuffer, and Environment handling must be modular.
*   **Metrics:** Must include logic to track and visualize Rewards per Episode and Loss per Step (save as png/matplotlib).

---

## 🚀 Progressive Implementation Stages

Please generate the code in three distinct files to reflect the incremental progression.

### 📁 Stage 1: `stage1_static_mode.py`
*   **Target Environment:** Static Mode (Easy).
*   **Goal:** Establish the baseline and fix highly correlated samples and oscillating targets.
*   **Mechanisms Required:**
    *   Basic DQN Architecture.
    *   **S1: Replay Buffer** (Standard FIFO queue).
    *   **S2: Target Network** (With hard update logic, e.g., update every N steps).
    *   Epsilon-greedy exploration logic.
    *   TD Target computation using standard Q-learning formula.

### 📁 Stage 2: `stage2_player_mode.py`
*   **Target Environment:** Player Mode (Medium).
*   **Goal:** Address Q-value overestimation and decouple action selection from evaluation.
*   **Mechanisms Required (Extending Stage 1):**
    *   **S3: Double DQN** (Online network selects action, Target network evaluates it).
    *   **S4: Dueling DQN** (Split network into Value stream and Advantage stream, then aggregate).

### 📁 Stage 3: `stage3_random_mode.py`
*   **Target Environment:** Random Mode (Hard).
*   **Goal:** Address sparse rewards, environment stochasticity, and training instability.
*   **Mechanisms Required (Extending Stage 2):**
    *   **S5: Prioritized Experience Replay (PER)** (Use SumTree or simplified proportional prioritization).
    *   **Stabilization Tricks:** Implement Gradient Clipping (`tf.clip_by_norm`) and Learning Rate Scheduling (`tf.keras.optimizers.schedules`).

---

## 📄 Output 2: Understanding Report Draft (`report.md`)
Generate a draft for my homework submission report. The report MUST include the following sections for EACH of the three modes:
1.  **Environment Analysis:** Difficulty level and characteristics.
2.  **Failure Symptom Analysis:** What specific instability or failure symptom occurs if advanced mechanisms are NOT used.
3.  **Mechanism Justification:** Why the baseline fails, why the newly introduced schemes solve the specific problem, and why advanced schemes were skipped in earlier stages.
4.  **Visualizations (Crucial):** Embed the expected plot images directly into the Markdown using relative paths (e.g., `![Stage 1 Reward](stage1_reward.png)` and `![Stage 1 Loss](stage1_loss.png)`). Provide a brief interpretation of what the curves should demonstrate based on your code's output.

---

## 🗒️ Output 3: Development Log (`conversation.md`)
Please generate a step-by-step development log simulating the execution process. This file should act as a transparent trace of how this project was built. For each phase (Stage 1 to 3, plus reporting), record:
*   **Step # & Objective:** e.g., "Step 1: Implement Static Mode Baseline".
*   **Action Taken / Simulated Prompt:** What logic or mechanism was requested to be implemented.
*   **Generation Result:** A brief summary of what was successfully created (e.g., "Generated `stage1_static_mode.py`, successfully implemented Replay Buffer and customized GradientTape training loop").
*   **Self-Correction / Notes:** Any minor adjustments made to ensure stability (e.g., "Noticed potential dimension mismatch in TD target, added tf.expand_dims").

---

## ⚡ Execution Command
Please acknowledge this prompt, ensure you understand the restrictions (especially TF/Keras + GradientTape only). Begin your execution step-by-step, and output the final deliverables in this exact order:
1. `stage1_static_mode.py`
2. `stage2_player_mode.py`
3. `stage3_random_mode.py`
4. `report.md`
5. `conversation.md`