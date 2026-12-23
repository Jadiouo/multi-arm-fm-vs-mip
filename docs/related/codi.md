# CoDi（Coordinated Diffusion）

- ID 2605.11485 對應正確（ID 相符）。
- 標題：Coordinated Diffusion: Generating Multi-Agent Behavior Without Multi-Agent Demonstrations
- 作者：Lasse Peters, Laura Ferranti, Andrea Bajcsy, Javier Alonso-Mora
- 年份／出處：2026，arXiv cs.RO 預印本（v1 2026-05-12，v2 2026-05-14），未見同行審查資訊
- 讀取範圍：arxiv.org/html 全文約 22.9 萬字元，讀到約 20 萬字元（附錄尾端未讀）；Sec. VI–VIII 已讀。

## 問題設定與方法
- 設定：多機器人協調的示範資料稀少，只有單機示範。
- 方法：把獨立訓練的單機 diffusion policy 用使用者定義的多機成本函數耦合起來（Abstract）。
- 目標策略為 KL 正則化合作博弈的閉式解 π ∝ exp(−J/λ)·∏ p_θ(i)（Sec. IV-A, Eq. 7）。
- 取樣時多機 score = 基底策略 score + 引導項，引導項用成本評估以無梯度方式估計（Sec. V-A, I）。
- 策略骨幹為 denoising UNet（Sec. VI）；執行是集中式。

## 實驗、動作維度、是否掃描
- 只有一個任務：兩支 7-DoF Franka 手臂（固定底座）協作拿取遠處物體；有模擬與硬體。
- 動作：末端執行器平移與旋轉速度加夾爪寬度，經 IK 轉關節速度；action chunk 16 步、10 Hz（Sec. VI）。動作維度 D 的數值：本文可讀範圍內未明載（Sec. III-C 僅寫 ℝ^(n_a×K)）。
- 沒有掃描 D，也沒有掃描機器人數。唯一的掃描是示範量 1k vs 200（Sec. VII-B, Fig. 4）。

## joint vs factored 去噪
- 有，但比的是「聯合引導 vs 各自獨立引導」，不是「聯合去噪 vs 拆開去噪」的網路結構。基底策略本來就是各自獨立的單機網路。
- 結論（Sec. VII-C, C4）：「joint guidance is critical for composing independently pre-trained single-agent policies into safe and efficient coordinated multi-agent behavior」。獨立引導「given enough time」常能完成任務，但會碰撞、延遲或失敗（Figs. 5a–5d）。

## 與回歸式基線比較
- 無 BC / MLP / MIP。基線都是在聯合 diffusion policy 上做引導或微調：CG-Joint、DPMD-Joint、SDAC-Joint、EXPO-Joint（Sec. VII-B）。

## 與我們題目的重疊程度：低
- 同為生成式、涉及「聯合 vs 拆開」，但沒有回歸式對照、沒有 D 掃描、只有單一任務。
- 區隔（推論）：我們比的是策略家族（生成 vs 回歸）隨 D 的變化，以及去噪結構；CoDi 的結論（需要聯合引導）可當作「耦合強時 factored 會輸」的佐證，引用即可。

## 關鍵引句
- "joint guidance is critical for safe and efficient coordination"（Sec. I, claim C4）
- "single-agent demonstrations must cover the support of the desired multi-agent behavior"（Abstract）
- 限制："relies on centralized execution"（Sec. VIII）
- 註：引句經 WebFetch 的摘錄模型轉出，投稿前請對原文核對。
