# 三篇文獻原文核對與補搜（2026-11-10，sonnet／high；指揮官抽查 Zhou 限制句、ν=cd、Pan MIP 定義三處逐字相符）

**回報：三篇原文核對與補搜**

我直接下載 arXiv 摘要頁與 HTML 全文，轉成文字後用 grep 核對，所以下列引句是原文逐字，不是摘要模型轉述。暫存檔在 scratchpad，專案內沒有改任何檔案。

## A. 原文核對

| 篇 | 標題 | 作者 | 日期 |
|---|---|---|---|
| Pan | Much Ado About Noising: Dispelling the Myths of Generative Robotic Control | Pan, Anantharaman, Huang, Jin, Pfrommer, Yuan, Permenter, Qu, Boffi, Shi, Simchowitz | v1 2025-12-01，v3 2026-02-23；搜尋結果顯示為 ICLR 2026 |
| Mazza | Understanding Multimodality in Generative Behavioral Cloning | Mazza, Datres, Rodriguez, Bodenstedt, Kutyniok, Speidel | v1 2026-05-21，v2 2026-09-30 |
| Zhou | Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning | Zhou, You, Wan, Dong, Gao, Mao | v1 2026-10-08，v2 2026-10-09 |

**Pan（引自 v3）**
- 摘要：「We find that GCPs do not owe their success to their ability to capture multi-modality or to express more complex observation-to-action mappings.」
- 摘要：「a minimum iterative policy (MIP), a lightweight two-step regression-based policy, essentially matches the performance of flow GCPs」。
  - 正文 Sec.4 全用 "Minimal Iterative Policy"，只有摘要頁寫 "minimum"。引用時用 Minimal。
- MIP 定義在 Sec.4.1（Eq.4.4、4.5）。
  - 逐字：「invokes only two iterations, one-step of stochasticity during training, and deterministic inference」（Sec.1.1 Contribution 3）。
  - 第一步輸入 I₀=0，第二步輸入 t⋆·â₀，t⋆=0.9，兩步都用真實動作 a 監督。
  - 所以 MIP 確實是兩步、迭代的，筆記成立。
- Sec.4.2：「the performance of GCPs comes from combining stochastic injection and iterative computation. Distributional training appears to be the least important factor.」
- 純回歸是同一網路設 z=0、t=0（Sec.3.1）。
- 範圍：「We restrict our study to flow-based GCPs」（Sec.1.1）。DDPM 未涵蓋，筆記成立。
- 數字全部對上：
  - Table 2：0.72 對 0.64。
  - Table 4：flow 81.6、MIP 82.2。
  - flow 用 9 步 Euler，網路約 20M 參數。
- 筆記與原文有出入的地方：
  1. Table 3 的 0.90 對 0.45 是 Push-T「state」版；image 版是 0.55 對 0.20。
  2. Sec.5.3 的規模結論只來自 Tool-Hang 與 Transport 兩個任務（Fig.11）。
     - 逐字：「regression, enjoys stronger relative performance at the smallest model sizes but scales more poorly than flow and MIP」。
     - Fig.11 圖說另寫 "all methods performance scales with model size"。
  3. 附錄 F.1（Fig.13）的 chunk 大小消融只在這兩個任務上做。
     - 逐字：「regression with larger action chunk can outperform flow with smaller action chunk size」。
     - Sec.3.1 另寫 action-chunking horizon 比目標函數影響更大。
     - 這是 chunk 長度，不是動作維度（推論）。

**Mazza（v2）**
- Prop.2（Sec.3，action-space 段）：N ≤ 1 + ⌊2(√(2π)|Φ⁻¹(τ)|+1)/(√(2π)τ) · L/Δ⌋。筆記的 c(τ) 寫法正確。
- Cor.3 在 App. B.3。
  - 逐字：L·B ≥ (N−1)(Δ/2)φ(Φ⁻¹(τ))。
  - 摘要：「covering many modes therefore requires either sharp transitions in base space or off-support bridge regions in action space」。
- Sec.5 自述限制：「our results are training-independent … Proposition 2 only identifies a structural limitation of low-Lipschitz samplers」。這是必要條件，筆記成立。
- 模擬基準幾乎單峰：Sec.4.2 Table 2 的 K̂ 約 1.005 到 1.231，Kitchen 最高 1.231。
  - 逐字：「deterministic regression remains competitive」。
- 需修正或補充的三處：
  1. Prop.2 的前提是「deterministic sampler」。
     - 實驗的 Act-Flow 是 ODE 解映射；Act-Diff 是 x₀ 預測加確定性 DDIM（App. D.1）。
     - 所以它涵蓋 diffusion，但只限確定性取樣。隨機 DDPM 取樣與 v 參數化未涵蓋。筆記的「沒處理 DDPM」要改精確。
  2. 筆記引 B.3 "To avoid a dimension-dependent bound" 不是最好的句子。
     - 較準確的是 B.3 開頭：「to avoid dependency on the dimension d of the base space of U」。
     - 免依賴的只是基底噪聲維度。L 與 Δ 都在動作空間量，沒有對動作總維度 D 作任何陳述。
     - 推論：D 增加時 L/Δ 如何變，原文未談。
  3. 筆記把 Push-T、UR3、LIBERO、Meta-World 與 Kitchen 寫成「實驗」，原文是用它們估 K̂，再報政策成功率（Fig.4、E.7）。
- Mazza 自己引 Pan 為 concurrent work，並說兩者「consistent」（Sec.4.2）。
- 找不到：沒有按動作維度、手臂數、寬度比較的實驗。grep 'action dimension / DoF / bimanual / multi-arm' 只命中一筆參考文獻標題。

**Zhou（v2）**
- 損失，§4 Eq.1：ℓ = (d/2) log σ² + ((ν+d)/2) log(1 + ‖r‖²/(νσ²))。
  - 逐字：「multivariate Student-t distribution centered at zero, with fixed degrees of freedom ν and scale matrix σθ²(o)」。
- 筆記關於「純量尺度」的說法成立。
  - A.4.2：「Each HT-Policy predicts one positive scalar scale σθ(o) for each observation and action chunk, shared across its d valid action coordinates」。
  - §4 的 "scale matrix" 與此不一致，以 A.4.2 為準。
- ν 固定且依維度設定：§4 寫「We set ν=cd, where d is the action dimension」，Fig.11 圖說是 "action-chunk dimension"，Eq.1 的 d 是展平 chunk 維度。
  - §5.5：「RoboCasa-GR1, Bridge, and LIBERO all achieve their highest tested success rates at c=4, supporting ν=4d as a practical default」。
  - 注意 RoboMimic 不在這個消融內。
- 自述限制，Sec.6 Conclusion 的 Limitations 段：
  - 「Second, HT-Policies can not explicitly represent multiple action modes. Our contribution offers an explanation for the observed gap … and an efficient alternative for tasks with limited multimodality, rather than a universal solution to policy learning.」
- Table 1 數字與筆記一致。
  - 這些是 RoboMimic 的 DP、MSE、HT 三方，與 RoboCasa-GR1 的 Flow 14.0、MSE 5.8、HT 33.5。
- A.5.2：MIP 分數是直接取自 Pan 的 Tables 11 與 12，不是重跑。
  - 逐字：「perform on par with MIP overall」；十個任務平均 HT 91.3/85.5，MIP 91.5/86.1。
- Zhou 對 MIP 的描述（Intro）與我們的理解一致：兩次 deterministic pass，第二次條件於第一次預測。
- 未逐字核對的筆記項目：「尺度頭隨機初始化」。
  - A.4.2 只看到 GR00T 與 Cosmos 的校準偏置（Cosmos 為最後一層權重歸零加校準偏置），沒看到 "randomly initialized" 的直接描述。
  - 找不到：從零訓練的 Chi-UNet／Transformer 尺度頭初始化，維持筆記的「找不到」。

## B. 補搜（用滿 8 次查詢）

在 8 次查詢中沒找到「控制總動作維度不變、比較生成式與回歸」的研究，也沒找到系統性掃動作維度或手臂數、且同時有回歸對照的研究。以下只是候選，標題與 id 已用 arXiv 頁面確認，內容為摘要或搜尋摘錄層級，未讀全文。

| 候選 | 做了什麼 | 固定總維度？ |
|---|---|---|
| RoboFactory 2503.16408 <https://arxiv.org/abs/2503.16408> | 多智能體操作，Diffusion Policy 成功率隨智能體數增加而下降 | 否（維度隨數量變），無回歸對照 |
| MIMIC-D 2509.14159 <https://arxiv.org/abs/2509.14159> | 去中心化 diffusion 多智能體協調，對照 BC | 否，未見數量掃描 |
| ManipTrans 2503.21860 <https://arxiv.org/abs/2503.21860> | 靈巧雙手基準，含 IBC、BET 回歸式與 DP | 否，沒有維度變因 |
| Blind Dexterous Grasping 2606.11767 <https://arxiv.org/abs/2606.11767> | 只換動作頭：diffusion、ACT、MLP | 否（單一設定） |
| CUBic 2605.13452 <https://arxiv.org/abs/2605.13452> | 雙臂耦合與否的架構 | 非回歸對照 |
| Mean-Field Diffuser 2605.30190 <https://arxiv.org/abs/2605.30190> | 離線 MARL，成千智能體 | 聯合維度隨智能體數線性增加，無回歸對照 |
| Diffusing to Coordinate 2602.18291 <https://arxiv.org/abs/2602.18291> | 線上多智能體 diffusion | 非 BC 比較 |

既有筆記已列的 CoDi 2605.11485、MADP 2509.17244、Factored DP 2605.22596 這次也再次出現。

## C. 建議引用句（英文，僅限原文能支撐）

- Pan：
  "Pan et al. (2026) report, across 28 behavior-cloning benchmarks with matched architectures, that flow-based generative control policies outperform regression by more than 5% on only a handful of tasks, and attribute the advantage to supervised iterative computation combined with injected stochasticity rather than to multimodality; a two-step deterministic-inference regression policy (MIP) essentially matches flow. They study flow policies only."
- Mazza：
  "Mazza et al. (2026) prove that a Lipschitz base-to-action sampler can place substantial probability on many well-separated modes only if its Lipschitz constant is large or it puts mass on off-support bridge regions; this is a training-independent necessary condition, and they estimate little conditional multimodality in standard simulation benchmarks, where deterministic regression remains competitive."
- Zhou：
  "Zhou et al. (2026) attribute the regression-generative gap to state-dependent, heavy-tailed action residuals and propose HT-Policies, a single-pass regression with a Student-t likelihood (ν = c·d, one predicted scalar scale per chunk) that is competitive with generative baselines; they state that HT-Policies cannot explicitly represent multiple action modes."

## 建議補充的限制

- Mazza 與 Pan 的 Related Work 都不要寫成「預測了 D 或 N」。
- Zhou 是在 VLA 與 RoboMimic 上做的結果，不要直接套到我們的 MLP 設定。
- Pan 的引用年份要統一：arXiv 是 2025，ICLR 與 Zhou 的引用是 2026。