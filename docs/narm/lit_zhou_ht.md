# Zhou 2610.12231（HT-Policy）全文閱讀筆記（2026-11-10）

> 子代理以 WebFetch 讀 HTML 全文大部分與程式庫 README（原始碼檔未讀；附錄 A.3、A.4.1、A.4.5、A.6 前半未完整讀到）。WebFetch 是摘要，引句與數字寫進論文前須回原文核對。

HT-Policy 實作要點（arXiv 2610.12231 v2，"Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning"，Zhou, You, Wan, Dong, Gao, Mao）
來源簡稱：HTML=https://arxiv.org/html/2610.12231；程式=https://github.com/the-labone/RegressionPolicy/tree/main/ht_loss（專案頁 https://projects.thelabone.org/regression-policy/ 連到它）。我讀了 HTML 全文大部分與程式庫 README；程式庫的原始碼檔沒讀到，只讀到 README。附錄有一段（A.3、A.4.1、A.4.5、A.6 前半）沒完整讀到。

1. 模型輸出
- 均值頭：直接輸出動作 chunk f_θ(o)。殘差 r = f_θ(o) − a。（HTML §3、§4）
- 尺度頭：每個樣本只輸出「一個正的純量」σ_θ(o)，整段 chunk 的所有維度共用，不是對角也不是全共變異。依據：A.4.2 "Each HT-Policy predicts one positive scalar scale"；Eq.1 只用 ‖r‖²/σ²。注意 §4 文字寫 "scale matrix σ²(o)"，與純量不一致，以式子與 A.4.2 為準。
- 尾部參數：ν 固定，不學。ν = c·d，預設 c=4，即 ν=4d（§5.5、Eq.3；程式庫 README 也是預設 ν=4d）。d 是展平後的 chunk 維度（RoboCasa-GR1 d=232=8 步×29 維）。
- 尺度頭本身是新加的、隨機初始化的頭（§4）。

2. 訓練損失
- Eq.1（HTML §4）：ℓ = (d/2)·log σ²(o) + ((ν+d)/2)·log(1 + ‖r‖₂² / (ν·σ²(o)))，不含常數項，無額外正則項。
- 程式庫 README：sigma = softplus(raw_scale + scale_bias) + min_scale，scale_bias 預設 0，min_scale 預設 1e-3。每樣本 L = 0.5(ν+d)·log1p(S/(ν σ²)) + d·log σ（S=殘差平方和，d=有效元素數）。reduction="mean" 時是 sum(L)/sum(d)，即除以有效座標數。整個非 batch 維度視為一個多變量事件。
- 論文附錄的初始化（A.4.2，GR00T）：softplus 後加 1e-3 下限；尺度頭初始化成讓 σ 約等於動作殘差 RMS（bias 為 −1.088／−0.4535／−0.5093，依資料集）；尺度頭學習率與網路相同（Fractal 例外 1.5e-4）。
- 找不到：從零訓練的 Chi-UNet／Transformer 的尺度頭架構與初始化。
- 梯度（Eq.2）：∇_f ℓ = (r/σ²)·(ν+d)/(ν+‖r‖²/σ²)。大殘差的權重被壓低，σ 變大也壓低梯度。c→∞ 退化成異方差高斯。

3. 推論
- 執行預測均值：A.4.4 "HT-Policies and MSE-Policies execute their predicted means"。單次前向，不抽樣，沒有溫度或截斷，尺度與殘差只在訓練時用。
- 從預訓練 flow 網路出發時，把動作輸入設 0、時間步設純噪聲端，f_θ(o)=v_θ(0,0,o)（反向路徑則 −v_θ(0,1,o)）（§4）。

4. 關鍵超參數與比較設定（都是大型 VLA 為主，與你的 MLP 設定差很遠）
- 優化器 AdamW，clip 1.0，BF16。π0.5：lr 2.5e-5，wd 0.01，β=(0.9,0.95)，30k 步，batch 32。GR00T：lr 1e-4，wd 1e-5，cosine，RoboCasa 60k 步、batch 512（Table 12、A.4.3–A.4.4）。
- RoboMimic 從零訓練（Table 1a）：與 DP 用同樣的 Chi-UNet／Chi-Transformer 骨幹，3 seed，每次評估 22 次 rollout（A.5.1）。Transport 用 300k 更新（A.6）。找不到：這些設定的學習率與 batch。
- Flow 基線步數：π0.5 用 10 步 Euler，GR00T 用 4 步，Cosmos3 用 30 步，Transport 用 9 步；HT 為 1 次前向（Table 14、26、A.7.3）。DP 的去噪步數找不到。
- 延遲（Table 26）：HT 約為 flow 的 1.9 到 16.7 倍快。
- 無明確 minmax／zscore 的比較，找不到。

5. 可複現的趨勢
- RoboMimic（Table 1a，9 任務，best/last10 平均）：U-Net 上 DP 93.8/84.7、MSE 81.7/72.3、HT 95.3/85.6；Transformer 上 DP 94.3/84.1、MSE 82.6/74.6、HT 91.9/82.9。HT 比 MSE 高約 8 到 14 個百分點，與 DP 相當（差在 ±2.4 內）。
- RoboCasa-GR1 從零訓練（Table 1b）：Flow 14.0、MSE 5.8、HT 33.5。
- 目標損失消融（Table 27，單一評估 seed）：MSE 37.8、同 ν 的 Student-t（無異方差）39.5、異方差高斯 42.5、HT 51.5。論文稱「學一個與觀測相關的尺度，對每種損失都有改善」。
- 消融（Fig.11/Table 29）：c=4 在三個基準都最佳，c→∞（高斯）較差。
- 與 MIP 相比（A.5.2）：「on par with MIP overall」。
- 找不到：任何單臂雙峰（左右繞障）或玩具雙峰實驗。論文沒有直接檢驗多峰假說（我的觀察：HT 以單純量尺度，沒有針對多峰的專門測試）。若要複現量級，可用「HT 約比 MSE 高 8 到 14 個百分點、接近生成式」當對照，但這是 VLA 與 RoboMimic 的結果，不保證搬到 MLP 上。

6. 對稱雙峰下 HT 會不會選邊（判斷）
- 論文原文：Limitations "HT-Policies can not explicitly represent multiple action modes."；"an efficient alternative for tasks with limited multimodality, rather than a universal solution"；Intro 還承認 MSE "tend to average across modes"（引的是「常見說法」，不是論文自己的實證）。
- 論文也沒說 HT 均值頭在多峰下收斂到哪。（找不到）
- 推論（非論文所述）：Eq.1 的 NLL 以殘差 r=f−a 為單峰、零中心、對稱的 Student-t，只有一個位置參數。在兩峰同機率對稱時，位置參數的最佳解落在兩峰之間，不會選邊。因為重尾，ν 小時損失對遠離中心的殘差只隨 log 成長，位置估計更像中位數／穩健估計，對對稱雙峰仍可能落在中間，但「峰與峰距離很大、且 σ 能撐大」時，Student-t 的非凸性理論上可能出現偏向某一峰的局部解（我沒有推導或實驗，只是可能性）。尺度 σ 會變大去吸收峰間距離（把雙峰當重尾噪聲），這正是論文的主張，所以預期輸出在兩峰之間、σ 偏大；成功率取決於中間點是否撞障礙。建議在你的測試平台直接量輸出分布與 σ。
- ν=4d 且 d 大（chunk 展平）時，Student-t 很接近高斯（自由度高），這會讓重尾效應較弱，單峰均值行為更接近 MSE；若你的 d≤32×H_p，也可以用不同 c 掃描。

實作時有疑義要先確認的點：(a) σ 是否一個純量對整段 chunk（我認為是，依據 A.4.2 與 Eq.1）；(b) 損失除以有效座標數 d 的 mean reduction（依程式庫 README）；(c) 要不要照 README 用 softplus+1e-3 下限；(d) 從零訓練的尺度頭初始化（論文未說明，建議仿 GR00T 做殘差 RMS 校準）。
