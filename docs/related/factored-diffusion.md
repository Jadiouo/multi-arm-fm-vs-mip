# Factored Diffusion Policies

- ID 2605.22596 對應正確（ID 相符）。
- 標題：Factored Diffusion Policies: Compositionally Generalized Robot Control with a Single Score Network
- 作者：Sayan Mitra, Ege Yuceel, Noah Giles, Abhishek Pai
- 年份／出處：2026（v1 2026-05-21，v2 2026-09-28），arXiv cs.LG 預印本，未見同行審查資訊
- 讀取範圍：arxiv.org/html 約 21.6 萬字元，讀到約 20 萬；附錄 D 實作與 F 環境細節多未讀到。

## 問題設定與方法
- 設定：任務由 K 個因子組成，示範只涵蓋有限組合，目標是泛化到未見組合（Sec. 2）。
- 方法：單一 diffusion score 網路，訓練時對每個因子做 null-token dropout；推論時把各因子條件的 score 相加（Sec. 3.2）。
- 好處：所需訓練任務數從因子基數的乘積降為總和。
- 理論：近似條件獨立下的分解誤差界與軌跡管（trajectory-tube）證書（Sec. 3.2–3.3）。

## 實驗、動作維度、是否掃描
- 無人機競速（13 維狀態、4 維控制，Sec. 2）；diffusion 輸出為 32 個關鍵點×4 = 128 值（Sec. 4.1）。論文未給單一 D。另有視覺單門實驗（Appendix C）。
- 掃描：K=2 vs K=3 因子（Table 2）、人工注入因子間交互強度 α（Table 3）。沒有掃動作維度。

## joint vs factored 去噪
- 有，這是最接近的一篇。比較同一個網路的「聯合讀出」與「因子組合推論」。
- Table 1：聯合讀出 101/104、留出 29/30；組合推論 98/104、26/30。"Composed inference never beats joint readout of the same network"（Sec. 4.1）。
- Table 3：注入交互強度 α 升到 1.0，組合推論留出通過數 26 降到 11/30，聯合讀出維持 101/104。即耦合越強，拆開越輸。
- 因子是「任務條件因子」，不是按肢體或機器人切動作維度；與我們的拆開（按肢體／機器人）不同。

## 與回歸式基線比較
- 沒有 BC／MLP／MIP。基線為無因子輸入的 diffusion、K 個網路組合（約 10% 留出）、無 dropout 的聯合條件 diffusion。僅在 Sec. 1 概念上提到 BC 策略「does not admit such a decomposition」。

## 與我們題目的重疊程度：中
- 重疊在「耦合強度旋鈕 × joint vs factored」。
- 區隔（推論）：它切的是任務因子（條件空間），我們切的是動作維度；它無回歸基線、無 D 掃描、單一領域（無人機）。我們的貢獻（生成 vs 回歸隨 D、耦合旋鈕下動作空間分解）沒被先做掉，但「耦合越強，factored 越差」這個方向已有先例，須引用並說明差異。

## 關鍵引句
- "Composed inference never beats joint readout of the same network"（Sec. 4.1）
- "All experiments are in simulation and within a single robotic domain (drone racing)"（Sec. 6）
- "the task budget grows with the sum of the factor cardinalities rather than their product"（Sec. 1）
- 註：引句經 WebFetch 摘錄，需核對原文。
