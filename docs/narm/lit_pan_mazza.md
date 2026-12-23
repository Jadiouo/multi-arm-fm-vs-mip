# Pan 2512.01809 與 Mazza 2605.22493 全文閱讀筆記（2026-11-10）

> **讀取方式**：子代理以 WebFetch 讀 arXiv HTML 版（約 0–200k 字元，未讀部分為參考文獻尾段）。WebFetch 回傳的是摘要，不是逐字全文，所以下列引句與數字**寫進論文前必須回原文逐字核對**。程式碼未打開。
> 注意：Pan 等提出的 MIP（兩步回歸）就是本專案的回歸基線；論文必須說明這是他們的設計，並說明 MIP 本身也是迭代的。

【範圍】兩篇都經 WebFetch 讀 arXiv HTML 版的 0–200000 字元（全文約 218k／209k）。剩下約 18k／9k 字元沒讀，內容是參考文獻尾段。Pan 的 Sec.7 Discussion 在第二段摘要中被跳過，限制段落是第一段摘要的轉述。WebFetch 是小模型摘要，不是逐字全文，所以下列引句請回原文核對。兩篇都有附錄，也都有程式碼：Pan 在 github.com/simchowitzlabpublic/much-ado-about-noising，Mazza 在 github.com/Lorenzo-Mazza/VersatIL。程式碼我沒打開看。

════ 1. Pan 等 (2512.01809v3)「Much Ado About Noising」 ════
(1) 主張與證據：
- 生成式控制策略（GCP）勝過回歸（RCP），不是靠多峰也不是靠更強表達力。原文（摘要）："do not owe their success to their ability to capture multi-modality or to express more complex observation-to-action mappings"。
- 優勢來自「有監督的迭代計算」加「適度隨機性」，分布擬合最不重要（Sec.4.2："combining stochastic injection and iterative computation"）。
- 設定：28 個行為複製任務（Push-T、Kitchen、Tool-Hang、Transport、Robomimic、MetaWorld、Adroit、D4RL、LIBERO），架構相同。Flow 用 9 步 Euler，回歸把噪聲設 0，網路約 20M 參數。另微調了 π0。
- 關鍵數字：
  - Sec.3.1：架構對齊後，GCP 只在「少數任務」領先回歸超過 5%，且多在高精度任務。
  - Table 3：Push-T 上回歸的 Lipschitz 估計較高（0.90 對 0.45）。
  - Table 4：LIBERO-10 上 flow 81.6，MIP 82.2。
  - Table 2：確定性專家資料下 flow 仍勝回歸（0.72 對 0.64）。
  - Fig.11：回歸在小模型表現較好，但隨規模放大成長較差。
  - 兩步回歸的 MIP 大致追平 flow。
  - 全文只研究 flow，沒研究 DDPM。
(2) 對我們現象的預測：
- D 的效應：不能判斷。論文談的是觀測維度，沒把動作維度當變數。附錄 F 只有動作 chunk 大小的消融：大 chunk 的回歸可勝過小 chunk 的 flow。
- N 的效應：不能判斷，沒有獨立多峰數量的實驗。Sec.3.2 只說「隱藏的多峰」可能存在。附錄 G 發現 Kitchen 的順序多樣性在回歸與生成式間相近。
- 耦合規則（所有手臂走同一側）：不能判斷。推論：若 FM 的優勢主要來自迭代式的流形貼合而非多峰，耦合規則改變後優勢縮小並不矛盾。這只是相容，不是預測。
- 容量反應：部分相關。他們的結果是回歸隨規模成長較差（Fig.11），架構選擇的影響大於 GCP 對 RCP 的差別（Sec.5.3、附錄 B.2）。但沒有「優勢隨 N 變」的預測。
(3) 引用句（英文）："Pan et al. (2025) argue that the advantage of generative control policies stems from supervised iterative computation and injected stochasticity rather than from multimodality or expressivity, and show that a two-step regression policy (MIP) roughly matches flow policies on 28 benchmark tasks."
不能聲稱：這篇預測了 D 或 N 的效應；它解釋了我們的耦合或寬度結果；它涵蓋 DDPM。我們用 MIP 當回歸基線，必須如實說這是他們的設計。他們的 MIP 論點也可能削弱「FM 對回歸」的對比，因為 MIP 本身就是迭代的。

════ 2. Mazza 等 (2605.22493v2)「Understanding Multimodality in Generative Behavioral Cloning」 ════
(1) 主張與證據：
- 動作空間生成器（flow／diffusion）的多峰覆蓋受「基底到動作映射的 Lipschitz 常數」限制。Prop.2：represented 的模數 N ≤ 1 + ⌊c(τ)·L/Δ⌋，Δ 是模間距，c(τ) 是只依 τ 的常數。要覆蓋多個分離的模，必須有陡峭轉換，或在動作空間產生離開資料支撐的「橋」質量（Cor.3）。
- 此界不依賴基底維度 d（App. B.3："To avoid a dimension-dependent bound"）。
- 潛變數策略（CVAE）另有一套機制：Prop.1 與 Cor.2，強 KL 正則會讓潛變數失去動作資訊。
- 實驗：4 個合成 2D 導航任務（最難的兩個 K=16）、Push-T、UR3、LIBERO、Meta-World、Kitchen，以及真實手術機器人的雙峰抓取（2 個模）。
- 關鍵數字：Circle 與 Sequential 的 Lipschitz 敏感度約 7.9 與 17.7，橋比例近 0，成功率 1.00 與 0.99。Radial 與 Corridor 的敏感度 2.63 與 1.67，橋比例 0.46 與 0.55，成功率 0.47 與 0.41。K=16 任務上生成式覆蓋近乎完整，成功率卻只有 0.37–0.52。標準模擬基準的估計模數接近 1（約 1.0–1.2），"deterministic regression remains competitive"。
- 限制（自述）：結果與訓練無關，Prop.2 只是必要條件，不保證訓練找得到多峰解。
(2) 對我們現象的預測：
- D 的效應：不能判斷。界不含維度，也沒有按 D 比較。
- N 的效應：推論。N 台各 2 側，聯合模數約 2^N，要求 L/Δ 隨之增大，所以預測模數增加會讓生成式更難覆蓋。這是我的推論，論文沒討論獨立因子結構。它也和我們「固定 D 時斜率正負不一」不一致，所以最多算部分相關。
- 耦合規則：推論。「同一側」把聯合模數從 2^N 降到 2，Lipschitz 負擔變小，這與 FM 優勢縮小相容。這只是推論，且回歸在 2 模下也會平均模。
- 容量反應：沒討論寬度或容量（附錄 D.2 只描述架構）。不能判斷。
(3) 引用句（英文）："Mazza et al. (2026) show that action-space generators such as flow and diffusion policies can only cover many well-separated modes if the base-to-action map has a large Lipschitz constant or places probability mass on off-support bridge regions, and report that standard simulation benchmarks exhibit little conditional multimodality."
不能聲稱：我們的結果驗證或否證 Prop.2（它是必要條件、與訓練無關，我們也沒量 Lipschitz 常數）；它預測 D 的效應；它處理了 DDPM／v 參數化。

════ 兩篇合起來可說的 ════
一篇主張迭代計算，一篇主張多峰受 Lipschitz 限制，兩者沒有直接對上我們「D 是否是唯一決定因素」的問題。我們的判定不能下結論，所以相關工作段落應寫成「我們沒有檢驗這些解釋」，而不是「我們的結果支持任一解釋」。
