# 可追溯性：commit 順序與「預先登記」的意思

出處：v4 補充 E 與 F.3、補充 H 的「Order of events」。權威檔案：`docs/ANALYSIS_PLAN_narm.md`、`docs/narm/tierB_addendum_3.md` 第 6–7 節、`docs/narm/posthoc_addendum_1.md`、`docs/experiments.tsv`、`PROGRESS.md`。

## 「預先登記」在這裡的意思

分析計畫、判定規則與句型範本，在主掃描之前凍結在版本控制下（tag `narm-frozen`）；沒有使用外部登記平台。1,696 列主分析結果釘在同一個有 tag 的 commit。偏離寫在計畫附帶的偏離紀錄裡（`docs/ANALYSIS_PLAN_narm.md` §15.3）。

## 主分析

- 1,696 列主分析結果，與 BC-MLP、DDPM-v 的列，釘在同一個有 tag 的 commit。
- HT-Policy 的列來自第二個有 tag 的 commit，這個 commit 只加了 HT-Policy 的實作。
- 論文的識別碼在審查期間不公開（v4 寫 "identifiers withheld for review"）。

## 事後描述（v4 補充 G，v5 補充 E）

- 事後描述來自第三個 commit：加進描述腳本、它的測試與它的定義，沒有輸出，並且在腳本執行之前就做了。
- 腳本只讀既有的主掃描與同側示範列。在這個 commit 之前，它的測試用同樣的函式呼叫過這些列，以核對能否重現已登記的數值；沒有印出任何新的量。
- 定義與允許的句型：`docs/narm/posthoc_addendum_1.md`。

## 敏感度分析（寬度與步數對齊的 MIP；v4 補充 H，v5 補充 F）

事件順序：

1. 設計在送出任何工作之前就 commit。
2. 多登記了一個彙總（11 個配置的 MIP 平均 AUC 變化），在第一個工作開始之前登記。
3. 分析腳本與它的測試，在任何結果存在之前 commit。
4. 720 列結果與分析輸出最後 commit。

見 `docs/narm/tierB_addendum_3.md` 第 6–7 節；開發 repo 的 `git log` 可查得識別碼與時間（公開 repo 只有一個快照 commit）。

這個分析的「計畫是在看到主結果之後才決定」是事實：附錄 3 第 0 節列出做計畫之前已經看過的東西。論文 v5 把它稱為「在主結果之後規劃、在執行之前寫定的後續分析」。
