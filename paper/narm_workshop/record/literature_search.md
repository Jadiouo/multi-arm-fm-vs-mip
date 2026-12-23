# 文獻搜尋紀錄

出處：v4 緒論與補充 F.8。權威檔案：`docs/narm/lit_verify_r1.md` 第 B 節；`docs/literature_testbed2.md`；`docs/related/`。

v4 緒論寫：「In a targeted literature search (8 queries) we found no study that holds total action dimension fixed while comparing generative and regression policies.」補充 F.8 寫：「The targeted literature search described in the Introduction consisted of 8 queries.」

v5 的緒論保留同一個結論（找不到這樣的研究），並指向這裡。

## 搜尋的結果

`docs/narm/lit_verify_r1.md` 第 B 節（「補搜（用滿 8 次查詢）」）：在 8 次查詢中沒找到「控制總動作維度不變、比較生成式與回歸」的研究，也沒找到系統性掃動作維度或手臂數、且同時有回歸對照的研究。候選（標題與 id 已用 arXiv 頁面確認，內容為摘要或搜尋摘錄層級，未讀全文）：

| 候選 | 做了什麼 | 固定總維度？ |
|---|---|---|
| RoboFactory 2503.16408 | 多智能體操作，Diffusion Policy 成功率隨智能體數增加而下降 | 否（維度隨數量變），無回歸對照 |
| MIMIC-D 2509.14159 | 去中心化 diffusion 多智能體協調，對照 BC | 否，未見數量掃描 |
| ManipTrans 2503.21860 | 靈巧雙手基準，含 IBC、BET 回歸式與 DP | 否，沒有維度變因 |
| Blind Dexterous Grasping 2606.11767 | 只換動作頭：diffusion、ACT、MLP | 否（單一設定） |
| CUBic 2605.13452 | 雙臂耦合與否的架構 | 非回歸對照 |
| Mean-Field Diffuser 2605.30190 | 離線 MARL，成千智能體 | 聯合維度隨智能體數線性增加，無回歸對照 |
| Diffusing to Coordinate 2602.18291 | 線上多智能體 diffusion | 非 BC 比較 |

既有筆記已列的 CoDi 2605.11485、MADP 2509.17244、Factored DP 2605.22596 這次也再次出現。

## 已知缺口

8 個查詢字串本身沒有存成文字檔，repo 內沒有逐字的 query 清單；上面是搜尋的結論與候選清單。公開前若要附 query 清單，需要從當時的對話紀錄補。
