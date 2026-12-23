# Action-Graph Policies（AGP）

- ID 2602.17009 對應正確（ID 相符）。
- 標題：Action-Graph Policies: Learning Action Co-dependencies in Multi-Agent Reinforcement Learning
- 作者：Nikunj Gupta, James Zachary Hare, Jesse Milzman, Rajgopal Kannan, Viktor Prasanna
- 年份／出處：2026（v1 2026-02-19，v2 2026-02-22），arXiv cs.LG 預印本
- 讀取範圍：arxiv.org/html 前約 10 萬字元（共約 14.8 萬）；附錄後段（Appendix B 局限、複雜度）未讀。

## 問題設定與方法
- 設定：Dec-POMDP 合作式多智能體強化學習，動作需要彼此相容。
- 方法：每個（agent, action）當節點，用注意力式訊息傳遞產生每個 agent 的「coordination context」，再據此選動作。
- 是價值式（Q-learning）實作，另有 AGP-PG 變體；不是 diffusion 或生成式。
- 理論：AGP 嚴格比獨立策略更具表達力（Thm 4.1）。

## 實驗、動作維度、是否掃描
- 協調矩陣遊戲（Top-K selection，N=6、K=2、二元動作，含反協調懲罰）；多智能體粒子環境（Reference、Push、World-Comm、Speaker-Listener、Crypto、Tag）。
- 動作皆為離散；未見 D 的數值，也未見 D 或 agent 數的掃描。大規模族群、連續動作列為未來工作（Sec. 1/6）。

## joint vs factored
- 比的是「有動作相依 vs 獨立策略」。獨立策略上限約 0.329，AGP 95.7% 成功（Sec. 5.1）。結論：獨立（factored）策略在強耦合任務有結構性上限。非 diffusion 去噪。
- 注意：摘要寫其他方法「10–25%」，Sec. 5.1 寫基線最高約 45%，兩者不一致，引用前需查證。

## 與回歸式基線比較
- 無 BC/MLP/MIP。基線為 IQL、VDN、QMIX、DCG、DICG、MACPF、FOP（皆 MARL）。

## 與我們題目的重疊程度：低
- 區隔（推論）：離散動作、強化學習、無生成式。但它的「獨立策略有上限、耦合需要建模」與我們的耦合旋鈕假說同方向，可當動機引用。

## 關鍵引句
- "AGP strictly generalizes independent policies"（Thm 4.1）
- "We consider a value-based instantiation of AGP."（Sec. 4）
- 未來工作："larger agent populations, learned coordination sparsity, and continuous-action settings"（Sec. 6）
- 註：引句經 WebFetch 摘錄，需核對原文。
