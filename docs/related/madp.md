# MADP（Scalable Multi Agent Diffusion Policies for Coverage Control）

- ID 2509.17244 對應正確（ID 相符）。
- 標題：Scalable Multi Agent Diffusion Policies for Coverage Control
- 作者：Frederic Vatnsdal, Romina Garcia Camargo, Saurav Agarwal, Alejandro Ribeiro
- 年份／出處：2025（v1 2025-09-21，v2 2026-05-06），arXiv cs.RO 預印本，頁面未列期刊或會議
- 讀取範圍：arxiv.org/html 全文（工具回報完整，未截斷）。

## 問題設定與方法
- 設定：去中心化的群體覆蓋控制（coverage control），有遮擋的重要度密度函數（Sec. I, IV）。
- 方法：每台機器人跑 diffusion policy，用 spatial transformer 融合自身觀測與鄰居的感知嵌入，本地取樣自己的動作。
- 訓練：集中式模仿「全知專家」（clairvoyant CVT）（Sec. I）。
- 目標：diffusion 能表達動作間的相依分布，且能泛化到不同機器人數。

## 實驗、動作維度、是否掃描
- 全向（holonomic）單積分器機器人；主要設定 N=32 機器人、F=32 個高斯特徵（Sec. IV-A, V）。
- 動作為每台機器人的速度向量；論文未明載 D 的數值（每機大概是 2 維，此為推論）。
- 掃描：有，掃機器人數 N 與特徵數 F（Sec. V-C, Fig. 7），表現隨機器人變少而下降。沒有掃動作維度，也不是受控的 D 掃描。

## joint vs factored 去噪
- 沒有。每台機器人本地取樣，沒有與聯合取樣對比的消融。

## 與回歸式基線比較
- 沒有 BC / MLP / MIP。比較對象：Clairvoyant CVT（專家）、DCVT（去中心化 CVT）、LPAC-K3（學習式 SOTA，Appendix A）。LPAC 屬 GNN 類，是否為回歸式本文未寫，不下結論。

## 與我們題目的重疊程度：低
- 區隔（推論）：它展示 diffusion 在多機群體上可行且可擴展，但沒有生成 vs 回歸的受控對照，也沒有把耦合強度當旋鈕；我們的 N=1–16 點機器人掃描更像它的 Sec. V-C 的受控版。

## 關鍵引句
- "The policy is trained centrally by imitating a clairvoyant expert with full state access"（Sec. I）
- "environments with varying numbers of robots (N) and features (F)"（Fig. 7 caption）
- "Our setting has ideal wireless conditions with neither delays nor errors in transmission"（Sec. IV）
- 註：引句經 WebFetch 摘錄，投稿前請核對原文。
