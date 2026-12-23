# 多智能體三篇原文核對（2026-11-11，sonnet／medium）

**核對結果（讀原文 arXiv HTML；注意 WebFetch 由摘錄模型轉出，引句可能有微幅轉述，投稿前仍建議人工開 PDF 對一次。各篇 HTML 約讀到 20 萬字元，尾端附錄未讀。）**

**我們的句子（main.tex 第 60 行）**："Multi-agent diffusion work such as CoDi, MADP and Factored Diffusion Policies studies how coupling interacts with decomposition or agent count."

**1. 書目一致性**：三篇的標題、作者、arXiv id 與 refs.bib 全部相符（peters2026=2605.11485、vatnsdal2025=2509.17244、mitra2026=2605.22596；abs 頁核對）。

**CoDi（Peters 2026）**
- 回歸基線：找不到。§VII-B 基線皆為聯合 diffusion policy 上的引導或微調："We instantiate several multi-agent baselines by applying established diffusion guidance schemes to a joint base policy"（CG-/DPMD-/SDAC-/EXPO-Joint）。§VIII 只有 "multi-agent imitation learning baselines" 一語，未描述。
- 掃描：找不到掃智能體數或動作維度。唯一的掃描是示範量："200 instead of 1k demonstrations"（§VII-B）。固定兩支 7-DoF 手臂。
- 研究主題：以多智能體成本函數耦合獨立訓練的單機 diffusion policy。§VII-C："(C4) joint guidance is critical for composing independently pre-trained single-agent policies into safe and efficient coordinated multi-agent behavior."
- 判斷：「coupling × decomposition」成立（耦合在引導層、分解在基底策略層）；「agent count」不成立。

**MADP（Vatnsdal 2025）**
- 回歸基線：找不到。基線為 Clairvoyant CVT、DCVT（皆非學習式）、LPAC-K3（"State-of-the-art, learning-based benchmark"，Appendix A）。MLP 只出現在架構內（§III-B）。
- 掃描：有掃機器人數。§V-C："While performance decreases when the number of robots is reduced, MADP shows clear gains as the swarm size scales"；Fig. 7："varying numbers of robots (N) and features (F)"。動作維度：只寫 "produces velocity actions for each robot"（§III），未明載數值，沒有掃 D，不存在固定總 D 的設計。
- 研究主題：去中心化群體覆蓋控制的擴展性。joint vs decomposed 去噪：找不到，每台機器人本地取樣，沒有對比消融。
- 判斷：「agent count」成立；「coupling interacts with decomposition」不成立。

**Factored Diffusion Policies（Mitra 2026）**
- 回歸基線：實驗中找不到。唯一相關為 §1 的概念對照："a behavior-cloning policy outputs a point estimate, and does not admit such a decomposition."。基線均為 diffusion（無因子輸入、K 網路組合、無 dropout 等，Table 1）。
- 掃描：沒掃動作維度；只有 K=2 與 K=3 的比較，不是掃描。動作固定為 32 關鍵點、4 維（§4.1）。
- 研究主題：以任務條件因子（非按肢體或機器人切動作維度）的 composed inference vs joint readout。§4.1："Composed inference never beats joint readout of the same network."；交互強度 α 掃描（§4.1，Table 3）顯示 composed 會隨 α 退化、joint 不受影響（§6："composed inference degrades while joint readout does not."）。
- 判斷：「coupling × decomposition」成立（最貼近）；「agent count」不成立，它不是多智能體數的研究，且因子不是智能體。

**5. 句子是否成立**
整句把三篇綁成同一件事，不精確：只有 MADP 研究 agent count；CoDi 與 Factored 研究耦合 vs 分解，但層次與切法不同；三篇都沒有回歸基線，也沒有動作維度掃描（這點可當我們的區隔，依據上列「找不到」，只對這三篇成立）。

建議替換句（原文可支撐）：
"CoDi~\cite{peters2026} couples independently trained single-agent diffusion policies through a joint cost and finds joint guidance critical for coordination; Factored Diffusion Policies~\cite{mitra2026} compare composed (per-factor) and joint score readout over task factors and find composed inference never beats joint readout and degrades as an injected factor interaction grows; MADP~\cite{vatnsdal2025} studies how a decentralized diffusion policy scales with the number of robots in coverage control. None of them compares against a regression baseline or varies the action dimension."

（若字數吃緊，至少把 MADP 單獨拆出來講 agent count，並避免寫 Factored 是 multi-agent。）

**限制**：CoDi 附錄 0.D 與三篇的尾段附錄未讀到；「找不到」僅指已讀範圍，推論：附錄出現回歸基線的機率低，但未證實。