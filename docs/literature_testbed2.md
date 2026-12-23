# 第二測試平台文獻核對（2026-11-04，網路搜尋＋摘要頁抓取；未 commit）

方法：WebSearch 找候選，再用 WebFetch 讀 arXiv 摘要頁確認存在與作者。只讀了摘要頁，沒讀全文，所以「是否變動動作維度／mode 數」多半只能依摘要判斷，標「摘要未提」者不等於論文沒做。找不到的寫找不到。（推論）為我的判斷。

## 結論
1. 沒找到系統性比較「生成式 vs 回歸 BC」且以動作維度 D 或 mode 數為變因的 mobile manipulation 論文。
2. 沒找到專門以 whole-body／mobile manipulation 多模態示範（繞左繞右、不同門）為主題的論文。最近的是 MobiGuide（只在動機層面）。
3. 2025–2026 沒找到直接回答「生成式優勢隨動作維度變化」的論文。最近的是三篇「優勢從哪來」的反思論文（下表 A），都未見以 D 為變因（摘要層級）。
（以上為非窮盡搜尋的結果。）

## A. 生成式 vs 回歸：優勢從哪來（最需引用，部分撞「解釋」但不撞 D 軸）
| 引用 | 連結 | 貢獻 | 與本計畫 |
|---|---|---|---|
| Pan, Anantharaman, Huang, Jin, Pfrommer, Yuan, Permenter, Qu, Boffi, Shi, Simchowitz. Much Ado About Noising: Dispelling the Myths of Generative Robotic Control. arXiv 2512.01809 | https://arxiv.org/abs/2512.01809 | 常見 BC benchmark 上，GCP 的成功不來自捕捉多模態，兩步回歸 MIP 可與 flow policy 相當 | 可借 baseline（MIP）。摘要未提變動 D 或 mode 數，D 軸仍是缺口（推論） |
| Mazza, Datres, Rodriguez, Bodenstedt, Kutyniok, Speidel. Understanding Multimodality in Generative Behavioral Cloning. arXiv 2605.22493（v1 2026-05-21，v2 2026-09-30，NeurIPS 2026 投稿） | https://arxiv.org/abs/2605.22493 | 理論：動作空間生成式策略的 mode 覆蓋受基底到動作映射的 Lipschitz 常數限制；標準模擬 benchmark 上條件多模態有限、確定性回歸仍有競爭力；有合成多模態導航與兩 mode 實機任務 | 最接近撞題：直接處理 mode。摘要未提 D 軸；且主張 mode 難覆蓋，與本計畫 M 軸（M=2,4,6）相關，須全文確認其任務與 mode 數（尚未讀） |
| Zhou, You, Wan, Dong, Gao, Mao. Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning. arXiv 2610.12231 | https://arxiv.org/abs/2610.12231 | 差距來自殘差的異方差與重尾，HT-Policy（Student-t 回歸）在 4 個模擬 benchmark 與實機上追平生成式 | 可借 baseline（HT-Policy 當第三種回歸）；也是對本計畫解讀的威脅：差距可能不是 mode（摘要未提 D 軸） |

## B. Mobile manipulation 上的生成式策略（無回歸 vs 生成式的系統比較）
| 引用 | 連結 | 貢獻 | 與本計畫 |
|---|---|---|---|
| Fu, Zhao, Finn. Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation. arXiv 2401.02117（作者名依記憶，搜尋結果只確認標題與編號，引用前請核對） | https://arxiv.org/abs/2401.02117 | 比較 ACT、Diffusion Policy、VINN，含 co-training；單任務 | 可借任務／baseline（ACT）。搜尋摘要稱 DP 在 Wipe Wine 低於 ACT，作者推測 50 筆示範對 DP 不足；沒有 D 或 mode 軸 |
| Dong, Zhang, Zhang, Ling, Fu, Bai, Márton, Bing, Chen, Knoll, Zhang. M4Diffuser: Multi-View Diffusion Policy with Manipulability-Aware Control for Robust Mobile Manipulation. arXiv 2509.14980 | https://arxiv.org/abs/2509.14980 | 多視角 diffusion policy 輸出末端目標，加 QP 全身控制器；成功率比 baseline 高 7–56% | 不撞題；展示「diffusion 管高層、控制器管全身」的設計，可當動作維度被壓低的反例（推論）。baseline 組成摘要未列 |
| Lim, Zhang, Bohm, Tidd, Huang, Luo. MobiGuide: Vocabulary-Guided Online Recovery for Mobile Manipulation. arXiv 2604.01567（v2 2026-10-14） | https://arxiv.org/abs/2604.01567 | 生成式 VLA，用軌跡詞彙保留多個有效動作 mode；批評 L1 回歸會平均 mode、diffusion 取樣漂移；例：抓瓶子可有多種底座＋手臂規劃 | 與第 2 題最接近：把 mobile manipulation 的 mode 當動機。摘要無定量的 mode／D 分析，可借任務想法（推論） |
| Ai, Luey, Dharmarajan, Han, Jiang, Ren, Xie, Wu, Fei-Fei, Zhang. I3L: Iterative Interactive Imitation Learning for Whole-Body Mobile Manipulation. arXiv 2610.17748 | https://arxiv.org/abs/2610.17748 | JoyLo+ 遙操作＋HG-DAgger，3 種機器人 8 個任務 | 可借任務／環境；摘要未提策略類別比較或多模態 |
| Li et al.（作者未逐一核對）. BEHAVIOR Robot Suite. arXiv 2503.05652 | https://arxiv.org/abs/2503.05652 | WB-VIMA：沿運動鏈階層預測全身動作；對照 DP3、RGB-DP | 可借任務／設計：上游關節條件化下游關節，與 D 增加時的動作結構相關。不是回歸 vs 生成式比較 |

## C. 其他（弱相關，僅列備查）
- Drolet, Stepputtis, Kailas, Jain, Peters, Schaal, Ben Amor. A Comparison of Imitation Learning Algorithms for Bimanual Manipulation. arXiv 2408.06536，https://arxiv.org/abs/2408.06536 。比較多種 IL 的穩健性、資料效率；摘要未列演算法、未提 D 軸。雙臂不是 mobile。
- Diffusion Policy（Chi et al.）arXiv 2303.04137：宣稱適合高維動作序列，但是論點不是 D 掃描（搜尋結果的二手說法，未獨立核對）。

## 對本計畫的含意
- 新穎性缺口（D 作自變因、M 作自變因、同一任務族內）在此次搜尋範圍內成立，但是非窮盡；Mazza 2605.22493 與 Zhou 2610.12231 必須讀全文，確認是否藏有 mode 數或 D 的消融。
- 需在討論中面對的對手解釋：迭代計算（Pan）、殘差尾部（Zhou）、Lipschitz 限制 mode 覆蓋（Mazza）。三者都可成為 H1 結果的替代解釋。
- 未驗證：Mobile ALOHA 的作者名；BRS 的作者名；MobiGuide／M4Diffuser 的 baseline 細節。
