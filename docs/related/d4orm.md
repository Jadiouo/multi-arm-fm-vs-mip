# D4orm（Multi-Robot Trajectories with Dynamics-aware Diffusion Denoised Deformations）

- ID 2503.12204 對應正確（ID 相符）。
- 作者：Yuhao Zhang, Keisuke Okumura, Heedo Woo, Ajay Shankar, Amanda Prorok
- 年份／出處：2025，IEEE/RSJ IROS 2025 接受；arXiv cs.RO（v4 為最新）
- 讀取範圍：arxiv.org/html 與 html/v4 皆 404；改用 arxiv.org/pdf 下載後以 pdftotext 讀全文（含正文與結論）。僅 grep 與節錄閱讀，未逐字讀完。

## 問題設定與方法
- 設定：多機器人無碰撞、動力學可行的軌跡規劃（優化問題，不是學習問題）。
- 方法：以 diffusion 式的逐步去噪作為「無學習」的取樣式優化；有動力學模型做 rollout，並以 Monte Carlo 近似梯度的 fitness 引導去噪。
- 在全隊「聯合控制空間軌跡」上整體去噪（"iteratively denoises joint control-space trajectories for the entire team"）。
- 支援 anytime 精煉、GPU 加速（JAX）。

## 實驗、動作維度、是否掃描
- 三種動力學：差速輪、2D 全向雙積分器（u=[ax,ay]）、3D 全向；跟 MPPI、CEM 比。
- 機器人數 8–16（含 10、16 等），有隨機器人數的 runtime／成功率掃描與障礙數掃描（Fig. 3, 4）；另有 8 架多旋翼零樣本實機。
- 軌跡總維度為 n×H×(狀態/控制)，未報成單一 D。掃的是機器人數，指標是規劃速度，不是策略品質隨 D 的變化。

## joint vs factored 去噪
- 沒有消融比較。論文動機是「聯合表示在機器人數增加時指數成長」，而它選擇仍在聯合空間去噪（"a process more equipped to handle high dimensionality"）。可視為間接主張聯合 diffusion 去噪能應付高維，但沒有實驗對比拆開版本。

## 與回歸式基線比較
- 沒有學習式 BC／回歸基線，因為整篇無學習成分（"no learning component"）。基線是 MPPI、CEM。

## 與我們題目的重疊程度：低
- 區隔（推論）：它是規劃，不是策略學習；沒有資料、沒有回歸對照。只有「機器人數 1–16 的掃描」這一點與我們的 N 掃描形式相近，可作為 N=16 規模合理性的參考。

## 關鍵引句
- "no learning component"（Abstract）
- "joint configuration space, which grows exponentially with the number of robots"（Sec. I）
- 未來工作：處理障礙密集與異質隊伍（Sec. VII 結論）。
