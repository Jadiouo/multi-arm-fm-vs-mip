# Tier B 預登記附錄 2：S5 的 HT-Policy 部分

- 寫於 2026-11-10，在送出 HT-Policy 工作之前 commit。
- 依據：`docs/ANALYSIS_PLAN_narm.md` §8.7、v2 §9.6。本附錄不修改計畫任何條文。
- 範圍由使用者在 2026-11-10 選定：「只跑 BC＋DDPM-v＋HT」。附錄 1 是 BC 與 DDPM-v。
- **全部是探索性描述，不進任何判定。**

## 1. 實作與 runner

- **演算法依據**：Zhou 等 arXiv 2610.12231 的全文筆記 `docs/narm/lit_zhou_ht.md`。
  - 均值頭輸出整段動作 chunk；每個樣本一個純量尺度 σ(o)。
  - 損失是 Student-t 負對數似然（論文 Eq.1），ν＝4d 固定，d＝chunk 展平維度，batch 平均後除以 d。
  - σ＝softplus(·)＋1e-3。推論輸出預測均值，單次前向。
- **程式**：`dpm/policies_ht.py`（commit 5e24d27、1216fcd），tag **`narm-tierb`**（1216fcd）。
  - 對 `dpm/policies.py` 只加了 `_build_net` hook 與檔尾的註冊 import。
  - 既有四個方法的行為不受影響，有兩重保護：
    - 實作者與審查者各自比對了改動前後的權重 sha 與取樣 sha，結果相同。
    - 新增測試 `test_existing_policies_use_default_net` 長期守住這一點。
  - 全部測試 493 passed。
  - 程式審查（sonnet）：必改 0 項。
- **對論文的偏離**（已寫在 docstring）：論文沒有給從零訓練 MLP 的尺度頭架構，所以這裡的做法是我們自己定的：
  - 尺度頭是接在共用主幹最後一層隱藏層上的單層 Linear，尺度頭的梯度會回傳到主幹。
  - 初始化方式：權重設 0；bias 讓初始 σ 等於正規化後訓練動作的 RMS（仿論文 GR00T 的殘差 RMS 校準）。
- **合成資料上的健全性檢查**（測試內，不代表對 narm 的預測）：
  - 對稱雙峰資料上，均值落在兩峰之間（max|mean|＝0.14，峰在 ±1）。
  - σ 約為單峰時的 20 倍。
  - 這與論文自述的限制一致："HT-Policies can not explicitly represent multiple action modes"。
- **runner 是新 tag**：HT 的列 git_sha＝1216fcd，與 Tier A（5b1642d）、附錄 1 的 Tier B 列不同。這些列只在 `results/narm/tierb/`，分析白名單不讀。

## 2. 格

ρ_train＝ρ_eval＝0.017，T＝60，bar_half 0.16，eval_eps 300。seed：訓練 180000、評估 180500，seed_idx 0–3，與附錄 1 的 DDPM-v 同格、同示範。

| 工作 | 設定 | 配置 | n | seeds | 格數 |
|---|---|---|---|---|---|
| B-S5h | HT-Policy：minmax、寬 512、24000 步（v2 §9.6「沿用 BC 的調參設定」，與附錄 1 的 BC 相同） | C0：(2,4)、(4,4)、(8,2)、(4,8)；C1：(4,4) | 200、800 | 4 | 40 |

## 3. 度量與句型

- **度量**同附錄 1 §2 第 3 點：
  - 逐 (配置,n) 的 s̃_arm、probe16_mid、chunk MMD；C1 另報 s̃_pair。
  - 與同格的 DDPM-v 並列。DDPM-v 與 HT 的 seed 基數、示範、評估任務相同，所以這組比較是成對的，但仍只描述。
  - 再與主掃描 seed_idx 0–3 的 FM、MIP 並列；這組是不成對的。
- **不能比較的欄位**（審查指出）：
  - HT 列的 `final_loss` 是 NLL／d，尺度和 MSE 不同，而且可能為負，不跨方法比較。
  - `sample_steps` 欄位對 HT 沒有意義，與 BC-MLP 相同。
  - 列內沒有 σ(o)，所以不報告 σ。
- **可以用的句型**：
  - 「描述（探索性，4 seeds）：HT-Policy 在 {配置, n} 的 s̃_arm＝{x}±{sd}；同格 DDPM-v {y}，主掃描 FM {z}、MIP {w}。」
  - 若 HT 在多數格接近 MIP，或低於 MIP，而且 probe16_mid 高（輸出落在兩側之間），只能寫：「與單峰輸出一致（描述）」。
  - 若 HT 接近 FM，只能寫：「在此設定下，HT 的成功率與 FM 相近（描述）；本實驗未設計來分離殘差重尾與多峰兩種解釋。」
- **不得寫**：
  - 「HT 的結果證實／否證了 Zhou 的解釋」，或「多峰才是原因」。
  - 任何規則式判定。
  - §10 的所有「不可以寫」。

## 4. 執行與紀錄

- 呼叫清單：`docs/narm/calls/tierb2.txt`（2 個呼叫）。
- driver：`docs/narm/narm_tierb_driver2.sh`，以 `NARM_WT=narm-run-ht NARM_TAG=narm-tierb` 執行。它與附錄 1 的 driver 只差在 worktree 與 tag 改成參數，preflight 與列檢查都相同。
- worktree：`.claude/worktrees/narm-run-ht`，detach 在 narm-tierb。
- 送出前在 `docs/experiments.tsv` 逐檔登記。
- 資源：走 gpujob＋`systemd-run` 記憶體上限 12G，預估牆鐘約 0.5 小時。
- 描述表：由附錄 1 提到的 `scripts/narm_tierb_describe.py` 一併產生。
