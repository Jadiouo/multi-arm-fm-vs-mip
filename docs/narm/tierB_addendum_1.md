# Tier B 預登記附錄 1：BC 描述＋S5 的 DDPM-v 部分

- 寫於 2026-11-10，在送出任何 Tier B 工作之前 commit。
- 依據：`docs/ANALYSIS_PLAN_narm.md` §8.7。本附錄不修改該文件任何條文。
- 範圍由使用者在 2026-11-10 選定：「只跑 BC＋DDPM-v＋HT」。HT-Policy 還沒有實作，要先讀全文（v2 §9.6，兩天規則），之後另寫附錄 2。
- **全部是探索性描述，不進任何判定**：B1、C3、S1c 等 Tier A 判讀一律不因本附錄的結果改變。

## 1. 格

全部在 runner commit `narm-frozen`（5b1642d）上執行，ρ_train＝ρ_eval＝0.017，T＝60，bar_half 0.16，eval_eps 300。seed 基數照計畫 §4.3 表「次要 S1 容量敏感度與 Tier B」：訓練 180000、評估 180500，seed_idx 0–3。

| 工作 | 方法與設定 | 配置 | n | seeds | 格數 |
|---|---|---|---|---|---|
| B-BC（§8.7 BC 描述） | BC-MLP：minmax、寬 512、24000 步 | C0：(1,16)、(2,8)、(4,4)、(8,2)、(1,32)、(2,16)、(4,8)、(8,4)（D∈{16,32}） | 50、200、800、3200 | 4 | 128 |
| B-S5d（§8.7 S5 ring，DDPM-v 部分） | Diffusion（v 參數化，DDIM 20 步）：zscore、寬 512、24000 步 | C0：(2,4)、(4,4)、(8,2)、(4,8)；C1：(4,4) | 200、800 | 4 | 40 |

設定的依據：
- BC 與 DDPM-v 在 narm 都不調參（§6.4「BC 不調參」）。
- 兩者都沿用第一平台主掃描的設定：`main_v3m_jit_BC-MLP` 是 minmax／512，`main_v3m_jit_Diffusion` 是 zscore／512，都是 24000 步，見 `docs/canonical_numbers.md` 的 RUN-J。

## 2. 度量（只描述）

1. 逐 (配置,n) 的 s̃_arm：4 seeds 的平均與 sd。C1 另報 s̃_pair。
2. BC：每個配置的 AUC_BC（四 n 梯形，§5 公式），與主掃描 seed_idx 0–3 的 AUC_FM、AUC_MIP 並列。
   - 不同 seed 基數代表示範與評估任務都不同，所以這是**不成對**的比較，只並列，不算差的區間。
3. DDPM-v：逐 (配置,n) 的 s̃_arm，以及 probe16_mid、chunk MMD，與主掃描 seed_idx 0–3 的 FM、MIP 並列；C1 (4,4) 另報 s̃_pair。
4. 不擬合 θ，不算 Δ_C，不做任何檢定。

## 3. 可以用的句型（只有這些）

- 「描述（探索性，4 seeds，ρ0＝0.017）：在 {配置}，BC 的 AUC＝{x}，FM 與 MIP（主掃描 seed 0–3）分別為 {y}、{z}。」
- 「描述（探索性）：DDPM-v 在 {配置, n} 的 s̃_arm＝{x}±{sd}；同格 FM {y}、MIP {z}。」
- 若 DDPM-v 的 s̃_arm 在 4 個 C0 配置都落在 FM 與 MIP 之間或接近 FM，只能寫：
  - 「與 FM 相近／介於兩者之間（描述）」。
  - 不得寫成「迭代計算解釋了 FM 的優勢」。Pan 2512.01809 的替代解釋只讀了摘要，本實驗也沒有設計來分離它。
- 不得寫：
  - 任何規則式判定。
  - 把 BC 寫成「回歸的代表」並據此推論 MIP。
  - §10 的所有「不可以寫」。

## 4. 執行與紀錄

- 呼叫清單：`docs/narm/calls/tierb1.txt`，3 個呼叫。
- 輸出：`results/narm/tierb/`。這個目錄不在分析白名單內，`analyze_narm.py` 不讀它。
- 送出前在 `docs/experiments.tsv` 逐檔登記。
- 不經 `narm_job.sh`（它只接受 Tier A 目錄），改用 `.scratch/narm_tierb_driver.sh`，做兩件事：
  - 送出前 preflight：HEAD＝narm-frozen 且乾淨，可用記憶體 ≥8 GB。
  - 每個呼叫跑完後，用 `scripts/narm_job_check.py check` 做同一套列檢查。
- 走 gpujob＋`systemd-run` 記憶體上限 12G；預估牆鐘約 2 小時。
- 描述表由一支 commit 過的小腳本產生（`scripts/narm_tierb_describe.py`，之後寫），不用手算。
