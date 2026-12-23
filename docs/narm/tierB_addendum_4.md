# Tier B 預登記附錄 4：n＝3200 的 MIP 以與 n＝800 相同的 epoch 數重訓（只改 n＝3200 一個點；識別字 MIP-E）

- 說明：檔名 `ep_*`、`epoch_*.txt` 與 `MIP-E` 只是識別字。**MIP-E 的定義是：n＝3200 的 MIP 以與 n＝800 相同的 epoch 數重訓（96,000 步）；n＝50、200、800 的 epoch 數不變，所以它不是「整條曲線 epoch 對齊」。**輸出目錄叫 `results/narm/capmatch_epoch/`，是因為執行腳本只允許 `capmatch*` 開頭的目錄（附錄 3 用的同一支腳本，不必改），不代表它是附錄 3 的一部分。
- 寫於 2026-12-04，在送出任何工作之前 commit。
- 依據：使用者 2026-12-04 決定；格式沿用 `docs/ANALYSIS_PLAN_narm.md` §8.7 的預登記附錄與 `docs/narm/tierB_addendum_3.md`。§8.7 原本列的 Tier B 項目不含這個實驗。本附錄不修改該文件任何條文。
- 起因：外部審查（v5，原文保存在 `docs/reviews/external_critique_v5_2026-12-04.md`）指出，論文 V-E 自己寫了「把 n＝3200 的 MIP 改成固定 epoch 重跑就能判斷下降的原因」卻沒有跑；這個實驗只需重跑 MIP，FM 不用動。使用者 2026-12-04 選「跑」，推翻同日稍早的「不追加」（原話在該檔開頭）。
- 做法：主掃描的 MIP（寬 512、24,000 步）在 n＝800 時，每個樣本被看到的次數（epoch 數）是 24,000 步 × 批次 256 ÷ 48,000 個 chunk＝128 次；在 n＝3200（192,000 個 chunk）同樣是 24,000 步時只有 32 次。（這是有放回抽樣下的期望值，不是每個 chunk 恰好被抽到這麼多次；以 chunk 計，一個示範有 60 個高度相關的 chunk，n＝800 與 n＝3200 的示範數差 4 倍。）本實驗只把 n＝3200 的步數加到 96,000（＝24,000 × 3200/800），讓 epoch 數回到 128 次，其餘一切與主掃描相同，然後看「n＝3200 低於 n＝800」是否消失，以及對 G 的影響（AUC 版的 G^E，與 n＝3200 這一點本身的差距，兩種都報）。
- **這是事先寫定的敏感度分析（在主分析與附錄 3 的結果之後才決定做）。它不取代、也不改變已登記的主判定（B1：不能判定）與 C3。論文的主判定仍以登記資料為準。**
- 全部是探索性，不進任何登記判定。

## 0. 已經看過／還沒看過

已經看過（本實驗是在看過這些之後才決定的）：
- 凍結報告（`results/narm/narm_report.md`）的全部內容，包括 11 個配置的 G 與各方法 AUC、θ 與三個區塊斜率的區間、Δ_C 的區間。
- 主掃描的 MIP 在 11 個配置都是 n＝3200 的 seed 平均成功率低於 n＝800，以及逐配置、逐 n 的 seed 平均（附錄 3 輸出 M4 表的 MIP 欄，那是主掃描的資料）。
- 附錄 3 的全部分析輸出（`results/narm/capmatch_describe/capmatch_describe.md`；本附錄起草者讀過全文）：寬 1024、48,000 步的 MIP（MIP-L）逐配置的 G^L 與 AUC；θ^L（登記規則套在那份資料上回傳 SMALL，三個區塊沒有符號相反的情形）；M4：MIP-L 也是 11 個配置中的 11 個，n＝3200 的 seed 平均低於 n＝800。並且，逐配置比較 n＝3200 的 seed 平均，MIP-L 比主掃描的 MIP 低的配置有 9 個（(1,8)、(2,4)、(4,2)、(1,16)、(2,8)、(4,4)、(8,2)、(4,8)、(8,4)），高的有 2 個（(1,32)、(2,16)）。也就是說，步數與寬度各加倍並沒有讓這個現象消失。
- 附錄 3 第 0 節列的其餘項目也都看過：容量檢查（S1）、調參紀錄（§16）與事後描述（`results/narm/posthoc/posthoc_describe.md`）。
- 外部審查 v5 的文字（上述起因）。審查文字本身不含 MIP-E 的任何結果。

所以：「n＝3200 的 MIP 比 n＝800 低」這個現象、以及「寬度與步數加倍沒有消除它」，在定義本實驗之前已知。**本附錄不登記預測方向**：事前沒有把握 epoch 對齊會不會讓它消失；任何結果都照第 3 節的句型報。

附錄 3 已經提供的線索（事實，不寫機制；數字取自 `results/narm/capmatch_describe/capmatch_describe.md` 的 M4 表，12 seeds 平均、不截斷）：MIP-L（步數 2 倍、寬度 2 倍）在 n＝3200 的成功率，11 個配置中有 9 個比主掃描的 MIP 低，降幅最大的是 (4,2)（0.7088 → 0.2234）、(8,2)（0.7203 → 0.4496）、(1,8)（0.6947 → 0.4653）、(4,4)（0.6783 → 0.4476）；2 個較高：(1,32)（0.7086 → 0.8408）、(2,16)（0.6342 → 0.6946）。同樣的 MIP-L 在 n＝800，11 個配置中有 10 個比主掃描的 MIP 高（例如 (8,2) 0.7848 → 0.8468、(4,2) 0.7626 → 0.7868）。所以「n＝3200 用更多步數」在最接近的前一個實驗裡，多半是更低而不是持平；「步數不足」不是已被支持的解釋。但 MIP-L 同時改了寬度，與 MIP-E 不同。本附錄仍不登記 MIP-E 的方向；MIP-E 較低時，不能當成新發現，較高時，則與附錄 3 的這個線索相反，兩者都照第 3 節的句型報。

還沒看過：
- MIP 在「寬 512、96,000 步」下，於主掃描的格子與種子上的**任何結果**（成功率、AUC、任何衍生量）。
- 任何「n＝3200 且 epoch 數與 n＝800 相同」的 MIP 結果。

## 1. 格

- **方法只有 MIP**，設定 `act_norm=minmax,width=512,steps=96000`（簡稱 MIP-E）。
  - 與主掃描 MIP 相比只改步數（24,000 → 96,000）。其餘參數與主掃描的呼叫行逐字相同：lr 1e-3、eval_eps 300、T 60、bar_half 0.16、ρ_train＝ρ_eval＝0.017、extra_eval、mmd、device cuda、workers 2。
  - 事實說明（不是機制）：訓練用的學習率排程是對整段 `steps` 做的餘弦衰減（`dpm/policies.py` 的 `CosineAnnealingLR(opt, steps)`），所以 96,000 步的訓練不是「在 24,000 步之後繼續」，而是整段排程拉長；批次大小固定 256（預設）、EMA 衰減固定 0.995、weight decay 1e-6，這三者都不隨步數縮放（EMA 的時間尺度約 200 步，相對整段排程縮短為 1/4）；chunk 數與 n 成正比（每個示範 60 個，主掃描的 `n_chunks` 欄位核對過：n＝50、200、800、3200 為 3,000、12,000、48,000、192,000）。
- **只跑 n＝3200。只跑獨立示範（C0）的 11 個配置**：(1,8)、(1,16)、(1,32)、(2,4)、(2,8)、(2,16)、(4,2)、(4,4)、(4,8)、(8,2)、(8,4) × seed_idx 0–11＝**132 列**。
- **同側示範（C1）不重跑**：C1 的 n＝3200 點沒有改，所以本附錄不處理 Δ_C、C3 或任何同側的量。
- **n＝50、200、800 的 MIP 與全部 FM 取自主掃描**，這三個 n 仍是 24,000 步，不是每個 n 都固定 epoch（以 batch 256 算，n＝50 與 200 的 epoch 數是 n＝800 的 16 倍與 4 倍）。
- **種子基數與主掃描相同**：train_base 170000、eval_base 170500。種子只由 seed_idx 決定，與 n 的清單無關（`scripts/run_s2.py` 的 `seed, eseed = train_base + s, eval_base + s`），所以每一列與主掃描同一格（同配置、n＝3200、同 seed_idx）的 FM 列與 MIP 列用的是同一批示範與同一批評估任務，可以逐 seed 配對（主掃描裡 FM 與 MIP 的 `demo_sha`、`eval_seed`、`seed` 已核對逐格相同）。
- **runner**：tag `narm-frozen`（5b1642d），在釘住的 worktree `.claude/worktrees/narm-run` 執行；本機 RTX 5070 Ti、torch 2.14.1+cu130（與主掃描相同）。
- **輸出目錄**：`results/narm/capmatch_epoch/`（新目錄）。凍結分析 `scripts/analyze_narm.py` 只讀白名單內的目錄（main、c1、s1、s2），不含它，所以凍結分析不受影響。
- **呼叫檔**（`docs/narm/calls/`，第一行是 `#` 註解，寫明內容與預期列數；每檔一個呼叫、12 個 seed 一次跑）：

| 呼叫檔 | 呼叫（tag） | 配置（C0） | 列數 |
|---|---|---|---|
| `epoch_N1.txt` | `ep_N1` | 1x8,1x16,1x32 | 36 |
| `epoch_N2.txt` | `ep_N2` | 2x4,2x8,2x16 | 36 |
| `epoch_N4.txt` | `ep_N4` | 4x2,4x4,4x8 | 36 |
| `epoch_N8.txt` | `ep_N8` | 8x2,8x4 | 24 |

  - 與主掃描對應呼叫行（`main_N1.txt` 等）相比，只改了：`--tag`、`--out results/narm/capmatch_epoch`、`--methods MIP`、只留 `--method_cfg MIP:act_norm=minmax,width=512,steps=96000`、`--n_demos 3200`；seed 範圍 0–11（`--seeds 12 --seed_start 0`）。N4、N8 在主掃描裡按 seed 切成兩行，這裡合成一行，不改變任何一格的種子。
  - 四個檔展開後恰好涵蓋 C0 的 11 個配置 × 12 seeds，不重不漏（送出前已用 `scripts/narm_job_check.py plan` 展開核對：36、36、36、24 列，合計 132；測試 `test_call_files_match_the_design` 也核對）。
- **工作切分與預估**：4 個 gpujob（一個呼叫檔一個）。**一次只送一個，前一個結束後才送下一個**，讓其他 session 的 GPU 工作可以插進隊列。
  - 估計方法（用主掃描與附錄 3 各列內記錄的秒數，只讀 `secs`、`secs_train` 這些時間欄位，沒有讀任何成功率欄位）：
    1. 主掃描 MIP（寬 512、24,000 步）在 n＝3200 的 132 列，每列 `secs_train` 平均 **53.0 秒**（各配置 50–60 秒），不含訓練的部分（示範產生、評估、probe）每列 2–17 秒（配置越大越多）；每步約 2.2 毫秒。
    2. 附錄 3 的 MIP-L（寬 1024、48,000 步）在 n＝3200 的列，`secs_train` 平均約 **146 秒**，每步約 3.0 毫秒（寬度加倍使每步變慢，約 1.4 倍）。
    3. MIP-E 是寬 512、96,000 步：預估每列 ＝ 4 × 53 ＋ 不含訓練的部分 ＝ **200–249 秒**（各配置，最大是 (2,16) 的 249）。保守上限：假設每步時間和寬 1024 一樣，＝ 2 × 146 ＋ 不含訓練部分 ＝ **271–330 秒**。
    4. 工作用 2 個 worker 並行，所以一個呼叫的時間 ＝ 列數 × 每列秒數 ÷ 2。採用每列 **250 秒**當預估：N1、N2、N4（36 列）約 **4,500 秒（1.25 小時）**，N8（24 列）約 **3,000 秒（0.83 小時）**；以 330 秒當上限：5,940 秒（1.65 小時）與 3,960 秒（1.1 小時）。四個工作都遠小於排隊腳本的單一工作上限 5.75 小時（`CHAIN_RUN_CAP`＝20,700 秒）與預先授權的 6 小時。全部 132 列合計預估約 **4.6 小時**（上限 6.1 小時，分四個工作跑完，不是一個工作）。
  - 記憶體：**門檻 11 GB**。依據：使用者要求開跑門檻＝「工作實際用量＋3 GB」。整個工作（含 worker）的記憶體在附錄 3 的 c1_D16 與 c1_D32 實測：整個 systemd scope 的峰值 6,096 MiB 與 7,453 MiB（含可回收的檔案快取），匿名記憶體最大 4,990 與 6,439 MiB（`.scratch/capmatch_chain/chain.log` 的 finished 行）；附錄 3 的 C0 工作（N1–N8）當時沒有量。本實驗的工作量與附錄 3 的 C0 工作同類（n＝3200 的資料量最大，是那四個 n 中最吃記憶體的一個；模型寬度 512 比 1024 小），所以用實測峰值的上緣估計 **7.5 GB**，加 3 GB＝10.5，取整為 **11 GB**（`free -g` 的可用量是取整數）。注意：實測的是 D＝32、C1、寬 1024 的工作，每 15 秒取樣，可能漏掉短暫尖峰；本實驗最後一個工作（N8，8 個臂）沒有量過，跑到時要特別看 `chain.log` 的 finished 行。`MemoryMax=12G`、`MemorySwapMax=0` 不變，是硬上限。理由與前兩次相同：只影響工作什麼時候開跑，不改變任何一列的結果。
  - VRAM：預估每個工作自己的程序合計 ≤4 GB（同附錄 3）。屬於預先授權範圍（≤10 GB、單一工作 ≤6 小時）；若實測超過，停下來問。

## 2. 度量

由一支在讀取任何結果之前 commit 的腳本計算（`scripts/narm_epoch_describe.py` 與 `tests/test_narm_epoch_describe.py`；本附錄寫成時腳本與測試已寫好、通過，但沒有任何 MIP-E 結果存在）。定義從凍結的 `scripts/analyze_narm.py`（腳本直接 import 的：`C0_CONFIGS`、`CEIL`、`DELTA_THETA`、`NS`、`Levels`、`auc`、`block_of`、`clip01`、`finite`、`level_tables`、`theta_series`；`t_ci` 與 `BLOCKS` 經 `ci3/ci4`、`theta_block` 間接使用）、`scripts/narm_posthoc_describe.py`（`ci3`、`ci4`、`check_integrity`、`input_files`）與附錄 3 的 `scripts/narm_capmatch_describe.py`（`theta_block`、`check_pairing`、`check_call_content`、`load_main_slim`）import，不另寫一套。

通則：
- S＝12（seed_idx 0–11）；n 用 NS 的四個。成功率欄位一律是 `norm_success`（沒有 C1，不用 `norm_s_pair`）。成功率進 AUC 前先截到 [0,1]；AUC 為 `auc(NS, ·)`（四個 n 的梯形、log2 n 軸，權重 (1,2,2,1)/6，n＝3200 的點占 1/6）；每個量先逐 seed 算，再對 12 個值取平均與 95% t 區間（df＝11，widen＝1.0）。
- **AUC_MIP^E 逐 seed 的算法**：對每個 seed_idx s，AUC_MIP^E(s)＝`auc(NS, [clip01(主掃描 MIP 在 n＝50、200、800 的 norm_success), clip01(MIP-E 在 n＝3200 的 norm_success)])`。**G^E(s)＝AUC_FM(s)−AUC_MIP^E(s)**；G(s)＝AUC_FM(s)−AUC_MIP(s)（主掃描）。FM 與 MIP 的其餘列一律取主掃描既有的（`results/narm/main`）。

**M1 n＝3200 對 n＝800（11 個 C0 配置各一）**：
- 逐配置：主掃描 MIP 在 n＝800 與 n＝3200 的 12 seeds 平均 `norm_success`，MIP-E 在 n＝3200 的 12 seeds 平均（都不截斷，僅描述）。
- 逐 seed 差 MIP-E(3200)−MIP(800) 與 MIP-E(3200)−MIP(3200)（同 seed_idx 配對），各取平均與 95% t 區間。
- **計數**：「n＝3200 的 seed 平均低於 n＝800」的配置數，MIP-E 一個、主掃描 MIP 一個（11 個中的幾個；主掃描的 MIP 與附錄 3 的 MIP-L 都是 11／11）。嚴格小於，相等不算。

**M2b n＝3200 這一點本身的差距（11 個 C0 配置各一，與 11 配置平均）**：
- 逐 seed（成功率先截到 [0,1]，與 AUC 的輸入相同）：FM(3200)−MIP-E(3200)、FM(3200)−MIP(3200)（主掃描），以及兩者之差（前者減後者）；各取平均與 95% t 區間（df＝11）。11 配置平均：每個 seed 先對 11 個配置取平均，再取區間。
- **關係（恆等式）**：只換 n＝3200 一個點，所以逐 seed 的 G^E−G ＝ 該點差距的變化 ÷ 6（AUC 權重 1/6）；M2b 把這個變化直接顯示，讀者不必自己換算。M2b 是描述，不進任何登記判定。

**M2 G^E（11 個 C0 配置各一，與彙總）**：
- 逐配置：G^E、G、**G^E−G**（逐 seed，＝AUC_MIP−AUC_MIP^E），平均與 95% t 區間；同時報 AUC_FM、AUC_MIP、AUC_MIP^E 的平均與區間、上限 1−AUC_MIP^E；貼頂旗標沿用主掃描（FM 的列沒有變）。
- 彙總：G^E 的區間下界大於 0 的配置數；G^E 與 G 的平均值的最小與最大。
- **θ^E**：與登記的 θ 完全相同的公式（§7.1：每個 D 一個截距的固定 D 模型、權重 `lnN_weights`），把 G 換成 G^E：合併斜率 θ^E，以及三個區塊（D＝8、16、32）的 θ^E_D，各自的 95% t 區間；並列登記的 θ（主掃描）。
- **機械地套用登記的類別規則**（§7.2：δ_θ＝0.04 的四態；§7.3 B1：任兩區塊各自有方向而符號相反則整體為不能判定），得到「這份資料下規則會回傳的類別」。只套 §7.2 與 B1；B2（Q）、LOF、bootstrap 次要核對，以及 18 個刪除子集中除「去掉全部貼頂配置」以外的 17 個，不在本附錄範圍，不算。
- **去貼頂子集**：去掉全部貼頂配置（做法同登記的第 18 個刪除子集）後的 θ^E 與 95% t 區間。
- 貼頂旗標沿用主掃描。

## 3. 只能這樣寫

通則：
- 一律稱為「**事先寫定的敏感度分析（在主分析與附錄 3 的結果之後才決定做）**」。不寫成登記的主結果；不取代 B1 與 C3；論文的主判定仍以登記資料為準。
- 報數值與區間。M2 的類別只寫成「登記的規則套在這份資料上會回傳 X」，不寫成判定。
- **必須寫出（限制 1）**：本實驗的 MIP-E 與主掃描的 FM、MIP 使用同樣的種子與示範，FM 的列與 n＝50、200、800 的 MIP 列沒有重跑，所以這不是獨立的重複實驗；12 個 seed 的區間量的是 seed 間的變動，不是跨實驗的重複性。
- **必須寫出（限制 2）**：只改了 MIP 在 n＝3200 的一個點（它在 AUC 裡占 1/6，所以 G^E 對 G 的位移最多是該點差距變化的 1/6，另見 M2b）；n＝50、200、800 仍是 24,000 步，所以**不是每個 n 都固定 epoch**；n＝3200 的點用了 4 倍的訓練步數（計算量不同，也不是兩邊都調到最佳；lr 等其他超參數兩邊都沒有調）；**學習率餘弦排程隨總步數整段拉長（不是接續訓練），批次大小與 EMA 衰減不隨步數縮放**。
- **必須寫出（限制 3）**：這個實驗是看過主掃描結果與附錄 3 的結果之後才決定做的；同側示範（C1）沒有重跑，結論只涵蓋獨立示範。
- 稱呼：一律寫「n＝3200 的 MIP 以與 n＝800 相同的 epoch 數重訓（MIP-E）」；不寫沒有限定的「epoch-matched MIP」或「epoch 對齊的 MIP」。
- 不寫機制：不寫「因為欠擬合」「因為訓練不足」「因為 epoch」「因為 mode」「FM 不會協調」「MIP 學會協調」。`docs/canonical_numbers_narm.md`「不能寫」與 `docs/ANALYSIS_PLAN_narm.md` §10「不可以寫」全部照舊適用。
- 貼頂但書照舊：提到 D＝8 區塊、(1,16)、(2,8) 或任何貼頂旗標為真的配置時，同句或鄰句寫明「該處 G 被 1−AUC_MIP 封頂；G^E 被 1−AUC_MIP^E 封頂，不讀成 FM 優勢的變化」。
- 不因結果追加實驗（見第 5 節）。

句型範本（只有這些；{} 為填入的數字）：
- M1 計數：「事先寫定的敏感度分析（在主分析與附錄 3 的結果之後才決定做；12 seeds，其餘的 MIP 與 FM 取自主掃描，同樣的種子與示範）：MIP 在 n＝3200 改用 96,000 步（MIP-E）後，11 個配置中有 {m} 個，n＝3200 的成功率（seed 平均）低於 n＝800（主掃描的 MIP 與附錄 3 的 MIP-L 都是 11 個中的 11 個）。」只陳述計數與數值，不推原因。
- M1 逐配置：「事先寫定的敏感度分析：在配置 {配置}，MIP-E 在 n＝3200 的成功率為 {a}（主掃描的 MIP：n＝800 為 {b}，n＝3200 為 {c}）；MIP-E 減 MIP（n＝800）為 {x} [{lo},{hi}]。」
- G^E 是否仍為正：「事先寫定的敏感度分析：把主掃描 MIP 在 n＝3200 的點換成 MIP-E 後，G^E 在 11 個配置中有 {m} 個的 95% 區間下界大於 0；G^E 的範圍為 {min} 到 {max}（主掃描的 G 為 {min0} 到 {max0}）。」若有配置的區間含 0 或為負，逐一列出配置與數值。
- G^E 對 G：「事先寫定的敏感度分析：在配置 {配置}，G 由 {G} 變為 G^E＝{G^E} [{lo},{hi}]；G^E−G＝{x} [{lo},{hi}]（AUC_MIP＝{a}，AUC_MIP^E＝{b}）。」貼頂配置加貼頂但書。
- n＝3200 這一點本身：「事先寫定的敏感度分析：在配置 {配置}，n＝3200 的 FM 減 MIP-E 為 {a} [{lo},{hi}]，FM 減 MIP 為 {b} [{lo},{hi}]，差距的變化為 {x} [{lo},{hi}]（G^E−G 為其 1/6）。」貼頂配置加貼頂但書（差距被 1−MIP-E(3200) 封頂）。
- θ^E：「事先寫定的敏感度分析：把登記的 θ 公式中的 G 換成 G^E，θ^E＝{x} [{lo},{hi}]（登記的 θ̂＝{y} [{lo0},{hi0}]）。登記的規則套在這份資料上會回傳『{類別}』；三個區塊的 θ^E_D 為 {a}、{b}、{c}，{B1 觸發／未觸發}。去掉全部貼頂配置後 θ^E＝{z} [{lo},{hi}]。這不改變登記的判定（不能判定，B1）。」
- 每次引用本實驗的數字，同一段內附上限制 1、2、3 各一句話（同樣的種子與示範、FM 沒有重跑；只改 n＝3200 一個點、不是每個 n 都固定 epoch、計算量不同、學習率排程整段拉長而 EMA 衰減不縮放；看過主結果與附錄 3 之後才決定；只涵蓋獨立示範）。

## 4. 完整性

腳本先檢查，**任何一項不過就只輸出失敗清單（不輸出任何表、不輸出任何新算出的量），結束碼非 0，不做分析**：
- `results/narm/capmatch_epoch/` 下恰有四個呼叫檔列出的檔案（`ep_N1`、`ep_N2`、`ep_N4`、`ep_N8` 的 `.jsonl`），沒有未列入的項目（同 `load_results` 的白名單做法）；共 132 列。
- 每列 `git_sha` 以 `5b1642d` 開頭、`git_dirty` 為 False；`method`＝MIP、`width`＝512、`steps`＝96000、`act_norm`＝minmax、`lr`＝1e-3、`device`＝cuda、`torch_version`＝2.14.1+cu130、`coupling`＝C0、`n_demos`＝3200；`eval_eps`＝300、`T`＝60、`bar_half`＝0.16、`rho_train`＝`rho_eval`＝0.017、`n_chunks`＝192,000。
- 每個配置恰有 seed_idx 0–11 共 12 列：沒有缺格、重複格或多餘格；缺列時錯誤訊息寫出缺幾格。
- `norm_success` 是有限數值。
- **示範與評估任務的配對**：每一列的 `demo_sha`（示範指紋）、`eval_seed`、`seed`、`demo_seed` 都要與主掃描同一格同一 seed_idx 的 **MIP 列與 FM 列**相同（`results/narm/main`）。
- 每個檔案的列要落在它自己的呼叫要求的格內，每個呼叫要求的格都要在它自己的檔案裡（檔案對調、列放錯檔都會被擋）。
- 主掃描側也重做 `posthoc_describe` 的完整性檢查（main 1056 列、c1 384 列、git_sha、格子齊全）。
- 另外在呼叫跑完後，`docs/narm/narm_capmatch_job.sh` 以 `scripts/narm_job_check.py check` 逐列核對（列數、設定欄位、種子映射、argv、git_sha、torch_version），再由 `docs/narm/capmatch_pair_check.py` 做一次配對檢查（不印任何結果欄位）；分析腳本再做一次。

## 5. 不做的事

- 不重跑 FM；不重跑 n＝50、200、800 的 MIP；不跑同側示範（C1）；不調 MIP 的其他超參數（lr、width、batch、act_norm 等）。
- 不做「每個 n 都固定 epoch」的重跑，也不做 n＝3200 以外的步數變化；也不做更大的寬度或步數、FM 更大。要加跑，須另寫附錄。
- 不新增本附錄第 2 節沒有列的量：不做附錄 3 的 M3（Δ_C、同側對獨立）與 M5（`step_1to2`、`slope_ge2`）；不做 MIP-E 對 MIP-L 的比較；不做 G^E 或 G^E−G 的 11 配置合併平均（M2b 的 11 配置平均只限 n＝3200 這一點的差距）；不做其他刪除子集、B2、LOF、bootstrap；不看訓練損失曲線、probe、MMD、extra_eval 等其他欄位；不做任何機制分析。
- 結果出來之前不看任何成功率：執行腳本不印成功率，runner 的 stdout 丟掉；分析腳本在讀任何結果之前就已 commit。
- 不因結果追加實驗；不用本實驗的結果回頭改任何登記條文、規則或已發布的判定。
- 在第一個工作開始執行之後，本附錄不再新增任何量。

## 6. 執行與紀錄

- 執行腳本：**`docs/narm/narm_capmatch_job.sh` 原樣使用，沒有修改**（附錄 3 的同一支，保留它全部的防護）。它的 tag／out 配對規則是「`--out` 在 `results/narm/capmatch*` 之下需要 `--git-tag` 以 `narm-frozen` 開頭」，`results/narm/capmatch_epoch` 剛好符合；配對檢查（`docs/narm/capmatch_pair_check.py`）只依格子（配置、n、seed_idx）找主掃描的 MIP 列，不依目錄名稱，所以 n＝3200 的列可直接用。這裡的 `capmatch` 只是目錄名稱的前綴。
- 排隊腳本：**`docs/narm/narm_epoch_chain.sh`，由 `docs/narm/narm_capmatch_chain.sh`（最後一次 commit da0130e）複製而來**。差異只有五項（檔頭註解也寫了）：(1) 呼叫檔是 `docs/narm/calls/epoch_NAME.txt`；(2) 預設清單 `N1:4500 N2:4500 N4:4500 N8:3000`；(3) 預設 log 目錄 `.scratch/epoch_chain`；(4) 預設門檻 `CHAIN_MIN_AVAIL_GB` 為 11（原為 16）；(5) 註解。其餘（一次只送一個、在隊列外等記憶體、可用記憶體連續兩次輪詢低於讓路界線時停掉工作、續跑、結束碼、cgroup 記憶體 log）一字不改。runner 與 worktree 內任何檔案都沒有動。
- 結束碼（工作）：0 全部完成｜2 前置檢查或用法錯誤｜41 列檢查或配對檢查失敗｜44 watchdog｜75 可用記憶體不足｜76 wall cap｜77 runner 非 0 結束（137＝被記憶體上限殺掉）｜143 收到 TERM／INT。除 0 以外，runner 都能續跑，重新送同一個工作即可。
- 預估秒數（每個呼叫，EST，給 watchdog 用）：N1、N2、N4 為 **4500**（36 列）；N8 為 **3000**（24 列）（算法見第 1 節）。`NARM_WD_FACTOR=1`：連續 max(EST, 600) 秒沒有新列就停（正常時約每 125 秒出一列；每個檔只有一個呼叫，wall cap 不會啟動第二個呼叫）。
- 排隊與門檻的命令（從專案根目錄執行；讓路設定照附錄 3 的 c1_D16／c1_D32：可用記憶體連續兩次輪詢〔間隔 15 秒〕低於 2 GB 就停掉工作、在隊列外等記憶體回到門檻後續跑）：
  `CHAIN_MIN_AVAIL_GB=11 CHAIN_YIELD_GB=2 CHAIN_POLL=15 CHAIN_MEM_TRIES=30 CHAIN_MEM_SLEEP=600 CHAIN_PREMEM_MAX=259200 bash docs/narm/narm_epoch_chain.sh`
  每個工作的實際命令（`--dry-run` 印出，不送出任何東西）：
  `gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 env NARM_MIN_AVAIL_GB=11 NARM_MEM_WAIT_MIN=2 NARM_WD_FACTOR=1 bash docs/narm/narm_capmatch_job.sh docs/narm/calls/epoch_N1.txt 4500 --git-tag narm-frozen`；其餘三個只換呼叫檔與 EST：`epoch_N2.txt 4500`、`epoch_N4.txt 4500`、`epoch_N8.txt 3000`。
  排隊腳本在每次送出前於隊列外等可用記憶體 ≥ 11 GB，並把每個工作實際的 scope 記憶體峰值與匿名記憶體最大寫進 `.scratch/epoch_chain/chain.log` 的 finished 行；跑完後若實測峰值加 3 GB 比 11 GB 高，在本節補一行，不改已跑完的工作。
- 跑完後補記（2026-12-07，依上一條）：四個工作實測 scope 峰值 N1 8,356 MiB、N2 7,270、N4 6,618、N8 7,431 MiB（匿名記憶體最大 6,156／6,011／5,388／5,696 MiB），四個都 rc＝0、沒有被讓路機制停掉、執行中可用記憶體最低 10 GB。N1 的峰值加 3 GB 約 11.2 GB，略高於門檻 11 GB；之後同類工作的門檻用 12 GB。已跑完的工作不改。
- 送出前：commit 本附錄、四個呼叫檔、`docs/narm/narm_epoch_chain.sh`、`scripts/narm_epoch_describe.py`、`tests/test_narm_epoch_describe.py`，以及 `docs/experiments.tsv` 的 4 行登記（每個呼叫一個結果檔，date 欄在送出後補；`rows` 欄寫「36（預期）」等，跑完後改成實際列數）。送出前再確認釘住的 worktree 的 HEAD 是 `narm-frozen`（5b1642d）且其 `results/narm/capmatch_epoch/` 還不存在。
- 跑完：把 worktree 的 `results/narm/capmatch_epoch/` 複製到主工作樹同名目錄（與主掃描、附錄 3 的做法相同），逐檔 sha256 與 worktree 核對後再分析；分析指令 `.venv/bin/python scripts/narm_epoch_describe.py`。
- 分析輸出放 `results/narm/epoch_describe/`（不在凍結分析白名單內），帶 provenance（git sha、dirty 旗標、argv）與每個輸入檔的路徑、列數、sha256。
