# Tier B 預登記附錄 3：寬度與步數對齊的 MIP（width-and-steps-matched MIP）

- 說明：檔名、目錄名 `capmatch` 與 tag `cm_*` 只是識別字（沿用最初的草稿名稱），不代表「容量對齊」；這個實驗的內容是 MIP 的寬度與訓練步數與 FM 對齊。

- 寫於 2026-11-19，在送出任何工作之前 commit。
- 依據：使用者 2026-11-19 決定；格式沿用 `docs/ANALYSIS_PLAN_narm.md` §8.7 的預登記附錄。§8.7 原本列的 Tier B 項目不含這個實驗。本附錄不修改該文件任何條文。
- 使用者在 2026-11-19 決定補這個實驗。起因：主掃描裡 FM 用寬 1024、48,000 步，MIP 用寬 512、24,000 步（各自的調參結果，§16）；MIP 在 11 個配置都是示範越多成功率越低；容量檢查（S1）顯示 MIP 步數加倍在某些配置上升很多。所以 G（FM 相對 MIP 的優勢）有一部分可能來自對照組設定較小。這個實驗讓 MIP 用和 FM 一樣的寬度與步數，重跑主掃描的格子；FM 不重跑，與主掃描既有的 FM 列配對。
- **這是事先寫定的敏感度分析（在主分析之後才決定做）。它不取代、也不改變已登記的主判定（B1：不能判定）與 C3。論文的主判定仍以登記資料為準。**
- 全部是探索性，不進任何登記判定。

## 0. 已經看過／還沒看過

已經看過：
- 凍結報告（`results/narm/narm_report.md`）的全部內容，包括 11 個配置的 G 與各方法 AUC 的平均值、θ 與三個區塊斜率的區間、Δ_C 兩個版本的區間、S1 的逐格變化。
- 容量檢查（S1，MIP，(2,16)、(4,4)、(4,8)、(8,4) 四個配置、n∈{200,800}、4 seeds）下「寬度加倍（1024／24,000）」與「步數加倍（512／48,000）」各自的變化。例如 (8,4) 步數加倍，n＝200 為 +0.0785、n＝800 為 +0.1466（s̃_arm）。**兩者同時加倍（1024／48,000）沒有被量過。**
- 調參紀錄（§16）：MIP 的 minmax／寬 1024／48,000 步這一級（minmax-L），在調參格 (2,4)、(4,4)、(2,16)、(8,4) × n∈{200,1600} × 3 seeds 的平均驗證成功率是 0.7361，比被選中的中間級（minmax-M）高 0.0251，SE 0.0421，所以依 one-SE 規則取了 M。
- 事後描述（`results/narm/posthoc/posthoc_describe.md`）：逐配置 G 與 AUC 的區間、N=1→N=2 的差、N≥2 的斜率、同側對獨立的分解。
- MIP 在 11 個配置都是 n＝3200 的成功率低於 n＝800（主掃描）。
- 調參資料（`results/narm/tune`，train_base 160000，與主掃描的種子不重疊；調參格 (2,4)、(4,4)、(2,16)、(8,4)、3 個 seed、MIP、minmax）：寬 1024／48,000 步（MIP-L）對寬 512／24,000 步（MIP-M）的平均成功率，在 n＝200 為 0.7905 對 0.7391（差約 +0.051），在 n＝1600 為 0.6816 對 0.6829（差約 −0.001）。所以事前可以預期增益集中在小 n，「n＝3200 低於 n＝800」的現象不一定會消失。

所以：「MIP 變大之後水準上升」這個方向，在定義本實驗之前大致已知；本實驗能新增的是兩者同時加倍的大小與不確定性，以及 G 的形狀（θ、Δ_C、步驟與斜率）是否隨之改變。

還沒看過：
- MIP 在「寬 1024、48,000 步」下，於主掃描的格子與種子上的**任何結果**（成功率、AUC、任何衍生量）。

## 1. 格

- **方法只有 MIP**，設定 `act_norm=minmax,width=1024,steps=48000`（簡稱 MIP-L）。
  - 這是調參網格的最大一級，也是 MIP 調參得分最高的候選（c*）；寬度與步數和 FM 的選定設定（zscore／1024／48,000）相同。
  - 其餘參數與主掃描的呼叫行逐字相同：lr 1e-3、eval_eps 300、T 60、bar_half 0.16、ρ_train＝ρ_eval＝0.017、extra_eval、mmd、device cuda、workers 2。
- **獨立示範（C0）**：11 個配置 × n∈{50,200,800,3200} × seed_idx 0–11＝528 列。
  - 配置：(1,8)、(1,16)、(1,32)、(2,4)、(2,8)、(2,16)、(4,2)、(4,4)、(4,8)、(8,2)、(8,4)。
- **同側示範（C1）**：(2,8)、(4,4)、(2,16)、(4,8) × 4 個 n × 12 seeds＝192 列。
- 合計 **720 列**。
- **種子基數與主掃描相同**：train_base 170000、eval_base 170500。所以每一列與主掃描同一格（同配置、同示範類型、同 n、同 seed_idx）的 FM 列與 MIP 列用的是同一批示範與同一批評估任務，可以逐 seed 配對（主掃描裡 FM 與 MIP 的 `demo_sha`、`eval_seed`、`seed` 已核對逐格相同，720 格全部）。
- **runner**：tag `narm-frozen`（5b1642d），在釘住的 worktree `.claude/worktrees/narm-run` 執行；本機 RTX 5070 Ti、torch 2.14.1+cu130（與主掃描相同，避免裝置差異混進比較）。
- **輸出目錄**：`results/narm/capmatch/`（新目錄）。凍結分析 `scripts/analyze_narm.py` 只讀白名單內的目錄（main、c1、s1、s2），不含它，所以凍結分析不受影響。
- **呼叫檔**（`docs/narm/calls/`，第一行是 `#` 註解，寫明內容與預期列數）：

| 呼叫檔 | 呼叫（tag） | 配置 | 列數 |
|---|---|---|---|
| `capmatch_N1.txt` | `cm_N1_s0`、`cm_N1_s6`（各 6 seeds） | C0：1x8,1x16,1x32 | 72＋72 |
| `capmatch_N2.txt` | `cm_N2_s0`、`cm_N2_s6` | C0：2x4,2x8,2x16 | 72＋72 |
| `capmatch_N4.txt` | `cm_N4_s0`、`cm_N4_s6` | C0：4x2,4x4,4x8 | 72＋72 |
| `capmatch_N8.txt` | `cm_N8_s0`、`cm_N8_s6` | C0：8x2,8x4 | 48＋48 |
| `capmatch_c1_D16.txt` | `cm_c1_D16`（12 seeds） | C1：2x8,4x4 | 96 |
| `capmatch_c1_D32.txt` | `cm_c1_D32`（12 seeds） | C1：2x16,4x8 | 96 |

  - 與主掃描對應呼叫行相比，只改了：`--tag`、`--out results/narm/capmatch`、`--methods MIP`、只留 `--method_cfg MIP:act_norm=minmax,width=1024,steps=48000`；N1、N2 另按 seed 切成 0–5 與 6–11 兩行（N4、N8 沿用主掃描的切法）。種子映射以 seed_idx 為準，切法不改變任何一格的種子。
  - 六個檔展開後恰好涵蓋 C0 的 528 格與 C1 的 192 格，不重不漏，且與主掃描 MIP 列的格子集合相同（送出前以程式展開核對，結果在 PROGRESS 紀錄）。
- **工作切分與預估**：6 個 gpujob（一個呼叫檔一個）。**一次只送一個，前一個結束後才送下一個**，讓其他 session 的 GPU 工作可以插進隊列。
  - 實測依據：調參時 MIP 在寬 1024／48,000 步、2 個 worker 下，每列平均約 **143.7 秒**（`results/narm/tune`，MIP 寬 1024／48,000 的 48 列〔minmax 與 zscore 各 24 列〕，列內 `secs` 的平均，已重算確認）。據此估 720 列約 **14.4 小時**（720 × 143.7 ÷ 2）；每個工作約 2.9 小時（144 列：N1、N2、N4）或 1.9 小時（96 列：N8、c1_D16、c1_D32）。
  - 保留原本較保守的推估（約 190 秒／列，由主掃描與容量檢查的秒數外推，約 19 小時；N1、N2、N4 各約 3.8 小時，N8、c1 各約 2.5 小時）當**上限**。
  - 記憶體：單一程序 RSS 峰值約 5.1 GiB（主掃描實測；`/usr/bin/time -v` 量的是最大單一程序）。2 個 worker 加主程序，整個工作估約 10–11 GiB，**整個工作的總量沒有實測過**；`MemoryMax=12G`。開跑前的可用記憶體門檻設成 **16 GB**（主掃描用 8 GB；提高是因為整個工作會用掉約 10 GiB），不足時最多等 30 分鐘，仍不足就不開跑、結束碼 75。
  - VRAM：預估每個工作自己的程序合計 ≤4 GB。腳本記錄到的是整張卡的讀數（含顯示與其他程序），判讀時要扣掉別人的用量。
  - 屬於預先授權範圍（≤10 GB、單一工作 ≤6 小時）；若實測超過，停下來問（腳本有記錄單一程序 RSS 與整張卡的 VRAM 峰值）。

## 2. 度量

由一支在讀取任何結果之前 commit 的腳本計算（`scripts/narm_capmatch_describe.py` 與其測試；本附錄寫成時還沒有寫）。定義全部從凍結的 `scripts/analyze_narm.py` import（`load_results`、`clip01`、`auc`、`g_series`、`theta_series`、`lnN_weights`、`t_ci`、`classify3`、`NS`、`C0_CONFIGS`、`C1_CONFIGS`、`BLOCKS`、`CEIL`），不另寫一套。

通則：
- S＝12（seed_idx 0–11）；n 用 NS 的四個。成功率進 AUC 前先截到 [0,1]；AUC 為 `auc(NS, ·)`（四個 n 的梯形、log2 n 軸）；每個量先逐 seed 算，再對 12 個值取平均與 95% t 區間（df＝11，widen＝1.0，與凍結分析一致：S2 的 r＝0.771，在預期範圍內，沒有放寬）。
- **G^L 逐 seed 的算法**（FM 與 MIP-L 在不同目錄，不能直接呼叫 `load_results`／`g_series`，載入器另寫）：對每個 seed_idx s，G^L(s)＝`auc(NS, [clip01(FM 列在 n 的 norm_success) for n in NS]) − auc(NS, [clip01(MIP-L 列在 n 的 norm_success) for n in NS])`。FM 列取主掃描同配置、同示範類型、同 seed_idx 者；`auc`、`clip01`、`NS` 用凍結腳本的。pair 版同理，把 `norm_success` 換成 `norm_s_pair`。
- **FM 一律取主掃描既有的列**（C0 取 `results/narm/main`，C1 取 `results/narm/c1`）。MIP（原設定）也取主掃描既有的列，記為 MIP；新跑的記為 MIP-L。
- 成功率欄位：arm 版用 `norm_success`，pair 版用 `norm_s_pair`（只有 C1 有；C1 與 C0 都要有，同凍結分析 §8.1）。其餘（M1、M2、M4、M5）用 `norm_success`。

**M1 逐配置（11 個 C0 配置各一）**：
- G^L＝AUC_FM（主掃描）−AUC_MIP-L，逐 seed → 平均與 95% t 區間。
- MIP 的增益＝AUC_MIP-L−AUC_MIP（主掃描），逐 seed 配對 → 平均與 95% t 區間。
- 同時報 AUC_FM、AUC_MIP、AUC_MIP-L 的平均與區間；貼頂旗標沿用主掃描（FM 的列沒有變）。
- 彙總（2026-11-19 補登記，見第 7 節）：11 個配置的 MIP 增益逐 seed 先取平均，再對 12 個值取平均與 95% t 區間（JSON 鍵 `mip_gain_pooled`）。

**M2 斜率**：
- 與登記的 θ 完全相同的公式（§7.1：每個 D 一個截距的固定 D 模型、權重 `lnN_weights`），把 G 換成 G^L：合併斜率 θ^L，以及三個區塊（D＝8、16、32）的 θ^L_D，各自的 95% t 區間。
- **機械地套用登記的類別規則**（§7.2：δ_θ＝0.04 的四態；§7.3 B1：任兩區塊各自有方向而符號相反則整體為不能判定），得到「這份資料下規則會回傳的類別」。只套 §7.2 與 B1；B2（Q）、LOF、bootstrap 次要核對，以及 18 個刪除子集中除「去掉全部貼頂配置」以外的 17 個，不在本附錄範圍，不算。
- 貼頂旗標沿用主掃描。
- 另外報「去掉全部貼頂配置後的 θ^L 與 95% t 區間」（做法同登記的第 18 個刪除子集；貼頂旗標沿用主掃描）。其餘刪除子集、B2、LOF、bootstrap 仍不算。

**M3 同側對獨立**：
- Δ_C^L＝G^L_C1−G^L_C0，做法同登記的 Δ_C（§8.1）：4 個成對配置 (2,8)、(4,4)、(2,16)、(4,8)；G^L_C1＝AUC_FM（主掃描 c1）−AUC_MIP-L（本實驗 C1），G^L_C0＝AUC_FM（主掃描 main）−AUC_MIP-L（本實驗 C0）；逐 seed 取 4 個配置的平均後，對 12 個值取平均與 95% t 區間。pair 版與 arm 版各一個。
- 並機械地對照 ±0.10（pair，δ_C）與 ±0.06（arm，δ_C^arm）的帶，用 `classify3` 得到「規則會回傳的類別」。
- 另外報 AUC_MIP-L 在兩種示範間的差（同側減獨立；4 個成對配置，逐 seed 取平均），arm 版與 pair 版各一個、各附 95% t 區間，並與登記資料中 MIP 的對應差（同樣 arm 版與 pair 版、各附區間）並列（只描述）。

**M4 示範數趨勢**：
- MIP-L 在每個配置、每個 n 的 seed 平均成功率（`norm_success` 的 12 seeds 平均，不截斷，僅描述）。
- 「n＝3200 的 seed 平均低於 n＝800」的配置數（C0 的 11 個配置中的幾個；主掃描的 MIP 是 11 個裡 11 個）。

**M5 形狀**：
- 事後描述附錄 1（`docs/narm/posthoc_addendum_1.md` 第 2 節 B）定義的 `step_1to2`（N=2 配置減 N=1 配置的 G 差）與 `slope_ge2`（只用 N≥2 的配置，G 對 ln N 的斜率），逐區塊與合併，用 G^L 重算，各自的 95% t 區間。這些量的定義在本實驗之前就已寫定。

## 3. 只能這樣寫

通則：
- 一律稱為「**事先寫定的敏感度分析（在主分析之後才決定做）**」。不寫成登記的主結果；不取代 B1 與 C3；論文的主判定仍以登記資料為準。
- 報數值與區間。M2、M3 的類別只寫成「登記的規則套在這份資料上會回傳 X」，不寫成判定。
- **必須寫出（限制 1）**：本實驗的 MIP-L 與主掃描的 FM、MIP 使用同樣的種子與示範，FM 的列沒有重跑，所以這不是獨立的重複實驗；12 個 seed 的區間量的是 seed 間的變動，不是跨實驗的重複性。
- **必須寫出（限制 2）**：比較變成「寬度與步數相同」，但**不是「兩邊都調到最佳」**。FM 仍在網格的最大一級、沒有更大的（§16 的限制）；MIP-L 也只是網格最大一級；lr 等其他超參數兩邊都沒有調。寬度與步數相同，不是計算量相同：MIP 每個訓練步做兩次前向，FM 做一次。
- 不寫機制：不寫「因為容量」「因為 mode」「FM 不會協調」「MIP 學會協調」。`docs/canonical_numbers_narm.md`「不能寫」與 `docs/ANALYSIS_PLAN_narm.md` §10「不可以寫」全部照舊適用。
- 貼頂但書照舊：提到 D＝8 區塊、(1,16)、(2,8) 或任何貼頂旗標為真的配置時，同句或鄰句寫明「該處 G 被 1−AUC_MIP-L 封頂，不讀成 FM 優勢的變化」（上限以 MIP-L 重算）。
- 同側（M3）的每一句都帶「在同側規則下」；pair 版另帶「兩種示範下不是同一把尺」。同側示範下 FM 的 AUC（4 個成對配置平均）≥ `CEIL`（0.95）時，必須寫出來。
- 不因結果追加實驗（見第 5 節）。

句型範本（只有這些；{} 為填入的數字）：
- G^L 是否仍為正：「事先寫定的敏感度分析（在主分析之後才決定做；12 seeds，FM 與 MIP 的列取自主掃描，同樣的種子與示範）：MIP 改用寬 1024、48,000 步後，G^L 在 11 個配置中有 {m} 個的 95% 區間下界大於 0；G^L 的範圍為 {min} 到 {max}（主掃描的 G 為 {min0} 到 {max0}）。」若有配置的區間含 0 或為負，逐一列出配置與數值。
- MIP 的增益：「事先寫定的敏感度分析：在配置 {配置}，MIP-L 的 AUC 比主掃描的 MIP 高 {x} [{lo},{hi}]（AUC_MIP＝{a}，AUC_MIP-L＝{b}）；G 由 {G} 變為 G^L＝{G^L} [{lo},{hi}]。」貼頂配置加貼頂但書。
- θ^L：「事先寫定的敏感度分析：把登記的 θ 公式中的 G 換成 G^L，θ^L＝{x} [{lo},{hi}]（登記的 θ̂＝{y} [{lo0},{hi0}]）。登記的規則套在這份資料上會回傳『{類別}』；三個區塊的 θ^L_D 為 {a}、{b}、{c}，{B1 觸發／未觸發}。這不改變登記的判定（不能判定，B1）。」
- Δ_C^L：「事先寫定的敏感度分析：在同側規則下，Δ_C^L（{pair 或 arm} 版）＝{x} [{lo},{hi}]（登記的 Δ_C＝{y} [{lo0},{hi0}]）。登記的規則套在這份資料上會回傳『{類別}』。」pair 版加：「兩種示範下不是同一把尺。」不改變登記的 C3。
- M4 計數：「事先寫定的敏感度分析：MIP-L 在 11 個配置中有 {m} 個，n＝3200 的成功率低於 n＝800（主掃描的 MIP 是 11 個中的 11 個）。」只陳述計數與數值，不推原因。
- M5：「事先寫定的敏感度分析：在 D＝{D} 區塊，N=1 到 N=2 的 G^L 差為 {x} [{lo},{hi}]；只用 N≥2 的配置，G^L 對 ln N 的斜率為 {y} [{lo},{hi}]（D＝8 只有兩點）。」含貼頂配置者加貼頂但書。
- MIP 的平均增益：「事先寫定的敏感度分析：11 個配置平均，MIP-L 的 AUC 比主掃描的 MIP 高 {x} [{lo},{hi}]。」平均裡含貼頂配置與否不影響這個量（它只用 MIP 的列），但引用時仍附限制 1、2。
- 每次引用本實驗的數字，同一段內附上限制 1 與限制 2 的一句話（同樣的種子與示範、FM 沒有重跑；兩邊都不是調到最佳）。

## 4. 完整性

腳本先檢查，**任何一項不過就只輸出失敗清單（不輸出任何表、不輸出任何新算出的量），結束碼非 0，不做分析**：
- capmatch 家族恰 720 列：C0（來自 `cm_N*` 的檔）528 列、C1（`cm_c1_*`）192 列；`results/narm/capmatch/` 下沒有未列入呼叫檔的檔案（同 `load_results` 的白名單做法）。
- 每列 `git_sha` 以 `5b1642d` 開頭、`git_dirty` 為 False；`method`＝MIP、`width`＝1024、`steps`＝48000、`act_norm`＝minmax、`lr`＝1e-3、`device`＝cuda、`torch_version`＝2.14.1+cu130。
- 每個（配置, n）恰有 seed_idx 0–11 共 12 列：沒有缺格、重複格或多餘格。
- 用到的欄位（`norm_success`；C1 另有 `norm_s_pair`）都是有限數值。
- **示範與評估任務的配對**：每一列的 `demo_sha`（示範指紋）與 `eval_seed`（評估種子）都要與主掃描同一格同一 seed_idx 的 MIP 列相同（C0 對 `results/narm/main`，C1 對 `results/narm/c1`；順便核對 `seed`、`demo_seed`）。主掃描中同一格的 FM 與 MIP 列這兩欄逐格相同（720 格已核對），所以這等於核對與 FM 列同一批示範與評估。
- 主掃描側也重做 `posthoc_describe` 的完整性檢查（main 1056 列、c1 384 列、git_sha、格子齊全）。
- 另外在每個呼叫跑完後，`docs/narm/narm_capmatch_job.sh` 以 `scripts/narm_job_check.py check` 逐列核對（列數、設定欄位、種子映射、argv、git_sha、torch_version）。配對檢查在每個呼叫跑完後就由 `docs/narm/capmatch_pair_check.py` 先做一次（不印任何結果欄位），分析腳本再做一次。

## 5. 不做的事

- 不重跑 FM；不調 MIP 的其他超參數（lr、act_norm 等）。
- 結果出來之前不看任何成功率：執行腳本不印成功率，runner 的 stdout 丟掉。
- 不因結果加跑別的設定（例如更大的寬度或步數、FM 更大）。要加跑，須另寫附錄。
- 不用本實驗的結果回頭改任何登記條文、規則或已發布的判定。

## 6. 執行與紀錄

- 執行腳本：`docs/narm/narm_capmatch_job.sh`，由 `scripts/narm_job.sh`（`git log -1 --format=%h -- scripts/narm_job.sh` 為 fd38693，主掃描用的同一支）複製而來，保留它全部的防護：開跑前檢查（tag、HEAD、worktree 乾淨、torch 版本、呼叫檔可解析、可用記憶體）、等記憶體最多 30 分鐘、`/usr/bin/time -v` 記單一程序最大 RSS、整張卡的 GPU 記憶體取樣、「無新列」watchdog、收到 TERM／INT 殺整個 process group、wall cap、續跑、呼叫檔至少要有一個呼叫。**差異只有三項**（檔頭註解也寫了）：
  1. 位置與路徑：腳本放在 `docs/narm/`，自己 `cd` 到釘住的 worktree `.claude/worktrees/narm-run` 執行；專案根目錄由腳本位置推出，不寫死；runner、檢查腳本與 log 目錄（`<worktree>/.scratch/narm_logs/`）的預設值都指向 worktree；呼叫檔路徑在 `cd` 之前先轉成絕對路徑。
  2. out 目錄與 tag 的配對：新增 `results/narm/capmatch*` 需要 `--git-tag` 以 `narm-frozen` 開頭；其餘規則不動。
  3. 每個呼叫的列檢查通過之後（已完成而被略過的呼叫也一樣），再跑 `docs/narm/capmatch_pair_check.py`：比對新列與主掃描同一格 MIP 列的 `demo_sha`、`eval_seed`、`seed`、`demo_seed`，只印比對列數與不一致的格子和欄位名稱，不印任何成功率；失敗視同列檢查失敗（結束碼 41）。
- 結束碼：0 全部完成｜2 前置檢查或用法錯誤｜41 列檢查或配對檢查失敗｜44 watchdog（連續 max(3 × EST, 600) 秒沒有新列）｜75 可用記憶體不足（最多等 30 分鐘，未開跑）｜76 wall cap（預設 21000 秒；已過時間加預估會超過就不開始下一個呼叫）｜77 runner 非 0 結束（137＝被記憶體上限殺掉）｜143 收到 TERM／INT。除 0 以外，runner 都能續跑，重新送同一個工作即可。wall cap 只擋「已經慢到約 2 倍以上」的情形，不是 6 小時的保證。
- 預估秒數（每個呼叫，EST＝143.7 秒／列 × 列數 ÷ 2）：N1、N2、N4 為 **5173**（72 列）；N8 為 **3449**（48 列）；c1_D16、c1_D32 為 **6898**（96 列）。watchdog 的倍數由 `NARM_WD_FACTOR` 控制（腳本預設 3）；本實驗送出時設成 1，也就是連續 max(EST, 600) 秒沒有新列就停（分別是 5173、3449、6898 秒）。理由：正常時約每 72 秒出一列，1 倍已遠大於正常間隔；隊列只有一個位置，worker 卡死時用 3 倍會讓其他 session 的工作多等好幾個小時。
- 開跑前可用記憶體門檻由環境變數 `NARM_MIN_AVAIL_GB` 控制，送出時設成 16（腳本預設 8）。`gpujob` 的說明寫「沿用目前目錄、venv、環境變數」，但 `tsp` 是否把送出端的環境變數帶進工作沒有實測，不保險，所以用 `env NARM_MIN_AVAIL_GB=16 bash …` 的形式，變數在工作自己的命令列上（已實測 `systemd-run --user --scope … env VAR=… bash -c 'echo $VAR'` 會印出值）。
- 送出形式（每個呼叫檔一個 gpujob，**一次只送一個，前一個結束後才送下一個**；從專案根目錄執行）：
  `gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 env NARM_MIN_AVAIL_GB=16 NARM_WD_FACTOR=1 bash docs/narm/narm_capmatch_job.sh docs/narm/calls/capmatch_N1.txt 5173 --git-tag narm-frozen`
  其餘五個只換呼叫檔與 EST：`capmatch_N2.txt 5173`、`capmatch_N4.txt 5173`、`capmatch_N8.txt 3449`、`capmatch_c1_D16.txt 6898`、`capmatch_c1_D32.txt 6898`。
- 「一次只送一個」由 `docs/narm/narm_capmatch_chain.sh` 執行：它依序送出六個呼叫檔，前一個工作結束才送下一個；結束碼 75（記憶體不足）時等 30 分鐘再送同一個檔（最多 8 次）；76（wall cap）時重送續跑（最多 3 次）；任何一個工作連續執行超過 20700 秒（5.75 小時；預先授權的上限是單一工作 6 小時）就停掉它並重送續跑；其他非 0 結束碼一律停下來不再送。它不改隊列的同時執行上限，也不印任何結果。
- 送出前：commit 本附錄、六個呼叫檔、`docs/narm/narm_capmatch_job.sh`、`docs/narm/capmatch_pair_check.py`、`docs/narm/narm_capmatch_chain.sh`，以及 `docs/experiments.tsv` 的 10 行登記（每個呼叫一個結果檔，date 欄在送出後補）。`rows` 欄寫「（預期）」的登記列，跑完後改成實際列數。
- 跑完：把 worktree 的 `results/narm/capmatch/` 複製到主工作樹同名目錄（與主掃描的做法相同），逐檔 sha256 與 worktree 核對後再分析；分析腳本在讀任何結果之前先 commit。
- 分析輸出放 `results/narm/capmatch_describe/`（不在凍結分析白名單內），帶 provenance（git sha、dirty 旗標、argv）。

## 7. 補登記（2026-11-19，送出之後、任何工作開始執行之前）

- 分析腳本的審查（`docs/narm/review_capmatch_describe_r1.md`）指出腳本多算了一個本附錄沒列的量：11 個配置合併的 MIP 增益（`mip_gain_pooled`）。這是我在派工時要求寫的彙總，但當時沒有寫進附錄。
- 處理：不刪，改為在這裡補登記（第 2 節 M1 與第 3 節句型已同步加上）。補登記時的狀態：第一個工作 #238 仍在隊列裡排隊（state＝queued），釘住的 worktree 裡還沒有 `results/narm/capmatch/`，沒有任何新結果存在。
- 同一次審查另有兩點說明，不是新量：M3 並列的「FM 在兩種示範間的差」與 MIP-L 無關，它的定義與登記在 `docs/narm/posthoc_addendum_1.md` 第 2 節 C（即 R20、R21）；配對檢查除了比主掃描的 MIP 列，也直接比 FM 列。
- 在第一個工作開始執行之後，本附錄不再新增任何量。

## 8. 執行備註（2026-12-02，不新增任何量）

- 進度：N1、N2、N4、N8 四個工作在 11-30 23:25 到 12-01 12:30 之間跑完（#460、#473、#474、#475，都是 rc=0；8 個呼叫的列檢查與配對檢查都通過），C0 的 528 列齊了。寫這條備註時還沒有讀任何結果欄位。
- 排隊腳本從 12-01 12:30 起等記憶體要送 c1_D16，等滿 24 小時（期間可用記憶體最高 15 GB，門檻 16 GB）後以結束碼 90 停止，沒有送出任何工作。
- 排隊腳本的改動（只改 `docs/narm/narm_capmatch_chain.sh`；執行腳本、呼叫檔、分析腳本都沒動）：工作執行期間，可用記憶體連續兩次輪詢（間隔 60 秒）低於 4 GB 時，腳本停掉我們的工作，在隊列外等記憶體回到門檻後重送同一個檔續跑（每個檔最多 6 次，之後以結束碼 93 停止）。續跑走的是第 6 節已寫明的同一條路：執行腳本依已有的列補跑缺的列，列檢查與配對檢查照舊。另外在 log 記下送出當下與執行期間最低的可用記憶體，因為整個工作的記憶體總量一直沒有實測過。
- 重新啟動時只送剩下的兩個檔：`CHAIN_PREMEM_MAX=259200 bash docs/narm/narm_capmatch_chain.sh c1_D16:6898 c1_D32:6898`（等記憶體的上限由 24 小時改為 72 小時）。開跑前的可用記憶體門檻仍是 16 GB；之後若使用者決定調整門檻，在這裡補一行。
- 門檻與讓路只影響工作什麼時候跑、會不會被中斷後續跑，不改變任何一列的種子、示範或設定。
- 同日補記（使用者指示）：使用者說門檻設成「工作實際會用到的量再多 3 GB」就好，重點是不要讓記憶體爆掉。整個工作的用量沒有實測過（估 10–11 GB，`MemoryMax=12G` 是硬上限），所以：c1_D16 先用估計上緣 11＋3＝14 GB 當門檻；排隊腳本在它執行時讀它自己那個 systemd scope 的 cgroup（`memory.current`、`memory.peak`、`memory.stat` 的 anon），把峰值寫進 log；c1_D32 的門檻改用「實測峰值＋3 GB」。讓路的界線配合改為可用記憶體連續兩次輪詢（間隔 15 秒）低於 2 GB。兩個檔分兩次啟動：
  `CHAIN_MIN_AVAIL_GB=14 CHAIN_YIELD_GB=2 CHAIN_POLL=15 CHAIN_MEM_TRIES=30 CHAIN_MEM_SLEEP=600 CHAIN_PREMEM_MAX=259200 bash docs/narm/narm_capmatch_chain.sh c1_D16:6898`，c1_D32 同式，只換門檻數字。這些都只影響工作什麼時候跑。
- 12-03 補記：c1_D16（#504，12-02 21:56–12-03 00:08，rc=0，96/96 列，列檢查與配對檢查通過）的實測：整個 scope 的記憶體峰值 6096 MiB（含檔案快取），匿名記憶體最大 4990 MiB，單一程序 RSS 峰值 3.34 GB。D=32 的單一程序峰值在主掃描是 D=16 的 1.5 倍（4.71 對 3.14 GB），所以 c1_D32 的用量估為 6.1 × 1.5 ≈ 9 GB，門檻取 9＋3＝12 GB：`CHAIN_MIN_AVAIL_GB=12 CHAIN_YIELD_GB=2 CHAIN_POLL=15 CHAIN_MEM_TRIES=30 CHAIN_MEM_SLEEP=600 CHAIN_PREMEM_MAX=259200 bash docs/narm/narm_capmatch_chain.sh c1_D32:6898`。
