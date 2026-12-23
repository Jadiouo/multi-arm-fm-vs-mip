# narm 事後描述附錄 1

- 寫於 2026-11-19，在執行 `scripts/narm_posthoc_describe.py` 之前 commit。
- 依據：`docs/canonical_numbers_narm.md`「沒有收進本表的東西」一節：事後拆解要進論文，先寫成 commit 過的腳本並登記。本附錄不修改 `docs/ANALYSIS_PLAN_narm.md` 任何條文。
- 使用者在 2026-11-19 決定要補這份描述。起因是：凍結分析只回報 G 對 ln N 的線性斜率與同側對獨立的 Δ_C；把資料畫成圖之後，讀者會問兩件凍結分析答不了的事：
  1. 逐配置的 G 有多不確定？G 隨臂數 N 的形狀是不是「一臂到兩臂上升、兩臂以上下降」？
  2. Δ_C 為負，是 FM 變差還是 MIP 變好？
- **全部是事後描述（post hoc）**：這些量是看過部分結果之後才定義的，不是登記結果，不產生任何類別或判定，不改變 B1（不能判定）與 C3 的登記判定。

## 0. 已經看過／還沒看過

已經看過：
- 凍結報告（`results/narm/narm_report.md`）印出的全部內容，包括：C 節 11 個配置的 G 平均值與各方法的 AUC 平均值；D 節 θ̂ 與三個區塊斜率的 t 區間；G 節 Δ_C 兩個版本的 t 區間。
- 由 11 個 G 平均值算出的、拿掉 N=1 後各區塊斜率的點估計（−0.1166、−0.0283、−0.0374，2026-11-19 用 `narm_summary.json` 算的，沒有區間），以及「三個區塊都在 N=2 最高」這個形狀。第 2 節 B 的量就是看了這個形狀之後才定義的。
- 補充材料中 (4,4) 配置、4 個 seed、n＝200 與 800 在兩種示範下的 per-arm 成功率。
- 閉門審查 r1 在 scratchpad 算過、記在 `docs/canonical_numbers_narm.md`「沒有收進本表的東西」的兩方法 s̃_pair 水準範圍（FM 0.83–0.94 → 0.90–0.98；MIP 0.50–0.55 → 0.83–0.91）。所以「同側示範下主要是 MIP 的水準上升」這個方向在定義第 2 節 C 之前就已經知道。

還沒看過：
- 第 2 節各個新量本身的逐 seed 區間（逐配置 G 與 AUC 的區間、N=1→N=2 差的區間、N≥2 斜率的區間、各方法在兩種示範下的水準與差的區間）。
- arm 版 12 個 seed 的各方法水準在兩種示範下的值（只看過上面 (4,4) 的 4-seed 值）。

所以第 2 節的 A 到 C 全是看過上面那些之後才定義的，方向大多已經知道，這份描述能新增的只有不確定性的大小；本附錄與腳本在執行前 commit，腳本只讀既有結果。

協定上的一點說明：測試檔（`tests/test_narm_posthoc_describe.py`）在 commit 之前就對真實資料呼叫過計算函式，用來比對已登記的數字（G、θ、Δ_C）；新量的值沒有被印出，也沒有人看過。

## 1. 資料

- 只讀既有結果：`results/narm/main/*.jsonl`（1056 列）與 `results/narm/c1/*.jsonl`（384 列），runner commit 5b1642d。
- 不跑任何新訓練。不使用 s1、s2、tierb 的任何列（`load_results` 會讀入 s1、s2 目錄，腳本立即丟棄，不進任何量）。
- 輸出：`results/narm/posthoc/posthoc_describe.md` 與同名 `.json`，兩者都帶 provenance（git sha、dirty 旗標、argv）。這個目錄不在分析白名單內，`analyze_narm.py` 不讀它。
- 定義全部從凍結的 `scripts/analyze_narm.py` import（`load_results`、`Levels`、`g_series`、`level_tables`、`auc`、`clip01`、`t_ci`、`lnN_weights`、`theta_series`、`NS`、`METHODS`、`BLOCKS`、`CEIL`、`C0_CONFIGS`、`C1_CONFIGS`），不另寫一套。

## 2. 度量

通則：
- S＝12 個 seed（seed_idx 0–11）；n 用 NS 的四個（50、200、800、3200）。
- 成功率進 AUC 前先截到 [0,1]（`clip01`，同凍結分析）；AUC 為 `auc(NS, ·)`（四 n 的梯形、log2 n 軸）；G＝AUC_FM−AUC_MIP，逐 seed 用 `g_series`。
- 每個量都先逐 seed 算，再對 12 個逐 seed 值取平均與 95% t 區間（`t_ci`，widen＝1.0，df＝11）。se＝逐 seed 值的標準差除以 √12。
- 沒有任何 p 值、檢定、類別或判語。

**A. 逐配置（JSON 鍵 `per_config`）**：11 個獨立示範配置（`C0_CONFIGS`），family "main"、欄位 `norm_success`。每個配置輸出：
- `G`：逐 seed 的 G → mean、lo、hi、se。
- `auc_fm`、`auc_mip`：逐 seed 的各方法 AUC → mean、lo、hi、se。
- `ceil`：是否貼頂。定義同凍結腳本：FM 的四個 n 的（seed 平均、截斷後）成功率再平均 ≥ CEIL（0.95）；用 `level_tables` 的 `fm4`。

**B. 逐區塊的形狀（JSON 鍵 `shape`，D ∈ {8,16,32}，另有 `pooled`）**：每個量都先逐 seed 算，再取區間。
- `step_1to2`：G(N=2 的配置) − G(N=1 的配置)；各區塊配置為 (1,D) 與 (2,D/2)。
- `slope_ge2`：只用該區塊 N≥2 的配置，G 對 ln N 的 OLS 斜率；用 `lnN_weights` 的權重（經 `theta_series`）。D=8 只有 N=2、4 兩點，斜率＝(G4−G2)/ln 2；D=16、32 有 N=2、4、8 三點。
- `step_1to2_fm`、`step_1to2_mip`：同樣的 N=1→N=2 差，分別用 AUC_FM 與 AUC_MIP 算。
- `ceil_note`：該區塊貼頂的配置清單。
- `pooled`：
  - `step_1to2`：三個區塊的逐 seed `step_1to2` 的平均。
  - `slope_ge2`：對 8 個 N≥2 的配置，擬合「每個 D 一個截距、共同斜率」的固定 D 模型的逐 seed 斜率；權重用與凍結分析 θ 相同的 `lnN_weights`／`theta_series`，只是配置集合不同。
  - 沒有合併版的 `step_1to2_fm`、`step_1to2_mip`。

**C. 同側對獨立的分解（JSON 鍵 `coupling`）**：4 個成對配置（`C1_CONFIGS`：(2,8)、(4,4)、(2,16)、(4,8)）；獨立示範取 family "main"，同側示範取 family "c1"，兩者 seed_idx 相同，是成對的。對 `arm`（欄位 `norm_success`）與 `pair`（欄位 `norm_s_pair`）各做一次：
- 每個方法 m：
  - `auc_c0`、`auc_c1`：逐 seed 先對 4 個配置取平均 → mean、lo、hi。
  - `diff`＝auc_c1 − auc_c0 的逐 seed 值 → mean、lo、hi、se。
  - `per_config`：4 個配置各自的 auc_c0、auc_c1、diff（mean、lo、hi）。
- `delta_c_check`＝diff_FM − diff_MIP 的逐 seed 平均。它在代數上等於已登記的 Δ_C，用來檢查腳本；測試要求它與 `narm_summary.json` 的 `R.c.pair.d`、`R.c.arm.d` 相差 <1e-9。
- `note_pair`（固定文字）：同側示範下 adjacent-pair success 多一個「兩臂同側通過」的條件，獨立示範下沒有，所以 pair 版的水準在兩種示範之間不是同一把尺；arm 版沒有側別條件。

## 3. 只能這樣寫

通則：
- 每一句都要帶「post hoc」或「事後描述」，並寫明不是登記結果。
- 只陳述數值與區間；不用 equivalent、directional、undetermined 這些類別詞，不用 significant。
- 不因這些量改變 B1（不能判定）與 C3 的登記判定，也不寫成「其實有方向」。
- 不寫機制：不寫「因為容量」「因為 mode」「FM 不會協調」「MIP 學會協調」。`docs/canonical_numbers_narm.md`「不能寫」清單全部照舊適用（含 `docs/ANALYSIS_PLAN_narm.md` §10 的「不可以寫」）。

貼頂但書：
- 提到 D=8 區塊、或 (1,16)、(2,8) 時，必須同句或鄰句寫明貼頂但書：那裡 G 被 1−AUC_MIP 封頂，不讀成 FM 優勢的變化。
- 以腳本的 `ceil` 旗標為準，旗標為真的配置都適用同樣的但書。

C 的專屬規則：
- C 的每一句都要帶「在同側規則下」。
- pair 版的每一句都要帶「兩種示範下不是同一把尺」的註記。
- 若同側示範下 FM 的水準接近 1，必須寫出來。
- 允許指出「差」是 FM 還是 MIP 的 AUC 在兩種示範間移動較多，但只陳述數值，不推原因。

句型（只有這些）：
- A：「事後描述（未登記，12 seeds）：在配置 {配置}，G＝{x} [{lo},{hi}]，AUC_FM＝{y}，AUC_MIP＝{z}。」貼頂配置加：「該配置貼頂，G 被 1−AUC_MIP 封頂，不讀成 FM 優勢的變化。」
- B：「事後描述（未登記）：在 D＝{D} 區塊，N=1 到 N=2 的 G 差為 {x} [{lo},{hi}]；其中 AUC_FM 的差為 {y}，AUC_MIP 的差為 {z}。」D=8 或含貼頂配置時加上貼頂但書。
- B：「事後描述（未登記）：只用 N≥2 的配置，G 對 ln N 的斜率為 {x} [{lo},{hi}]（{區塊或合併}）。」D=8 須註明只有兩點。
- C：「事後描述（未登記）：在同側規則下，{arm 或 pair} 版的 AUC，FM 由獨立示範的 {a} 變為同側示範的 {b}，MIP 由 {c} 變為 {d}；差（同側減獨立）分別為 {e}、{f}。」pair 版加：「兩種示範下不是同一把尺。」
- B（合併版）：「事後描述（未登記）：三個區塊平均，N=1 到 N=2 的 G 差為 {x} [{lo},{hi}]。」因為平均裡含貼頂區塊，必須帶貼頂但書。
- `delta_c_check` 不寫進論文；它只是腳本的自我檢查。論文裡 Δ_C 一律引用已登記的 R10、R11。

## 4. 完整性

腳本先檢查，任何一項不過就只輸出失敗清單（不輸出任何表、不輸出任何新算出的量），結束碼非 0：
- main 家族恰 1056 列；c1 家族恰 384 列。
- 用到的每一列 `git_sha` 以 `5b1642d` 開頭，且 `git_dirty` 為 False（缺欄位視為不過）。
- 每個（方法, 配置, n）恰有 seed_idx 0–11 共 12 列：沒有缺格、重複格或多餘格（多一個 seed 也算多餘）。
- 用到的欄位都是有限數值：main、c1 的 `norm_success`；c1 與 main 中四個成對配置的 `norm_s_pair`。
- results 目錄裡 main、c1 下沒有未列入清單的檔案（同 `load_results` 的白名單）。

驗證（測試 `tests/test_narm_posthoc_describe.py`）：
- 真實資料：腳本的 11 個 G、AUC_FM、AUC_MIP 平均值與 `narm_summary.json` 的 `levels` 相差 <1e-9；貼頂配置集合與 `R.ceil.flagged` 相同；斜率函式對各區塊全部配置（含 N=1）與對全部 11 配置的平均，等於 `R.main.blocks.<D>.theta` 與 `R.main.theta`（<1e-9）；`delta_c_check` 等於 `R.c.*.d`。
- 合成資料：N=1→N=2 差、斜率（含 D=8 兩點）、t 區間、成對分解的手算比對；缺一列、多一個 seed、`git_dirty`、sha 不對、欄位為 NaN 各自都使腳本不輸出表、結束碼非 0。
- 輸出的 md 不含任何判語詞（顯著、有方向、等價、equivalent、directional、undetermined、significant）。

執行：在乾淨工作樹上跑 `python scripts/narm_posthoc_describe.py`；輸出的 md 與 json 加上腳本 commit 的 sha 後，才能把數字寫進論文，並依 `docs/canonical_numbers_narm.md` 與 experiments.tsv 的慣例登記。

## 5. 澄清（2026-11-19，執行之後寫的，不改任何量的定義）

第 3 節寫「每一句都要帶 post hoc 或事後描述」。在論文裡的做法是：
- 事後描述集中放在兩個地方：標題含「Post hoc description」的獨立小節（Results 的 C 小節），以及補充材料 G 節。兩處的第一句都聲明「本節全部是事後描述、不是登記結果」，節內的句子不再逐句重複這個標記。
- 這兩處以外提到這些量的句子（摘要、引言、討論、結論、圖說、表說明），每一句各自帶「post hoc」。
- 貼頂但書、「在同側規則下」、pair 版「不是同一把尺」這三條不放寬，照第 3 節逐句處理。

這是呈現方式的澄清，是在看過腳本輸出之後寫的；它不改變任何量的定義，也不改變哪些話可以說。
