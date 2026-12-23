# narm 探索性事後描述附錄 5：MIP 為什麼示範越多、訓練越久反而變差（失敗拆解、走中間的指標、訓練損失、(1,32) 逐 seed、同側對獨立三種尺度）

- 寫於 2026-12-21，在執行 `scripts/narm_posthoc5_diagnose.py` 之前 commit。（`docs/narm/posthoc_addendum_5.md`；不要和 `tierB_addendum_5` 之類混淆。）
- 依據：`docs/canonical_numbers_narm.md`「沒有收進本表的東西」一節（事後拆解要進論文，先寫成 commit 過的腳本並登記），以及 `docs/narm/posthoc_addendum_1.md`、`posthoc_addendum_4.md` 的格式與嚴格度。本附錄不修改 `docs/ANALYSIS_PLAN_narm.md` 任何條文，也不修改任何已發布的數字。
- 起因：論文 v10 的模擬同儕審查（`docs/reviews/external_critiques_v10_2026-12-21.md` 第二份，Major 1、Major 4 與最後的 What Would Make This Paper Publishable）指控論文沒有診斷 MIP 的下降（示範越多越差、訓練越久越差、(1,32)、n＝200 的 MIP-L 一群 seed 偏低），並提出兩個可檢驗的假設。本附錄把這兩個假設各自能在**既有的結果列**上被看到什麼，連同判讀規則，在算出任何新數字之前寫定。
- **全部是探索性事後描述（exploratory post hoc）**：不是登記結果，不產生類別，不改變 B1（不能判定）與 C3，不改變 R1–R35。資料是觀察性的（沒有介入），所以規則只回傳 consistent with／inconsistent with／these data cannot tell；**一致不等於證明**。
- 只讀既有的列，不跑 GPU，不跑任何新訓練。

## 0. 已經看過／還沒看過

已經看過（這些都不是本附錄的新量）：
- 論文 v10 全文、教練 v10（`docs/reviews/coach_v10_2026-12-21.md`）、模擬審查全文。審查引用的論文表格數字（已發布）：(1,32)、n＝200 的 MIP-L 12 個 seed 裡 8 個在 0.363–0.593、4 個在 0.737–0.827（Table XIII）；MIP 在 (2,4) 隨 n 單調下降 0.823→0.637；n＝3200 的 MIP-L 在 (4,2) 為 0.2234、MIP 為 0.7088；MIP-E 在 (4,2)、(2,4)、(8,2)、(8,4) 的變化量 −0.4597、−0.3324、−0.2790、−0.2618（Table XII；比較基準以論文表為準）；同側對獨立四個配置平均的 AUC：FM 0.9429→0.9756、MIP 0.7360→0.9071，Δ_C＝−0.1384（Table VII）；教練從原始資料暫算的四個配對配置同側 FM 優勢（**教練的暫算，不可引用**）。
- **主 session 看過的列**：main 第一列（FM (1,8) n＝50 seed 0）；capmatch 第一列（MIP-L (1,8) n＝50 seed 7：probe_mid 1.0、collision 0.113）；capmatch_epoch 第一列（MIP-E (2,4) seed 0：collision 0.813、timeout 0.008、probe_mid 1.0）。**後兩列的後果**：一列撞桿 0.113、一列撞桿 0.813，probe_mid 都是 1.0，所以「探針指標在 MIP 家族飽和」已經被懷疑；規則因此事先含一個飽和開關（P2，第 2 節）。另外，MIP-E 那一列的失敗幾乎全是撞桿，所以 P1（失敗以撞桿為主）對 MIP-E 方向的結果已經有一筆已知的資料點；P1 因此不是獨立的檢驗，第 2 節照實寫。
- **起草本附錄的 session 看過的**：(a) main、c1、capmatch、capmatch_epoch 各檔第一列的**欄位名稱、型別與清單長度，沒有看任何值**（loss_curve 長度 241 對 48,000 步、481 對 96,000 步；probe_y 長度 N×1000；extra_evals 長度 2 或 4）；(b) 已發布的 `narm_summary.json`、`posthoc_describe.json`、`capmatch_describe.json`、`epoch_describe.json` 的鍵名；(c) 測試 T1 在真實資料上跑過，**不印、不寫任何導出量**：結果只有通過／不通過（見第 5 節）；(d) 腳本的 `build` 與 `render` 在真實資料上以「警告視為錯誤」在記憶體裡完整跑過一次，只為確認不會出錯：只印了「完成、完整性失敗 0 項、各節都有內容、md 字數」，**V1–V6 的任何值都沒有印出、沒有寫檔、沒有人看**（`results/narm/posthoc5/` 不存在）。
- **V5 的方向在寫定前已部分看過（commit 前由主 session 補記）**：主 session 用已發布的四配置平均算過 log-odds 上升（FM +0.88、MIP +1.25）與錯誤率下降比（FM 57.3%、MIP 64.8%）；`docs/reviews/critiques_v10_factcheck_2026-12-21.md` 用已發布的逐配置平均數算過 log-odds 差（(4,8) 方向清楚、(4,4) 約平手、(2,8) 反向）、同側 MIP 錯誤率約隨 1/N 的型態，並引用 `narm_report.md` 已發布的 probe16 中間比例（FM 0.036、MIP 0.601）。所以 V5 只是把這些補上逐 seed 區間，不是獨立的檢驗。
- 第一平台對 BC-MLP 崩潰的事後診斷（第 1 節「背景」引用）。
- `docs/narm/tierB_addendum_3.md` 第 19 行的調參資料：MIP-L 對 MIP 的增益集中在小 n。

**還沒看過**：V1–V6 的所有值（含各 seed 的撞桿／逾時、probe_y、final_loss、loss_curve 的任何尾段、同側的錯誤率比與 log-odds 差）；是否 MIP 家族的 probe_mid 真的幾乎全是 1.0；MIP 的 1000 個探針樣本是否真的全同（只從程式讀到「推論沒有噪聲」）；(8,4)、n＝200 的 MIP-L 是否也有一群 seed 偏低。

## 1. 欄位定義與限制（讀自 `dpm/arm_eval.py`、`dpm/narm.py`、`dpm/policies.py`、`scripts/run_s2.py`，凍結版 tag `narm-frozen`／5b1642d；`dpm/policies.py` 之後只加了 `_build_net` 與 HT 登錄，不影響 MIP、FM）

**collision、timeout、success**（`narm.rollout_narm`）
- **逐「手臂回合」**：一列有 E＝300 個 episode、每個 episode N 隻臂，三個欄位都是 E×N 個手臂回合上的比例（不是逐 episode）。
- 每隻臂**第一個事件**決定結果（latched）：末端線段碰桿（先檢查）→ collision；否則末端進入目標 0.02 內 → success；整段 T＝60 步都沒有事件 → timeout。事件之後仍繼續模擬（只用來量 `drift_*`），不改紀錄。所以 **success＋collision＋timeout＝1 恆成立**，`success`＝`s_arm`；timeout 的意思就是「既沒成功也沒撞」，含任何形式的沒到（卡住、繞遠、關節到限位），欄位本身不能分。
- `norm_success`＝`success`／`expert_success`（同一批評估任務上專家的 s_arm），進 AUC 前截到 [0,1]（凍結定義）。**失敗拆解用未正規化的 success／collision／timeout**，因為只有它們相加為 1；`expert_success` 一併列出。
- 一列只有一個數（12 seed 平均才有區間）；沒有逐 episode 的紀錄（主掃描沒開 `--episode_log`，結果檔旁沒有 `_eplog`）。

**probe_mid、probe_y、probe_mid_arm、probe_never**（`narm.probe_narm`、`arm_eval.probe_cross_y`）
- **單一名義起點與單一目標**：所有臂在名義姿勢（起點 (0.7, 0)）、目標 PROBE_GOAL＝(0.9, 0)（目標範圍的正中心），N 隻臂看到**完全相同**的觀測；不是評估時的散佈起點（ρ0＝0.017）、也不是閉環軌跡上的狀態。
- **開環**：取第一個 chunk（H_p＝16 步）執行，之後**保持最後一個動作**（零階保持）到最多 60 步；y 是末端**第一次到達 x＝BAR_X（0.80）** 時的 y（線性內插），沒到則為 NaN（`probe_never`，`probe_y` 存 null）。
- **中間帶**：|y| < 0.16（`bar_half`＝0.16 是桿的半長，列內有 `bar_half` 欄），NaN 不算中間。所以 probe_mid 是「開環走完第一個 chunk 再保持時，會在桿的範圍內穿過桿的平面」的比例，是撞桿的代理，**不是撞桿本身**。`probe_mid_arm` 是逐臂的比例，`probe_mid` 是它們的平均（腳本逐列核對）。專家路徑穿過桿平面時 |y|≥ 0.16＋0.05。
- **MIP 沒有推論噪聲**（`policies.MIP._sample_norm`：a1＝f(0,o,0)、a＝f(a1,o,t*)，沒有注入噪聲），1000 個樣本是同一個觀測重複，**預期全同**；所以每臂的 probe_mid_arm 是 0 或 1，一列只有 N 個不同的 y（N＝1 時只有 1 個），probe_mid 在 N＋1 個值裡。腳本把「一臂的 1000 個 y 有幾種不同值」與「非 0／1 的 probe_mid_arm」寫成計數（V2 確定性檢查）；若計數非 0，以計數為準。FM 有噪聲，1000 個樣本是真的分布。
- **對 H-mean 的含意（限制）**：(i) 探針只在狀態空間的一個點（最對稱的點），閉環碰桿發生在散佈起點與推進後的各種狀態；(ii) MIP 在該點是一個確定的值，所以逐 seed 的探針指標只有 N＋1 級（N＝1 時是 0／1），大部分列可能同值；(iii) 兩列已知（上節）都是 1.0 而撞桿率差很多，所以這個指標在 MIP 家族可能沒有鑑別力；(iv) 有 N 隻臂時，探針給每臂完全相同的觀測，無法顯示「其他臂的動作透露該走哪邊」這類跨臂依賴。**直接檢驗 H-mean 要的是閉環穿過桿平面的 y（`--episode_log` 的 `cross_y`），主掃描沒有。**
- 連續指標：每臂的 probe_y（1000 個樣本）取 |y| 的中位數（MIP 就是那個確定的值），再對 seed×臂取中位數與四分位。

**probe16_***：只執行第一個 chunk 的 16 個動作、不延伸；中間帶固定 |y16|＜0.065；只在專家預檢（≥0.95）通過時才有值，否則為 None。V2 只列通過的列數與中間比例，不進規則。

**final_loss、loss_curve**（`policies._TorchPolicy.fit`）
- `loss_curve` 在 `it % 200 == 0` 或最後一步記錄**單一 minibatch（256）的損失**（不是整段平均、不是 EMA 網路的損失）：24,000 步 121 點、48,000 步 241 點、96,000 步 481 點（腳本核對長度與 `final_loss` ＝ 最後一點，容差 1e-5）；數值四捨五入到 5 位。學習率是餘弦排程到 0，所以尾段是學習率最小的一段。
- **FM 與 MIP 的損失目標不同，不可互比**：FM 回歸速度場（a−x0，含噪聲 x0，損失有不為 0 的下限）；MIP 是兩項損失，第二項除以 (1−t*)²＝0.01（放大 100 倍）。MIP 家族內也只有同寬同步數的列可比（MIP：512／24,000；MIP-L：1024／48,000；MIP-E：512／96,000）。動作先正規化（FM zscore、MIP minmax）。
- 尾段＝最後 ceil(0.10×點數) 個記錄點（至少 2 個；121 點取 13、241 點取 25、481 點取 49），取均值與變異係數 cv（標準差／均值）；`spike`＝（第一個 10% 之後的最大值）／（後半段的中位數）。這些是**單一 minibatch 損失的描述量，噪聲大**，沒有「正常範圍」的外部標準，所以規則只做同格內的 seed 間比較。

**不用的欄位**：`drift_*`（事件後的漂移，與失敗原因無關）、`mmd`（MIP 輸出是確定的，與 FM 的分布比較不屬於本題）、`extra_evals`（見第 7 節，列為後續）、`traj_data.npz`（(4,4)、n＝800、seed 0 的 4 個 episode，無法做統計；只能作為說明性的個例）。

**背景：第一平台**
- `results/s1/main_a_report.md` §7 D4：BC-MLP 訓練步數×4，n_links＝3 的成功率 0.443→0.003，n_links＝8 的 0.040→0.027；final loss 下降（0.0024→0.0014、0.0018→0.0010）；probe middle 兩邊都是 1.000；依 §12 D4 的規則判為「崩潰不是欠擬合」。
- `PROGRESS.md` 第 58 行把原因記為固定對稱起點，並收回「MIP 示範越多越差可能與步數固定有關」的推論；§12 RC1：J-eval 條件下回歸方法走的那一側與 sign(ee_y0) 一致的比例 0.961 [0.943, 0.972]，但 FM／DDPM 也有 0.89–0.97，所以「順著起點偏移選邊」不是回歸方法獨有。第二平台的調參資料（`tierB_addendum_3.md` 第 19 行）顯示加大 MIP 的增益集中在小 n。
- 這些是第一平台的結果，只作背景：第二平台的起點有散佈（ρ0＝0.017），任務與配置都不同，不能直接搬過來。

## 2. 假設、預測與預先寫定的判讀規則

兩個假設都來自審查（審查把它們寫成「明顯可檢驗的假設」）。本附錄只問：既有列上的描述量，**與它的預測一致、不一致、還是看不出來**。

### H-mean（L2 迴歸收斂到條件平均，輸出走中間而撞桿）

預測（在 MIP 家族的 C0 資料上）：
- **P1　失敗以撞桿為主**：成功率隨 n（或隨步數）下降的配置裡，下降量主要是撞桿增加，不是逾時增加。
- **P2　探針的「走中間」指標隨 n 上升、且成功率低的格較高。**
- **P3　逐 seed 關聯**：同一格內，走中間的指標越高，成功率越低。

**P1 的規則**（三組比較各自算；A＝MIP n 800→3200、B＝MIP-L n 800→3200、C＝MIP→MIP-E 在 n＝3200；11 個 C0 配置，逐 seed 配對差）：
- 配置「進分母」＝成功率平均下降 ≥ 0.05；配置「達門檻」＝進分母且 Δ撞桿／（−Δ成功）≥ 0.80。
- 進分母的配置數 < 6 → these data cannot tell；達門檻比例 ≥ 0.75 → consistent with；≤ 0.25 → inconsistent with；其餘 → these data cannot tell。
- **P1 的特異性低**：任何產生碰桿的原因（包括與「走中間」無關的）都滿足 P1；而且 success＋collision＋timeout＝1，所以「失敗以撞桿為主」在 MIP 的失敗本來多是撞桿時近乎必然。**P1 單獨 consistent 不構成對 H-mean 的支持。**

**P2 的規則**（逐方法：MIP、MIP-L，各用自己的 C0 的 44 格＝11 配置×4 個 n）：
- **飽和開關**：該方法 C0 列中 probe_mid＝1.0 的比例 ≥ 0.90 → 探針的中間帶指標視為飽和，改用「中間度」c＝−（每臂 |y| 中位數的列平均）；否則 c＝probe_mid_arm 的列平均。（|y| 越小越靠近桿的中央，c 越大。）
- (a)＝11 個配置中 c(n＝3200)＞c(n＝800) 的個數；(b)＝44 格的 c 與格平均成功率（截到 [0,1]）的 Spearman。
- (a) ≥ 8 且 (b) ≤ −0.5 → consistent with；(a) ≤ 3 且 (b) ≥ −0.2 → inconsistent with；其餘（含 c 有 NaN）→ these data cannot tell。
- 注意格與格之間不獨立（同配置、同 n 的 seed 共用示範），(b) 不是 44 個獨立點。

**P3 的規則**（同一個 c；V6）：
- 每個 C0 格（44 格）算 12 個 seed 的 Spearman(c，成功率)；c 或成功率在格內是常數的格沒有定義。有定義的格 < 10 → these data cannot tell；逐格 Spearman 的中位數 ≤ −0.4 → consistent with；≥ −0.1 → inconsistent with；其餘 → these data cannot tell。
- MIP 的 c 在格內只有 N＋1 級（或只有 0／1），大部分格可能沒有定義；這時規則回傳 these data cannot tell，這是預期結果之一。

**H-mean 的合成**（腳本照這個機械地回傳，MIP 用 P1(A)，MIP-L 用同一規則、P1 取 B）：
- inconsistent with：P1 為 inconsistent，或 P2 與 P3 都是 inconsistent；
- consistent with：P1 為 consistent、P2 或 P3 至少一個 consistent、且 P1、P2、P3 都不是 inconsistent；
- 其餘：these data cannot tell。

**一致不等於證明**：就算回傳 consistent with，也只是這幾個描述量沒有與 H-mean 的預測矛盾；(i) P1 的特異性低；(ii) 探針是單點（見第 1 節限制）；(iii) 其他說法（例如條件平均在非對稱的散佈起點仍會被起點偏移推向某一邊、輸出對狀態不夠平滑、有限樣本下回歸到示範的某一側等）可能預測同一組現象。模型內部（輸出是否真的等於條件平均）沒有被量，也沒有量過閉環穿過桿平面的 y。

### H-opt（(1,32)、n＝200 的 MIP-L 有一群 seed 偏低，是最佳化的問題，學習率沒調）

只對這一格（事先固定）做規則；(8,4)、n＝200 做同一張表當對照，不進 H-opt 的判讀。
- **分群**（在 MIP-L 這一格的 12 個 seed 的截到 [0,1] 的 norm_success 上）：排序後相鄰值的最大間隙 ≥ 0.10、且兩側各 ≥ 3 個 seed → 有分群，低群＝間隙以下；否則沒有分群，規則回傳 these data cannot tell（沒有「一群偏低」可以談）。已知（以審查引用的區間 0.593 與 0.737 計）(1,32)、n＝200 有分群（最大間隙約 0.144），所以分群規則在這一格預期成立，這是已知的、不是檢驗。
- 三個逐 seed 的訓練曲線特徵：尾段均值（主要）、尾段 cv、spike；各自的「低群高於高群」的秩 AUC＝低群×高群所有配對中低群較大的比例（平手算 0.5）。再算 Spearman（成功率，尾段均值）（12 個 seed），以及同一個分群套在**同 seed 的主掃描 MIP** 的尾段均值上的秩 AUC（對照：差別是否是 seed 層級的資料性質）。
- **consistent with**：[尾段均值秩 AUC ≥ 0.90 且 Spearman ≤ −0.6 且主掃描 MIP 對照的秩 AUC ＜ 0.90] 或 [尾段 cv 與 spike 的秩 AUC 都 ≥ 0.90]。
- **inconsistent with**：三個秩 AUC 都在 [0.30, 0.70] 且 |Spearman| ≤ 0.30。
- 其餘 → these data cannot tell。
- 虛無下的機率（8 對 4 個 seed，窮舉）：秩 AUC ≥ 0.90 的機率 7/495＝0.014；三個特徵各自落在 [0.30, 0.70] 約 0.72，所以「inconsistent」在沒有任何訊號時也會以約 0.25 的機率出現（獨立近似），它只代表「這些特徵看不到低群與高群的差別」，**不是**「最佳化沒問題」。
- **一致不等於證明**：consistent with 只表示低群的曲線特徵和高群不同；這和最佳化問題、與資料性質、與初始化都相容。這批資料沒有學習率的變動，**不能檢驗「學習率沒調」本身**。同 seed 的主掃描 MIP（同一組示範與評估任務、不同寬度與步數）只是粗略的對照。

### 允許與禁止的措辭
- 結果句只能寫「這批資料上，預先寫定的規則回傳 consistent with／inconsistent with／these data cannot tell（H-mean 或 H-opt；附上哪個比較、哪組資料）」，並附限制（探針是單點、MIP-L 的限制 1、2、觀察性）。
- **不能寫** because、caused by、due to、由…造成、因為、來自、導致、主導、決定、證實、解釋了、機制是；也不寫「崩落」「訓練失敗」「過擬合」「欠擬合」「不穩定」作為結論。不寫兩個假設的勝負比較。`docs/canonical_numbers_narm.md`「不能寫」清單與 `docs/ANALYSIS_PLAN_narm.md` §10 照舊適用。
- 不產生類別（不套 §7.2、不改 B1、C3）。

## 3. 描述（V1–V6）

通則：配置＝C0 的 11 個（V5 與 V6 的同側部分用 C1 的 4 個：(2,8)、(4,4)、(2,16)、(4,8)）；方法＝FM、MIP（主掃描）、MIP-L（capmatch）、MIP-E（capmatch_epoch，只有 n＝3200、C0）；12 個 seed；區間用凍結的 `t_ci`（widen＝1.0），腳本用 `narm_posthoc_describe.ci4`；AUC 用凍結的 `analyze_narm.auc`（權重 (1,2,2,1)／6）。完整性檢查用 `narm_posthoc2_describe.load_all`（main、c1、capmatch）與 `narm_epoch_describe.check_epoch`（epoch），再加上診斷列的逐列一致性與「與已驗證的列逐格相同」；任何一項不過，只輸出失敗清單，結束碼非 0。

- **V1　失敗拆解**：每方法×示範種類×配置×n 的 12 seed 平均 success／collision／timeout（逐手臂回合，未正規化）、collision 與 timeout 的 12 seed 區間、撞桿占失敗的比例（Σcollision／(Σcollision＋Σtimeout)）。另外 P1 的三組配對比較（上節）。
- **V2　走中間的指標**：每格的 probe_mid 平均、(seed×臂) 中 probe_mid_arm ≥ 0.5 的比例、每臂 |y| 中位數的中位數與四分位、probe_never、probe16 通過的列數與中間比例，並列成功率（截到 [0,1]）。每方法的確定性與一致性檢查（只有計數）與 C0 列中 probe_mid＝1.0 的比例（飽和開關）。P2、P3 的規則回傳。
- **V3　訓練損失**：每格的 final_loss、尾段均值（含區間）、尾段 cv、spike；MIP→MIP-E 在 n＝3200 的逐 seed 配對：尾段損失的變化與成功率的變化並列（第一平台 D4 的第二平台版），尾段損失較低的配置數、成功率較低的配置數、兩者同時的配置數。不訂規則（損失不能鑑別 H-mean，見第 1 節）。
- **V4　(1,32)、n＝200 的 MIP-L 逐 seed**：成功率、撞桿、逾時、probe_mid、|y|、final_loss、尾段均值／cv／spike，右側並列同格同 seed 的主掃描 MIP；(8,4)、n＝200 同一張表。H-opt 規則回傳。另掃描：同一個分群規則套到每一個 MIP 家族格，列出有分群的格（描述，不進規則）。
- **V5　同側對獨立**：(2,8)、(4,4)、(2,16)、(4,8) 各自在 C0、C1 的 AUC_FM、AUC_MIP、AUC_MIP-L；三種尺度（X＝MIP、MIP-L；FM 為共同比較對象；逐 seed 計算，12 seed 的 95% t 區間）：
  1. 成功率差：AUC_FM − AUC_X（同側減獨立就是已登記的 Δ_C 的算法，核對到 1e-9，不改它）；
  2. 錯誤率比：ln[ max(1−AUC_X, ε) ／ max(1−AUC_FM, ε) ]，逐 seed 取 ln 再取區間；
  3. log-odds 差：logit(AUC_FM) − logit(AUC_X)，AUC 先截在 [ε, 1−ε]。
  ε 的截斷規則：**主要 ε＝0.002**（AUC 錯誤率的解析度——300 個 episode 裡一次失敗乘上 AUC 權重 1/6–2/6——約 0.0006–0.0011，ε 約為其 2–3 倍），**敏感度 ε＝0.01**；兩者都報，並報下限實際生效的 (seed, 方法, 條件) 個數。AUC 是各 n 成功率的加權平均，不是單一事件的機率，log-odds 只是單調轉換，**不認定哪一種尺度才對**；三種尺度的「同側減獨立」變化各自在四個配置平均後取區間，只陳述區間含不含 0 與方向。另列 C1 減 C0 的 AUC 上升量、C0 的天花板餘地（1−AUC）與用掉的比例（上升／餘地，餘地 ≤ ε 時不算）。不寫「天花板壓縮占多少」這種單一數字；三個尺度並列讓讀者自己看。
- **V6　seed 層級關聯**：MIP、MIP-L、MIP-E 每一格 12 個 seed 的 Spearman（中間度對成功率；probe_mid_arm 平均與 −|y| 兩種都存 json），有定義的格數、逐格中位數、為負的比例；圖 2 是格層級的散布（每格的 |y| 中位數的中位數對平均成功率）。只作描述；P3 規則在 V2。

輸出：`results/narm/posthoc5/posthoc5_diagnose.{md,json}`（json 含 provenance、每個輸入檔的 sha256、所有值）與兩張圖：`fig1_failure_split.png`（11 個配置各一格，x 是 n，實線撞桿、虛線逾時，MIP、MIP-L、FM 三色，MIP-E 的 n＝3200 用菱形）、`fig2_probe_vs_success.png`。圖軸標籤為英文，可直接進論文。

## 4. 不做的事

- 不改 `scripts/analyze_narm.py`、不改 runner、不改已發布的輸出與任何已發布的數字；不改變任何登記結果；不重跑任何訓練。
- 不做任何檢定、p 值；Spearman 與秩 AUC 只作描述；規則的門檻是事先固定的，不依結果調整。
- 不看逐 episode 的紀錄（沒有）；不用 `traj_data.npz` 做統計；不用 `extra_evals`、`mmd`、`drift_*`。
- 不論各項的值是什麼，全部都報告，不挑；規則回傳什麼就寫什麼。

## 5. 驗證

測試：`.venv/bin/python -m pytest -q tests/test_narm_posthoc5_diagnose.py`（單檔；不送 GPU；不寫入 results/、paper/）。
- T1　真實資料，**不印、不寫、不斷言任何導出的診斷量**：四個來源的所有列通過逐列一致性（success＋collision＋timeout＝1、success＝s_arm、norm_success＝success／expert_success、loss_curve 長度與 final_loss、probe_mid 與 probe_mid_arm、probe_y 長度、probe16 欄位）；每一列與已驗證的同格列逐格相同；已發布的 G、G^L、mip_gain（11 配置）、Δ_C、Δ_C^L（含逐配置）、同側對獨立的平均 AUC 水準逐位重現（1e-9），Δ_C 的已發布小數 −0.1384。
- T2　合成資料：獨立的 numpy／scipy 實作重算 V1（平均、占比、P1 計數與規則）、損失特徵（含記錄規則 `it % 200 == 0 or it == steps−1` 的長度）、V2（中間度、飽和開關、P2、P3）、V3、V5（三種尺度、ε 下限、逐配置與合併的變化、上升與餘地）、分群規則與秩 AUC；手造的格驗證 H-opt 規則三種回傳與 H-mean 合成表的每一種組合。
- T3　完整性：逐列一致性的各種破壞（和不為 1、loss_curve 缺一點、probe_y 缺一個、probe_mid 與逐臂不符、probe16 欄位不符、expert_success 不符、final_loss 不符、缺列、epoch 缺列、非有限值）、缺檔、壞 JSON，各自使腳本不輸出任何表（也不輸出圖），結束碼非 0；已驗證列與診斷列不同、重複、集合不同時，訊息各自點名。
- T4　輸出：md 不含歸因詞與判語詞；每個規則行只含三個固定片語之一；md 的值與 json 一致；json 含輸入檔 sha256、provenance、兩張圖；失敗執行會先刪除舊輸出（含舊圖）。
- T5　第 2 節的常數（門檻、ε、固定格）與本附錄一致；附錄本身含這些常數。
- **這一輪的結果**：`tests/test_narm_posthoc5_diagnose.py` 40 個測試全過（含真實資料的 T1 四項）。真實資料上的 V1–V6 輸出**還沒有寫檔、沒有人看**。

## 6. 執行方式

執行前：本附錄、`scripts/narm_posthoc5_diagnose.py`、`tests/test_narm_posthoc5_diagnose.py` 先 commit（記錄 sha）；`free -h` 看可用記憶體。

CPU、單一程序；測試載入真實資料的峰值約 0.73 GB；開跑門檻＝實測用量＋3 GB：
```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 .venv/bin/python scripts/narm_posthoc5_diagnose.py
```
在乾淨工作樹上執行。輸出連同腳本 commit 的 sha 才能寫進論文；依 `docs/canonical_numbers_narm.md` 與 `docs/experiments.tsv` 的慣例登記（新增 R36 起的列，標「探索性事後描述，未登記」，附本附錄與腳本 sha；experiments.tsv 補 sha 與 argv）。

## 7. 若要因果檢驗，需要的新實驗（只列，不做）

- **閉環穿過桿平面的 y**：重跑（或在新的 checkpoint 上）用 `--episode_log`，記錄逐臂的 `cross_y`、`side`、`fail_type`；H-mean 的直接量就是閉環時 MIP 是否穿過桿的中央。目前主掃描沒存 checkpoint，需要重訓。
- **探針換成散佈起點上的多個狀態**：在散佈起點與目標範圍內取多個觀測，量第一個 chunk 的 y，取代單點探針。
- **最佳化對照**（針對 H-opt）：(1,32)、n＝200 的 MIP-L 用 `--train_seed_offset`（只改網路初始化與 minibatch 順序，示範與評估不變）重訓同樣 12 個 seed，並掃學習率（至少 3 個值）；若偏低的 seed 隨初始化改變而換人，與「偏低的是這幾組示範」是不同的圖像。需要事先登記。
- **條件平均的直接計算**：用示範資料估計條件平均（例如核迴歸）當參照，比較 MIP 輸出與它的距離隨 n 與步數的變化。
- **其他臂的觀測遮蔽**（教練 Q3）：同側示範下遮住其他臂的觀測，看 MIP 的上升是否消失；這回答的是 V5 的另一個問題（跨臂資訊），不是本附錄的假設。
- 以上都需要 GPU 與新的登記；本附錄不做。

## 8. 之後寫論文時要記得

- 論文若引用本附錄的輸出：每句標「exploratory post hoc」，並附探針是單點、MIP-L 的限制、觀察性；規則行只寫三個固定片語之一；不寫歸因。
- 這個輸出不改變 θ 為 undetermined、Δ_C 為負這兩個已登記的結果；V5 只是把 Δ_C 放在另外兩種尺度旁邊看，也不改變它。
- 模擬審查裡 DDPM-v 在同側示範下下降約 20 點的現象（審查 Major 1 末段）不在本附錄範圍（沒有 DDPM 的診斷欄位分析）。
