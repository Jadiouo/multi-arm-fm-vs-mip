# NUMBERS_final：封版稿（v11.3 → final）新增數字的出處與核對

對象：`main.tex`／`main.pdf`（封版候選，2026-12-23）。v11.3（commit b10d64a）以前的數字見 `NUMBERS_v11.md` 及更早的 NUMBERS 檔。

## 自動核對（2026-12-23）
- 方法：抽出封版稿中所有小數與千分位整數，去掉 v11.3 已有的，剩下 74 個；逐一在 `docs/canonical_numbers_narm.md`、`results/narm/tierD_describe/*.md`、`results/narm/tierC_describe/*.md` 找逐字相同的值，或能四捨五入成它的更多位數值。
- 結果：73 個找得到；1 個（86,400）是算術：E1 shuffle 依捐贈側別分層的兩組手臂回合 43,392＋43,008（`results/narm/tierC_describe/tierC_e1.md` 第 47 行）。
- 核對腳本是一次性的，指令與輸出留在本檔，沒有另存成 repo 腳本。

## 新增數字的出處（依 canonical 列）
| canonical | 內容 | 論文位置 | 出處檔 |
|---|---|---|---|
| R52 | D1：逐臂 MIP 0.7202／0.7125（ℓ＝0.7163）、集中式 0.7496／0.9174、γ、ρ 與其區間 | 摘要、Discussion、補充 I.5 | `results/narm/tierD_describe/tierD_d1.{md,json}` |
| R53 | D2：2,434 個失敗 episode 0 個分邊、撞桿／逾時率、277／73、C0 對照 | 正文 IV-A、補充 I.6 | `results/narm/tierD_describe/tierD_d2.{md,json}` |
| R54 | D3：Δ_N 與區間、Δ8−Δ2、C0 對照、逐格範圍 | Discussion、補充 I.7、Table XIII | `results/narm/tierD_describe/tierD_d3.{md,json}` |
| R55 | D3 事後：各 N 第一步／第二步（同側與獨立）、空間 0.2160（seed 0.2050–0.2250）、增加／空間、H3b 最大可能差 0.0200–0.0567 | Discussion、補充 I.7、Table XIII | `results/narm/tierD_describe/tierD_d3_room.{md,json}`（`scripts/narm_tierD_d3_room.py`） |
| R56 | D2 事後：逾時臂最終 x 0.8474–0.9412、離目標最近距離中位數 0.0275（0.0200–0.0782）、12-seed 撞桿／逾時率、D2 同側計數（手臂 28,800，失敗臂 3,766＝撞桿 1,872＋逾時 1,894） | 正文 IV-A、補充 I.6 | `results/narm/tierD_describe/tierD_d2_timeouts.{md,json}`（`scripts/narm_tierD_d2_timeouts.py`） |
| R51 | E1：48,580（有記錄到過桿線的手臂回合，含 478 個撞桿）、0.4994 | 補充 I.1 | `results/narm/tierC_describe/tierC_e1_sidecheck.{md,json}` |
| R49 | E3：同格 MIP 0.787（1e-3）、0.824（3e-4）、0.555（1e-4） | 正文 IV-B、補充 I.3、Table XII | `results/narm/tierC_describe/tierC_e3.{md,json}` |

## 封版這一輪（Part A）改了什麼
1. 補充 I.6 加 D2 同側計數（失敗臂 3,766＝撞桿 1,872＋逾時 1,894），支撐正文「about half collisions and half timeouts」；Table XIII 改成同側與獨立各三列，各列有第一步、第二步與 Δ_N。
2. 摘要與引言拿掉「五個成立、三個無法判定」的計分寫法，改成直接寫 E2、D1、D2、D3、E3 的結果；摘要補 0.75 基準（使用者決定）；摘要 200 詞（去掉 \cite、把 \FM／\MIP 展開成字、去掉 $ 後按空白分詞；前一版用刪掉巨集的數法少算，實為 203，審查 final r1 抓到）。
3. IV-B 的 E3：同格 MIP 在 3e-4 升到 0.824、在 1e-4 降到 0.555。
4. Discussion 的 D3 段縮成兩句，保留「兩條規則都不可能回傳 consistent with、寫規則時沒檢查」的揭露（使用者決定）。
5. 補充材料行距 0.97（`\linespread`，只作用在 `\clearpage` 之後），全文 17 頁 → 16 頁；正文第 1–4 頁的 pdftotext 與改行距前逐字相同。
