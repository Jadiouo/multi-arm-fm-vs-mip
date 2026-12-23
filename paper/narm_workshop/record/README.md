# narm 論文的工程紀錄（process record）

> 公開版說明：這裡提到的 commit、tag、`NUMBERS_v*`、`v4_sealed/` 與 `docs/canonical_numbers_narm.md` 都在未公開的開發 repo 裡。這個公開 repo 只有一個快照 commit，用 `git log` 查不到這些識別碼。下文「審查期間不公開」是當時要投稿時寫的。

這個資料夾放 v4 補充材料裡「證明流程乾淨、但不影響讀者對結論信心」的工程紀錄。v5 論文（`../main.tex`）把這些搬出來，正文只留會改變讀者對結論信心的東西（ρ0 的選法、調參不對稱、天花板、敏感度分析讓 θ_32 翻號、證據層級表）。

內容逐字承接 v4（`../v4_sealed/main.tex`）補充 E、F.3、F.4、F.5、F.8、C、H 的事實與數字；沒有重新計算任何數字。路徑一律相對於專案根目錄。Commit 識別碼在審查期間不公開，所以這裡只寫順序，並指向 repo 內寫有識別碼的檔案。

| 檔案 | 內容 | v4 的位置 |
|---|---|---|
| `traceability.md` | 凍結、跑、分析、入庫的 commit 順序；什麼叫「預先登記」 | 補充 E、F.3 第一與第四段、H 的「Order of events」 |
| `report_corrections.md` | 凍結報告的兩處呈現錯誤與更正方式 | 補充 F.3 |
| `capacity_check_table.md` | 容量檢查 32 列完整表與其說明 | 補充 F.4、F.5、Table S1 |
| `pilot_dose.md` | ρ0 劑量 pilot 的原始數字（5 個劑量）與四條標準 | 補充 C、Table p05 |
| `literature_search.md` | 文獻搜尋（8 次查詢）的紀錄 | 補充 F.8 |

論文的數字出處對照在 `../NUMBERS_v5.md`；數字的權威來源是 `docs/canonical_numbers_narm.md`。
