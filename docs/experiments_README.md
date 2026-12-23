# experiments.tsv 說明

`docs/experiments.tsv` 對 `results/s1/` 底下每一個 `.jsonl` 列一行（tab 分隔，UTF-8）。目的：任何結果都能回溯到「哪一版程式、哪一行指令」。

| 欄位 | 意義 |
|---|---|
| `results_file` / `rows` / `tag` | 結果檔名、列數（執行中的檔是快照）、`--tag` |
| `commit` | 產生結果時的程式版本。單一 sha＝可確定；`範圍 X..Y`＝只能確定落在兩個 commit 之間；`無法確定` |
| `commit_basis` | 判定 commit 的依據（git log 對照、列欄位、PROGRESS 等） |
| `command` / `command_basis` | 完整指令與來源。`gpujob ls` 或腳本原文＝原文；basis 開頭為「重建」＝由 PROGRESS／列欄位反推，不是原文 |
| `date` | 檔案 mtime（約等於結束時間，本機時區） |
| `device` / `purpose` / `notes` | 在哪跑、為什麼跑、補充 |

「commit 可確定」的意思：runner、`dpm/`、`modal_s1.py` 的版本可確定。執行當下工作區有沒有未 commit 的修改，舊結果無法驗證，一律標為推論。

## 從 git 欄位加入之後
`scripts/run_s1.py` 與 `scripts/modal_s1.py` 的每一列自帶 `git_sha`、`git_dirty`、`argv`、`torch_version`（`dpm/provenance.py`）。
`git_dirty` 只檢查 `dpm/ scripts/ tests/ data/ pyproject.toml`，所以 `results/`、`.scratch/`、`docs/` 不會讓它變 true。拿不到 git 時為 null。
分析腳本（`analyze_s1a/v3/posthoc`、`select_v3`）的 summary json 有 `meta`，report 末尾有 `<!-- provenance: ... -->`。
有這些欄位的結果，`commit` 欄直接抄 `git_sha`，`git_dirty` 為 true 時要在 notes 說明。

## 規則
**之後每次送工作，都要先在這裡加一行**（送出前，不是跑完才補）：
1. 用 `git log -1` 確認要跑的程式已 commit，再送工作。
2. 加一行：tag、預定指令、commit、purpose。`rows` 跑完後補。
3. 沒辦法確定的欄位寫「無法確定」，不要猜。
4. 新增 `.jsonl` 到 `results/s1/` 時，這個表也要一起 commit。
