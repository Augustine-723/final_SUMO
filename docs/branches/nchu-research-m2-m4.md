# 分支說明：feature/nchu-research-m2-m4

2026-12-15 更新：本分支另納入 SUMO 1.29 版本對齊、進口等待與停車場速度覆寫修復，以及固定動作回歸，見 [最新驗收](../progress/2026-12-15-safety-fixes.md)。下文 M4 的碰撞為 v3 歷史阻擋；修正後 v4 尚未啟動正式訓練，仍以草稿 PR 保留。

此分支接續已合併的路網 PR #3，以原專案 `Augustine-723/final_SUMO` 的 `main`（`bf7d690`）為基底。內容為 M2／M3 研究流程與 M4 訓練檢查點；**M4 尚有可重現的車人碰撞，不能視為完整 RL 比較成果，也不應直接恢復正式訓練。**

## 本次內容

| 節點 | 已完成內容 | 狀態與限制 |
|---|---|---|
| M2 | 空白現場調查表、嚴格匯入驗證、八個獨立車／人燈組的有限時序回放；固定／感應基準可共用行人計畫 | 合成驗證通過；尚無現場實測資料 |
| M3 | 65 維研究觀測，涵蓋 N/E/S/W/P、行人等待、實際燈色；balanced_wait 計入全部車輛停止、待插入延遲與路側行人等待；保存成本及品質指標 | 合成驗證通過；公平性／動態獎勵仍為草案 |
| M4a | DQN／PPO 短程訓練、重載推論、三種基準配對；完整回合 checkpoint、optimizer／RNG／DQN replay 續跑 | 短程流程通過，不代表長程安全或已收斂 |
| M4b | 三個訓練種子、等互動預算、驗證／測試分離、時限控制、品質失敗即停止、診斷重現與報表 | 共保存 10／180 個正式完整回合，長程驗收失敗，待修復 |

研究控制層另加入至少 3 秒黃燈及 2 秒全紅過渡，避免獨立行人事件直接把車行綠燈切成紅燈，並保留較長的名義黃燈。這些時長是工程假設；安全層造成的回放偏差仍會記錄，不能稱為已確認的現場秒數。

CPU／GPU 的套件設定分開，支援凍結 `cpu`／`cuda` 裝置選擇。本輪僅使用 CPU；GTX 1650 已辨識，但未安裝 CUDA wheel、未量測 GPU 加速比。A2C 尚未加入。

原有大型訓練與最終評估 workflow 改為手動觸發，避免一般 push 自動執行舊版大實驗。原本 smoke-test workflow 仍可由 push／PR 觸發；本分支不直接修改 `main` 或部署網站。

## 必須先解決的阻擋

v3 的 PPO／22，第 2 回合 evening／交通種子 `1220001` 出現行人卡住、1 次車人碰撞及 17 次車輛 teleport。378 車與 112 人雖完成通行，仍屬無效案例。失敗回合未發布 checkpoint；從上一個完整 checkpoint 重跑後，路徑、return、碰撞、teleport 及抵達數完全一致。

下一步需檢查北側 walking area、行穿線與左轉車停等位置，以及新 WALK 互鎖／轉向讓行是否形成相互等待，並新增回歸案例。根因尚未定位；不得以刪除種子、關閉碰撞檢查或放寬驗收規避。修改共用環境後，應重新凍結協定及訓練，不能混用修正前的模型。

## 驗證與資料範圍

- Windows、Conda `sumo_rl`、SUMO 1.29.0；完整單元／整合測試與發布前檢查記錄見 [validation.json](../../experiments/checkpoints/nchu-research-m2-m4-2026-12-14/validation.json)。測試通過不等於長程訓練已通過。
- [M2／M3 驗證摘要](../../experiments/m2_m3/validation.json)、[M4 短程驗收](../../experiments/m4/session-20261214-cpu-v3/pilot_acceptance.json) 與 [M4 已知失敗重現](../../experiments/m4/session-20261214-cpu-v3/reproduction_PPO22_episode2.json) 均納入 Git。
- 本分支只上傳程式、設定、文件與輕量 CSV／JSON／曲線。不含 `results/` 中的模型、replay buffer、RNG、完整 FCD 或本機來源快照；這些仍留在原電腦，另一台電腦需要另行複製或重新產生。
- 凍結雜湊使用當時檔案的原始位元組。Git 換行轉換可能改變雜湊；若要重現既有本機實驗，應使用其 `source_snapshot/` 原始來源，不可改寫 manifest 繞過驗證。新研究應從目前 checkout 重新 prepare。
- 本機正在編輯的 `submission/Final_Presentation.pptx` 與 Office 暫存鎖定檔不屬於此次研究提交，保留原樣。

操作入口：[M2／M3 說明](../nchu_m2_m3.md)、[M4 說明](../nchu_m4.md)、[目前阻擋與下次工作](../progress/2026-12-14-m4.md)。這次以草稿 PR 保留審查入口，未自動合併。
